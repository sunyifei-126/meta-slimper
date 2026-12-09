"""Feature tokenization and the stacked SlimPer ranker."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .config import FeatureSchema, SlimPerConfig
from .data import RequestBatch
from .layers import SegmentLinear, SlimPerLayer, mlp


class FeatureTokenizer(nn.Module):
    def __init__(self, schema, config):
        super().__init__()
        self.schema = schema
        self.config = config
        width = config.embedding_dim
        table_sizes = {
            "table_" + feature.table_name: feature.vocabulary_size
            for group in (schema.user_sparse, schema.candidate_sparse, schema.event_sparse)
            for feature in group
        }
        self.embeddings = nn.ModuleDict(
            {name: nn.Embedding(size, width, padding_idx=0) for name, size in table_sizes.items()}
        )
        self.content = mlp(len(schema.event_sparse) * width, config.hidden_dim, width)
        self.action = nn.Embedding(schema.num_actions, width)
        self.watch = nn.Embedding(config.watch_buckets, width)
        self.engagement = mlp(2 * width, config.hidden_dim, width)
        self.position = nn.Embedding(config.max_history, width)
        self.delta = nn.Embedding(config.time_buckets, width)
        self.context = nn.Conv1d(width, width, config.context_window, bias=False)
        self.user_dense = self._dense_module(schema.user_dense_dim)
        self.candidate_dense = self._dense_module(schema.candidate_dense_dim)

    def _dense_module(self, input_width):
        if input_width == 0:
            return None
        return mlp(input_width, self.config.hidden_dim, self.config.dense_dim)

    def pool(self, fields, features):
        tokens = []
        for feature in features:
            ids = fields[feature.name]
            mask = (ids != 0).unsqueeze(-1)
            embedded = self.embeddings["table_" + feature.table_name](ids) * mask
            pooled = embedded.sum(-2)
            if feature.pooling == "mean":
                pooled = pooled / mask.sum(-2).clamp_min(1)
            tokens.append(pooled)
        return torch.stack(tokens, dim=-2)

    @staticmethod
    def bucketize(values, num_buckets):
        return torch.floor(torch.log2(1 + values)).long().clamp(0, num_buckets - 1)

    def forward(self, batch: RequestBatch):
        cfg = self.config
        user = self.pool(batch.user_sparse, self.schema.user_sparse)
        candidate = self.pool(batch.candidate_sparse, self.schema.candidate_sparse)
        content = self.content(self.pool(batch.event_sparse, self.schema.event_sparse).flatten(-2))
        mask = batch.history_mask.unsqueeze(-1)
        content = content * mask
        positions = torch.arange(content.shape[1], device=content.device)
        temporal = self.position(positions) + self.delta(
            self.bucketize(batch.delta_seconds, cfg.time_buckets)
        )
        engagement = self.engagement(
            torch.cat(
                (
                    self.action(batch.actions),
                    self.watch(self.bucketize(batch.watch_seconds, cfg.watch_buckets)),
                ),
                dim=-1,
            )
        )
        events = content + temporal + engagement
        if cfg.use_context:
            # Left padding implements the causal window [t-w+1, ..., t].
            local = F.pad(content.transpose(1, 2), (cfg.context_window - 1, 0))
            events = events + self.context(local).transpose(1, 2)
        events = events * mask
        user_dense = user.new_zeros(user.shape[0], cfg.dense_dim)
        candidate_dense = candidate.new_zeros(*candidate.shape[:2], cfg.dense_dim)
        if self.user_dense is not None:
            user_dense = self.user_dense(batch.user_dense)
        if self.candidate_dense is not None:
            candidate_dense = self.candidate_dense(batch.candidate_dense)
        dense = torch.cat(
            (
                user_dense[:, None, :].expand(-1, candidate.shape[1], -1),
                candidate_dense,
            ),
            dim=-1,
        )
        return user, candidate, events, dense


@dataclass
class SlimPerOutput:
    logits: torch.Tensor
    knowledge_base: torch.Tensor
    diagnostics: list[dict[str, torch.Tensor]]


class SlimPer(nn.Module):
    """Multi-task binary ranker with request-shared user-side tokenization.

    ``forward`` returns [requests, candidates, tasks] logits. Padding and label
    masks belong to the batch and are respected by Trainer and its predictors.
    """

    def __init__(self, schema: FeatureSchema, config: SlimPerConfig | None = None):
        super().__init__()
        self.schema = schema
        self.config = config or SlimPerConfig()
        cfg = self.config
        self.tokenizer = FeatureTokenizer(schema, cfg)
        self.initialize = SegmentLinear(len(schema.candidate_sparse), cfg.kb_slots)
        self.layers = nn.ModuleList(
            [SlimPerLayer(cfg, len(schema.user_sparse)) for _ in range(cfg.num_layers)]
        )
        readout_count = cfg.num_layers if cfg.layerwise_readout else 1
        self.readout_projection = nn.ModuleList(
            [SegmentLinear(cfg.kb_slots, cfg.compressed_slots) for _ in range(readout_count)]
        )
        self.readouts = nn.ModuleList(
            [
                mlp(
                    cfg.compressed_slots * cfg.embedding_dim,
                    cfg.hidden_dim,
                    len(schema.tasks) * cfg.task_dim,
                    cfg.dropout,
                )
                for _ in range(readout_count)
            ]
        )
        self.task_weight = nn.Parameter(torch.empty(len(schema.tasks), cfg.task_dim))
        self.task_bias = nn.Parameter(torch.zeros(len(schema.tasks)))
        nn.init.xavier_uniform_(self.task_weight)

    def forward(self, batch: RequestBatch, return_details=False):
        if batch.history_mask.shape[1] > self.config.max_history:
            raise ValueError("History exceeds max_history; use RequestCollator to truncate")
        user, candidate, events, dense = self.tokenizer(batch)
        history_mask = batch.history_mask
        if not self.config.use_history:
            history_mask = torch.zeros_like(history_mask)
        knowledge = self.initialize(candidate)
        task_embedding = None
        diagnostics = []
        for index, layer in enumerate(self.layers):
            knowledge, detail = layer(knowledge, user, events, history_mask, dense, return_details)
            if return_details:
                diagnostics.append(detail)
            if self.config.layerwise_readout or index == len(self.layers) - 1:
                readout_index = index if self.config.layerwise_readout else 0
                projected = self.readout_projection[readout_index](knowledge).flatten(2)
                embedding = self.readouts[readout_index](projected).reshape(
                    *knowledge.shape[:2], len(self.schema.tasks), self.config.task_dim
                )
                task_embedding = embedding if task_embedding is None else task_embedding + embedding
        logits = (task_embedding * self.task_weight).sum(-1) + self.task_bias
        if return_details:
            return SlimPerOutput(logits, knowledge, diagnostics)
        return logits

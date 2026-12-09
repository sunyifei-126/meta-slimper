"""The paper's segment projection and Select-Match-Refine operations.

R = requests, C = candidates, K = knowledge-base slots, H = heads,
q = query slots, t = template slots, d = embedding width, N = events.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import SlimPerConfig


class SegmentLinear(nn.Module):
    """Equation (13): project the slot axis, preserving embedding coordinates."""

    def __init__(self, in_slots, out_slots):
        super().__init__()
        self.projection = nn.Linear(in_slots, out_slots, bias=False)

    def forward(self, tokens):
        return self.projection(tokens.transpose(-1, -2)).transpose(-1, -2)


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, inputs):
        # Accumulate in float32 for half precision, retain float64 for gradcheck.
        values = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(inputs.dtype) * self.weight


def mlp(in_dim, hidden_dim, out_dim, dropout=0.0):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class SequenceSelection(nn.Module):
    """Equation (6), sharing history K/V across all candidates in a request.

    Candidates are folded into the query axis, so history is never repeated C times.
    The optional explicit path returns weights for inspection and uses O(RHCqN) memory.
    """

    def __init__(self, heads):
        super().__init__()
        self.heads = heads

    def forward(self, queries, events, event_mask, explain=False):
        requests, candidates, query_slots, width = queries.shape
        head_dim = width // self.heads
        query = queries.reshape(requests, candidates * query_slots, self.heads, head_dim)
        query = query.transpose(1, 2)  # [R,H,Cq,d/H]
        # A zero sentinel is visible only for entirely empty histories.
        events = F.pad(events, (0, 0, 0, 1))
        mask = torch.cat((event_mask, ~event_mask.any(-1, keepdim=True)), dim=-1)
        keys = events.reshape(requests, -1, self.heads, head_dim).transpose(1, 2)
        attention_mask = mask[:, None, None, :]
        weights = None
        if explain:
            scores = query @ keys.transpose(-1, -2) / math.sqrt(head_dim)
            weights = scores.masked_fill(~attention_mask, float("-inf")).softmax(-1)
            selected = weights @ keys
            weights = weights[..., :-1].reshape(requests, self.heads, candidates, query_slots, -1)
        else:
            selected = F.scaled_dot_product_attention(
                query, keys, keys, attn_mask=attention_mask, dropout_p=0.0
            )
        selected = selected.reshape(requests, self.heads, candidates, query_slots, head_dim)
        return selected, weights


class SparseSelection(nn.Module):
    """Equation (4): an MLP produces q-by-feature weights for each head.

    Both Q and S are compressed along their slot axis before concatenation.
    The final weights are unconstrained, following the parametric branch of Eq. (4).
    """

    def __init__(self, config, num_features):
        super().__init__()
        self.heads = config.num_heads
        self.queries = config.query_slots
        self.num_features = num_features
        self.query_summary = SegmentLinear(config.query_slots, 1)
        self.sparse_summary = SegmentLinear(num_features, 1)
        self.kernel = mlp(
            2 * config.embedding_dim,
            config.hidden_dim,
            config.num_heads * config.query_slots * num_features,
            config.dropout,
        )

    def forward(self, queries, sparse):
        requests, candidates, _, width = queries.shape
        query_summary = self.query_summary(queries).squeeze(-2)
        sparse_summary = self.sparse_summary(sparse).squeeze(-2)
        sparse_summary = sparse_summary[:, None, :].expand(-1, candidates, -1)
        weights = self.kernel(torch.cat((query_summary, sparse_summary), dim=-1))
        weights = weights.reshape(
            requests, candidates, self.heads, self.queries, self.num_features
        ).permute(0, 2, 1, 3, 4)
        values = sparse.reshape(
            requests, self.num_features, self.heads, width // self.heads
        ).permute(0, 2, 1, 3)
        selected = torch.einsum("rhcqf,rhfd->rhcqd", weights, values)
        return selected, weights


class SlimPerLayer(nn.Module):
    def __init__(self, config: SlimPerConfig, num_sparse):
        super().__init__()
        self.config = config
        self.query = SegmentLinear(config.kb_slots, config.query_slots)
        self.templates = SegmentLinear(config.kb_slots, config.template_slots)
        self.compress = SegmentLinear(config.kb_slots, config.compressed_slots)
        self.sparse_select = SparseSelection(config, num_sparse)
        self.sequence_select = SequenceSelection(config.num_heads)
        evidence_dim = config.num_heads * config.query_slots * config.template_slots
        if not config.use_matching:
            evidence_dim = config.query_slots * config.embedding_dim
        self.sparse_norm = RMSNorm(evidence_dim)
        self.event_norm = RMSNorm(evidence_dim)
        refine_input = (
            2 * evidence_dim + config.compressed_slots * config.embedding_dim + 2 * config.dense_dim
        )
        self.refine = mlp(
            refine_input,
            config.hidden_dim,
            config.kb_slots * config.embedding_dim,
            config.dropout,
        )

    def forward(self, knowledge, sparse, events, event_mask, dense, explain=False):
        cfg = self.config
        requests, candidates, _, width = knowledge.shape
        queries = self.query(knowledge)
        sparse_selected, sparse_weights = self.sparse_select(queries, sparse)
        event_selected, event_weights = self.sequence_select(queries, events, event_mask, explain)
        if cfg.use_matching:
            templates = (
                self.templates(knowledge)
                .reshape(
                    requests, candidates, cfg.template_slots, cfg.num_heads, width // cfg.num_heads
                )
                .permute(0, 3, 1, 2, 4)
            )
            sparse_scores = sparse_selected @ templates.transpose(-1, -2)
            event_scores = event_selected @ templates.transpose(-1, -2)
        else:
            # A selectable research ablation feeds retrieved vectors into refinement.
            sparse_scores, event_scores = sparse_selected, event_selected
        sparse_scores = sparse_scores.transpose(1, 2).flatten(2)
        event_scores = event_scores.transpose(1, 2).flatten(2)
        update = self.refine(
            torch.cat(
                (
                    self.sparse_norm(sparse_scores),
                    self.event_norm(event_scores),
                    self.compress(knowledge).flatten(2),
                    dense,
                ),
                dim=-1,
            )
        )
        knowledge = knowledge + update.reshape_as(knowledge)  # Equation (10)
        diagnostics = {}
        if explain:
            diagnostics = {"history_attention": event_weights, "sparse_weights": sparse_weights}
        return knowledge, diagnostics

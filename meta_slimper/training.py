"""Small fit/evaluate/predict API with masked multi-task loss and portable checkpoints."""

import os
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from .config import FeatureSchema, SlimPerConfig
from .metrics import binary_metrics, ranking_metrics
from .model import SlimPer


def masked_loss(logits, batch):
    """Average each observed task, then average active tasks with equal weights."""
    mask = batch.label_mask & batch.candidate_mask.unsqueeze(-1)
    counts = mask.sum(dim=(0, 1))
    active = counts > 0
    if not active.any():
        return None
    losses = F.binary_cross_entropy_with_logits(logits, batch.labels, reduction="none")
    per_task = (losses * mask).sum(dim=(0, 1)) / counts.clamp_min(1)
    return per_task[active].mean()


class Trainer:
    def __init__(self, model: SlimPer, device="cpu", learning_rate=1e-3, weight_decay=1e-5):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )

    def fit(self, train_loader, epochs=1, validation_loader=None):
        if epochs < 1:
            raise ValueError("epochs must be positive")
        history = []
        for epoch in range(epochs):
            self.model.train()
            loss_sum, updates = 0.0, 0
            for batch in train_loader:
                batch = batch.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                loss = masked_loss(self.model(batch), batch)
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 5.0, error_if_nonfinite=True
                )
                self.optimizer.step()
                loss_sum += loss.item()
                updates += 1
            if updates == 0:
                raise ValueError("Training requires at least one observed task label")
            row = {"epoch": epoch + 1, "mean_batch_loss": loss_sum / updates, "updates": updates}
            if validation_loader is not None:
                row["validation"] = self.evaluate(validation_loader)
            history.append(row)
        return history

    @torch.inference_mode()
    def evaluate(self, loader):
        was_training = self.model.training
        self.model.eval()
        labels = [[] for _ in self.model.schema.tasks]
        scores = [[] for _ in self.model.schema.tasks]
        groups = [[] for _ in self.model.schema.tasks]
        try:
            for batch in loader:
                batch = batch.to(self.device)
                logits = self.model(batch).cpu()
                targets = batch.labels.cpu()
                masks = (batch.label_mask & batch.candidate_mask.unsqueeze(-1)).cpu()
                for task in range(len(labels)):
                    mask = masks[..., task]
                    labels[task].append(targets[..., task][mask])
                    scores[task].append(logits[..., task][mask])
                    for row in range(len(logits)):
                        groups[task].append(
                            (targets[row, :, task][mask[row]], logits[row, :, task][mask[row]])
                        )
        finally:
            self.model.train(was_training)
        result = {}
        for task, name in enumerate(self.model.schema.tasks):
            target = torch.cat(labels[task]) if labels[task] else torch.empty(0)
            score = torch.cat(scores[task]) if scores[task] else torch.empty(0)
            result[name] = {**binary_metrics(target, score), **ranking_metrics(groups[task])}
        return result

    @torch.inference_mode()
    def predict(self, loader):
        """Return JSON-serializable rows in input order, omitting padded candidates."""
        was_training = self.model.training
        self.model.eval()
        rows = []
        try:
            for batch in loader:
                probabilities = self.model(batch.to(self.device)).sigmoid().cpu()
                for request, request_id in enumerate(batch.request_ids):
                    for candidate, candidate_id in enumerate(batch.candidate_ids[request]):
                        rows.append(
                            {
                                "request_id": request_id,
                                "candidate_id": candidate_id,
                                "scores": dict(
                                    zip(
                                        self.model.schema.tasks,
                                        probabilities[request, candidate].tolist(),
                                    )
                                ),
                            }
                        )
        finally:
            self.model.train(was_training)
        return rows

    def save(self, path):
        """Atomically replace a checkpoint containing model weights and feature metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "schema": self.model.schema.to_dict(),
            "config": self.model.config.to_dict(),
            "state_dict": {
                key: value.detach().cpu() for key, value in self.model.state_dict().items()
            },
        }
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=".checkpoint-", suffix=".pt"
        )
        os.close(descriptor)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    @classmethod
    def load(cls, path, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format")
        model = SlimPer(
            FeatureSchema.from_dict(payload["schema"]), SlimPerConfig(**payload["config"])
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return cls(model, device=device)

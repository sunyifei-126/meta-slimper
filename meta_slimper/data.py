"""Request-level JSONL loading, validation, padding, and missing-label masks."""

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .config import FeatureSchema


@dataclass
class RequestBatch:
    user_sparse: dict[str, torch.Tensor]
    candidate_sparse: dict[str, torch.Tensor]
    event_sparse: dict[str, torch.Tensor]
    user_dense: torch.Tensor
    candidate_dense: torch.Tensor
    actions: torch.Tensor
    delta_seconds: torch.Tensor
    watch_seconds: torch.Tensor
    history_mask: torch.Tensor
    candidate_mask: torch.Tensor
    labels: torch.Tensor
    label_mask: torch.Tensor
    request_ids: list[str]
    candidate_ids: list[list[str]]

    def to(self, device):
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                value = value.to(device)
            elif isinstance(value, dict):
                value = {key: tensor.to(device) for key, tensor in value.items()}
            values[field.name] = value
        return RequestBatch(**values)


class JsonlDataset(Dataset):
    """Index byte offsets so examples are read lazily from UTF-8 JSONL files."""

    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f"Dataset is empty: {self.path.name}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())


def _ids(value, feature):
    values = value if isinstance(value, list) else [value]
    if any(type(item) is not int or not 0 <= item < feature.vocabulary_size for item in values):
        raise ValueError(f"{feature.name}: IDs must be integers in [0, vocabulary_size)")
    return values


def _sparse(rows, features, shape):
    result = {}
    for feature in features:
        values = [_ids(row.get("sparse", {}).get(feature.name, []), feature) for row in rows]
        bag_size = max(1, max(map(len, values), default=0))
        tensor = torch.zeros(len(rows), bag_size, dtype=torch.long)
        for index, ids in enumerate(values):
            tensor[index, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        result[feature.name] = tensor.reshape(*shape, bag_size)
    return result


def _dense(rows, width, shape):
    values = [row.get("dense", [0.0] * width) for row in rows]
    if any(len(row) != width for row in values):
        raise ValueError(f"Expected {width} dense values per feature group")
    tensor = torch.tensor(values, dtype=torch.float32).reshape(*shape, width)
    if not torch.isfinite(tensor).all():
        raise ValueError("Dense values must be finite")
    return tensor


class RequestCollator:
    """Keep the most recent events, ordered oldest to newest, and pad on the right."""

    def __init__(self, schema: FeatureSchema, max_history=128):
        if max_history < 1:
            raise ValueError("max_history must be positive")
        self.schema = schema
        self.max_history = max_history

    def __call__(self, records):
        if not records or any(not row.get("candidates") for row in records):
            raise ValueError("Each batch and each request must contain candidates")
        schema = self.schema
        requests = len(records)
        candidates = max(len(row["candidates"]) for row in records)
        histories = [row.get("history", [])[-self.max_history :] for row in records]
        history_size = max(1, max(map(len, histories)))
        user_rows = [row.get("user", {}) for row in records]
        candidate_rows, event_rows = [], []
        candidate_mask = torch.zeros(requests, candidates, dtype=torch.bool)
        history_mask = torch.zeros(requests, history_size, dtype=torch.bool)
        labels = torch.zeros(requests, candidates, len(schema.tasks))
        label_mask = torch.zeros_like(labels, dtype=torch.bool)
        candidate_ids = []
        for request, (record, history) in enumerate(zip(records, histories)):
            items = record["candidates"]
            candidate_rows.extend(items + [{}] * (candidates - len(items)))
            event_rows.extend(history + [{}] * (history_size - len(history)))
            candidate_mask[request, : len(items)] = True
            history_mask[request, : len(history)] = True
            candidate_ids.append([str(item.get("id", index)) for index, item in enumerate(items)])
            for index, item in enumerate(items):
                for task_index, task in enumerate(schema.tasks):
                    label = item.get("labels", {}).get(task)
                    if label is not None:
                        if (
                            not isinstance(label, (int, float))
                            or not math.isfinite(label)
                            or not 0 <= label <= 1
                        ):
                            raise ValueError("Binary task labels must lie in [0, 1] or be null")
                        labels[request, index, task_index] = label
                        label_mask[request, index, task_index] = True
        action_values = [row.get("action", 0) for row in event_rows]
        if any(
            type(action) is not int or not 0 <= action < schema.num_actions
            for action in action_values
        ):
            raise ValueError("Event actions must be integer IDs in [0, num_actions)")
        temporal = {}
        for key in ("delta_seconds", "watch_seconds"):
            value = torch.tensor([row.get(key, 0.0) for row in event_rows], dtype=torch.float32)
            if not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"{key} must be finite and nonnegative")
            temporal[key] = value.reshape(requests, history_size)
        return RequestBatch(
            user_sparse=_sparse(user_rows, schema.user_sparse, (requests,)),
            candidate_sparse=_sparse(
                candidate_rows, schema.candidate_sparse, (requests, candidates)
            ),
            event_sparse=_sparse(event_rows, schema.event_sparse, (requests, history_size)),
            user_dense=_dense(user_rows, schema.user_dense_dim, (requests,)),
            candidate_dense=_dense(
                candidate_rows, schema.candidate_dense_dim, (requests, candidates)
            ),
            actions=torch.tensor(action_values, dtype=torch.long).reshape(requests, history_size),
            history_mask=history_mask,
            candidate_mask=candidate_mask,
            labels=labels,
            label_mask=label_mask,
            request_ids=[str(row.get("request_id", index)) for index, row in enumerate(records)],
            candidate_ids=candidate_ids,
            **temporal,
        )


def make_loader(dataset, schema, config, batch_size=8, shuffle=False, seed=42):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=RequestCollator(schema, config.max_history),
        generator=torch.Generator().manual_seed(seed),
    )

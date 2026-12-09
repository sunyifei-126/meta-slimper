"""Deterministic, entirely artificial request data for exercising the public API."""

import json
import math
import random
from pathlib import Path

from .config import FeatureSchema, SlimPerConfig, SparseFeature


def demo_schema():
    return FeatureSchema(
        user_sparse=(SparseFeature("user_id", 66), SparseFeature("interests", 10, "category")),
        candidate_sparse=(SparseFeature("item_id", 130), SparseFeature("category", 10)),
        event_sparse=(SparseFeature("item_id", 130), SparseFeature("category", 10)),
        user_dense_dim=2,
        candidate_dense_dim=2,
        tasks=("click", "engage"),
        num_actions=4,
    )


def synthetic_requests(count=96, seed=42, max_history=32):
    if count < 1 or max_history < 0:
        raise ValueError("count must be positive and max_history nonnegative")
    rng = random.Random(seed)
    records = []
    for index in range(count):
        favorite = rng.randrange(2, 10)
        activity = rng.random()
        length = rng.randrange(max_history + 1)
        history = []
        for event in range(length):
            item = rng.randrange(2, 130)
            history.append(
                {
                    "sparse": {"item_id": item, "category": 2 + (item - 2) % 8},
                    "action": rng.randrange(1, 4),
                    "watch_seconds": rng.random() * 60,
                    "delta_seconds": (length - event) * 300,
                }
            )
        candidates = []
        for candidate in range(rng.randrange(2, 6)):
            item = rng.randrange(2, 130)
            category = 2 + (item - 2) % 8
            quality, relevance = rng.random(), rng.random()
            click_logit = -1.5 + 2.5 * (category == favorite) + quality + activity
            engage_logit = -2.0 + 1.5 * (category == favorite) + 2 * relevance
            candidates.append(
                {
                    "id": f"candidate-{candidate}",
                    "sparse": {"item_id": item, "category": category},
                    "dense": [quality, relevance],
                    "labels": {
                        "click": int(rng.random() < 1 / (1 + math.exp(-click_logit))),
                        "engage": int(rng.random() < 1 / (1 + math.exp(-engage_logit))),
                    },
                }
            )
        records.append(
            {
                "request_id": f"synthetic-{seed}-{index}",
                "user": {
                    "sparse": {"user_id": rng.randrange(2, 66), "interests": [favorite]},
                    "dense": [activity, length / max(1, max_history)],
                },
                "history": history,
                "candidates": candidates,
            }
        )
    return records


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_demo(directory, count=96, seed=42):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, size, split_seed in (
        ("train", count, seed),
        ("valid", max(8, count // 4), seed + 1),
        ("test", max(8, count // 4), seed + 2),
    ):
        write_jsonl(directory / f"{name}.jsonl", synthetic_requests(size, split_seed))
    (directory / "schema.json").write_text(json.dumps(demo_schema().to_dict(), indent=2) + "\n")
    (directory / "config.json").write_text(json.dumps(SlimPerConfig().to_dict(), indent=2) + "\n")

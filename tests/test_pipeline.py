import copy
import json

import pytest
import torch

from meta_slimper import JsonlDataset, RequestCollator, SlimPer, SlimPerConfig, Trainer, make_loader
from meta_slimper.cli import main
from meta_slimper.metrics import binary_auc, binary_metrics, ranking_metrics
from meta_slimper.synthetic import demo_schema, synthetic_requests, write_demo
from scripts.prepare_movielens import prepare


def test_fit_checkpoint_and_prediction_roundtrip(tmp_path):
    torch.manual_seed(1)
    schema = demo_schema()
    config = SlimPerConfig(num_layers=1, hidden_dim=32)
    rows = synthetic_requests(4, max_history=4)
    loader = make_loader(rows, schema, config, batch_size=2)
    trainer = Trainer(SlimPer(schema, config))
    assert trainer.fit(loader)[0]["updates"] == 2
    before = trainer.predict(loader)
    checkpoint = tmp_path / "model.pt"
    trainer.save(checkpoint)
    restored = Trainer.load(checkpoint)
    assert restored.predict(loader) == before
    assert len(before) == sum(len(row["candidates"]) for row in rows)
    assert all(0 <= p <= 1 for row in before for p in row["scores"].values())


def test_cli_end_to_end(tmp_path):
    data = tmp_path / "data"
    main(["make-demo", "--output", str(data), "--requests", "4"])
    config = {"num_layers": 1, "embedding_dim": 8, "hidden_dim": 16}
    (data / "config.json").write_text(json.dumps(config))
    checkpoint = tmp_path / "model.pt"
    main(
        [
            "train",
            "--train",
            str(data / "train.jsonl"),
            "--schema",
            str(data / "schema.json"),
            "--config",
            str(data / "config.json"),
            "--valid",
            str(data / "valid.jsonl"),
            "--output",
            str(checkpoint),
        ]
    )
    for command in ("evaluate", "predict", "explain"):
        args = [command, "--checkpoint", str(checkpoint), "--data", str(data / "test.jsonl")]
        if command != "evaluate":
            args += ["--output", str(tmp_path / f"{command}.json")]
        main(args)
    assert json.loads((tmp_path / "explain.json").read_text())["layers"]
    assert (tmp_path / "predict.json").read_text().strip()


@pytest.mark.parametrize("label", [float("nan"), 2.0, -1.0])
def test_reject_invalid_labels(label):
    rows = synthetic_requests(1)
    rows[0]["candidates"][0]["labels"]["click"] = label
    with pytest.raises(ValueError):
        RequestCollator(demo_schema())(rows)


def test_id_contract_and_recent_history_truncation():
    rows = synthetic_requests(1, seed=7, max_history=20)
    original = copy.deepcopy(rows)
    collate = RequestCollator(demo_schema(), max_history=2)
    batch = collate(rows)
    assert batch.history_mask.shape[1] <= 2
    if rows[0]["history"]:
        assert (
            batch.event_sparse["item_id"][0, -1, 0] == rows[0]["history"][-1]["sparse"]["item_id"]
        )
    assert rows == original
    rows[0]["candidates"][0]["sparse"]["item_id"] = 130
    with pytest.raises(ValueError):
        collate(rows)


def test_auc_ties_and_degenerate_metrics():
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    assert binary_auc(labels, torch.zeros(4)) == 0.5
    assert binary_auc(labels, labels) == 1.0
    assert binary_auc(labels, -labels) == 0.0
    assert binary_metrics(torch.ones(4), torch.zeros(4))["auc"] is None
    assert binary_metrics(torch.empty(0), torch.empty(0))["count"] == 0
    metrics = ranking_metrics([(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))])
    assert metrics["mrr@10"] == 0.5
    assert metrics["ndcg@10"] == pytest.approx(1 / 1.584962500721156)


def test_jsonl_lazy_dataset(tmp_path):
    write_demo(tmp_path, count=4)
    dataset = JsonlDataset(tmp_path / "train.jsonl")
    assert len(dataset) == 4
    assert dataset[0]["request_id"] == "synthetic-42-0"


def test_movielens_strict_time_split_and_ties(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "movies.dat").write_text("1::Example A::Drama\n2::Example B::Comedy\n")
    lines = [f"1::{1 + index % 2}::{1 + index % 5}::{100 + index // 2}\n" for index in range(20)]
    (raw / "ratings.dat").write_text("".join(lines))
    output = tmp_path / "converted"
    metadata = prepare(raw, output, max_history=4)
    assert metadata["counts"] == {"train": 16, "valid": 2, "test": 2}
    for split in ("train", "valid", "test"):
        rows = [json.loads(line) for line in (output / f"{split}.jsonl").read_text().splitlines()]
        assert all(event["delta_seconds"] > 0 for row in rows for event in row["history"])
        assert all(len(row["history"]) <= 4 for row in rows)
    train = JsonlDataset(output / "train.jsonl")
    assert train[0]["history"] == train[1]["history"] == []

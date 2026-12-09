"""Command-line data generation, training, evaluation, prediction, and explanation."""

import argparse
import json
from pathlib import Path

import torch

from .config import FeatureSchema, SlimPerConfig
from .data import JsonlDataset, make_loader
from .model import SlimPer
from .synthetic import write_demo, write_jsonl
from .training import Trainer


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="meta-slimper personalized ranking lab")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("make-demo", help="Create artificial multi-candidate request data")
    demo.add_argument("--output", default="data/demo")
    demo.add_argument("--requests", type=int, default=96)
    demo.add_argument("--seed", type=int, default=42)
    train = commands.add_parser("train")
    train.add_argument("--train", required=True)
    train.add_argument("--valid")
    train.add_argument("--schema", required=True)
    train.add_argument("--config")
    train.add_argument("--output", default="artifacts/model.pt")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=42)
    for command in ("evaluate", "predict", "explain"):
        child = commands.add_parser(command)
        child.add_argument("--checkpoint", required=True)
        child.add_argument("--data", required=True)
        child.add_argument("--batch-size", type=int, default=8)
        child.add_argument("--device", default="cpu")
        if command in ("predict", "explain"):
            child.add_argument("--output", required=True)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.command == "make-demo":
        write_demo(args.output, args.requests, args.seed)
        print(f"Generated synthetic data in {args.output}")
        return
    if args.command == "train":
        torch.manual_seed(args.seed)
        schema = FeatureSchema.from_dict(read_json(args.schema))
        config = SlimPerConfig(**read_json(args.config)) if args.config else SlimPerConfig()
        trainer = Trainer(
            SlimPer(schema, config), device=args.device, learning_rate=args.learning_rate
        )
        train_loader = make_loader(
            JsonlDataset(args.train), schema, config, args.batch_size, True, args.seed
        )
        valid_loader = None
        if args.valid:
            valid_loader = make_loader(JsonlDataset(args.valid), schema, config, args.batch_size)
        history = trainer.fit(train_loader, args.epochs, valid_loader)
        trainer.save(args.output)
        print(json.dumps(history, indent=2, allow_nan=False))
        return
    trainer = Trainer.load(args.checkpoint, args.device)
    model = trainer.model
    loader = make_loader(JsonlDataset(args.data), model.schema, model.config, args.batch_size)
    if args.command == "evaluate":
        print(json.dumps(trainer.evaluate(loader), indent=2, allow_nan=False))
    elif args.command == "predict":
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.output, trainer.predict(loader))
    else:
        # Bound the inspection to one request. Full weights scale with history length.
        record = loader.dataset[0]
        batch = loader.collate_fn([record]).to(args.device)
        with torch.inference_mode():
            output = model(batch, return_details=True)
        size = int(batch.history_mask[0].sum())
        result = {
            "request_id": batch.request_ids[0],
            "candidate_ids": batch.candidate_ids[0],
            "tasks": list(model.schema.tasks),
            "probabilities": output.logits[0].sigmoid().tolist(),
            "history_order": "oldest_to_newest_after_truncation",
            "layers": [
                {
                    "history_attention": layer["history_attention"][0, ..., :size].tolist(),
                    "sparse_weights": layer["sparse_weights"][0].tolist(),
                }
                for layer in output.diagnostics
            ],
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

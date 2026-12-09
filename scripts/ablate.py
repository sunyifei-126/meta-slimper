"""Run controlled architecture comparisons on one fixed data split."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from meta_slimper import FeatureSchema, JsonlDataset, SlimPer, SlimPerConfig, Trainer, make_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", default="artifacts/ablation.json")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = Path(args.data_dir)
    schema = FeatureSchema.from_dict(json.loads((root / "schema.json").read_text()))
    config = SlimPerConfig(**json.loads((root / "config.json").read_text()))
    variants = {
        "slimper": config,
        "one_layer": replace(config, num_layers=1),
        "without_matching": replace(config, use_matching=False),
        "without_context": replace(config, use_context=False),
        "without_history": replace(config, use_history=False),
        "last_layer_readout": replace(config, layerwise_readout=False),
    }
    results = []
    for seed in args.seeds:
        for name, variant in variants.items():
            torch.manual_seed(seed)
            trainer = Trainer(SlimPer(schema, variant), device=args.device)
            train = make_loader(
                JsonlDataset(root / "train.jsonl"), schema, variant, shuffle=True, seed=seed
            )
            valid = make_loader(JsonlDataset(root / "valid.jsonl"), schema, variant)
            trainer.fit(train, args.epochs)
            results.append(
                {
                    "variant": name,
                    "seed": seed,
                    "config": variant.to_dict(),
                    "parameters": sum(p.numel() for p in trainer.model.parameters()),
                    "validation": trainer.evaluate(valid),
                }
            )
            print(f"Completed {name}, seed {seed}", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

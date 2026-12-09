"""A complete, small training-to-prediction example using synthetic requests."""

import json

import torch

from meta_slimper import SlimPer, SlimPerConfig, Trainer, make_loader
from meta_slimper.synthetic import demo_schema, synthetic_requests


def main():
    torch.manual_seed(42)
    schema, config = demo_schema(), SlimPerConfig()
    train = make_loader(synthetic_requests(24, seed=42), schema, config, shuffle=True)
    valid = make_loader(synthetic_requests(8, seed=43), schema, config)
    trainer = Trainer(SlimPer(schema, config))
    trainer.fit(train, epochs=1, validation_loader=valid)
    trainer.save("artifacts/quickstart.pt")
    restored = Trainer.load("artifacts/quickstart.pt")
    print(json.dumps(restored.predict(valid)[:3], indent=2))


if __name__ == "__main__":
    main()

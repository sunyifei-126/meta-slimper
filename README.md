# meta-slimper

**Select, Match, Refine — a PyTorch lab for personalized ranking.**

[中文说明](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Data contract](docs/data.md) · [Experiments](docs/experiments.md)

Build request-level rankers for search, advertising, and recommendation with explicit feature schemas, multi-task predictions, and inspectable history attention. This independent educational implementation follows the public SlimPer paper. The package interface is inspired by DeepCTR's modular feature and model workflow. [SlimPer paper](https://arxiv.org/abs/2607.12281) · [DeepCTR](https://github.com/shenweichen/DeepCTR)

## What you can explore

- A fixed-size knowledge base for each candidate, refined through stacked layers.
- Separate sparse MLP selection and history attention, followed by explicit template matching.
- User-side tokenization shared across candidates, including multi-valued sparse features and event content, action, watch-time, time and local context.
- Multi-task training with missing-label masks, checkpoint reload, prediction export and attention inspection.
- Synthetic request data, a MovieLens 1M adapter, and controlled ablations for depth, matching, context, history and readout.

## Quick start

Use Python 3.10 or newer. Run these commands from the repository root. Install a suitable PyTorch build for your accelerator if needed. The default examples run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python examples/quickstart.py
```

On Windows, activate with `.venv\Scripts\activate`. The example constructs artificial requests, makes a few training updates, saves and reloads a checkpoint, and prints per-candidate probabilities. The numbers depend on the run and describe the synthetic task.

### Command-line workflow

```bash
slimper make-demo --output data/demo --requests 96
slimper train --train data/demo/train.jsonl --valid data/demo/valid.jsonl \
  --schema data/demo/schema.json --config configs/small.json \
  --epochs 1 --output artifacts/model.pt
slimper evaluate --checkpoint artifacts/model.pt --data data/demo/test.jsonl
slimper predict --checkpoint artifacts/model.pt --data data/demo/test.jsonl \
  --output artifacts/predictions.jsonl
slimper explain --checkpoint artifacts/model.pt --data data/demo/test.jsonl \
  --output artifacts/attention.json
```

`python -m meta_slimper` is also available. Predictions contain `request_id`, `candidate_id` and a `scores` mapping from task names to probabilities. Rows follow input order. Rank candidates by the task score relevant to your application. The explanation command inspects the first request and exports each layer's history weights and sparse selection weights.

### Python API

```python
import torch
from meta_slimper import SlimPer, SlimPerConfig, Trainer, make_loader
from meta_slimper.synthetic import demo_schema, synthetic_requests

torch.manual_seed(42)
schema = demo_schema()
config = SlimPerConfig(embedding_dim=32, num_layers=3, kb_slots=8)
train = make_loader(synthetic_requests(24, seed=42), schema, config, shuffle=True)
test = make_loader(synthetic_requests(8, seed=43), schema, config)

trainer = Trainer(SlimPer(schema, config))
history = trainer.fit(train, epochs=1)
predictions = trainer.predict(test)
```

For ordinary PyTorch training loops, `model(batch)` produces logits of shape `[requests, candidates, tasks]`. Use `batch.candidate_mask` and `batch.label_mask` when computing losses. `model(batch, return_details=True)` also returns the final knowledge base and layer diagnostics.

## Public-data experiment

Download and extract MovieLens 1M under `data/raw/`, following its usage terms. The adapter predicts whether an observed rating is at least four stars. It uses a global chronological 80/10/10 split and strictly earlier events as history. Earlier held-out events become available as the simulated evaluation clock advances. [Dataset and terms](https://grouplens.org/datasets/movielens/1m/)

```bash
python scripts/prepare_movielens.py --source data/raw/ml-1m --output data/movielens
slimper train --train data/movielens/train.jsonl --valid data/movielens/valid.jsonl \
  --schema data/movielens/schema.json --config data/movielens/config.json \
  --output artifacts/movielens.pt
slimper evaluate --checkpoint artifacts/movielens.pt --data data/movielens/test.jsonl
python scripts/ablate.py --data-dir data/movielens --seeds 17 42 73
```

Public-data scores measure this adapter's task. The paper's industrial experiments use proprietary data and a different training system. Here, AdamW, a causal convolution, logarithmic time buckets and compact MLP widths are documented implementation choices. Feed and Reels presets match the published `L`, `K`, `d`, `q`, `t` dimensions. Their remaining settings are configurable reproduction choices.

## Project map

| Path | Purpose |
| --- | --- |
| `meta_slimper/config.py` | Feature schemas and model configuration |
| `meta_slimper/data.py` | Lazy JSONL reader and request collation |
| `meta_slimper/model.py` | Tokenizers, knowledge-base initialization and task readout |
| `meta_slimper/layers.py` | Select, Match, Refine with equation references |
| `meta_slimper/training.py` | Training, evaluation, prediction and checkpoints |
| `scripts/` | Public-data preparation and ablations |
| `tests/` | Numerical, masking, temporal and pipeline checks |

## Verification

```bash
python -m pytest -q
ruff check .
```

Tests cover forward/backward finiteness, request and candidate independence, padding, empty histories, SDPA equivalence and gradients, causal context, missing labels, checkpoint round-trips and the CLI. Full benchmark training and deployment measurements are separate experiments. This repository contains implementation and verification code, with experiment outputs generated locally.

## References and license

Please cite the original research when using the architecture.

```bibtex
@misc{wang2026slimper,
  title = {SlimPer: Make Personalization Model Slim and Smart},
  author = {Wang, Siqi and Chen, Xianjie and others},
  year = {2026},
  eprint = {2607.12281},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR},
  url = {https://arxiv.org/abs/2607.12281}
}
```

Source code is available under the [MIT license](LICENSE). External datasets retain their respective licenses.

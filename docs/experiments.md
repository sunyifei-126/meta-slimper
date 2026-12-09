# Reproducible experiments

## Configurations

| Configuration | L | K | d | q | t | Intended use |
| --- | --- | --- | --- | --- | --- | --- |
| `small.json` | 3 | 8 | 32 | 2 | 4 | CPU examples and debugging |
| `paper_feed.json` | 5 | 64 | 256 | 16 | 32 | Published Feed architecture dimensions |
| `paper_reels.json` | 7 | 64 | 256 | 16 | 32 | Published Reels architecture dimensions |

`d` is total model width in this implementation. Presets specify head count, hidden widths, event windows and history limits as independent implementation choices. The published dimensions come from Appendix A. [SlimPer PDF](https://arxiv.org/pdf/2607.12281)

## Controlled ablations

```bash
python scripts/ablate.py --data-dir data/demo --epochs 1 --seeds 17 42 73
```

The script compares the full model with one layer, vector-only refinement, disabled local context, disabled history evidence, and final-layer-only readout. It evaluates on validation data and records parameter counts and seeds. For a new hypothesis, change one configuration field, fix the split and preprocessing, and repeat across seeds. The matching ablation changes the refinement input width, so report the resulting parameter difference.

For capacity experiments, vary `kb_slots`, `query_slots` and `template_slots` together. For history-length studies, change `max_history` while holding all other settings fixed. Profile inference after warmup with synchronized device timing, and distinguish tokenization time from the refinement stack. Peak memory depends on the attention backend and whether diagnostics are enabled.

## Metrics and model selection

`evaluate` reports binary log loss, exact tie-aware ROC AUC and normalized entropy for each task. Normalized entropy divides log loss by the binary entropy of the observed labels. Single-class AUC and zero-entropy normalization return JSON null. Fractional targets support log loss, while AUC is defined only for binary labels.

NDCG@10 and MRR@10 average over requests with at least two labeled candidates and at least one positive target. The returned `ranking_groups` makes the denominator explicit. Evaluation buffers labels and scores in host memory to compute exact AUC.

Use validation results to select a configuration. Evaluate the selected model once on held-out test data. Record the schema, temporal split, feature transforms, optimizer, learning rate, seeds, library versions and hardware alongside results.

## Checkpoints and experiment scope

Checkpoints include architecture, schema and model tensors. Vocabulary mappings and normalization statistics belong to the data pipeline and must accompany a deployment. `Trainer.load` restores model weights for inference or a fresh optimizer run. Exact optimizer-state resumption needs a separate training-state checkpoint.

Tests exercise tiny synthetic and handcrafted fixtures. Full public benchmark runs, accelerator performance and production uplift require their own measured experiments. The initial project reports executable behavior and test outcomes, with performance claims reserved for those experiments.

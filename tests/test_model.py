import copy
from dataclasses import replace

import pytest
import torch

from meta_slimper import RequestCollator, SlimPer, SlimPerConfig
from meta_slimper.layers import SegmentLinear, SequenceSelection
from meta_slimper.synthetic import demo_schema, synthetic_requests
from meta_slimper.training import masked_loss


@pytest.fixture
def setup_model():
    torch.manual_seed(7)
    config = SlimPerConfig(
        embedding_dim=16, num_heads=2, num_layers=2, hidden_dim=32, max_history=16
    )
    schema = demo_schema()
    records = synthetic_requests(3, seed=7, max_history=10)
    records[0]["history"] = []
    model = SlimPer(schema, config)
    return model, RequestCollator(schema, config.max_history), records


def test_segment_projection_acts_on_slots():
    layer = SegmentLinear(3, 2)
    values = torch.randn(2, 4, 3, 5)
    torch.testing.assert_close(
        layer(values), torch.einsum("ok,bckd->bcod", layer.projection.weight, values)
    )


def test_finite_forward_backward_with_empty_history(setup_model):
    model, collate, records = setup_model
    batch = collate(records)
    output = model(batch, return_details=True)
    assert output.logits.shape == batch.labels.shape
    assert output.knowledge_base.shape[-2:] == (model.config.kb_slots, model.config.embedding_dim)
    loss = masked_loss(output.logits, batch)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert output.diagnostics[0]["history_attention"][0].count_nonzero() == 0


def test_all_histories_empty(setup_model):
    model, collate, records = setup_model
    for row in records:
        row["history"] = []
    batch = collate(records)
    logits = model(batch)
    masked_loss(logits, batch).backward()
    assert torch.isfinite(logits).all()


def test_batch_and_candidate_independence(setup_model):
    model, collate, records = setup_model
    model.eval()
    combined = model(collate(records))
    for request, record in enumerate(records):
        for candidate, item in enumerate(record["candidates"]):
            single = copy.deepcopy(record)
            single["candidates"] = [item]
            independent = model(collate([single]))
            torch.testing.assert_close(
                combined[request, candidate], independent[0, 0], atol=1e-5, rtol=1e-5
            )


def test_candidate_permutation_equivariance(setup_model):
    model, collate, records = setup_model
    model.eval()
    record = records[1]
    reversed_record = copy.deepcopy(record)
    reversed_record["candidates"].reverse()
    torch.testing.assert_close(model(collate([record])).flip(1), model(collate([reversed_record])))


def test_padding_values_do_not_change_predictions(setup_model):
    model, collate, records = setup_model
    model.eval()
    batch = collate(records)
    original = model(batch)
    for field in batch.event_sparse.values():
        field[~batch.history_mask] = 2
    batch.delta_seconds[~batch.history_mask] = 99999
    batch.watch_seconds[~batch.history_mask] = 999
    batch.actions[~batch.history_mask] = 1
    torch.testing.assert_close(original, model(batch))


def test_explicit_and_sdpa_attention_match_with_gradients():
    torch.manual_seed(4)
    queries = torch.randn(2, 3, 2, 8, dtype=torch.float64, requires_grad=True)
    events = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, False, False, False], [False] * 5])
    layer = SequenceSelection(heads=2)
    fast, _ = layer(queries, events, mask)
    explicit, weights = layer(queries, events, mask, explain=True)
    torch.testing.assert_close(fast, explicit)
    gradients = torch.autograd.grad(fast.square().sum(), (queries, events), retain_graph=True)
    references = torch.autograd.grad(explicit.square().sum(), (queries, events))
    for actual, expected in zip(gradients, references):
        torch.testing.assert_close(actual, expected)
    assert weights[1].count_nonzero() == 0
    assert weights[0, ..., 2:].count_nonzero() == 0


@pytest.mark.parametrize(
    "option", ["use_matching", "use_context", "use_history", "layerwise_readout"]
)
def test_ablation_paths_backward(setup_model, option):
    original, collate, records = setup_model
    model = SlimPer(original.schema, replace(original.config, **{option: False}))
    batch = collate(records)
    loss = masked_loss(model(batch), batch)
    loss.backward()
    assert torch.isfinite(loss)


def test_missing_labels_and_padding_are_ignored(setup_model):
    model, collate, records = setup_model
    for record in records:
        for item in record["candidates"]:
            item["labels"].pop("engage")
    batch = collate(records)
    logits = model(batch)
    loss = masked_loss(logits, batch)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[..., 0][batch.candidate_mask], batch.labels[..., 0][batch.candidate_mask]
    )
    torch.testing.assert_close(loss, expected)
    batch.label_mask.zero_()
    assert masked_loss(logits, batch) is None


def test_event_context_is_causal(setup_model):
    model, collate, records = setup_model
    record = records[1]
    assert len(record["history"]) >= 2
    batch = collate([record])
    original = model.tokenizer(batch)[2]
    batch.event_sparse["item_id"][0, -1] = 129
    changed = model.tokenizer(batch)[2]
    torch.testing.assert_close(original[:, :-1], changed[:, :-1])

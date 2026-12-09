"""Binary prediction and within-request ranking metrics, with explicit undefined cases."""

import math

import torch
from torch.nn import functional as F


def binary_auc(labels, scores):
    """Exact Mann-Whitney AUC with average ranks for tied scores."""
    if not torch.all((labels == 0) | (labels == 1)):
        return None
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = torch.argsort(scores, stable=True)
    _, counts = torch.unique_consecutive(scores[order], return_counts=True)
    ends = counts.cumsum(0).double()
    starts = ends - counts + 1
    ranks = ((starts + ends) / 2).repeat_interleave(counts)
    rank_sum = ranks[labels[order].bool()].sum().item()
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def binary_metrics(labels, logits):
    if labels.numel() == 0:
        return {"count": 0, "log_loss": None, "auc": None, "normalized_entropy": None}
    loss = F.binary_cross_entropy_with_logits(logits.double(), labels.double()).item()
    rate = labels.double().mean().item()
    entropy = -rate * math.log(rate) - (1 - rate) * math.log1p(-rate) if 0 < rate < 1 else 0
    return {
        "count": len(labels),
        "log_loss": loss,
        "auc": binary_auc(labels, logits),
        "normalized_entropy": loss / entropy if entropy > 0 else None,
    }


def ranking_metrics(groups, k=10):
    ndcg, reciprocal_ranks = [], []
    for labels, scores in groups:
        if len(labels) < 2 or not (labels > 0).any():
            continue
        order = torch.argsort(scores, descending=True, stable=True)
        relevance = labels[order][:k].double()
        ideal = labels.sort(descending=True).values[:k].double()
        discount = torch.log2(torch.arange(len(relevance), dtype=torch.float64) + 2)
        ndcg.append(
            (((2**relevance - 1) / discount).sum() / ((2**ideal - 1) / discount).sum()).item()
        )
        positive_ranks = (relevance > 0).nonzero().flatten()
        reciprocal_ranks.append(1 / (positive_ranks[0].item() + 1) if len(positive_ranks) else 0.0)
    return {
        "ranking_groups": len(ndcg),
        f"ndcg@{k}": sum(ndcg) / len(ndcg) if ndcg else None,
        f"mrr@{k}": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else None,
    }

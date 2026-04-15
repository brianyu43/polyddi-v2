from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class BinaryMetrics:
    auroc: float
    auprc: float
    f1: float
    precision: float
    recall: float
    threshold: float = 0.5

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_binary_metrics(
    logits: Any,
    labels: Any,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Compute standard binary metrics from raw logits and 0/1 labels."""
    scores = _to_numpy(logits).reshape(-1)
    targets = _to_numpy(labels).reshape(-1).astype(np.int64)
    if scores.shape[0] != targets.shape[0]:
        raise ValueError("logits and labels must have the same length.")
    if not np.isin(targets, [0, 1]).all():
        raise ValueError("Binary metrics require labels encoded as 0/1 values.")

    probabilities = _sigmoid(scores)
    predictions = (probabilities >= threshold).astype(np.int64)

    tp = int(np.logical_and(predictions == 1, targets == 1).sum())
    fp = int(np.logical_and(predictions == 1, targets == 0).sum())
    fn = int(np.logical_and(predictions == 0, targets == 1).sum())

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)

    return BinaryMetrics(
        auroc=_binary_auroc(probabilities, targets),
        auprc=_binary_auprc(probabilities, targets),
        f1=float(f1),
        precision=float(precision),
        recall=float(recall),
        threshold=float(threshold),
    )


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    try:
        import torch
    except ModuleNotFoundError:
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(np.float64, copy=False)
    positive = scores >= 0
    output = np.empty_like(scores, dtype=np.float64)
    output[positive] = 1.0 / (1.0 + np.exp(-scores[positive]))
    exp_scores = np.exp(scores[~positive])
    output[~positive] = exp_scores / (1.0 + exp_scores)
    return output


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _binary_auroc(probabilities: np.ndarray, targets: np.ndarray) -> float:
    positives = int(targets.sum())
    negatives = int((1 - targets).sum())
    if positives == 0 or negatives == 0:
        return 0.5

    order = np.argsort(probabilities, kind="mergesort")
    sorted_scores = probabilities[order]
    sorted_targets = targets[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)

    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[start:end] = 0.5 * (start + end - 1) + 1.0
        start = end

    positive_rank_sum = float(ranks[sorted_targets == 1].sum())
    u_statistic = positive_rank_sum - positives * (positives + 1) / 2.0
    return float(u_statistic / (positives * negatives))


def _binary_auprc(probabilities: np.ndarray, targets: np.ndarray) -> float:
    positives = int(targets.sum())
    if positives == 0:
        return 0.0

    order = np.argsort(-probabilities, kind="mergesort")
    sorted_targets = targets[order]
    true_positive = 0
    false_positive = 0
    precision_points = []
    recall_points = []

    for target in sorted_targets:
        if target == 1:
            true_positive += 1
        else:
            false_positive += 1
        precision_points.append(true_positive / (true_positive + false_positive))
        recall_points.append(true_positive / positives)

    precision_points = np.asarray(precision_points, dtype=np.float64)
    recall_points = np.asarray(recall_points, dtype=np.float64)
    recall_steps = np.diff(np.concatenate(([0.0], recall_points)))
    return float(np.sum(precision_points * recall_steps))

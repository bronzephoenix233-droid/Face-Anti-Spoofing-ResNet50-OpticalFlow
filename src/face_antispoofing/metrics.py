"""Evaluation metrics for live/spoof binary classification."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    eer: float
    tpr: float
    fpr: float
    tp: int
    tn: int
    fp: int
    fn: int


def confusion_counts(labels: list[int], scores: list[float], threshold: float = 0.5) -> dict[str, int]:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length.")
    predictions = [1 if score >= threshold else 0 for score in scores]
    return {
        "tp": sum(pred == 1 and label == 1 for pred, label in zip(predictions, labels)),
        "tn": sum(pred == 0 and label == 0 for pred, label in zip(predictions, labels)),
        "fp": sum(pred == 1 and label == 0 for pred, label in zip(predictions, labels)),
        "fn": sum(pred == 0 and label == 1 for pred, label in zip(predictions, labels)),
    }


def estimate_eer(labels: list[int], scores: list[float]) -> float:
    thresholds = [float("-inf"), *sorted(set(scores)), float("inf")]
    best_gap = float("inf")
    best_eer = 1.0
    for threshold in thresholds:
        counts = confusion_counts(labels, scores, threshold)
        fpr = counts["fp"] / max(counts["fp"] + counts["tn"], 1)
        fnr = counts["fn"] / max(counts["fn"] + counts["tp"], 1)
        gap = abs(fpr - fnr)
        if gap < best_gap:
            best_gap = gap
            best_eer = (fpr + fnr) / 2.0
    return best_eer


def evaluate_binary_scores(labels: list[int], scores: list[float], threshold: float = 0.5) -> BinaryMetrics:
    counts = confusion_counts(labels, scores, threshold)
    total = max(len(labels), 1)
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    return BinaryMetrics(
        accuracy=(tp + tn) / total,
        eer=estimate_eer(labels, scores),
        tpr=tp / max(tp + fn, 1),
        fpr=fp / max(fp + tn, 1),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )

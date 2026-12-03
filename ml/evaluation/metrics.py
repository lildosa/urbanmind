"""Evaluation metrics, confusion matrix math, and validation threshold selection."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary pixel confusion matrix."""

    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict[str, int]:
        """Serialize confusion matrix counts."""
        return asdict(self)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Classification metrics computed from a binary confusion matrix."""

    precision: float
    recall: float
    f1: float
    iou: float
    accuracy: float
    threshold: float
    confusion_matrix: ConfusionMatrix

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to a JSON-friendly dictionary."""
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "iou": self.iou,
            "accuracy": self.accuracy,
            "threshold": self.threshold,
            "confusion_matrix": self.confusion_matrix.to_dict(),
        }


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using chunked reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def compute_confusion_matrix(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    threshold: float,
    valid_mask: np.ndarray | None = None,
) -> ConfusionMatrix:
    """Compute TP/FP/TN/FN over valid pixels for predicted probabilities."""
    if probs.shape != targets.shape:
        raise ValueError(f"Shape mismatch: probs {probs.shape} vs targets {targets.shape}.")

    pred = probs >= threshold
    truth = targets > 0.5

    if valid_mask is not None:
        if valid_mask.shape != probs.shape:
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} does not match probs {probs.shape}."
            )
        mask = valid_mask.astype(bool)
        pred = pred[mask]
        truth = truth[mask]
    else:
        pred = pred.ravel()
        truth = truth.ravel()

    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    tn = int(np.count_nonzero(~pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn)


def metrics_from_confusion_matrix(
    cm: ConfusionMatrix,
    *,
    threshold: float,
) -> EvaluationMetrics:
    """Compute precision, recall, F1, IoU, and accuracy with zero-division guards."""
    precision = cm.tp / (cm.tp + cm.fp) if (cm.tp + cm.fp) > 0 else 0.0
    recall = cm.tp / (cm.tp + cm.fn) if (cm.tp + cm.fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    union = cm.tp + cm.fp + cm.fn
    iou = cm.tp / union if union > 0 else 0.0
    total = cm.tp + cm.fp + cm.tn + cm.fn
    accuracy = (cm.tp + cm.tn) / total if total > 0 else 0.0

    return EvaluationMetrics(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        iou=float(iou),
        accuracy=float(accuracy),
        threshold=float(threshold),
        confusion_matrix=cm,
    )


def find_best_threshold(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    thresholds: tuple[float, ...] | None = None,
) -> EvaluationMetrics:
    """Sweep probability thresholds on validation data and return metrics for best F1."""
    candidates = thresholds or tuple(round(0.10 + 0.05 * idx, 2) for idx in range(17))
    best: EvaluationMetrics | None = None

    for thresh in candidates:
        cm = compute_confusion_matrix(
            probs,
            targets,
            threshold=float(thresh),
            valid_mask=valid_mask,
        )
        candidate_metrics = metrics_from_confusion_matrix(cm, threshold=float(thresh))
        if best is None or candidate_metrics.f1 > best.f1:
            best = candidate_metrics
        elif candidate_metrics.f1 == best.f1 and abs(thresh - 0.5) < abs(best.threshold - 0.5):
            best = candidate_metrics

    if best is None:
        raise ValueError("At least one threshold candidate must be provided.")
    return best

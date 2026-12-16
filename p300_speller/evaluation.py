"""Metrics for the LDA baseline and reconstruction of recorded text."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from .data import GRID


def flash_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Measure classification of flashes with a 0.5 target threshold."""
    labels, probabilities = labels.ravel(), probabilities.ravel()
    decisions = probabilities >= 0.5
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[False, True]).ravel()
    return {
        "balanced_accuracy": balanced_accuracy_score(labels, decisions),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "roc_auc": roc_auc_score(labels, probabilities),
    }


def decode(codes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Combine scores from complete repetitions to recover one sign per trial."""
    if codes.ndim != 3 or codes.shape != scores.shape or codes.shape[-1] != 12:
        raise ValueError("Oczekiwano spójnych tablic znak × powtórzenie × 12 błysków.")
    order = np.argsort(codes, axis=-1)
    totals = np.take_along_axis(scores, order, axis=-1).sum(axis=1)
    return GRID[totals[:, :6].argmax(axis=1), totals[:, 6:].argmax(axis=1)]

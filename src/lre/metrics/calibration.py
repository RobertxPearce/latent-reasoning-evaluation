"""Confidence metrics: how well a confidence in [0, 1] matches whether the answers are correct."""

import numpy as np


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of k correct out of n, as in John's evaluate.py."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return center - half, center + half


def auroc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Chance that a random correct answer has higher confidence than a random wrong one (ties count half). 0.5 is
    chance level; nan if every answer is correct or every one is wrong."""
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=bool)
    pos, neg = confidence[correct], np.sort(confidence[~correct])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    below, up_to = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((below + up_to).sum() / 2 / (len(pos) * len(neg)))


def brier(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Mean squared difference between the confidence and being correct (1) or wrong (0). Lower is better."""
    return float(np.mean((np.asarray(confidence, dtype=float) - np.asarray(correct, dtype=float)) ** 2))


def ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: the gap between mean confidence and accuracy, averaged over equal-width confidence
    bins weighted by how many answers fall in each. Lower is better."""
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in np.unique(bins):
        inside = bins == b
        total += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return float(total)

"""Confidence probes: logistic regression from a hidden state to the probability that the answer is correct."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

# Strengths of the L2 penalty to choose from, on standardized features
L2_GRID = (0.01, 0.1, 1.0, 10.0)


@dataclass
class Probe:
    mean: np.ndarray
    std: np.ndarray
    weight: np.ndarray
    bias: float
    l2: float

    def confidence(self, x: np.ndarray) -> np.ndarray:
        # einsum: numpy's @ gives false overflow warnings on Macs
        score = np.einsum("ij,j->i", (x - self.mean) / self.std, self.weight) + self.bias
        return 1 / (1 + np.exp(-np.clip(score, -500, 500)))


def _fit(x: np.ndarray, y: np.ndarray, l2: float) -> Probe:
    """Minimize the mean log loss + l2/2 * |weight|^2 (the bias isn't penalized)."""
    x = x.astype(np.float64)
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1.0  # a feature that never varies says nothing; dividing by ~0 would blow up new values
    features, labels = torch.from_numpy((x - mean) / std), torch.from_numpy(y.astype(np.float64))
    weight = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(features @ weight + bias, labels)
        loss = loss + l2 / 2 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return Probe(mean, std, weight.detach().numpy(), bias.item(), l2)


def can_fit(y: np.ndarray, n_folds: int = 5) -> bool:
    """A probe needs enough correct and enough wrong answers for every fold to have some of each."""
    return min(y.sum(), len(y) - y.sum()) >= 2 * n_folds


def _folds(y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Each problem's fold, with the correct and the wrong answers spread evenly."""
    rng, fold = np.random.default_rng(seed), np.empty(len(y), dtype=int)
    for label in (0, 1):
        rows = rng.permutation(np.flatnonzero(y == label))
        fold[rows] = np.arange(len(rows)) % n_folds
    return fold


def fit_probe(x: np.ndarray, y: np.ndarray, seed: int = 0, n_folds: int = 5) -> Probe:
    """Fit on all of (x, y), with the L2 strength that has the lowest log loss in cross-validation inside (x, y)."""
    fold = _folds(y, n_folds, seed)
    losses = []
    for l2 in L2_GRID:
        p = np.empty(len(y))
        for k in range(n_folds):
            p[fold == k] = _fit(x[fold != k], y[fold != k], l2).confidence(x[fold == k])
        p = np.clip(p, 1e-12, 1 - 1e-12)
        losses.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return _fit(x, y, L2_GRID[int(np.argmin(losses))])


def cross_val_confidence(x: np.ndarray, y: np.ndarray, seed: int = 0, n_folds: int = 5) -> np.ndarray:
    """Each problem's confidence from a probe fit on the other folds, so no probe scores a problem it was fit on."""
    fold = _folds(y, n_folds, seed + 1)
    p = np.empty(len(y))
    for k in range(n_folds):
        p[fold == k] = fit_probe(x[fold != k], y[fold != k], seed, n_folds).confidence(x[fold == k])
    return p

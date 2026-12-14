"""AUROC under a fresh probe, with bootstrap intervals.

A *fresh probe* is a logistic regression fitted after training, on the model being evaluated, and scored by
cross-fitting, so that each problem's confidence comes from a probe that never saw it (`fold_splits`, `fresh_probe`).
The folds depend only on the number of problems, so every run is scored on the same folds. A measure is averaged over
the repeated fold splits (`over_splits`); intervals resample problems and seeds (`seeds_bootstrap`).

AUROC for right against wrong answers: Hendrycks & Gimpel (ICLR 2017). Everything is computed in float64. Labels `y` are
1 for a right answer and 0 for a wrong one.
"""

import torch
import torch.nn.functional as F

L2_GRID = [1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 100.0]  # strengths l2 of the penalty l2/2 ||w||^2 on the mean log loss


def _t(x):
    return torch.as_tensor(x, dtype=torch.float64)


def ranks(x):
    """1-based ranks of x; tied values share their average rank."""
    _, inverse, counts = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    last = torch.cumsum(counts, 0).to(torch.float64)
    return (last - (counts - 1) / 2)[inverse]


def auroc(score, y):
    """The chance that a random right answer scores higher than a random wrong one, ties counting half (the
    Mann-Whitney U over the number of right-wrong pairs). NaN if all answers are right or all wrong."""
    score, y = _t(score), _t(y)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks(score)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def accuracy(_, y):
    return float(_t(y).mean())


def fold_splits(n, k=5, repeats=5, seed=0):
    """(repeats, n) fold ids in 0..k-1: each repeat deals the problems, in a random order, to the k folds in turn."""
    generator = torch.Generator().manual_seed(seed)
    out = torch.empty(repeats, n, dtype=torch.long)
    for r in range(repeats):
        out[r, torch.randperm(n, generator=generator)] = torch.arange(n) % k
    return out


def fit_logistic(X, y, l2s):
    """Logistic regressions on standardized X, one per L2 strength, fitted together by LBFGS on the mean log loss +
    l2/2 ||w||^2 (the bias is not penalized). Returns W (d x len(l2s)) and b (len(l2s))."""
    l2s = _t(l2s)
    W = torch.zeros(X.shape[1], len(l2s), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(len(l2s), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")
    target = y[:, None].expand(-1, len(l2s))

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ W + b, target, reduction="none").mean(0)
        loss = (loss + l2s / 2 * (W**2).sum(0)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def fit_probe(X, y, inner):
    """A linear probe on standardized inputs, its L2 strength chosen from L2_GRID by 3-fold cross-validated log loss
    (`inner`: the fold of each row). Returns (mu, sd, w, b, l2)."""
    X, y = _t(X).cpu(), _t(y).cpu()
    loss = torch.zeros(len(L2_GRID), dtype=torch.float64)
    for i in range(3):
        fit_on, check_on = inner != i, inner == i
        mu, sd = X[fit_on].mean(0), X[fit_on].std(0) + 1e-6
        W, b = fit_logistic((X[fit_on] - mu) / sd, y[fit_on], L2_GRID)
        z = (X[check_on] - mu) / sd @ W + b
        loss += F.binary_cross_entropy_with_logits(z, y[check_on][:, None].expand_as(z), reduction="none").mean(0)
    l2 = L2_GRID[int(loss.argmin())]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    W, b = fit_logistic((X - mu) / sd, y, [l2])
    return mu, sd, W[:, 0], b[0], l2


def fresh_probe(X, y):
    """Out-of-fold probabilities of a right answer, (5, n): one row per fold split of `fold_splits`. For each held-out
    fold, the probe is fitted on the other four, with its L2 strength chosen by 3 inner folds of those four."""
    X, y = _t(X), _t(y)
    splits = fold_splits(len(y))
    P = torch.empty(splits.shape, dtype=torch.float64)
    for r, folds in enumerate(splits):
        for f in range(5):
            train, test = folds != f, folds == f
            inner = fold_splits(int(train.sum()), k=3, repeats=1, seed=1 + 100 * r + f)[0]
            mu, sd, w, b, _ = fit_probe(X[train], y[train], inner)
            P[r, test] = torch.sigmoid((X[test] - mu) / sd @ w + b)
    return P


def over_splits(measure, P, y, idx=None):
    """Mean over fold splits (the rows of P) of measure(P[r][idx], y[idx])."""
    idx = torch.arange(len(y)) if idx is None else idx
    return sum(measure(p[idx], y[idx]) for p in P) / len(P)


def seeds_bootstrap(runs_t, runs_c, measure, n_boot=1000):
    """(difference, low, high): the mean over treatment seeds minus the mean over control seeds of over_splits(measure,
    P, y), with a 95% percentile interval. runs_t and runs_c are lists of (P, y), one per seed, on the same problems.
    Each replicate resamples the problems (the same ones for every run) and the seeds within each arm; the probes are
    not refitted."""
    n = len(runs_t[0][1])
    generator = torch.Generator().manual_seed(0)

    def values(runs, idx):
        return torch.tensor([over_splits(measure, P, y, idx) for P, y in runs], dtype=torch.float64)

    everything = torch.arange(n)
    difference = float(values(runs_t, everything).mean() - values(runs_c, everything).mean())
    boots = []
    for _ in range(n_boot):
        i = torch.randint(0, n, (n,), generator=generator)
        pick_t = torch.randint(0, len(runs_t), (len(runs_t),), generator=generator)
        pick_c = torch.randint(0, len(runs_c), (len(runs_c),), generator=generator)
        boots.append(float(values(runs_t, i)[pick_t].mean() - values(runs_c, i)[pick_c].mean()))
    boots = torch.tensor(boots, dtype=torch.float64)
    return difference, float(torch.quantile(boots, 0.025)), float(torch.quantile(boots, 0.975))

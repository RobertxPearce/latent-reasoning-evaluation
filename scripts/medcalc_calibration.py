"""
MedCalc-Bench: does a model know when it's wrong, and could it answer only when it's confident?

    python scripts/medcalc_calibration.py
    python scripts/medcalc_calibration.py --suite medcalc-llama-3.2-1b --methods cot no-cot coconut coconut-long

An answer is right by MedCalc's own rule (correct_range). Confidences, for every method that has the outputs:

    answer_prob       the model's probability of the answer it wrote
    agreement         the share of 5 sampled answers that match it (scripts/sample_answers.py): within 5%, or exactly
                      for scores that are counted in points
    probe_valid       logistic regression on the last layer's hidden state, fit on the 300 validation problems
    probe_cv          the same, 5-fold cross-validated inside the test set
    calculator_cv     no model at all: the accuracy of the problem's calculator in the other folds. A probe that does no
                      better has only learned which kinds of problem are hard.

A problem without an answer is wrong and has confidence 0. Writes results/<suite>/:

    medcalc_calibration.csv  accuracy, mean confidence, AUROC (with a 95% bootstrap interval), AUROC within calculators
                             (pairs of problems with the same calculator, also with an interval), ECE, Brier. Ignore
                             the within-calculator value of the two _cv confidences: leaving a right answer out lowers
                             its calculator's accuracy in the other folds, which pushes it below 0.5. probe_valid has
                             no such bias.
    medcalc_threshold.csv    answer only above a cut-off: the cut-off is chosen on four folds to reach a target accuracy
                             and used on the fifth. The share answered and the accuracy reached.
    medcalc_confidences.csv  every problem's confidences
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lre.evaluation import cross_val_confidence, fit_probe, load_hidden, load_predictions
from lre.evaluation.probe import _folds
from lre.metrics import auroc, brier, ece

TARGETS = (0.7, 0.8, 0.9)


def within_auroc(conf: np.ndarray, y: np.ndarray, group: np.ndarray) -> float:
    """AUROC over the (right, wrong) pairs that share a group."""
    wins = pairs = 0.0
    for g in np.unique(group):
        right, wrong = conf[(group == g) & (y == 1)], conf[(group == g) & (y == 0)]
        if len(right) and len(wrong):
            diff = right[:, None] - wrong[None]
            wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            pairs += diff.size
    return wins / pairs if pairs else float("nan")


def within_interval(conf: np.ndarray, y: np.ndarray, group: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    """95% interval of within_auroc, from resampling the problems within each group."""
    rng, members = np.random.default_rng(seed), [np.flatnonzero(group == g) for g in np.unique(group)]
    values = []
    for _ in range(n):
        i = np.concatenate([rng.choice(m, len(m)) for m in members])
        values.append(within_auroc(conf[i], y[i], group[i]))
    return tuple(np.percentile(values, [2.5, 97.5]))


def bootstrap(conf: np.ndarray, y: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            values.append(auroc(conf[i], y[i]))
    return tuple(np.percentile(values, [2.5, 97.5]))


def calculator_confidence(calculator: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Each problem's calculator's accuracy in the other folds, pulled towards the overall accuracy (2 problems)."""
    conf = np.empty(len(y))
    for k in np.unique(fold):
        seen, base = fold != k, y[fold != k].mean()
        for i in np.flatnonzero(fold == k):
            same = seen & (calculator == calculator[i])
            conf[i] = (y[same].sum() + 2 * base) / (same.sum() + 2)
    return conf


def choose_cutoff(conf: np.ndarray, y: np.ndarray, target: float, at_least: int = 20) -> float:
    """The lowest cut-off whose answers (at least `at_least`) reach the target accuracy; infinity if none does."""
    best = np.inf
    for c in np.unique(conf):
        keep = conf >= c
        if keep.sum() >= at_least and y[keep].mean() >= target:
            best = min(best, c)
    return best


def agreement(path: Path, ids: list[str], has_range: dict[str, bool]) -> np.ndarray | None:
    if not path.exists():
        return None
    rows = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    out = []
    for i in ids:
        own, samples = rows[i]["greedy"], rows[i]["samples"]
        if own is None:
            out.append(0.0)
            continue
        own = float(own)
        # MedCalc's rule, around the model's own answer: 5% for lab tests, physical values and doses, exact for scores
        room = 0.05 * abs(own) if has_range[i] else 1e-9
        out.append(np.mean([s is not None and abs(float(s) - own) <= room for s in samples]))
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="medcalc-llama-3.2-1b")
    parser.add_argument("--methods", nargs="+", default=["cot", "no-cot", "coconut"])
    parser.add_argument("--layer", type=int, default=-1, help="0: embeddings, 1-16: Llama 3.2 1B's layers, -1: the last")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    problems = json.loads((args.data_dir / "medcalc.json").read_text())
    has_range = {p["id"]: float(p["upper"]) > float(p["lower"]) for p in problems}
    table, thresholds, everything = [], [], []
    for method in args.methods:
        folder = args.outputs / args.suite / method
        test, valid = load_predictions(folder / "medcalc"), load_predictions(folder / "medcalc-valid")
        y, y_valid = (d["correct_range"].to_numpy().astype(int) for d in (test, valid))
        answered, calculator = test["answered"].to_numpy().astype(bool), test["calculator"].to_numpy()
        fold = _folds(y, 5, args.seed + 1)

        confidences = {"answer_prob": test["answer_prob"].to_numpy()}
        sampled = agreement(folder / "medcalc-samples" / "samples.jsonl", list(test["id"]), has_range)
        if sampled is not None:
            confidences["agreement"] = sampled
        confidences["calculator_cv"] = calculator_confidence(calculator, y, fold)
        for position in ("pre_answer", "last_thought"):
            x, x_valid = (load_hidden(folder / d, position, args.layer) for d in ("medcalc", "medcalc-valid"))
            if x is None:
                continue
            name = "" if position == "pre_answer" else f" ({position})"
            confidences[f"probe_valid{name}"] = fit_probe(x_valid, y_valid, args.seed).confidence(x)
            confidences[f"probe_cv{name}"] = cross_val_confidence(x, y, args.seed)

        for name, conf in confidences.items():
            conf = np.where(answered, conf, 0.0)
            low, high = bootstrap(conf, y)
            within_low, within_high = within_interval(conf, y, calculator, 1000, args.seed)
            table.append({"method": method, "confidence": name, "accuracy": y.mean(), "mean_confidence": conf.mean(),
                          "auroc": auroc(conf, y), "auroc_low": low, "auroc_high": high,
                          "auroc_within_calculator": within_auroc(conf, y, calculator),
                          "within_low": within_low, "within_high": within_high,
                          "ece": ece(conf, y), "brier": brier(conf, y)})
            for target in TARGETS:
                keep = np.zeros(len(y), dtype=bool)
                for k in range(5):
                    keep[fold == k] = conf[fold == k] >= choose_cutoff(conf[fold != k], y[fold != k], target)
                thresholds.append({"method": method, "confidence": name, "target": target, "answered": keep.mean(),
                                   "n_answered": int(keep.sum()),
                                   "accuracy": y[keep].mean() if keep.any() else float("nan")})
            everything += [{"method": method, "confidence": name, "id": i, "value": v, "correct": c}
                           for i, v, c in zip(test["id"], conf, y)]
        print(f"{method}: done", flush=True)

    out = args.results / args.suite
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(out / "medcalc_calibration.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / "medcalc_threshold.csv", index=False)
    pd.DataFrame(everything).to_csv(out / "medcalc_confidences.csv", index=False)
    print(pd.DataFrame(table).round(3).to_string(index=False))
    print(pd.DataFrame(thresholds).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

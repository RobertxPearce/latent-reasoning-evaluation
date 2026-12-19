"""
MedCalc-Bench: which layers hold a confidence, and is it more than knowing which kinds of problem are hard?

    python scripts/medcalc_layers.py
    python scripts/medcalc_layers.py --methods cot no-cot coconut coconut-long coconut-6stage

For every layer's hidden state just before the answer (0: embeddings, 16: the last of Llama 3.2 1B), three probes:

    probe_cv     as in scripts/medcalc_calibration.py: cross-validated in the test set
    probe_valid  the same: fit on the 300 validation problems
    centred      ridge regression on the test set's other folds (832 problems) after taking away each calculator's mean,
                 so that all it can learn is what differs between problems with the same calculator

"within" is the AUROC over pairs of problems with the same calculator (centred: and in the same fold, so that both were
scored by one model). 0.5 there: the layer tells which calculators are hard, but not which answers are wrong. The 95%
intervals resample problems within calculators and leave out the luck of the folds (centred).

`centred` can fall below 0.5 where there is no signal: a right answer that is left out lowers the share of right answers
it is learned from. So values near 0.5 mean nothing, in either direction.

Looking at 17 layers, the best one is partly luck: read the pattern over the layers, not the highest value.

Writes results/<suite>/medcalc_layers.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from medcalc_calibration import within_auroc, within_interval

from lre.evaluation import cross_val_confidence, fit_probe, load_hidden, load_predictions
from lre.metrics import auroc


def centred_probe(x: np.ndarray, y: np.ndarray, group: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Each problem's score from the other folds, after taking away the means of its calculator in those folds."""
    score = np.zeros(len(y))
    for k in np.unique(fold):
        train, test = fold != k, fold == k
        scaled = x / (x[train].std(axis=0) + 1e-6)
        x_mean, y_mean = np.empty_like(scaled), np.empty(len(y))
        for g in np.unique(group):
            rows = train & (group == g)
            rows = rows if rows.any() else train
            x_mean[group == g], y_mean[group == g] = scaled[rows].mean(axis=0), y[rows].mean()
        rest = scaled - x_mean
        kernel = rest[train] @ rest[train].T
        # Strong: there are more features than problems. Not tuned. The last term is for embeddings that are all the same.
        penalty = 10 * np.trace(kernel) / train.sum() + 1e-6
        weights = np.linalg.solve(kernel + penalty * np.eye(train.sum()), (y - y_mean)[train])
        score[test] = rest[test] @ rest[train].T @ weights
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="medcalc-llama-3.2-1b")
    parser.add_argument("--methods", nargs="+", default=["cot", "no-cot", "coconut"])
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(17)))
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    table = []
    for method in args.methods:
        folder = args.outputs / args.suite / method
        test, valid = load_predictions(folder / "medcalc"), load_predictions(folder / "medcalc-valid")
        y, y_valid = (d["correct_range"].to_numpy().astype(int) for d in (test, valid))
        answered, calculator = test["answered"].to_numpy().astype(bool), test["calculator"].to_numpy()
        calculator = np.unique(calculator, return_inverse=True)[1]
        fold = np.random.default_rng(args.seed).integers(0, 5, len(y))
        for layer in args.layers:
            x, x_valid = (load_hidden(folder / d, "pre_answer", layer) for d in ("medcalc", "medcalc-valid"))
            cv = np.where(answered, cross_val_confidence(x, y, args.seed), 0.0)
            conf = np.where(answered, fit_probe(x_valid, y_valid, args.seed).confidence(x), 0.0)
            centred = centred_probe(np.asarray(x, dtype=np.float64), y.astype(float), calculator, fold)
            same = calculator * 5 + fold
            low, high = within_interval(conf, y, calculator, args.bootstrap, args.seed)
            centred_low, centred_high = within_interval(centred, y, same, args.bootstrap, args.seed)
            table.append({"method": method, "layer": layer, "probe_cv_auroc": auroc(cv, y),
                          "probe_valid_auroc": auroc(conf, y),
                          "probe_valid_within": within_auroc(conf, y, calculator),
                          "probe_valid_low": low, "probe_valid_high": high,
                          "centred_within": within_auroc(centred, y, same),
                          "centred_low": centred_low, "centred_high": centred_high})
        print(f"{method}: done", flush=True)

    out = args.results / args.suite
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(out / "medcalc_layers.csv", index=False)
    print(pd.DataFrame(table).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

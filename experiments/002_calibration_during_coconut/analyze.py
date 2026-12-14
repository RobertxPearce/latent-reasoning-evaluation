"""Section 5's comparisons, from the runs' saved answers and thoughts (CPU).

AUROC of a fresh probe (measures.fresh_probe): a logistic regression on the run's own thought 6 predicting its own right
answers, cross-fitted within the evaluation set. Each run's out-of-fold probabilities are cached in its folder.

Usage (from this folder):
  python analyze.py short         after training from the short-trained model (train.py, seeds 0-19)
  python analyze.py long_300      ... from the long-trained model (rerun001.py, seeds 0-9); also long_1000, long_2500
      Penalty minus control (short: also minus the detached penalty) on GSM8k test and held-out set C: the probe's
      AUROC and accuracy, with 95% intervals over problems and seeds (measures.seeds_bootstrap); and the controls' AUROC
      of the probability the model gives its own answer. Writes results/<name>.json, which figures.py reads.
  python analyze.py final_stage   the margin penalty at r = 0.1 during the final stage (train_long.py, seeds 0-4; runs
      that were stopped are skipped) minus the control with the same seed, on GSM8k test, averaged over the epochs
      24.25, 24.5, 24.75 and 25: the probe's AUROC and accuracy. Writes results/final_stage.json.
"""

import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments/001_calibration_through_thoughts"))
import measures  # noqa: E402

LONG = REPO / "outputs/002/rerun001/runs"
AFTER = {  # name: (folder, number of seeds, the runs' suffix)
    "short": (REPO / "outputs/001/runs", 20, "_d100"),
    "long_300": (LONG, 10, "_d100"),
    "long_1000": (LONG, 10, "_t1000_d100"),
    "long_2500": (LONG, 10, "_t2500_d100"),
}


def probe_outputs(folder, s, file="eval.pt"):
    """(P, y, logp) of one run on set s: the fresh probe's out-of-fold probabilities (5 x n), the run's right answers and
    the log-probabilities of its answers."""
    saved = torch.load(folder / file, weights_only=False)
    r = saved.get("sets", saved)[s]
    cache = folder / "probes" / f"{Path(file).stem}_{s}.pt"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        torch.save(measures.fresh_probe(r["states"][:, 6], r["right"]), cache)
    return torch.load(cache), r["right"].double(), r["logp"]


def compare(runs_t, runs_c):
    mean = lambda runs, f: sum(measures.over_splits(f, P, y) for P, y in runs) / len(runs)  # noqa: E731
    out = {}
    for name, measure in (("auroc", measures.auroc), ("accuracy", measures.accuracy)):
        value, low, high = measures.seeds_bootstrap(runs_t, runs_c, measure)
        out[name] = {"penalty": mean(runs_t, measure), "control": mean(runs_c, measure), "difference": value,
                     "ci95": [low, high]}
    return out


def after_training(name):
    folder, n_seeds, suffix = AFTER[name]
    out = {}
    for s in ("test", "heldout_C"):
        load = lambda arm, end="": [probe_outputs(folder / f"gpt2_{arm}_s{i}{end}{suffix}", s)  # noqa: E731
                                    for i in range(n_seeds)]
        penalty, control = load("margin_frozen_r1"), load("control")
        pairs = lambda runs: [(P, y) for P, y, _ in runs]  # noqa: E731
        out[s] = {"penalty minus control": compare(pairs(penalty), pairs(control)),
                  "control: AUROC of the answer probability":
                      sum(measures.auroc(logp, y) for _, y, logp in control) / n_seeds}
        if name == "short":
            out[s]["penalty minus detached"] = compare(pairs(penalty), pairs(load("margin_frozen_r1", "_detached")))
    return out


def final_stage():
    runs = REPO / "outputs/002/runs"
    points = ("24.25", "24.5", "24.75", "25")
    out = {}
    for seed in range(5):
        if (runs / f"margin_r0.1_s{seed}" / "stopped.json").exists():
            continue
        (a_t, y_t), (a_c, y_c) = (
            (sum(measures.over_splits(measures.auroc, P, y) for P, y, _ in rows) / 4,
             sum(float(y.mean()) for _, y, _ in rows) / 4)
            for rows in ([probe_outputs(runs / f"{m}_s{seed}", "test", f"eval_{p}.pt") for p in points]
                         for m in ("margin_r0.1", "control")))
        out[f"seed {seed}"] = {"auroc": a_t - a_c, "accuracy": y_t - y_c}
    return out


if __name__ == "__main__":
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    name = sys.argv[1]
    result = final_stage() if name == "final_stage" else after_training(name)
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(result, open(HERE / "results" / f"{name}.json", "w"), indent=1)
    print(json.dumps(result, indent=1))

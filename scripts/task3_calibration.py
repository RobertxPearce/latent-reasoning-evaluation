"""
Task 3, calibration: how well a probe on the final reasoning state knows whether the answer is correct.

    python scripts/task3_calibration.py --suite easy-gpt2
    python scripts/task3_calibration.py --suite full-gpt2 --shots 0 1 2 4

For each method, two confidences are measured on E2H and (with --shots) on MATH:

    probe         logistic regression on one layer's hidden state, at each position saved by scripts/predict.py
    answer_prob   the model's own probability of the answer it wrote (a baseline; needs no fitting)

Each is reported for all problems and for the answered ones only (the `problems` column). A problem without an answer is
wrong under the strict rule and has answer_prob 0, so over all problems both confidences get credit just for noticing a
missing answer. Compare confidences on the answered problems; over all of them, it's a different question.

What the probe is fit on (--fit-on):

    cv            5-fold cross-validation inside E2H: each problem is scored by a probe that wasn't fit on it. The
                  probe for MATH is fit on all of E2H.
    calibration   the held-out calibration problems (scripts/prepare_data.py --n-calibration). Use --fit-max-steps 2
                  with the easy models, so the probe is fit on the problem lengths they were trained on.

Writes results/<suite>/task3_calibration.csv (accuracy, mean confidence, AUROC, ECE, Brier per group) and
task3_confidences.csv (every problem's confidence, for reliability diagrams).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lre.evaluation import cross_val_confidence, fit_probe, load_hidden, load_predictions, output_dir
from lre.evaluation.probe import can_fit
from lre.metrics import auroc, brier, ece

METHODS = ["cot", "no-cot", "coconut"]
POSITIONS = ["pre_answer", "last_thought"]


def metrics(confidence: np.ndarray, correct: np.ndarray) -> dict:
    if not len(correct):
        return {"n": 0} | dict.fromkeys(["accuracy", "mean_confidence", "auroc", "ece", "brier"], float("nan"))
    return {
        "n": len(correct),
        "accuracy": correct.mean(),
        "mean_confidence": confidence.mean(),
        "auroc": auroc(confidence, correct),
        "ece": ece(confidence, correct),
        "brier": brier(confidence, correct),
    }


def groups(df: pd.DataFrame, max_easy_steps: int) -> list[tuple[str, np.ndarray]]:
    """(name, which problems). E2H problems with no steps are only in "all": their steps are missing."""
    n = df["n_steps"].to_numpy()
    out = [("all", np.ones(len(df), dtype=bool))]
    if n.any():
        out += [(f"1-{max_easy_steps} steps", (n > 0) & (n <= max_easy_steps)),
                (f"{max_easy_steps + 1}+ steps", n > max_easy_steps)]
    return [(name, mask) for name, mask in out if mask.any()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, help="a suite: easy-gpt2, full-gpt2, full-llama-3.2-1b, ... (configs/<suite>/)")
    parser.add_argument("--fit-on", choices=["cv", "calibration"], default="cv")
    parser.add_argument("--fit-max-steps", type=int, default=None, help="calibration problems with at most this many steps")
    parser.add_argument("--shots", type=int, nargs="*", default=[], help="also measure on MATH with these many examples")
    parser.add_argument("--layer", type=int, default=-1, help="0: embeddings, 1-12: GPT-2 small's layers, -1: the last")
    parser.add_argument("--rule", choices=["strict", "lenient"], default="strict", help="which scoring the labels use")
    parser.add_argument("--max-easy-steps", type=int, default=2, help="where E2H is split into shorter and longer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    label = "correct" if args.rule == "strict" else "correct_lenient"

    rows, confidences = [], []
    for method in METHODS:
        run = f"gsm-{method}-{args.suite}"

        def load(data, shots=0):
            folder = output_dir(args.outputs, run, data, shots)
            df = load_predictions(folder)
            return folder, df, df[label].to_numpy().astype(int)

        tests = {"e2h": load("e2h")} | {f"math-{k}shot": load("math", k) for k in args.shots}

        def record(test, source, position, confidence):
            _, df, y = tests[test]
            info = {"method": method, "test": test, "source": source, "position": position}
            answered = df["answered"].to_numpy()
            for name, mask in groups(df, args.max_easy_steps):
                for problems, keep in (("all", mask), ("answered", mask & answered)):
                    rows.append(info | {"group": name, "problems": problems} | metrics(confidence[keep], y[keep]))
            confidences.extend(info | {"id": i, "n_steps": n, "answered": a, "correct": c, "confidence": p}
                               for i, n, a, c, p in zip(df["id"], df["n_steps"], answered, y, confidence))

        for test, (_, df, _) in tests.items():
            record(test, "answer_prob", "", df["answer_prob"].to_numpy())

        # What the probe is fit on
        fit_folder, fit_df, fit_y = tests["e2h"] if args.fit_on == "cv" else load("calibration")
        keep = np.ones(len(fit_y), dtype=bool)
        if args.fit_on == "calibration" and args.fit_max_steps is not None:
            keep = (fit_df["n_steps"] <= args.fit_max_steps).to_numpy()
        fit_y = fit_y[keep]
        print(f"{run}: probe fit on {len(fit_y)} problems, {fit_y.sum()} correct", flush=True)
        if not can_fit(fit_y):
            print(f"{run}: too few correct or too few wrong answers to fit a probe, skipped", flush=True)
            continue

        for position in POSITIONS:
            fit_x = load_hidden(fit_folder, position, args.layer)
            if fit_x is None:
                continue  # only COCONUT has thoughts
            fit_x = fit_x[keep]
            probe = fit_probe(fit_x, fit_y, args.seed)
            for test, (folder, _, _) in tests.items():
                if test == "e2h" and args.fit_on == "cv":
                    confidence = cross_val_confidence(fit_x, fit_y, args.seed)
                else:
                    confidence = probe.confidence(load_hidden(folder, position, args.layer))
                record(test, "probe", position, confidence)

    table = pd.DataFrame(rows)
    table["fit_on"], table["layer"], table["rule"] = args.fit_on, args.layer, args.rule
    folder = args.results / args.suite
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "task3_calibration.csv", index=False)
    pd.DataFrame(confidences).to_csv(folder / "task3_confidences.csv", index=False)

    print(table[table["group"] == "all"].drop(columns=["group", "fit_on", "layer", "rule"]).round(3).to_string(index=False))
    print(f"Wrote {folder / 'task3_calibration.csv'}")


if __name__ == "__main__":
    main()

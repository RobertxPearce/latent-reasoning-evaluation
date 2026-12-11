"""
Summarize a model's MedCalc-Bench answers: accuracy overall and by category, output type and note type.

    python scripts/medcalc_summary.py outputs/medcalc-llama-3.2-1b/cot/medcalc
    python scripts/medcalc_summary.py outputs/trial-medcalc-llama-3.2-1b/cot/medcalc --bar 0.2 --min-each 30

Correct is MedCalc's own rule (`correct_range`: within 5% for decimal answers, exact otherwise). With --bar (the trial):
also TRIAL PASSED or FAILED, the bar set before the trial: accuracy of at least --bar, and at least --min-each right
and wrong answers, so that calibration (which needs both) can be measured. Writes medcalc_summary.csv next to the
answers.
"""

import argparse
from pathlib import Path

import pandas as pd

from lre.evaluation import load_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bar", type=float, default=None, help="lowest accuracy that passes (the trial: 0.2)")
    parser.add_argument("--min-each", type=int, default=30, help="fewest right, and fewest wrong, answers that pass")
    return parser.parse_args()


def summary(df: pd.DataFrame) -> dict:
    return {
        "problems": len(df),
        "accuracy": df["correct_range"].mean(),
        "answered": df["answered"].mean(),
        "hit_token_limit": df["hit_token_limit"].mean(),
        "answer_prob_right": df.loc[df["correct_range"], "answer_prob"].mean(),
        "answer_prob_wrong": df.loc[~df["correct_range"], "answer_prob"].mean(),
    }


def main() -> None:
    args = parse_args()
    df = load_predictions(args.folder)
    rows = {"all": summary(df)}
    for column in ("category", "output_type", "note_type"):
        for value, group in df.groupby(column):
            rows[f"{column}={value}"] = summary(group)
    table = pd.DataFrame(rows).T
    table.to_csv(args.folder / "medcalc_summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(table)

    right, wrong = int(df["correct_range"].sum()), int((~df["correct_range"]).sum())
    if args.bar is None:
        print(f"\n{right}/{len(df)} right ({right / len(df):.1%}), {wrong} wrong.")
        return
    passed = right / len(df) >= args.bar and min(right, wrong) >= args.min_each
    print(f"\n{right}/{len(df)} right ({right / len(df):.1%}), {wrong} wrong. Bar: {args.bar:.0%} and at least "
          f"{args.min_each} of each.")
    print("TRIAL PASSED" if passed else "TRIAL FAILED")


if __name__ == "__main__":
    main()

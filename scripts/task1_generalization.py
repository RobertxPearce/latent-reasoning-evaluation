"""
Task 1, easy-to-hard generalization: accuracy on E2H-GSM8K of the models trained on 1-2-step problems.

    python scripts/task1_generalization.py --suite easy-gpt2

Reads outputs/gsm-{cot,no-cot,coconut}-<suite>/e2h/ (made by scripts/predict.py) and writes
results/<suite>/task1_generalization.csv: accuracy over all problems, by number of steps, for trained-on lengths (1-2
steps) vs. longer ones, and by quarter of the E2H difficulty rating. Number of steps and rating are different notions
of difficulty (rank correlation about 0.27), so both are reported.
"""

import argparse
from pathlib import Path

import pandas as pd

from lre.evaluation import accuracy_row, load_predictions, output_dir

METHODS = ["cot", "no-cot", "coconut"]


def groups(df: pd.DataFrame, max_easy_steps: int) -> list[tuple[str, str, pd.DataFrame]]:
    """(kind, name, problems) for every row of the table."""
    # The 18 problems with no steps aren't easy ones, their steps are missing: left out of the step groups
    has_steps = df[df["n_steps"] > 0]
    easy = has_steps["n_steps"] <= max_easy_steps
    out = [
        ("all", "all", df),
        ("trained length", f"1-{max_easy_steps} steps", has_steps[easy]),
        ("trained length", f"{max_easy_steps + 1}+ steps", has_steps[~easy]),
    ]
    out += [("steps", str(n), part) for n, part in has_steps.groupby("n_steps")]
    # Quarters of the rating over all 1,319 problems, 1 = easiest
    quarter = (df["rating"].rank(method="first", pct=True) * 4).apply(lambda q: min(4, int(-(-q // 1))))
    out += [("rating quarter", str(q), df[quarter == q]) for q in (1, 2, 3, 4)]
    return [(kind, name, part) for kind, name, part in out if len(part)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="easy-gpt2", help="a suite: easy-gpt2, full-gpt2, full-llama-3.2-1b, ... (configs/<suite>/)")
    parser.add_argument("--max-easy-steps", type=int, default=2, help="most steps in the easy training problems")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows = []
    for method in METHODS:
        df = load_predictions(output_dir(args.outputs, f"gsm-{method}-{args.suite}", "e2h"))
        for kind, name, part in groups(df, args.max_easy_steps):
            rows.append({"method": method, "group_kind": kind, "group": name} | accuracy_row(part))

    table = pd.DataFrame(rows)
    path = args.results / args.suite / "task1_generalization.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)

    print("Strict accuracy:")
    print(table.pivot_table(index=["group_kind", "group"], columns="method", values="acc_strict", sort=False).round(3))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

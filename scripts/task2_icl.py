"""
Task 2, in-context learning: accuracy on the easier MATH problems with different numbers of in-context examples, of the
models trained on all of GSM8k-Aug.

    python scripts/task2_icl.py --suite full-gpt2 --shots 0 1 2 4

Reads outputs/gsm-{cot,no-cot,coconut}-<suite>/math-<shots>shot/ (made by scripts/predict.py) and writes
results/<suite>/task2_icl.csv: accuracy per method and number of examples, over all problems and by MATH level.

With --data e2h, the same on E2H-GSM8K, by number of steps, in results/<suite>/task2_icl_e2h.csv. Its 0-example scores
are the E2H ones that tasks 1 and 3 already have.

If COCONUT was also tested with its examples written with thoughts (predict.py --example-thoughts), those results are
the method "coconut-thoughts" (its 0-example row is COCONUT's: without examples there is nothing to write).

If COCONUT started from the base model was also tested (configs/<suite>/gsm-coconut-base.yaml, run
gsm-coconut-base-<suite>), it is the method "coconut-base", and with thoughts "coconut-base-thoughts".
"""

import argparse
from pathlib import Path

import pandas as pd

from lre.evaluation import accuracy_row, load_predictions, output_dir

METHODS = ["cot", "no-cot", "coconut"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="full-gpt2", help="a suite: easy-gpt2, full-gpt2, full-llama-3.2-1b, ... (configs/<suite>/)")
    parser.add_argument("--shots", type=int, nargs="+", default=[0, 1, 2, 4])
    parser.add_argument("--data", choices=["math", "e2h"], default="math")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows = []
    variants = [(method, method, "") for method in METHODS]
    if (args.outputs / f"gsm-coconut-base-{args.suite}").is_dir():
        variants.append(("coconut-base", "coconut-base", ""))
    for name in ("coconut", "coconut-base"):
        run = f"gsm-{name}-{args.suite}"
        if any(output_dir(args.outputs, run, args.data, s, "thoughts").exists() for s in args.shots):
            variants.append((f"{name}-thoughts", name, "thoughts"))
    for name, method, variant in variants:
        for shots in args.shots:
            folder = output_dir(args.outputs, f"gsm-{method}-{args.suite}", args.data, shots, variant if shots else "")
            df = load_predictions(folder)
            rows.append({"method": name, "shots": shots, "level": "all"} | accuracy_row(df))
            if args.data == "e2h":  # the problems with no labeled steps are only in "all"
                df = df[df["n_steps"] > 0].copy()
                df["level"] = df["n_steps"].le(2).map({True: "1-2 steps", False: "3+ steps"})
            for level, part in df.groupby("level"):
                rows.append({"method": name, "shots": shots, "level": str(level)} | accuracy_row(part))

    table = pd.DataFrame(rows)
    path = args.results / args.suite / ("task2_icl.csv" if args.data == "math" else "task2_icl_e2h.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)

    overall = table[table["level"] == "all"]
    print("Strict accuracy by number of in-context examples:")
    print(overall.pivot_table(index="method", columns="shots", values="acc_strict", sort=False).round(3))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

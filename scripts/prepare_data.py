"""
Make the training and test files for COCONUT and CODI, and the files the three tasks are evaluated on.

Training: the easy problems (few steps) from GSM8k-Aug's training split, with a
validation set carved out of them. Testing: all 1,319 E2H-GSM8K problems.

    python scripts/prepare_data.py --max-steps 2 --n-val 500 --seed 0

Writes (under --out-dir, default data/):

    coconut/train.json, coconut/valid.json, coconut/test_e2h.json
    codi/train.json, codi/valid.json, codi/test_e2h.json
    coconut/train_full.json, coconut/valid_full.json
                       every GSM8k-Aug problem (task 2's models), split the same way
    math.json          MATH test problems for task 2: easier levels, plain-number answers
    math_demos.json    MATH training problems, the in-context examples
    calibration.json   only with --n-calibration: problems held out of every training
                       and validation file, to fit task 3's probes on
    e2h_gsm8k.json     full E2H records (id, rating, ...) in the same order as the
                       test_e2h.json files, so results can be matched by position
    config.json        the arguments used, so the files can be remade
"""

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from lre.data import (
    filter_by_steps,
    load_e2h_gsm8k,
    load_gsm8k_aug,
    load_math,
    to_codi,
    to_coconut,
    train_val_split,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-steps", type=int, default=2, help="most steps an easy problem can have")
    parser.add_argument("--min-steps", type=int, default=1, help="fewest steps (zero-step problems are missing their steps)")
    parser.add_argument("--n-val", type=int, default=500, help="easy problems set aside for validation")
    parser.add_argument("--seed", type=int, default=0, help="seed for the train/validation split")
    parser.add_argument("--n-calibration", type=int, default=0,
                        help="problems held out for task 3's probes (0: none; changes the training files if not 0)")
    parser.add_argument("--math-levels", type=int, nargs="+", default=[1, 2], help="MATH levels that count as easier")
    parser.add_argument("--max-question-tokens", type=int, default=256, help="drop longer MATH questions")
    parser.add_argument("--max-demo-tokens", type=int, default=128, help="drop longer MATH in-context examples")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data", help="where to write the files")
    return parser.parse_args()


def make_math(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    """MATH test problems and in-context examples, short enough that 4 examples fit in GPT-2's 1,024 tokens."""
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

    def n_tokens(text: str) -> int:
        return len(tokenizer(text, truncation=False, verbose=False)["input_ids"])

    test = [ex for ex in load_math("test", args.math_levels) if n_tokens(ex["question"]) <= args.max_question_tokens]
    test_questions = {ex["question"] for ex in test}
    demos = [
        ex for ex in load_math("train", args.math_levels)
        if n_tokens(f"{ex['question']}\n### {ex['answer']}\n\n") <= args.max_demo_tokens
        and ex["question"] not in test_questions
    ]
    return test, demos


def hold_out(examples: list[dict], n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """(the rest, `n` random examples). The rest has none of the held-out questions, repeats included."""
    with_steps = [ex for ex in examples if ex["steps"]]
    held_out = random.Random(f"calibration-{seed}").sample(with_steps, n)
    questions = {ex["question"].strip() for ex in held_out}
    return [ex for ex in examples if ex["question"].strip() not in questions], held_out


def main() -> None:
    args = parse_args()
    out = args.out_dir

    aug_train = load_gsm8k_aug("train")

    # Held out before anything else, so no model (easy or full) trains or validates on these problems
    calibration_path = out / "calibration.json"
    if args.n_calibration:
        aug_train, calibration = hold_out(aug_train, args.n_calibration, args.seed)
        write_json(calibration, calibration_path)
        print(f"Calibration: {len(calibration):,}")
    else:
        calibration_path.unlink(missing_ok=True)  # an old file's problems are in the training data now

    # Task 2's training data: every problem
    full_train, full_val = train_val_split(aug_train, n_val=args.n_val, seed=args.seed)

    # Task 1's training data: easy problems only, then split off validation
    easy = filter_by_steps(aug_train, max_steps=args.max_steps, min_steps=args.min_steps)
    train, val = train_val_split(easy, n_val=args.n_val, seed=args.seed)

    # Test data: every E2H problem, all difficulties
    test = load_e2h_gsm8k()

    for name, records in [("train", train), ("valid", val), ("test_e2h", test)]:
        write_json([to_coconut(ex) for ex in records], out / "coconut" / f"{name}.json")
        write_json([to_codi(ex) for ex in records], out / "codi" / f"{name}.json")
    write_json(test, out / "e2h_gsm8k.json")

    write_json([to_coconut(ex) for ex in full_train], out / "coconut" / "train_full.json")
    write_json([to_coconut(ex) for ex in full_val], out / "coconut" / "valid_full.json")

    math_test, math_demos = make_math(args)
    write_json(math_test, out / "math.json")
    write_json(math_demos, out / "math_demos.json")

    with open(out / "config.json", "w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2)

    print(f"GSM8k-Aug train: {len(aug_train):,} problems")
    print(f"Easy ({args.min_steps}-{args.max_steps} steps): {len(easy):,}")
    print(f"\ttrain: {len(train):,}")
    print(f"\tvalid: {len(val):,}")
    print(f"Full train: {len(full_train):,}, valid: {len(full_val):,}")
    print(f"E2H test: {len(test):,}")
    print(f"MATH levels {args.math_levels}: {len(math_test):,} test, {len(math_demos):,} in-context examples")
    print(f"Wrote files to {out}")


if __name__ == "__main__":
    main()

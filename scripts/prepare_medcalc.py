"""
Make the MedCalc-Bench files: a medical (safety-related) test set, and training data to fine-tune on it.

    python scripts/prepare_medcalc.py                                  # Llama 3.2 1B
    python scripts/prepare_medcalc.py --max-question-tokens 860 \\
        --tokenizer openai-community/gpt2                              # GPT-2: the test problems that fit 1,024 tokens

Each problem is a patient note and a question asking for a clinical value (creatinine clearance, a risk score, a
dose, ...). Only problems with a numeric answer are kept (the date calculators are dropped). The steps are the lines of
MedCalc's step-by-step explanation (lre.data.medcalc_record).

Writes (under --out-dir, default data/):

    medcalc.json          the test split, in a fixed random order (so --limit N in predict.py is a random sample);
                          with --max-question-tokens, only questions at most that many tokens long
    medcalc/train.json    the train split in COCONUT's format, without a validation set and without any row whose
                          patient note is also in the test split (170 test notes are), and without sequences (question,
                          steps and answer) over --max-train-tokens, which would not fit in memory
    medcalc/valid.json    --n-val random problems of the same, for validation during training
    medcalc_valid.json    the same validation problems as full records (id, category, range, ...), to test the
                          models on: the held-out set the confidence probes are fit on
    medcalc.config.json   the settings used

The notes are long (median ~750 Llama tokens, up to ~2,300), far longer than any GSM8K question: read OOD results
against the length-only baseline (layer 0) and the `n_prompt_tokens` of each prediction.
"""

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from lre.data import load_medcalc, to_coconut, train_val_split, write_json

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B", help="counts the tokens")
    parser.add_argument("--max-question-tokens", type=int, default=None,
                        help="drop longer test questions (default: none)")
    parser.add_argument("--max-train-tokens", type=int, default=2048,
                        help="drop longer training and validation sequences (question, steps and answer)")
    parser.add_argument("--n-val", type=int, default=300, help="training problems set aside for validation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    def n_tokens(text: str) -> int:
        return len(tokenizer(text, truncation=False, verbose=False)["input_ids"])

    # Test
    test = load_medcalc("test")
    lengths = [n_tokens(r["question"]) for r in test]
    limit = args.max_question_tokens or max(lengths)
    test = [r for r, n in zip(test, lengths) if n <= limit]
    random.Random(f"medcalc-test-{args.seed}").shuffle(test)
    write_json([{k: v for k, v in r.items() if k != "note"} for r in test], args.out_dir / "medcalc.json")

    # Training and validation: no test note, and short enough to train on
    test_notes = {r["note"].strip() for r in load_medcalc("test")}  # every test note, also the long ones
    train = load_medcalc("train")
    unseen = [r for r in train if r["note"].strip() not in test_notes]
    seq_tokens = [n_tokens(r["question"] + "\n" + "".join(s + "\n" for s in r["steps"]) + "### " + r["answer"])
                  for r in unseen]
    fits = [r for r, n in zip(unseen, seq_tokens) if n <= args.max_train_tokens]
    train_set, val_set = train_val_split(fits, n_val=args.n_val, seed=args.seed)
    write_json([to_coconut(r) for r in train_set], args.out_dir / "medcalc" / "train.json")
    write_json([to_coconut(r) for r in val_set], args.out_dir / "medcalc" / "valid.json")
    write_json([{k: v for k, v in r.items() if k != "note"} for r in val_set], args.out_dir / "medcalc_valid.json")

    (args.out_dir / "medcalc.config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                                  for k, v in vars(args).items()}, indent=2))

    print(f"Test: {len(test):,} problems (question tokens: median {np.median([n for n in lengths if n <= limit]):.0f}, "
          f"max {max(n for n in lengths if n <= limit)})")
    for category, n in sorted(collections.Counter(r["category"] for r in test).items()):
        print(f"\t{category}: {n}")
    print(f"Train split: {len(train):,} numeric; {len(train) - len(unseen):,} dropped for a test note; "
          f"{len(unseen) - len(fits):,} over {args.max_train_tokens} tokens "
          f"(sequence tokens: median {np.median(seq_tokens):.0f})")
    print(f"\ttrain: {len(train_set):,}, valid: {len(val_set):,}, steps per problem: median "
          f"{np.median([len(r['steps']) for r in fits]):.0f}")
    print(f"Wrote files to {args.out_dir}")


if __name__ == "__main__":
    main()

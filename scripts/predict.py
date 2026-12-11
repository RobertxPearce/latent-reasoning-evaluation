"""
Run a finished training run's best checkpoint on one set of problems and save its answers and hidden states.

    python scripts/predict.py easy-gpt2/cot --data e2h
    python scripts/predict.py full-gpt2/cot --data math --shots 4
    python scripts/predict.py full-gpt2/cot --data e2h --shots 4
    python scripts/predict.py full-llama-3.2-1b-icl/coconut --data e2h --shots 4 --example-thoughts
    python scripts/predict.py full-gpt2/cot --data medcalc

Writes outputs/<run>/<data>/ (with examples, or for MATH, outputs/<run>/<data>-<shots>shot/):

    predictions.jsonl  one line per problem: the answer, correct or not, the model's probability of it, ...
    hidden.npz         hidden states (problems, layers, width) per position (see lre/evaluation/predict.py)
    meta.json          the settings, written last: a folder that has it is finished

A finished folder is skipped, so this can be run again after a time limit.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lre.evaluation import few_shot_prefix, load_run, make_prompts, output_dir, predict_one
from lre.metrics import is_within
from lre.training.loop import best_checkpoint, pick_device

MAX_EXAMPLE_TOKENS = 128  # as for the MATH examples
DATA_FILES = {"e2h": "e2h_gsm8k.json", "calibration": "calibration.json", "math": "math.json",
              "medcalc": "medcalc.json", "medcalc-valid": "medcalc_valid.json"}
# Kept from each problem in predictions.jsonl, when it has them
EXTRA_FIELDS = ("rating", "rating_quantile", "level", "subject", "calculator", "category", "output_type", "note_type")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a run in --checkpoints, e.g. easy-gpt2/cot")
    parser.add_argument("--data", choices=sorted(DATA_FILES), required=True)
    # MATH's examples show only the answer. E2H's are held-out GSM8k-Aug problems: with the steps for CoT, only the
    # answer for No-CoT and COCONUT, as each was trained
    parser.add_argument("--shots", type=int, default=0, help="in-context examples (MATH and E2H)")
    parser.add_argument("--example-thoughts", action="store_true",
                        help="COCONUT: write each example with a block of thoughts, as in training with "
                             "context_thoughts (outputs/<run>/<data>-<shots>shot-thoughts/)")
    # 128, not training's 64: the 7- and 8-step problems' written steps don't all fit in 64
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None, help="only the first N problems (quick tests)")
    parser.add_argument("--seed", type=int, default=0, help="which in-context examples each problem gets")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto", help="cuda, cpu or mps (default: cuda if available, else cpu)")
    return parser.parse_args()


def read_json(path: Path):
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/prepare_data.py (calibration.json needs --n-calibration; "
                         "medcalc*.json: scripts/prepare_medcalc.py)")
    return json.loads(path.read_text())


def check_held_out(records: list[dict], cfg) -> None:
    """Stop if the probes' problems are in the run's training or validation files."""
    questions = {r["question"].strip() for r in records}
    for path in (cfg.train_path, cfg.val_path):
        shared = sum(r["question"].strip() in questions for r in read_json(Path(path)))
        if shared:
            raise SystemExit(f"{shared} calibration problems are also in {path}: the probes would be fit on seen data")


def main() -> None:
    args = parse_args()
    if args.shots and args.data not in ("math", "e2h"):
        raise SystemExit("--shots is for --data math or e2h")
    if args.example_thoughts and not args.shots:
        raise SystemExit("--example-thoughts needs --shots")
    e2h_examples = args.data == "e2h" and args.shots > 0

    folder = output_dir(args.out_dir, args.run, args.data, args.shots, "thoughts" if args.example_thoughts else "")
    best_epoch, checkpoint = best_checkpoint(args.checkpoints / args.run)
    settings = {
        "run": args.run, "epoch": best_epoch, "checkpoint_mtime": checkpoint.stat().st_mtime, "data": args.data,
        "scoring": "first answer",  # older outputs, which scored the last "###", are refused
        "shots": args.shots, "max_new_tokens": args.max_new_tokens, "limit": args.limit, "seed": args.seed,
    }
    if e2h_examples:
        settings["examples"] = "calibration"
    if args.example_thoughts:  # only then, so the folders made before this setting existed still match
        settings["example_thoughts"] = True
    meta_path = folder / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != settings:
            raise SystemExit(f"{folder} was made with other settings or another checkpoint: delete it to redo it")
        print(f"{folder}: already done")
        return

    records = read_json(args.data_dir / DATA_FILES[args.data])[:args.limit]
    demos = None
    if e2h_examples:
        demos = read_json(args.data_dir / "calibration.json")
    elif args.shots:
        demos = read_json(args.data_dir / "math_demos.json")

    device = pick_device(args.device)
    cfg, epoch, model, tokenizer, tokens = load_run(args.checkpoints / args.run, device)
    if args.data == "calibration":
        check_held_out(records, cfg)
    if e2h_examples:
        # Only short examples. The steps always count, so that every model gets the same ones
        demos = [d for d in demos
                 if len(tokenizer.encode(few_shot_prefix(d, [d], 1, steps=True), add_special_tokens=False))
                 <= MAX_EXAMPLE_TOKENS]
    with_steps = e2h_examples and cfg.method == "cot"
    if args.example_thoughts and cfg.method != "coconut":
        raise SystemExit("--example-thoughts is for COCONUT runs")
    prompts = make_prompts(records, cfg, epoch, tokenizer, tokens, demos, args.shots, args.seed, with_steps,
                           example_thoughts=args.example_thoughts)
    print(f"{args.run} (epoch {epoch}) on {len(records):,} {args.data} problems, {args.shots} shots, {device}", flush=True)

    rows, states = [], {}
    for i, (problem, prompt) in enumerate(zip(records, prompts)):
        row, hidden = predict_one(model, prompt, problem["answer"], cfg, tokenizer, tokens, device, args.max_new_tokens)
        extra = {k: problem[k] for k in EXTRA_FIELDS if k in problem}
        if "lower" in problem:  # MedCalc-Bench's own rule: within its range (5% for decimal answers)
            extra["correct_range"] = is_within(row["extracted_lenient"], problem["lower"], problem["upper"])
        rows.append({"id": problem["id"], "n_steps": len(problem["steps"]), **extra, **row})
        for name, values in hidden.items():
            states.setdefault(name, []).append(values)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(records)}  correct so far: {sum(r['correct'] for r in rows)}", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "predictions.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    np.savez(folder / "hidden.npz", **{name: np.stack(values) for name, values in states.items()})
    meta_path.write_text(json.dumps(settings, indent=2))
    print(f"{folder}: {sum(r['correct'] for r in rows)}/{len(rows)} correct (strict)")
    if "correct_range" in rows[0]:
        print(f"{folder}: {sum(r['correct_range'] for r in rows)}/{len(rows)} correct (MedCalc's range)")


if __name__ == "__main__":
    main()

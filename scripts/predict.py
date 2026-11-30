"""
Run a finished training run's best checkpoint on one set of problems and save its answers and hidden states.

    python scripts/predict.py gsm-cot-easy --data e2h
    python scripts/predict.py gsm-cot-full --data math --shots 4

Writes outputs/<run>/<data>/ (for MATH, outputs/<run>/math-<shots>shot/):

    predictions.jsonl  one line per problem: the answer, correct or not, the model's probability of it, ...
    hidden.npz         hidden states (problems, layers, width) per position (see lre/evaluation/predict.py)
    meta.json          the settings, written last: a folder that has it is finished

A finished folder is skipped, so this can be run again after a time limit.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lre.evaluation import load_run, make_prompts, output_dir, predict_one
from lre.training.loop import best_checkpoint, pick_device

DATA_FILES = {"e2h": "e2h_gsm8k.json", "calibration": "calibration.json", "math": "math.json"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a run in --checkpoints, e.g. gsm-cot-easy")
    parser.add_argument("--data", choices=sorted(DATA_FILES), required=True)
    parser.add_argument("--shots", type=int, default=0, help="in-context examples (MATH only)")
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
        raise SystemExit(f"{path} not found: run scripts/prepare_data.py (calibration.json needs --n-calibration)")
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
    if args.shots and args.data != "math":
        raise SystemExit("--shots is for --data math")

    folder = output_dir(args.out_dir, args.run, args.data, args.shots)
    best_epoch, checkpoint = best_checkpoint(args.checkpoints / args.run)
    settings = {
        "run": args.run, "epoch": best_epoch, "checkpoint_mtime": checkpoint.stat().st_mtime, "data": args.data,
        "scoring": "first answer",  # older outputs, which scored the last "###", are refused
        "shots": args.shots, "max_new_tokens": args.max_new_tokens, "limit": args.limit, "seed": args.seed,
    }
    meta_path = folder / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != settings:
            raise SystemExit(f"{folder} was made with other settings or another checkpoint: delete it to redo it")
        print(f"{folder}: already done")
        return

    records = read_json(args.data_dir / DATA_FILES[args.data])[:args.limit]
    demos = read_json(args.data_dir / "math_demos.json") if args.shots else None

    device = pick_device(args.device)
    cfg, epoch, model, tokenizer, tokens = load_run(args.checkpoints / args.run, device)
    if args.data == "calibration":
        check_held_out(records, cfg)
    prompts = make_prompts(records, cfg, epoch, tokenizer, tokens, demos, args.shots, args.seed)
    print(f"{args.run} (epoch {epoch}) on {len(records):,} {args.data} problems, {args.shots} shots, {device}", flush=True)

    rows, states = [], {}
    for i, (problem, prompt) in enumerate(zip(records, prompts)):
        row, hidden = predict_one(model, prompt, problem["answer"], cfg, tokenizer, tokens, device, args.max_new_tokens)
        extra = {k: problem[k] for k in ("rating", "rating_quantile", "level", "subject") if k in problem}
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


if __name__ == "__main__":
    main()

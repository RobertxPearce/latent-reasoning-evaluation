"""
Three checks on why in-context examples hurt the Task 2 models (docs/llama-3.2-1b_task2_overview.md, section 9): with
one example, E2H-GSM8K accuracy falls from 26-46% to 4-8%. Each check is run on the same random subset of E2H-GSM8K
problems, with the same examples as Task 2 (held-out GSM8k-Aug problems, the same draw for each problem).

    base      The pretrained model, before our fine-tuning, with the CoT prompts (examples show their steps), with 0, 1,
              2 and 4 examples. If its accuracy rises with examples, the model could use them before fine-tuning.
    eos       The fine-tuned models, each example tokenized as in training and ending with end-of-text (eos), or also
    eos_bos   starting with the start token, as back-to-back training sequences (eos_bos). Task 2 ended each example
              with a blank line, which the models never saw after an answer. If accuracy recovers, that was the cause.
    filler    The fine-tuned models, each prompt's examples replaced by the same number of tokens of unrelated text (no
              numbers). If accuracy falls as much as with examples, any text before the question causes the drop.

    python scripts/icl_checks.py base --device mps
    python scripts/icl_checks.py eos eos_bos filler --device mps
    python scripts/icl_checks.py --summary

Writes outputs/<suite>/icl_checks/<model>/<check>-<shots>shot/ (predictions.jsonl, meta.json; no hidden states), where
<model> is cot, no-cot, coconut, or base for the pretrained model. A finished folder is skipped, so this can be stopped and run again.

--summary prints each check next to Task 2's results on the same problems (from outputs/<suite>/<method>/e2h and e2h-<shots>shot)
and writes results/<suite>/icl_checks.csv.
"""

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml
from transformers import AutoTokenizer

from lre.evaluation import (accuracy_row, few_shot_prefix, load_predictions, load_run, make_prompts, output_dir,
                            predict_one)
from lre.training.config import TrainConfig
from lre.training.data import add_latent_tokens
from lre.training.loop import build_model, pick_device

METHODS = ["cot", "no-cot", "coconut"]
CHECKS = ["base", "eos", "eos_bos", "filler"]
DEFAULT_SHOTS = {"base": [0, 1, 2, 4], "eos": [1, 4], "eos_bos": [1, 4], "filler": [1, 4]}
MAX_EXAMPLE_TOKENS = 128  # as in scripts/predict.py, so the examples are Task 2's

# Unrelated text for the filler check: no numbers, nothing to calculate
FILLER = """\
The old lighthouse stood at the end of a narrow path that wound between low hedges and patches of heather. In the
early morning the fog rolled in from the sea and covered the rocks below, and the keeper would climb the spiral stairs
to check the lamp before the fishing boats set out. The walls were thick and white, and the wind made a low humming
sound as it passed the windows near the top. Gulls gathered on the railing and watched the water for any sign of fish.

In the village below, the bakery opened before sunrise. The smell of fresh bread drifted down the main street, past
the closed shutters of the bookshop and the small post office with its faded green door. A cat slept on the warm step
of the bakery while the baker shaped loaves and set them in rows on wooden boards. Later in the morning the market
square filled with stalls selling cheese, apples, flowers and woven baskets, and people stopped to talk about the
weather and the state of the harbour wall.

The river that ran through the valley was slow and wide, its banks lined with willows that trailed their branches in
the current. Herons stood in the shallows, perfectly still, and dragonflies darted over the reeds in the afternoon
heat. Children walked along the towpath on their way home from school, throwing sticks into the water and racing to
the next bridge to see whose stick appeared first. In autumn the leaves turned gold and drifted down onto the surface,
gathering in the quiet pools behind fallen branches.

Up on the hill, the forest was dark and cool even in summer. Moss covered the stones of an old wall that had once
marked the edge of a field, and ferns grew thick in the hollows. Walkers followed a trail marked with painted posts,
listening to the tapping of a woodpecker somewhere above them. In a clearing near the top there was a wooden bench
where people liked to rest and look out over the valley, the river, the village and, far away, the grey line of the
sea where the lighthouse stood.

In the evenings the village hall held concerts and meetings. A choir practised there on quiet nights, and the sound of
their singing carried across the green. Lanterns were hung along the lane for the winter festival, and neighbours
brought soup and bread to share. The library kept its doors open late, and the librarian, who knew every reader by
name, would recommend novels about distant islands, forgotten kingdoms and long journeys across the desert.

When the storms came in late autumn, the sea crashed against the harbour wall and threw spray high over the road.
Fishermen pulled their boats up onto the shingle and tied them down with heavy ropes. People stayed indoors, lit their
fires and listened to the rain on the roofs. By morning the storm had usually passed, leaving the beach covered with
seaweed, driftwood and the occasional glass float washed in from somewhere far across the ocean. The keeper would walk
the shore, collecting what the tide had left, and then climb the stairs once more to look out at the calm water.
"""
FILLER = "\n\n".join(" ".join(paragraph.split()) for paragraph in FILLER.split("\n\n"))  # unwrap the lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checks", nargs="*", choices=CHECKS, help="the checks to run")
    parser.add_argument("--summary", action="store_true", help="compare the finished checks with Task 2")
    parser.add_argument("--suite", default="full-llama-3.2-1b", help="the runs <suite>/{cot,no-cot,coconut}")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS, help="for eos, eos_bos and filler")
    parser.add_argument("--shots", type=int, nargs="+", default=None,
                        help="numbers of examples (default: 0 1 2 4 for base, 1 4 for the others)")
    parser.add_argument("--n", type=int, default=300, help="E2H-GSM8K problems, the same random subset for every check")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--device", default="auto", help="cuda, mps or cpu (default: cuda if available, else cpu)")
    args = parser.parse_args()
    if not args.checks and not args.summary:
        parser.error("name a check to run, or --summary")
    return args


def subset(records: list[dict], n: int) -> list[dict]:
    """The same `n` problems every time, in their file order."""
    if n >= len(records):
        return records
    keep = set(random.Random("icl-checks").sample(range(len(records)), n))
    return [r for i, r in enumerate(records) if i in keep]


def load_base(run_dir: Path, device):
    """The pretrained model the run started from, with no fine-tuning, set up as the CoT run: (cfg, model, tokenizer,
    tokens). The thought tokens are added (as in every run) but never used."""
    cfg = TrainConfig(**yaml.safe_load((run_dir / "config.yaml").read_text()))
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    tokens = add_latent_tokens(tokenizer)
    model = build_model(replace(cfg, load_model_path=None, load_best_from=None), tokenizer, tokens)
    return cfg, model.to(device).eval(), tokenizer, tokens


def run_check(check: str, model_parts, records, demos, shots: int, args, folder: Path, settings: dict):
    meta_path = folder / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != settings:
            raise SystemExit(f"{folder} was made with other settings: delete it to redo it")
        print(f"{folder}: already done")
        return
    cfg, epoch, model, tokenizer, tokens, device = model_parts
    extra = {"separator": check} if check in ("eos", "eos_bos") else {"filler": FILLER} if check == "filler" else {}
    prompts = make_prompts(records, cfg, epoch, tokenizer, tokens, demos, shots, steps=cfg.method == "cot", **extra)

    start, rows = time.time(), []
    for i, (problem, prompt) in enumerate(zip(records, prompts)):
        row, _ = predict_one(model, prompt, problem["answer"], cfg, tokenizer, tokens, device, args.max_new_tokens)
        rows.append({"id": problem["id"], "n_steps": len(problem["steps"]), **row})
        if (i + 1) % 25 == 0:
            per = (time.time() - start) / (i + 1)
            correct = sum(r["correct"] for r in rows)
            print(f"  {i + 1}/{len(records)}  correct {correct}  {per:.1f} s/problem", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "predictions.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    meta_path.write_text(json.dumps(settings, indent=2))
    print(f"{folder}: {sum(r['correct'] for r in rows)}/{len(rows)} correct (strict), "
          f"{(time.time() - start) / 60:.0f} min", flush=True)


def run_checks(args, records) -> None:
    device = pick_device(args.device)
    all_demos = json.loads((args.data_dir / "calibration.json").read_text())
    plans = []  # (check, run): base on the CoT run's starting model, the others on every method's best checkpoint
    if "base" in args.checks:
        plans.append(("base", f"{args.suite}/cot"))
    for method in args.methods:
        plans += [(check, f"{args.suite}/{method}") for check in args.checks if check != "base"]

    loaded_run, parts = None, None
    for check, run in plans:
        if run != loaded_run:  # one model in memory at a time
            if check == "base":
                cfg, model, tokenizer, tokens = load_base(args.checkpoints / run, device)
                epoch = 1
            else:
                cfg, epoch, model, tokenizer, tokens = load_run(args.checkpoints / run, device)
            parts, loaded_run = (cfg, epoch, model, tokenizer, tokens, device), run
            demos = [d for d in all_demos
                     if len(tokenizer.encode(few_shot_prefix(d, [d], 1, steps=True), add_special_tokens=False))
                     <= MAX_EXAMPLE_TOKENS]
        name = f"{args.suite}/base" if check == "base" else run
        for shots in args.shots or DEFAULT_SHOTS[check]:
            if shots == 0 and check != "base":
                continue  # without examples these checks are the Task 2 prompts
            folder = args.outputs / args.suite / "icl_checks" / name.split("/")[-1] / f"{check}-{shots}shot"
            settings = {"check": check, "run": name, "model": parts[0].model_id, "epoch": None if check == "base" else
                        parts[1], "shots": shots, "n": len(records), "max_new_tokens": args.max_new_tokens}
            print(f"{name} {check} {shots} shots on {len(records)} problems ({device})", flush=True)
            run_check(check, parts, records, demos, shots, args, folder, settings)


def summarize(args, records) -> None:
    ids = {r["id"] for r in records}
    rows = []

    def add(model, check, shots, folder):
        if not (folder / "meta.json").exists():
            return
        df = load_predictions(folder)
        df = df[df["id"].isin(ids)]
        if len(df) != len(ids):
            raise SystemExit(f"{folder} has {len(df)} of the {len(ids)} problems")
        row = accuracy_row(df)
        rows.append({"model": model, "check": check, "shots": shots, "n": row["n"], "accuracy": row["acc_strict"],
                     "low": row["acc_strict_low"], "high": row["acc_strict_high"], "answered": row["answered_rate"]})

    checks_dir = args.outputs / args.suite / "icl_checks"
    for shots in DEFAULT_SHOTS["base"]:
        add("base", "base", shots, checks_dir / "base" / f"base-{shots}shot")
    for method in METHODS:
        run = f"{args.suite}/{method}"
        for shots in sorted({0, 1, 2, 4} | set(args.shots or [])):
            add(method, "task2 (blank line)", shots, output_dir(args.outputs, run, "e2h", shots))
            for check in ("eos", "eos_bos", "filler"):
                add(method, check, shots, checks_dir / method / f"{check}-{shots}shot")
    if not rows:
        raise SystemExit(f"nothing finished in {checks_dir} or the Task 2 outputs")

    table = pd.DataFrame(rows)
    out = args.results / args.suite / "icl_checks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    wide = table.assign(cell=lambda d: (100 * d["accuracy"]).round(1).astype(str) + "%").pivot_table(
        index=["model", "check"], columns="shots", values="cell", aggfunc="first", sort=False)
    print(f"Strict accuracy on the same {len(ids)} E2H-GSM8K problems (columns: number of examples)\n")
    print(wide.fillna("").to_string())
    print(f"\nWith 95% intervals and answer rates: {out}")


def main() -> None:
    args = parse_args()
    records = subset(json.loads((args.data_dir / "e2h_gsm8k.json").read_text()), args.n)
    if args.checks:
        run_checks(args, records)
    if args.summary:
        summarize(args, records)


if __name__ == "__main__":
    main()

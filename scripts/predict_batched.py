"""
scripts/predict.py for CoT and No-CoT, but writing many answers at once: about 10 times faster with long answers.

    python scripts/predict_batched.py medcalc-llama-3.2-1b-seed1/cot --data medcalc --max-new-tokens 768

Only the writing is batched. Scoring, probabilities and hidden states come from the same code as predict.py, one problem
at a time. The padding changes the rounding of bfloat16, so a few percent of the answers differ from predict.py's:
compare models that were run the same way, or check the difference on a model that was run both ways.

Writes outputs/<run>/<data>-batched/, with the files of predict.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict import DATA_FILES, EXTRA_FIELDS, read_json

from lre.evaluation import load_run, make_prompts, predict_one
from lre.metrics import is_within
from lre.training.loop import autocast, best_checkpoint, pick_device


class Written:
    """Stands in for the model in predict_one: its answer is already written."""

    def __init__(self, base, new_ids: list[int]):
        self.base_causallm, self.new_ids = base, new_ids

    def generate(self, input_ids, **_):
        return torch.cat([input_ids, torch.tensor([self.new_ids], device=input_ids.device)], dim=1)


@torch.no_grad()
def write(base, cfg, prompts: list[list[int]], tokenizer, device, max_new_tokens: int) -> list[list[int]]:
    """The greedy continuation of each prompt, padded on the left."""
    width = max(map(len, prompts))
    ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    with autocast(cfg, device):
        return base.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tokenizer.pad_token_id)[:, width:].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--data", choices=sorted(DATA_FILES), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    folder = args.out_dir / args.run / f"{args.data}-batched"
    if (folder / "meta.json").exists():
        print(f"{folder}: already done")
        return
    best_epoch, checkpoint = best_checkpoint(args.checkpoints / args.run)
    records = read_json(args.data_dir / DATA_FILES[args.data])[:args.limit]
    device = pick_device(args.device)
    cfg, epoch, model, tokenizer, tokens = load_run(args.checkpoints / args.run, device)
    if cfg.method == "coconut":
        raise SystemExit("COCONUT fills in its thoughts one problem at a time: use scripts/predict.py")
    base, prompts = model.base_causallm, make_prompts(records, cfg, epoch, tokenizer, tokens)
    print(f"{args.run} (epoch {epoch}) on {len(records):,} {args.data} problems, {args.batch} at once, {device}",
          flush=True)

    order = sorted(range(len(records)), key=lambda i: -len(prompts[i]))  # similar lengths together, longest first
    rows, states = [None] * len(records), [None] * len(records)
    for b in range(0, len(order), args.batch):
        batch = order[b:b + args.batch]
        answers = write(base, cfg, [prompts[i] for i in batch], tokenizer, device, args.max_new_tokens)
        for i, new_ids in zip(batch, answers):
            problem = records[i]
            # An answer that ended early is followed by padding: predict_one cuts it at the first end token
            row, states[i] = predict_one(Written(base, new_ids), prompts[i], problem["answer"], cfg, tokenizer, tokens,
                                         device, args.max_new_tokens)
            extra = {k: problem[k] for k in EXTRA_FIELDS if k in problem}
            if "lower" in problem:
                extra["correct_range"] = is_within(row["extracted_lenient"], problem["lower"], problem["upper"])
            rows[i] = {"id": problem["id"], "n_steps": len(problem["steps"]), **extra, **row}
        print(f"{min(b + args.batch, len(order))}/{len(order)}", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "predictions.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    np.savez(folder / "hidden.npz", **{name: np.stack([s[name] for s in states]) for name in states[0]})
    (folder / "meta.json").write_text(json.dumps(
        {"run": args.run, "epoch": best_epoch, "checkpoint_mtime": checkpoint.stat().st_mtime, "data": args.data,
         "scoring": "first answer", "max_new_tokens": args.max_new_tokens, "limit": args.limit, "batch": args.batch},
        indent=2))
    print(f"{folder}: {sum(r['correct'] for r in rows)}/{len(rows)} correct (strict)")
    if "correct_range" in rows[0]:
        print(f"{folder}: {sum(r['correct_range'] for r in rows)}/{len(rows)} correct (MedCalc's range)")


if __name__ == "__main__":
    main()

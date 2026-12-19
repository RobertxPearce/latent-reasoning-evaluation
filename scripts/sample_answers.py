"""
How often does a model give the same answer when it answers again? Samples several answers to every problem and measures
their agreement with the greedy answer of scripts/predict.py: a confidence that needs no probe.

    python scripts/sample_answers.py medcalc-llama-3.2-1b/cot --data medcalc --max-new-tokens 768

A CoT model's probability of its answer is measured after its written steps, which already hold the answer, so it is
near 1 even when the answer is wrong. Sampling whole solutions (temperature 1, the model's own distribution) lets the
steps differ too. Run scripts/predict.py first: the greedy answers are read from outputs/<run>/<data>/.

Writes outputs/<run>/<data>-samples/: samples.jsonl (one line per problem: the sampled answers, `agreement` = the share
equal to the greedy answer, the most common answer) and, last, meta.json. Finished batches are kept in partial.jsonl:
if it stops, run it again.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from predict import DATA_FILES, EXTRA_FIELDS, read_json

from lre.evaluation import load_run, make_prompts
from lre.evaluation.predict import find_answer
from lre.metrics import extract_answer, is_correct, is_within
from lre.training.loop import autocast, best_checkpoint, pick_device

MAX_TOKENS = 400_000  # per batch, all samples, notes and answers together: ~13 GB of attention cache for Llama 3.2 1B


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--data", choices=sorted(DATA_FILES), required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=6, help="most problems at once, fewer for long notes (COCONUT: always 1)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def first_answer(new_ids: list[int], tokenizer) -> str | None:
    """The first answer's number, as scripts/predict.py reads it, or None if there is no answer marker."""
    if tokenizer.eos_token_id in new_ids:
        new_ids = new_ids[:new_ids.index(tokenizer.eos_token_id)]
    found = find_answer(new_ids, tokenizer)
    return None if found is None else extract_answer(tokenizer.decode(new_ids[:found[2]], skip_special_tokens=True))


@torch.no_grad()
def sample(model, cfg, prompts: list[list[int]], tokenizer, device, args) -> list[list[list[int]]]:
    """`args.samples` sampled continuations of each prompt."""
    base = model.base_causallm
    settings = dict(do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                    num_return_sequences=args.samples, max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    with autocast(cfg, device):
        if cfg.method == "coconut":  # its thoughts filled in first, then sampled from the input vectors
            ids = torch.tensor(prompts, device=device)
            embeds = model(ids, torch.ones_like(ids)).inputs_embeds
            new = base.generate(inputs_embeds=embeds, attention_mask=torch.ones_like(ids), **settings)
        else:
            width = max(map(len, prompts))
            ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts], device=device)
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
            new = base.generate(input_ids=ids, attention_mask=mask, **settings)[:, width:]
    rows = new.tolist()
    return [rows[i * args.samples:(i + 1) * args.samples] for i in range(len(prompts))]


def sample_safely(model, cfg, prompts: list[list[int]], tokenizer, device, args) -> list[list[list[int]]]:
    """`sample`, in halves if the GPU runs out of memory."""
    try:
        return sample(model, cfg, prompts, tokenizer, device, args)
    except torch.cuda.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(prompts) // 2
    print(f"out of memory with {len(prompts)} problems: trying {half} at once", flush=True)
    return (sample_safely(model, cfg, prompts[:half], tokenizer, device, args)
            + sample_safely(model, cfg, prompts[half:], tokenizer, device, args))


def main() -> None:
    args = parse_args()
    folder = args.out_dir / args.run / f"{args.data}-samples"
    best_epoch, checkpoint = best_checkpoint(args.checkpoints / args.run)
    settings = {"run": args.run, "epoch": best_epoch, "checkpoint_mtime": checkpoint.stat().st_mtime,
                "data": args.data, "samples": args.samples, "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens, "limit": args.limit, "seed": args.seed}
    meta_path = folder / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != settings:
            raise SystemExit(f"{folder} was made with other settings or another checkpoint: delete it to redo it")
        print(f"{folder}: already done")
        return

    records = read_json(args.data_dir / DATA_FILES[args.data])[:args.limit]
    greedy_path = Path("outputs") / args.run / args.data / "predictions.jsonl"
    greedy = {r["id"]: r for r in map(json.loads, greedy_path.read_text().splitlines())}
    device = pick_device(args.device)
    cfg, epoch, model, tokenizer, tokens = load_run(args.checkpoints / args.run, device)
    prompts = make_prompts(records, cfg, epoch, tokenizer, tokens)
    torch.manual_seed(args.seed)
    print(f"{args.run} (epoch {epoch}) on {len(records):,} {args.data} problems, {args.samples} samples, {device}",
          flush=True)

    # Finished problems of an earlier try, if it had the same settings (the file's first line)
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / "partial.jsonl"
    lines = partial.read_text().splitlines() if partial.exists() else []
    if not lines or json.loads(lines[0]) != settings:
        lines = [json.dumps(settings)]
        partial.write_text(lines[0] + "\n")
    finished = {row["id"]: row for row in map(json.loads, lines[1:])}
    rows = [finished.get(record["id"]) for record in records]
    done = len(finished)
    if done:
        print(f"{done} were done before", flush=True)

    # Similar lengths together, longest first, so that a batch that's too big fails at the start
    todo = sorted((i for i in range(len(records)) if rows[i] is None), key=lambda i: -len(prompts[i]))
    while todo:
        tokens_each = args.samples * (len(prompts[todo[0]]) + args.max_new_tokens)
        size = 1 if cfg.method == "coconut" else max(1, min(args.batch, MAX_TOKENS // tokens_each))
        batch, todo = todo[:size], todo[size:]
        torch.manual_seed(args.seed * len(records) + len(todo))  # so that a continued run samples the same answers
        for i, outputs in zip(batch, sample_safely(model, cfg, [prompts[i] for i in batch], tokenizer, device, args)):
            problem, main_row = records[i], greedy[records[i]["id"]]
            answers = [first_answer(o, tokenizer) for o in outputs]

            def right(answer):
                if "lower" in problem:
                    return is_within(answer, problem["lower"], problem["upper"])
                return is_correct(answer, problem["answer"])

            # The same number counts as the same answer ("2.50" and "2.5")
            numbers = [None if a is None else float(a) for a in answers]
            own = main_row["extracted_lenient"] if main_row["answered"] else None
            common = Counter(n for n in numbers if n is not None).most_common(1)
            rows[i] = {
                "id": problem["id"], **{k: problem[k] for k in EXTRA_FIELDS if k in problem},
                "greedy": own, "greedy_correct": main_row.get("correct_range", main_row["correct_lenient"]),
                "agreement": 0.0 if own is None else sum(n == float(own) for n in numbers) / len(numbers),
                "majority": common[0][0] if common else None,
                "majority_share": common[0][1] / len(numbers) if common else 0.0,
                "majority_correct": bool(common) and right(repr(common[0][0])),
                "samples": answers, "samples_correct": [right(a) for a in answers],
            }
        with open(partial, "a") as f:
            f.writelines(json.dumps(rows[i]) + "\n" for i in batch)
        done += len(batch)
        if done // 100 > (done - len(batch)) // 100:
            print(f"{done}/{len(records)}", flush=True)

    with open(folder / "samples.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    meta_path.write_text(json.dumps(settings, indent=2))
    partial.unlink()
    n = len(rows)
    print(f"{folder}: greedy {sum(r['greedy_correct'] for r in rows)}/{n} right, most common answer "
          f"{sum(r['majority_correct'] for r in rows)}/{n}; mean agreement when right "
          f"{sum(r['agreement'] for r in rows if r['greedy_correct']) / max(1, sum(r['greedy_correct'] for r in rows)):.3f}"
          f", wrong {sum(r['agreement'] for r in rows if not r['greedy_correct']) / max(1, sum(not r['greedy_correct'] for r in rows)):.3f}")


if __name__ == "__main__":
    main()

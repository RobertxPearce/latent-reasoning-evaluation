"""
Does a COCONUT model use its thoughts? Tests a finished run again with its thoughts changed, and compares the answers.

    python scripts/thoughts_check.py medcalc-llama-3.2-1b/coconut --data medcalc

Conditions (the question is always the problem's own):

    own       the model's own thoughts, as scripts/predict.py (its answers should match that script's)
    n0, n1..  fewer thoughts than it was trained with, its own (n0: the start and end markers with nothing between)
    mean      each thought replaced by the average thought at its place over these problems: a normal-looking thought
              that says nothing about this problem
    swapped   the thoughts of another problem; with a `calculator` field, one that needs a different calculator
    blank     each thought replaced by the embedding of the <|latent|> token, with no hidden state fed back

If the thoughts carry something the answer needs, `own` is more accurate than `mean`, `swapped` and `blank`. The
positions after the question can still read the question in every condition; only the vectors fed in change.

Writes outputs/<run>/<data>-thoughts/: <condition>.jsonl, summary.csv and, last, meta.json.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from predict import DATA_FILES, EXTRA_FIELDS, read_json

from lre.evaluation import load_run, make_prompts
from lre.evaluation.predict import find_answer
from lre.metrics import extract_answer, extract_answer_strict, is_correct, is_correct_strict, is_within
from lre.training.loop import autocast, best_checkpoint, pick_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a COCONUT run in --checkpoints")
    parser.add_argument("--data", choices=sorted(DATA_FILES), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None, help="only the first N problems (quick tests)")
    parser.add_argument("--seed", type=int, default=0, help="which problem's thoughts each problem gets in `swapped`")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def swap_partners(records: list[dict], seed: int) -> list[int]:
    """For each problem, another one whose thoughts it gets, with a different calculator when the data has them."""
    rng = random.Random(f"swap-{seed}")
    partners = []
    for i, r in enumerate(records):
        others = [j for j, o in enumerate(records)
                  if j != i and ("calculator" not in r or o["calculator"] != r["calculator"])]
        partners.append(rng.choice(others or [j for j in range(len(records)) if j != i]))
    return partners


class Thinker:
    """Runs one prompt up to its thoughts, then answers it with any thoughts put in their place."""

    def __init__(self, model, cfg, tokenizer, tokens, device):
        self.base, self.cfg, self.tokenizer, self.tokens, self.device = model.base_causallm, cfg, tokenizer, tokens, device
        self.embed = self.base.get_input_embeddings()

    def token(self, token_id: int) -> torch.Tensor:
        return self.embed(torch.tensor([[token_id]], device=self.device))

    def step(self, embeds, cache):
        out = self.base.base_model(inputs_embeds=embeds, past_key_values=cache, use_cache=True)
        return out.last_hidden_state, out.past_key_values

    def start(self, prompt: list[int]):
        """The question and the start marker: (the first thought, the cache). The same first pass as Coconut.forward."""
        n = prompt.index(self.tokens.latent_id)
        self.n_question = n
        hidden, cache = self.step(self.embed(torch.tensor([prompt[:n]], device=self.device)), None)
        return hidden[:, -1:], cache

    def think(self, first, cache, n: int):
        """The model's own `n` thoughts, (n, width), and the cache cut back to the question."""
        thoughts = [first]
        while len(thoughts) < n:
            hidden, cache = self.step(thoughts[-1].to(self.embed.weight.dtype), cache)
            thoughts.append(hidden[:, -1:])
        cache.crop(self.n_question)
        return torch.cat(thoughts, dim=1)[0], cache

    def answer(self, thoughts, cache, max_new_tokens: int):
        """The greedy answer after `thoughts` (None: no thoughts): (new tokens, each one's probability, the cache)."""
        end = self.token(self.tokens.end_id)
        rows = [] if thoughts is None else [t[None, None].to(end.dtype) for t in thoughts]
        for vector in rows[:-1]:
            _, cache = self.step(vector, cache)
        hidden, cache = self.step(torch.cat([*rows[-1:], end], dim=1), cache)  # the last thought with the end marker

        new_ids, log_probs = [], []
        while len(new_ids) < max_new_tokens:
            logits = self.base.get_output_embeddings()(hidden[0, -1]).float()
            token_id = logits.argmax().item()
            if token_id == self.tokenizer.eos_token_id:
                break
            new_ids.append(token_id)
            log_probs.append(logits.log_softmax(-1)[token_id].item())
            hidden, cache = self.step(self.token(token_id), cache)
        cache.crop(self.n_question)
        return new_ids, log_probs, cache


def score(problem: dict, new_ids: list[int], log_probs: list[float], tokenizer) -> dict:
    """The record of one answer, scored as scripts/predict.py does (the first answer only)."""
    found = find_answer(new_ids, tokenizer)
    _, start, end = found or (len(new_ids),) * 3
    text = tokenizer.decode(new_ids[:end], skip_special_tokens=True)
    answered = bool(tokenizer.decode(new_ids[start:end]).strip())
    strict, lenient = extract_answer_strict(text), extract_answer(text)
    row = {
        "id": problem["id"], "n_steps": len(problem["steps"]),
        **{k: problem[k] for k in EXTRA_FIELDS if k in problem},
        "answer": problem["answer"], "scored_output": text,
        "extracted": strict, "correct": is_correct_strict(strict, problem["answer"]),
        "extracted_lenient": lenient, "correct_lenient": is_correct(lenient, problem["answer"]),
        "answer_prob": float(torch.tensor(log_probs[start:end]).sum().exp()) if answered else 0.0,
        "answered": answered,
    }
    if "lower" in problem:
        row["correct_range"] = is_within(lenient, problem["lower"], problem["upper"])
    return row


@torch.no_grad()
def main() -> None:
    args = parse_args()
    folder = args.out_dir / args.run / f"{args.data}-thoughts"
    best_epoch, checkpoint = best_checkpoint(args.checkpoints / args.run)
    settings = {"run": args.run, "epoch": best_epoch, "checkpoint_mtime": checkpoint.stat().st_mtime,
                "data": args.data, "max_new_tokens": args.max_new_tokens, "limit": args.limit, "seed": args.seed}
    meta_path = folder / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != settings:
            raise SystemExit(f"{folder} was made with other settings or another checkpoint: delete it to redo it")
        print(f"{folder}: already done")
        return

    records = read_json(args.data_dir / DATA_FILES[args.data])[:args.limit]
    device = pick_device(args.device)
    cfg, epoch, model, tokenizer, tokens = load_run(args.checkpoints / args.run, device)
    if cfg.method != "coconut":
        raise SystemExit("only COCONUT runs have thoughts")
    prompts = make_prompts(records, cfg, epoch, tokenizer, tokens)
    n_thoughts = prompts[0].count(tokens.latent_id)
    thinker = Thinker(model, cfg, tokenizer, tokens, device)
    print(f"{args.run} (epoch {epoch}) on {len(records):,} {args.data} problems, {n_thoughts} thoughts, {device}",
          flush=True)

    # Every problem's own thoughts first: `mean` and `swapped` need the other problems' too
    own = []
    with autocast(cfg, device):
        for i, prompt in enumerate(prompts):
            first, cache = thinker.start(prompt)
            own.append(thinker.think(first, cache, n_thoughts)[0].float().cpu())
            if (i + 1) % 200 == 0:
                print(f"thoughts {i + 1}/{len(prompts)}", flush=True)
    own = torch.stack(own)
    mean, partners = own.mean(0), swap_partners(records, args.seed)
    blank = thinker.token(tokens.latent_id)[0].float().cpu().expand(n_thoughts, -1)

    rows = {c: [] for c in ["own", *[f"n{n}" for n in range(n_thoughts)], "mean", "swapped", "blank"]}
    with autocast(cfg, device):
        for i, (problem, prompt) in enumerate(zip(records, prompts)):
            _, cache = thinker.start(prompt)
            feed = {"own": own[i], "mean": mean, "swapped": own[partners[i]], "blank": blank,
                    **{f"n{n}": own[i][:n] if n else None for n in range(n_thoughts)}}
            for condition in rows:
                vectors = feed[condition]
                new_ids, log_probs, cache = thinker.answer(None if vectors is None else vectors.to(device), cache,
                                                           args.max_new_tokens)
                row = score(problem, new_ids, log_probs, tokenizer)
                if condition == "swapped":
                    row["thoughts_from"] = records[partners[i]]["id"]
                rows[condition].append(row)
            if (i + 1) % 100 == 0:
                key = "correct_range" if "correct_range" in rows["own"][0] else "correct_lenient"
                print(f"{i + 1}/{len(records)}  correct so far: "
                      + "  ".join(f"{c} {sum(r[key] for r in rs)}" for c, rs in rows.items()), flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    for condition, rs in rows.items():
        with open(folder / f"{condition}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rs)
    key = "correct_range" if "correct_range" in rows["own"][0] else "correct_lenient"
    with open(folder / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "problems", "correct", "accuracy", "same_answer_as_own"])
        for condition, rs in rows.items():
            same = sum(a["extracted_lenient"] == b["extracted_lenient"] for a, b in zip(rs, rows["own"]))
            right = sum(r[key] for r in rs)
            writer.writerow([condition, len(rs), right, right / len(rs), same / len(rs)])
    meta_path.write_text(json.dumps(settings, indent=2))
    print((folder / "summary.csv").read_text())


if __name__ == "__main__":
    main()

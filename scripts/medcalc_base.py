"""
MedCalc-Bench with the base model, before any fine-tuning: what the fine-tuned models started from.

    python scripts/medcalc_base.py --format answer
    python scripts/medcalc_base.py --format steps --limit 300

The base model doesn't know the answer format, so each prompt starts with --shots solved training problems, drawn at
random for each problem from the short ones: with their steps (`steps`, to compare with CoT) or only their answers
(`answer`, to compare with No-CoT). Scored as scripts/predict.py does (the first answer only).

Writes outputs/medcalc-llama-3.2-1b/base/medcalc-<format>/: predictions.jsonl and, last, meta.json.
"""

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from predict import EXTRA_FIELDS, read_json
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from lre.evaluation import predict_one
from lre.evaluation.predict import find_answer
from lre.metrics import is_within
from lre.models import PlainLM
from lre.training.loop import pick_device

NEW_TOKENS = {"answer": 32, "steps": 768}  # 768: as the CoT model
NO_THOUGHTS = SimpleNamespace(latent_id=-1)  # predict_one counts the prompt's thoughts by this id


class AfterAnswer(StoppingCriteria):
    """Stop at the end of the first answer's line: after examples, the model would go on to make up more problems."""

    def __init__(self, n_prompt: int, tokenizer):
        self.n_prompt, self.tokenizer = n_prompt, tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        new = input_ids[0, self.n_prompt:].tolist()
        # find_answer reads every token: only look once there is a marker near the end
        marker = "###" in self.tokenizer.decode(new[-64:])
        found = find_answer(new, self.tokenizer) if marker else None
        done = found is not None and found[2] < len(new) and found[2] > found[1]
        return torch.tensor([done], device=input_ids.device)


class BaseModel(PlainLM):
    def generate(self, input_ids, **kwargs):
        stop = StoppingCriteriaList([AfterAnswer(input_ids.shape[1], self.tokenizer)])
        return self.base_causallm.generate(input_ids=input_ids, stopping_criteria=stop, **kwargs)


def example(record: dict, steps: bool) -> str:
    lines = [record["question"], *(record["steps"] if steps else []), f"### {record['answer']}"]
    return "\n".join(lines) + "\n\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=sorted(NEW_TOKENS), required=True)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--shots", type=int, default=3)
    parser.add_argument("--max-example-tokens", type=int, default=600, help="examples longer than this aren't used")
    parser.add_argument("--limit", type=int, default=None, help="only the first N problems")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/medcalc-llama-3.2-1b/base"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    folder = args.out_dir / f"medcalc-{args.format}"
    settings = {k: v for k, v in vars(args).items() if k not in ("data_dir", "out_dir", "device")}
    meta_path = folder / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != settings:
            raise SystemExit(f"{folder} was made with other settings: delete it to redo it")
        print(f"{folder}: already done")
        return

    device = pick_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = BaseModel(AutoModelForCausalLM.from_pretrained(args.model)).to(device).eval()
    model.tokenizer = tokenizer
    cfg = SimpleNamespace(method="base", precision="bf16")

    steps = args.format == "steps"
    # The length always counts the steps, so both formats draw the same examples
    demos = [r for r in read_json(args.data_dir / "medcalc" / "train.json")
             if len(tokenizer.encode(example(r, True))) <= args.max_example_tokens]
    records = read_json(args.data_dir / "medcalc.json")[:args.limit]
    print(f"{args.model} on {len(records):,} medcalc problems, {args.shots} examples ({args.format}) from "
          f"{len(demos):,}, {device}", flush=True)

    rows = []
    for i, problem in enumerate(records):
        shots = random.Random(f"{args.seed}-{problem['id']}").sample(demos, args.shots)
        prompt = tokenizer.encode("".join(example(d, steps) for d in shots) + problem["question"] + "\n")
        row, _ = predict_one(model, prompt, problem["answer"], cfg, tokenizer, NO_THOUGHTS, device, NEW_TOKENS[args.format])
        rows.append({"id": problem["id"], "n_steps": len(problem["steps"]),
                     **{k: problem[k] for k in EXTRA_FIELDS if k in problem},
                     "correct_range": is_within(row["extracted_lenient"], problem["lower"], problem["upper"]),
                     **{k: v for k, v in row.items() if k != "n_thoughts"}})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(records)}  correct so far: {sum(r['correct_range'] for r in rows)}", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "predictions.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    meta_path.write_text(json.dumps(settings, indent=2))
    print(f"{folder}: {sum(r['correct_range'] for r in rows)}/{len(rows)} correct (MedCalc's range)")


if __name__ == "__main__":
    main()

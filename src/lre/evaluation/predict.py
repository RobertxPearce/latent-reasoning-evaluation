"""
Run a trained model on a set of problems. Used by scripts/predict.py.

For every problem: the greedy answer, scored with both rules in lre.metrics, the model's probability of the answer it
wrote, and the hidden states of every layer at the positions the confidence probes read.

Only the first answer counts (`find_answer`): a model that has seen in-context examples can answer the problem and then
go on to make up the next one, and the rules in lre.metrics would score that one, because they read the last "###".

    pre_answer      the position just before the first answer marker "###". CoT: the end of its last written step.
                    No-CoT: the end of the question. COCONUT: the end-of-thoughts marker. Without a marker, the last
                    position.
    last_thought    COCONUT only: the last thought.
"""

import random
from dataclasses import replace
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

from lre.metrics import extract_answer, extract_answer_strict, is_correct, is_correct_strict
from lre.training.config import TrainConfig
from lre.training.data import add_latent_tokens, build_prompts, example_text, tokenize_records
from lre.training.loop import autocast, best_checkpoint, build_model, load_weights, prompt_settings


def load_run(run_dir: str | Path, device: torch.device):
    """The best checkpoint of a finished run: (cfg, epoch, model, tokenizer, tokens)."""
    run_dir = Path(run_dir)
    epoch, checkpoint = best_checkpoint(run_dir)
    cfg = TrainConfig(**yaml.safe_load((run_dir / "config.yaml").read_text()))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    tokens = add_latent_tokens(tokenizer)
    # The run's starting point isn't needed: its own checkpoint replaces every weight
    model = build_model(replace(cfg, load_model_path=None, load_best_from=None), tokenizer, tokens)
    load_weights(model, checkpoint)
    return cfg, epoch, model.to(device).eval(), tokenizer, tokens


def few_shot_examples(record: dict, demos: list[dict], shots: int, seed: int = 0) -> list[dict]:
    """The `shots` in-context examples for `record`, drawn at random for each problem, the same ones for every model,
    and nested: the 2-shot prompt holds the 1-shot prompt's example plus one more, so accuracy at different shots is
    compared on related prompts."""
    if shots > len(demos):
        raise ValueError(f"{shots} examples asked for, only {len(demos)} available")
    order = random.Random(f"{seed}-{record['id']}").sample(range(len(demos)), len(demos))
    return [demos[i] for i in order[:shots]]


def few_shot_prefix(record: dict, demos: list[dict], shots: int, seed: int = 0, steps: bool = False,
                    thoughts: int | None = None) -> str:
    """`shots` in-context examples (question and answer, and the steps if `steps`) to put before the problem, each
    followed by a blank line. With `thoughts`, each example has a block of that many thoughts after its question
    (COCONUT's final stage), written as in training (lre.training.data.example_text)."""
    return "".join(example_text(demo, 0 if steps else None, thoughts)
                   for demo in few_shot_examples(record, demos, shots, seed))


# How the in-context examples are separated (see `make_prompts`)
SEPARATORS = ("blank", "eos", "eos_bos")


def training_ids(demo: dict, tokenizer, steps: bool, start: bool) -> list[int]:
    """One example tokenized exactly as a training sequence (the pieces of lre.training.data.tokenize_records): the
    question and a newline, the steps if `steps`, then "### " and the answer and end-of-text. The tokenizer's start
    tokens only with `start`."""
    ids = tokenizer.encode(demo["question"] + "\n", add_special_tokens=start)
    if steps:
        ids += [i for step in demo["steps"] for i in tokenizer.encode(step + "\n", add_special_tokens=False)]
    return ids + tokenizer.encode("### " + demo["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]


def filler_ids(filler: str, n: int, tokenizer) -> list[int]:
    """`n` tokens of `filler` (repeated if it's too short), the last of them a blank line, as after an example."""
    blank = tokenizer.encode("\n\n", add_special_tokens=False)
    text = tokenizer.encode(filler, add_special_tokens=False)
    if not text or n <= len(blank):
        return blank[:n]
    body = (text * (n // len(text) + 1))[:n - len(blank)]
    return body + blank


def make_prompts(records, cfg, epoch, tokenizer, tokens, demos=None, shots=0, seed=0, steps=False,
                 separator: str = "blank", filler: str | None = None,
                 example_thoughts: bool = False) -> list[list[int]]:
    """Each problem's prompt: the in-context examples, the question and, for COCONUT, the thoughts (the number that
    `epoch` was trained with). The examples hold no thoughts: `Coconut` takes one block of thoughts per prompt. With
    `steps`, each example shows its solution steps too.

    The tokens a tokenizer puts at the start of every encoding (Llama's <|begin_of_text|>; none for GPT-2) appear
    once, at the very start, as in training: the examples go between them and the question.

    `separator` (the Task 2 checks; Task 2 itself uses "blank"):
        blank      each example ends with a blank line, the examples are encoded together
        eos        each example is tokenized as in training and ends with end-of-text, as a training sequence does
        eos_bos    as eos, and each example and the question also start with the start tokens: back-to-back training
                   sequences (the same as eos for GPT-2, which has no start token)
    `filler`: instead of the examples, as many tokens of this text as the blank-line examples would take, ending
    with a blank line, to see whether any text before the question has the same effect as examples.
    `example_thoughts` (COCONUT, blank separator): each example gets a block of thoughts after its question, as many
    as the question's, as when trained with context_thoughts. The model fills them in with its own hidden states."""
    if separator not in SEPARATORS:
        raise ValueError(f"separator must be one of {SEPARATORS}, not {separator!r}")
    if example_thoughts and (cfg.method != "coconut" or steps or separator != "blank" or filler is not None):
        raise ValueError("example_thoughts is for COCONUT, with answer-only examples and the blank separator")
    rows = build_prompts(tokenize_records(records, tokenizer), cfg.stage(epoch - 1), tokens, **prompt_settings(cfg))
    prompts = [row["input_ids"] for row in rows]
    if not shots:
        return prompts

    lead = tokenizer.encode("", add_special_tokens=True)
    if any(prompt[:len(lead)] != lead for prompt in prompts):
        raise ValueError(f"expected every prompt to start with the tokenizer's start tokens {lead}")
    prefixes = []
    for r, prompt in zip(records, prompts):
        if separator == "blank" or filler is not None:
            n_thoughts = prompt.count(tokens.latent_id) if example_thoughts else None
            prefix = tokenizer.encode(few_shot_prefix(r, demos, shots, seed, steps, n_thoughts),
                                      add_special_tokens=False)
            if filler is not None:
                prefix = filler_ids(filler, len(prefix), tokenizer)
        else:
            examples = few_shot_examples(r, demos, shots, seed)
            prefix = [i for d in examples for i in training_ids(d, tokenizer, steps, start=separator == "eos_bos")]
            if separator == "eos_bos":  # the prompt's start tokens begin the first example; the question gets its own
                prefix = prefix[len(lead):] + lead
        prefixes.append(prefix)
    return [lead + prefix + prompt[len(lead):] for prefix, prompt in zip(prefixes, prompts)]


def find_answer(new_ids: list[int], tokenizer) -> tuple[int, int, int] | None:
    """Where the first answer is in the generated tokens: (marker, start, end). The marker is the first run of "#" with
    at least three of them, at `marker`; the answer is new_ids[start:end], up to the end of its line, the next "#" or
    the end of the text. None if there is no marker."""
    pieces = [tokenizer.decode([i]) for i in new_ids]
    i = 0
    while i < len(pieces):
        start, hashes = i, 0
        while i < len(pieces) and pieces[i].strip() and not pieces[i].strip().strip("#"):
            hashes += pieces[i].count("#")
            i += 1
        if hashes >= 3:
            end = i
            while end < len(pieces) and not pieces[end].strip():  # blank before the answer, e.g. a newline
                end += 1
            while end < len(pieces) and "\n" not in pieces[end] and "#" not in pieces[end]:
                end += 1
            return start, i, end
        i = max(i, start + 1)
    return None


@torch.no_grad()
def predict_one(model, prompt: list[int], gold: str, cfg, tokenizer, tokens, device, max_new_tokens: int):
    """One problem: (its record, {position name: hidden states (layers, width)}). Layer 0 is the embeddings."""
    base = model.base_causallm
    limit = base.config.max_position_embeddings
    if len(prompt) + max_new_tokens > limit:
        raise ValueError(f"prompt of {len(prompt)} tokens + {max_new_tokens} new ones is over the model's {limit}")

    embed = base.get_input_embeddings()
    input_ids = torch.tensor([prompt], device=device)
    with autocast(cfg, device):
        if cfg.method == "coconut":
            output, prompt_embeds = model.generate(input_ids, max_new_tokens=max_new_tokens, output_embedding=True)
        else:
            output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), do_sample=False,
                                    max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            prompt_embeds = embed(input_ids)

        new_ids = output[0][len(prompt):].tolist()
        if tokenizer.eos_token_id in new_ids:
            new_ids = new_ids[:new_ids.index(tokenizer.eos_token_id)]
        n_generated, full_text = len(new_ids), tokenizer.decode(new_ids, skip_special_tokens=True)

        # Everything after the first answer is left out
        found = find_answer(new_ids, tokenizer)
        marker, start, end = found or (len(new_ids),) * 3
        new_ids = new_ids[:end]
        answer_ids = new_ids[start:]
        answered = bool(tokenizer.decode(answer_ids).strip())
        new = torch.tensor([new_ids], dtype=torch.long, device=device)

        # One more pass over the prompt (its thoughts filled in) and the answer, for the hidden states of all layers
        hidden = base.base_model(inputs_embeds=torch.cat([prompt_embeds, embed(new)], dim=1),
                                 output_hidden_states=True, use_cache=False).hidden_states

        # The model's probability of the answer it wrote (0 if it wrote none: see `answered`)
        answer_prob = 0.0
        if answered:
            before = len(prompt) + start - 1  # the marker's last position predicts the answer's first token
            logits = base.get_output_embeddings()(hidden[-1][0, before:-1]).float()
            answer_prob = logits.log_softmax(-1).gather(1, new[0, start:, None]).sum().exp().item()

    positions = {"pre_answer": len(prompt) + marker - 1}
    if cfg.method == "coconut" and tokens.latent_id in prompt:
        positions["last_thought"] = len(prompt) - 1 - prompt[::-1].index(tokens.latent_id)
    states = {
        name: torch.stack([layer[0, pos] for layer in hidden]).float().cpu().numpy() for name, pos in positions.items()
    }

    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    strict, lenient = extract_answer_strict(text), extract_answer(text)
    record = {
        "answer": gold,
        "output": full_text,
        "scored_output": text,
        "extracted": strict,
        "correct": is_correct_strict(strict, gold),
        "extracted_lenient": lenient,
        "correct_lenient": is_correct(lenient, gold),
        "answer_prob": answer_prob,
        "answered": answered,
        # wrote more text after the first answer
        "continued": answered and bool(full_text[len(text):].strip()),
        "n_new_tokens": len(new_ids),
        "n_thoughts": prompt.count(tokens.latent_id),
        "n_prompt_tokens": len(prompt),
        # the limit cut off the answer (or came before one); text after a complete answer doesn't count
        "hit_token_limit": n_generated >= max_new_tokens and end == n_generated,
    }
    return record, states

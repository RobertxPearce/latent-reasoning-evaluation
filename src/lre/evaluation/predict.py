"""
Run a trained model on a set of problems. Used by scripts/predict.py.

For every problem: the greedy answer, scored with both rules in lre.metrics, the model's probability of the answer it
wrote, and the hidden states of every layer at the positions the confidence probes read:

    pre_answer      the position just before the answer marker "###" (the last one, as in scoring). CoT: the end of its
                    last written step. No-CoT: the end of the question. COCONUT: the end-of-thoughts marker. Without a
                    marker, the last position.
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
from lre.training.data import add_latent_tokens, build_prompts, tokenize_records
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


def few_shot_prefix(record: dict, demos: list[dict], shots: int, seed: int = 0) -> str:
    """`shots` in-context examples (question and answer, no reasoning) to put before the problem.

    They are drawn at random for each problem, the same ones for every model, and nested: the 2-shot prompt holds
    the 1-shot prompt's example plus one more, so accuracy at different shots is compared on related prompts.
    """
    if shots > len(demos):
        raise ValueError(f"{shots} examples asked for, only {len(demos)} available")
    order = random.Random(f"{seed}-{record['id']}").sample(range(len(demos)), len(demos))
    return "".join(f"{demos[i]['question']}\n### {demos[i]['answer']}\n\n" for i in order[:shots])


def make_prompts(records, cfg, epoch, tokenizer, tokens, demos=None, shots=0, seed=0) -> list[list[int]]:
    """Each problem's prompt: the in-context examples, the question and, for COCONUT, the thoughts (the number that
    `epoch` was trained with). The examples hold no thoughts: `Coconut` takes one block of thoughts per prompt."""
    rows = build_prompts(tokenize_records(records, tokenizer), cfg.stage(epoch - 1), tokens, **prompt_settings(cfg))
    prompts = [row["input_ids"] for row in rows]
    if shots:
        prefixes = [tokenizer.encode(few_shot_prefix(r, demos, shots, seed)) for r in records]
        prompts = [prefix + prompt for prefix, prompt in zip(prefixes, prompts)]
    return prompts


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
        new = torch.tensor([new_ids], dtype=torch.long, device=device)

        # One more pass over the prompt (its thoughts filled in) and the answer, for the hidden states of all layers
        hidden = base.base_model(inputs_embeds=torch.cat([prompt_embeds, embed(new)], dim=1),
                                 output_hidden_states=True, use_cache=False).hidden_states

        # "###" is one GPT-2 token. Its last appearance starts the answer that scoring reads
        marker = tokenizer.convert_tokens_to_ids("###")
        has_marker = marker in new_ids
        m = len(new_ids) - 1 - new_ids[::-1].index(marker) if has_marker else None

        # The model's probability of the answer it wrote (0 if it wrote none)
        answer_prob = 0.0
        if has_marker and m + 1 < len(new_ids):
            first = len(prompt) + m  # the marker's position predicts the answer's first token
            logits = base.get_output_embeddings()(hidden[-1][0, first:-1]).float()
            answer_ids = new[0, m + 1:]
            answer_prob = logits.log_softmax(-1).gather(1, answer_ids[:, None]).sum().exp().item()

    positions = {"pre_answer": len(prompt) + (m if has_marker else len(new_ids)) - 1}
    if cfg.method == "coconut" and tokens.latent_id in prompt:
        positions["last_thought"] = len(prompt) - 1 - prompt[::-1].index(tokens.latent_id)
    states = {
        name: torch.stack([layer[0, pos] for layer in hidden]).float().cpu().numpy() for name, pos in positions.items()
    }

    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    strict, lenient = extract_answer_strict(text), extract_answer(text)
    record = {
        "answer": gold,
        "output": text,
        "extracted": strict,
        "correct": is_correct_strict(strict, gold),
        "extracted_lenient": lenient,
        "correct_lenient": is_correct(lenient, gold),
        "answer_prob": answer_prob,
        "has_marker": has_marker,
        "n_new_tokens": len(new_ids),
        "n_thoughts": prompt.count(tokens.latent_id),
        "n_prompt_tokens": len(prompt),
        "hit_token_limit": len(new_ids) >= max_new_tokens,
    }
    return record, states

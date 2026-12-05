# Based on COCONUT's dataset.py (Copyright (c) Meta Platforms, Inc. and affiliates, MIT License), as changed in
# John's version (Code/johns_coconut_implementation/dataset.py). The differences are listed in
# docs/implementation_differences.md.
"""
Turn the COCONUT files from `scripts/prepare_data.py` into the token sequences the models train on.

1. `add_latent_tokens`: add the three thought tokens to the tokenizer.
2. `tokenize_records`: tokenize every problem once, as question / steps / answer.
3. `build_stage`: one curriculum stage's training sequences and labels. Called again every epoch.
4. `build_prompts`: the prompts the model writes its answers from, for validation and testing.
5. `Collator`: pads a batch.

What a stage looks like, for a 2-step problem with `c_thought=2` ([S], [L], [E] are the start, thought and end
tokens; the loss is only on the part after [E]):

    stage 0:  Q [S][E] step1 step2 ### 360<eos>
    stage 1:  Q [S][L][L][E] step2 ### 360<eos>
    stage 2:  Q [S][L][L][L][L][E] ### 360<eos>
    stage 3:  Q [S][L][L][L][L][L][L][E] ### 360<eos>      no step 3 to replace: the extra thoughts replace nothing
    stage > max_latent_stage: every step removed, max_latent_stage * c_thought thoughts (with pad_latent_to_max)

CoT is stage 0 with no markers (`special_markers=False`): Q step1 step2 ### 360<eos>.
No-CoT drops every step (`no_cot=True`): Q ### 360<eos>.
"""

import itertools
import os
import random
from dataclasses import dataclass

import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase
from transformers.data.data_collator import pad_without_fast_tokenizer_warning

START_LATENT = "<|start-latent|>"
END_LATENT = "<|end-latent|>"
LATENT = "<|latent|>"

# Labels with this value are left out of the loss
IGNORE_INDEX = -100

# Below this many problems, one process is faster than starting workers
PARALLEL_FROM = 10_000


def _num_proc(n_rows: int) -> int | None:
    """Worker processes for `Dataset.map`: the cores this job may use, at most 32.

    `os.sched_getaffinity` (the cores a cluster job was given) only exists on Linux; elsewhere use every core.
    """
    if n_rows < PARALLEL_FROM:
        return None
    if hasattr(os, "sched_getaffinity"):
        cores = len(os.sched_getaffinity(0))
    else:
        cores = os.cpu_count() or 1
    return min(32, cores)


@dataclass(frozen=True)
class LatentTokens:
    """Token IDs of the three thought tokens."""

    start_id: int
    latent_id: int
    end_id: int


def add_latent_tokens(tokenizer: PreTrainedTokenizerBase) -> LatentTokens:
    """Add the thought tokens to `tokenizer` (in place) and return their IDs.

    Also pads with the end-of-text token, as COCONUT does (GPT-2 has no pad token). Every method adds the tokens,
    CoT and No-CoT included, so all checkpoints have the same vocabulary. The order of the `add_tokens` calls sets
    the IDs and matches John's run.py.
    """
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # `Collator` pads on the right; GPT-2 already does, some Llama tokenizers don't
    tokenizer.add_tokens(START_LATENT)
    tokenizer.add_tokens(END_LATENT)
    tokenizer.add_tokens(LATENT)

    return LatentTokens(
        start_id=tokenizer.convert_tokens_to_ids(START_LATENT),
        latent_id=tokenizer.convert_tokens_to_ids(LATENT),
        end_id=tokenizer.convert_tokens_to_ids(END_LATENT),
    )


def tokenize_records(records: list[dict], tokenizer: PreTrainedTokenizerBase) -> Dataset:
    """Tokenize COCONUT records ({"question", "steps", "answer"}) into a Dataset with columns
    `question_tokenized`, `steps_tokenized` (one list per step), `answer_tokenized` and `idx` (position in
    `records`).

    The pieces are the question + newline, each step + newline, and "### " + answer + end-of-text, so that put
    together they are the whole problem. That only holds for tokenizers that don't start every encoding with a
    space (GPT-2 doesn't), and is checked on the first record.
    """
    if not records:
        raise ValueError("no records to tokenize")

    def tokenize(sample: dict) -> dict:
        return {
            "question_tokenized": tokenizer.encode(sample["question"] + "\n", add_special_tokens=True),
            "steps_tokenized": [tokenizer.encode(s + "\n", add_special_tokens=False) for s in sample["steps"]],
            "answer_tokenized": tokenizer.encode("### " + sample["answer"], add_special_tokens=False)
            + [tokenizer.eos_token_id],
            "idx": sample["idx"],
        }

    dataset = Dataset.from_dict({
        "question": [r["question"] for r in records],
        "steps": [r["steps"] for r in records],
        "answer": [r["answer"] for r in records],
        "idx": list(range(len(records))),
    })
    dataset = dataset.map(tokenize, remove_columns=list(dataset.features), num_proc=_num_proc(len(dataset)))

    # The pieces must put back together into the whole problem, tokenized at once
    first = records[0]
    whole = first["question"] + "\n" + "".join(s + "\n" for s in first["steps"]) + "### " + first["answer"]
    expected = tokenizer.encode(whole, add_special_tokens=True) + [tokenizer.eos_token_id]
    pieces = (
        dataset[0]["question_tokenized"]
        + list(itertools.chain.from_iterable(dataset[0]["steps_tokenized"]))
        + dataset[0]["answer_tokenized"]
    )
    if pieces != expected:
        raise ValueError(
            "question, steps and answer tokenized apart don't match the whole problem tokenized at once; "
            "this tokenizer probably adds a space at the start of each encoding (see part_encoder in John's dataset.py)"
        )

    return dataset


def build_stage(
    dataset: Dataset,
    stage: int,
    tokens: LatentTokens,
    *,
    c_thought: int,
    max_latent_stage: int,
    pad_latent_to_max: bool = True,
    no_cot: bool = False,
    special_markers: bool = True,
    uniform_prob: float = 0.0,
    seed: int = 0,
    epoch: int = 0,
) -> Dataset:
    """Training sequences for curriculum stage `stage`, from `tokenize_records` output.

    At stage s <= max_latent_stage the first s steps are replaced by s * c_thought thoughts. Above it every step is
    removed, and there are max_latent_stage * c_thought thoughts (with `pad_latent_to_max`) or one set per step, at
    most max_latent_stage (without).

    Easy-split note: at a stage above a problem's number of steps (stage 3 for a 2-step problem), every step is
    already removed but the thoughts keep growing, so the extra thoughts replace no step. See "max_latent_stage on
    the easy split" in docs/implementation_differences.md.

    - `no_cot`: drop every step and add no thoughts (No-CoT).
    - `special_markers`: put [S] and [E] around the thoughts. False for CoT, No-CoT and "without thoughts" runs.
    - `uniform_prob`: chance that a problem gets a random stage (0 to its number of steps) instead of `stage`.
      The draw is fixed by (seed, epoch, idx), so the same run always gives the same sequences.

    Each row has `input_ids`, `labels` (IGNORE_INDEX up to and including [E]), `attention_mask`, `position_ids`
    and `idx`. Rows stay in the order of `dataset`: shuffle in the training loop.
    """
    n_markers = 2 if special_markers else 0

    def process(sample: dict) -> dict:
        question = sample["question_tokenized"]
        steps = sample["steps_tokenized"]

        rng = random.Random(f"{seed}-{epoch}-{sample['idx']}")
        if rng.random() < uniform_prob:
            sample_stage = rng.choice(list(range(len(steps) + 1)))
        else:
            sample_stage = stage

        if sample_stage > max_latent_stage:
            n_skip_steps = len(steps)
            if pad_latent_to_max:
                n_thought_sets = max_latent_stage
            else:
                n_thought_sets = min(len(steps), max_latent_stage)
        else:
            n_skip_steps = n_thought_sets = sample_stage

        if no_cot:
            n_skip_steps, n_thought_sets = len(steps), 0

        n_thoughts = n_thought_sets * c_thought

        prefix = (
            question
            + ([tokens.start_id] if special_markers else [])
            + [tokens.latent_id] * n_thoughts
            + ([tokens.end_id] if special_markers else [])
        )
        target = list(itertools.chain.from_iterable(steps[n_skip_steps:])) + sample["answer_tokenized"]
        input_ids = prefix + target

        assert len(prefix) == len(question) + n_thoughts + n_markers
        return {
            "input_ids": input_ids,
            "labels": [IGNORE_INDEX] * len(prefix) + target,
            "attention_mask": [1] * len(input_ids),
            "idx": sample["idx"],
            "position_ids": list(range(len(input_ids))),
        }

    return dataset.map(process, remove_columns=list(dataset.features), num_proc=_num_proc(len(dataset)))


def build_prompts(
    dataset: Dataset,
    stage: int,
    tokens: LatentTokens,
    *,
    c_thought: int,
    max_latent_stage: int,
    pad_latent_to_max: bool = True,
    special_markers: bool = True,
) -> Dataset:
    """Prompts to generate answers from: the question, [S], the thoughts for `stage`, [E].

    The number of thoughts is min(stage, max_latent_stage) * c_thought, the same for every problem with
    `pad_latent_to_max`. Without it, a problem gets at most one set of thoughts per step, which can be fewer than
    `build_stage` trains with at a stage above the problem's number of steps (as in the official code).

    Each row has `input_ids`, `attention_mask`, `position_ids` and `idx`.
    """

    def process(sample: dict) -> dict:
        if pad_latent_to_max:
            most_sets = max_latent_stage
        else:
            most_sets = min(max_latent_stage, len(sample["steps_tokenized"]))
        n_thoughts = min(most_sets, stage) * c_thought

        input_ids = (
            sample["question_tokenized"]
            + ([tokens.start_id] if special_markers else [])
            + [tokens.latent_id] * n_thoughts
            + ([tokens.end_id] if special_markers else [])
        )
        return {
            "input_ids": input_ids,
            "idx": sample["idx"],
            "attention_mask": [1] * len(input_ids),
            "position_ids": list(range(len(input_ids))),
        }

    return dataset.map(process, remove_columns=list(dataset.features), num_proc=_num_proc(len(dataset)))


@dataclass
class Collator:
    """Pad a batch of `build_stage` or `build_prompts` rows into tensors.

    Rows with thoughts are first padded on the left so every row's first thought is at the same position, which
    lets the model compute each thought for the whole batch in one pass:

        xxxxxxxxxx<latent><latent>xxxxx--
        -----xxxxx<latent>xxxxxxxx-------
        ---xxxxxxx<latent><latent>xxxxxxx       ("x" a token, "-" padding)

    Then every row is padded on the right to the longest. Left padding gets position ID 0, attention 0 and label
    IGNORE_INDEX; right padding gets position ID 0, the pad token and label IGNORE_INDEX.
    """

    tokenizer: PreTrainedTokenizerBase
    latent_id: int | None = None
    label_pad_token_id: int = IGNORE_INDEX

    def __call__(self, features: list[dict]) -> dict:
        if self.tokenizer.padding_side != "right":
            raise ValueError("the tokenizer must pad on the right")

        first_latents = [f["input_ids"].index(self.latent_id) for f in features if self.latent_id in f["input_ids"]]
        if first_latents:
            align_to = max(first_latents)
            padded = []
            for f in features:
                n_pad = align_to - f["input_ids"].index(self.latent_id) if self.latent_id in f["input_ids"] else 0
                f = dict(f)
                f["position_ids"] = [0] * n_pad + list(range(len(f["input_ids"])))
                f["input_ids"] = [self.tokenizer.pad_token_id] * n_pad + f["input_ids"]
                if "labels" in f:
                    f["labels"] = [self.label_pad_token_id] * n_pad + f["labels"]
                f["attention_mask"] = [0] * n_pad + f["attention_mask"]
                padded.append(f)
            features = padded

        # The tokenizer pads everything except labels and position IDs, which are padded by hand below
        batch = pad_without_fast_tokenizer_warning(
            self.tokenizer,
            [{k: v for k, v in f.items() if k not in ("labels", "position_ids")} for f in features],
            padding=True,
            return_tensors="pt",
        )

        if "labels" in features[0]:
            longest = max(len(f["labels"]) for f in features)
            batch["labels"] = torch.tensor(
                [f["labels"] + [self.label_pad_token_id] * (longest - len(f["labels"])) for f in features],
                dtype=torch.int64,
            )

        if "position_ids" in features[0]:
            longest = max(len(f["position_ids"]) for f in features)
            batch["position_ids"] = torch.tensor(
                [f["position_ids"] + [0] * (longest - len(f["position_ids"])) for f in features],
                dtype=torch.int64,
            )

        return batch

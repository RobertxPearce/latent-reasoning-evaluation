# Based on COCONUT's dataset.py (Copyright (c) Meta Platforms, Inc. and affiliates, MIT License), as changed in
# John's version (Code/johns_coconut_implementation/dataset.py). The differences are listed in
# docs/implementation_differences.md.
"""
Turn the COCONUT files from `scripts/prepare_data.py` into the token sequences the models train on.

1. `add_latent_tokens`: add the three thought tokens to the tokenizer.
2. `tokenize_records`: tokenize every problem once, as question / steps / answer.
3. `build_stage`: one curriculum stage's training sequences and labels. Called again every epoch.
4. `build_prompts`: the prompts the model writes its answers from, for validation and testing.
5. `example_text`, `stage_example_text`, `WithExamples`: solved examples put before each problem (in-context
   examples), in training and in testing.
6. `Collator`: pads a batch.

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
import torch.utils.data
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


def stage_layout(n_steps: int, stage: int, *, c_thought: int, max_latent_stage: int, pad_latent_to_max: bool = True,
                 no_cot: bool = False) -> tuple[int, int]:
    """How a problem with `n_steps` steps is written at curriculum `stage`: (steps replaced or removed, thoughts).
    The first value counts from the start; it can be more than `n_steps` (then every step is gone)."""
    if stage > max_latent_stage:
        n_skip_steps = n_steps
        n_thought_sets = max_latent_stage if pad_latent_to_max else min(n_steps, max_latent_stage)
    else:
        n_skip_steps = n_thought_sets = stage
    if no_cot:
        n_skip_steps, n_thought_sets = n_steps, 0
    return n_skip_steps, n_thought_sets * c_thought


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

        n_skip_steps, n_thoughts = stage_layout(len(steps), sample_stage, c_thought=c_thought,
                                                max_latent_stage=max_latent_stage,
                                                pad_latent_to_max=pad_latent_to_max, no_cot=no_cot)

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


# ---------------------------------------------------------------------------------------------------------------
# In-context examples: the same text in training (`WithExamples`) and in testing (lre.evaluation.make_prompts)


def example_text(record: dict, skip_steps: int | None = None, thoughts: int | None = None) -> str:
    """One solved example as it is put before a problem: the question and a newline, a block of `thoughts` thoughts
    (none without), the steps after the first `skip_steps` (None: no steps, the answer only), then "### " and the
    answer and a blank line. Without thoughts this is the text of Task 2's examples."""
    block = START_LATENT + LATENT * thoughts + END_LATENT if thoughts is not None else ""
    steps = "" if skip_steps is None else "".join(s + "\n" for s in record["steps"][skip_steps:])
    return f"{record['question']}\n{block}{steps}### {record['answer']}\n\n"


def stage_example_text(record: dict, stage: int, *, c_thought: int, max_latent_stage: int,
                       pad_latent_to_max: bool = True, no_cot: bool = False, special_markers: bool = True,
                       thoughts: bool = False) -> str:
    """An example written the way the model writes its own answers at `stage` (`build_stage`'s settings): the steps
    for CoT, the answer only for No-CoT. For COCONUT (`special_markers`) the answer only, or with `thoughts`, the
    stage's block of thoughts and the steps not yet replaced, as in its own training sequence."""
    if special_markers and not thoughts:
        return example_text(record)
    n_skip, n_thoughts = stage_layout(len(record["steps"]), stage, c_thought=c_thought,
                                      max_latent_stage=max_latent_stage, pad_latent_to_max=pad_latent_to_max,
                                      no_cot=no_cot)
    return example_text(record, n_skip, n_thoughts if special_markers else None)


class WithExamples(torch.utils.data.Dataset):
    """`build_stage` or `build_prompts` rows with solved examples put before the question, for training a model
    to read examples in its prompt (MetaICL-style: Min et al., 2022).

    Each row gets no examples with probability `none_prob`, otherwise between `min_shots` and `max_shots` of them
    (uniformly), drawn from `pool` (records) and written by `render`. Like Task 2's prompts: the tokenizer's start
    tokens, then the examples (encoded together, as one text), then the row's question. The examples are never
    trained on (IGNORE_INDEX labels), so the loss stays on the row's own target.

    The draw depends only on (seed, `key`, the row's idx): the same every time, a new one each epoch when `key` is
    the epoch. With `pool_is_rows` the pool is the rows' own records, and a row never gets itself as an example.
    """

    def __init__(self, rows, pool: list[dict], tokenizer: PreTrainedTokenizerBase, render, *, max_shots: int,
                 min_shots: int = 1, none_prob: float = 0.0, seed: int = 0, key="", pool_is_rows: bool = False):
        if not 1 <= min_shots <= max_shots or max_shots + pool_is_rows > len(pool):
            raise ValueError(f"can't draw {min_shots}-{max_shots} examples from {len(pool)} problems")
        self.rows, self.pool, self.tokenizer, self.render = rows, pool, tokenizer, render
        self.max_shots, self.min_shots, self.none_prob = max_shots, min_shots, none_prob
        self.seed, self.key, self.pool_is_rows = seed, key, pool_is_rows
        self.lead = tokenizer.encode("", add_special_tokens=True)

    def __len__(self) -> int:
        return len(self.rows)

    def examples(self, idx: int) -> list[dict]:
        rng = random.Random(f"examples-{self.seed}-{self.key}-{idx}")
        if rng.random() < self.none_prob:
            return []
        shots = rng.randint(self.min_shots, self.max_shots)
        picks = [j for j in rng.sample(range(len(self.pool)), shots + 1) if not (self.pool_is_rows and j == idx)]
        return [self.pool[j] for j in picks[:shots]]

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        examples = self.examples(row["idx"])
        if not examples:
            return row
        ids = row["input_ids"]
        if ids[:len(self.lead)] != self.lead:
            raise ValueError(f"expected the row to start with the tokenizer's start tokens {self.lead}")
        prefix = self.tokenizer.encode("".join(self.render(r) for r in examples), add_special_tokens=False)
        n = len(self.lead)
        out = dict(row)
        out["input_ids"] = ids[:n] + prefix + ids[n:]
        out["attention_mask"] = [1] * len(out["input_ids"])
        out["position_ids"] = list(range(len(out["input_ids"])))
        if "labels" in row:
            out["labels"] = row["labels"][:n] + [IGNORE_INDEX] * len(prefix) + row["labels"][n:]
        return out


def thought_blocks(input_ids: list[int], latent_id: int) -> list[tuple[int, int]]:
    """(first position, number of thoughts) of each run of consecutive thoughts, in order."""
    blocks = []
    for pos, token in enumerate(input_ids):
        if token != latent_id:
            continue
        if blocks and blocks[-1][0] + blocks[-1][1] == pos:
            blocks[-1] = (blocks[-1][0], blocks[-1][1] + 1)
        else:
            blocks.append((pos, 1))
    return blocks


@dataclass
class Collator:
    """Pad a batch of `build_stage` or `build_prompts` rows into tensors.

    Rows with thoughts are first padded on the left so every row's first thought is at the same position, which
    lets the model compute each thought for the whole batch in one pass:

        xxxxxxxxxx<latent><latent>xxxxx--
        -----xxxxx<latent>xxxxxxxx-------
        ---xxxxxxx<latent><latent>xxxxxxx       ("x" a token, "-" padding)

    Rows with several blocks of thoughts (in-context examples written with thoughts, `WithExamples`) get the same
    for every block: the j-th block of every row that has one starts in the same column. Before a later block, the
    padding goes just before the token in front of the block (its [S] marker), so that token, whose hidden state
    becomes the first thought, stays next to it. The model then needs one pass per thought column, not per row.

    Then every row is padded on the right to the longest. Padding before or inside a row gets position ID 0,
    attention 0 and label IGNORE_INDEX (the real tokens keep their position IDs); right padding gets position ID 0,
    the pad token and label IGNORE_INDEX.
    """

    tokenizer: PreTrainedTokenizerBase
    latent_id: int | None = None
    label_pad_token_id: int = IGNORE_INDEX

    def _insert_padding(self, f: dict, at: int, n: int) -> None:
        f["input_ids"][at:at] = [self.tokenizer.pad_token_id] * n
        f["attention_mask"][at:at] = [0] * n
        f["position_ids"][at:at] = [0] * n
        if "labels" in f:
            f["labels"][at:at] = [self.label_pad_token_id] * n

    def __call__(self, features: list[dict]) -> dict:
        if self.tokenizer.padding_side != "right":
            raise ValueError("the tokenizer must pad on the right")

        if self.latent_id is not None and any(self.latent_id in f["input_ids"] for f in features):
            features = [
                {**f, **{k: list(f[k]) for k in ("input_ids", "attention_mask", "labels") if k in f},
                 "position_ids": list(f.get("position_ids", range(len(f["input_ids"]))))}
                for f in features
            ]
            n_blocks = max(len(thought_blocks(f["input_ids"], self.latent_id)) for f in features)
            for j in range(n_blocks):
                starts = {}
                for i, f in enumerate(features):
                    blocks = thought_blocks(f["input_ids"], self.latent_id)
                    if len(blocks) > j:
                        starts[i] = blocks[j][0]
                align_to = max(starts.values())
                for i, start in starts.items():
                    if align_to > start:
                        # The first block: on the left, as the official code. Later ones: before the [S] marker
                        self._insert_padding(features[i], 0 if j == 0 else start - 1, align_to - start)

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

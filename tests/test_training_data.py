"""Tests for lre.training.data. Needs the GPT-2 tokenizer (downloaded from Hugging Face on first use)."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer

from lre.training.data import (
    IGNORE_INDEX,
    Collator,
    add_latent_tokens,
    build_prompts,
    build_stage,
    tokenize_records,
)

# John's code sits next to this repo in the shared folder, not in the repo itself
JOHNS_DIR = Path(__file__).resolve().parents[2] / "johns_coconut_implementation"

# Records in the shape of data/coconut/*.json, with 0 to 4 steps
RECORDS = [
    {
        "question": "Out of 600 employees, 30% got a salary increase. How many did not get one?",
        "steps": ["<<600*30/100=180>>", "<<600-180=420>>"],
        "answer": "420",
    },
    {
        "question": "Tom has 3 apples and buys 5 more. How many apples does he have?",
        "steps": ["<<3+5=8>>"],
        "answer": "8",
    },
    {
        "question": "A shirt costs $12. Pants cost twice as much. Shoes cost $5 more than the pants. "
        "What do all three cost together?",
        "steps": ["<<12*2=24>>", "<<24+5=29>>", "<<12+24+29=65>>"],
        "answer": "65",
    },
    {
        "question": "This problem's steps are missing from the data.",
        "steps": [],
        "answer": "1,000",
    },
    {
        "question": "Ann reads 10 pages a day for 4 days, then 15 a day for 2 days, then gives away half. "
        "How many pages are left of 200?",
        "steps": ["<<10*4=40>>", "<<15*2=30>>", "<<40+30=70>>", "<<200-70=130>>"],
        "answer": "130",
    },
]

# The paper's GSM8k COCONUT settings
COCONUT = dict(c_thought=2, max_latent_stage=3, pad_latent_to_max=True)


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    add_latent_tokens(tok)
    return tok


@pytest.fixture(scope="module")
def ids(tokenizer):
    return add_latent_tokens(tokenizer)  # adding again changes nothing; returns the IDs


@pytest.fixture(scope="module")
def tokenized(tokenizer):
    return tokenize_records(RECORDS, tokenizer)


def count(row, token_id):
    return row["input_ids"].count(token_id)


def labelled_text(row, tokenizer):
    return tokenizer.decode([t for t in row["labels"] if t != IGNORE_INDEX])


def test_add_latent_tokens(tokenizer, ids):
    # Appended after GPT-2's 50,257 tokens, in John's order: start, end, latent
    assert (ids.start_id, ids.end_id, ids.latent_id) == (50257, 50258, 50259)
    assert tokenizer.pad_token_id == tokenizer.eos_token_id


def test_tokenize_round_trip(tokenizer, tokenized):
    for record, row in zip(RECORDS, tokenized):
        whole = record["question"] + "\n" + "".join(s + "\n" for s in record["steps"]) + "### " + record["answer"]
        pieces = row["question_tokenized"] + sum(row["steps_tokenized"], []) + row["answer_tokenized"]
        assert pieces == tokenizer.encode(whole) + [tokenizer.eos_token_id]
        assert len(row["steps_tokenized"]) == len(record["steps"])


def test_stage_table(tokenizer, ids, tokenized):
    """The 2-step problem through the curriculum: thoughts 0, 2, 4, 6, 6."""
    expected = {
        0: (0, "<<600*30/100=180>>\n<<600-180=420>>\n### 420<|endoftext|>"),
        1: (2, "<<600-180=420>>\n### 420<|endoftext|>"),
        2: (4, "### 420<|endoftext|>"),
        3: (6, "### 420<|endoftext|>"),  # no step 3: the 2 extra thoughts replace nothing
        4: (6, "### 420<|endoftext|>"),
    }
    for stage, (n_thoughts, target) in expected.items():
        row = build_stage(tokenized, stage, ids, **COCONUT)[0]
        assert count(row, ids.latent_id) == n_thoughts
        assert count(row, ids.start_id) == count(row, ids.end_id) == 1
        assert labelled_text(row, tokenizer) == target
        # loss starts right after [E]
        end = row["input_ids"].index(ids.end_id)
        assert all(t == IGNORE_INDEX for t in row["labels"][: end + 1])
        assert row["labels"][end + 1 :] == row["input_ids"][end + 1 :]
        assert row["position_ids"] == list(range(len(row["input_ids"])))


def test_stage_without_padding(ids, tokenized):
    # Above max_latent_stage, one set of thoughts per step instead of the full number
    rows = build_stage(tokenized, 4, ids, c_thought=2, max_latent_stage=3, pad_latent_to_max=False)
    assert [count(r, ids.latent_id) for r in rows] == [4, 2, 6, 0, 6]


def test_cot_and_no_cot(tokenizer, ids, tokenized):
    cot = build_stage(tokenized, 0, ids, c_thought=0, max_latent_stage=0, special_markers=False)[0]
    assert tokenizer.decode(cot["input_ids"]) == (
        RECORDS[0]["question"] + "\n<<600*30/100=180>>\n<<600-180=420>>\n### 420<|endoftext|>"
    )
    assert labelled_text(cot, tokenizer) == "<<600*30/100=180>>\n<<600-180=420>>\n### 420<|endoftext|>"

    no_cot = build_stage(tokenized, 0, ids, c_thought=0, max_latent_stage=0, no_cot=True, special_markers=False)[0]
    assert tokenizer.decode(no_cot["input_ids"]) == RECORDS[0]["question"] + "\n### 420<|endoftext|>"
    assert labelled_text(no_cot, tokenizer) == "### 420<|endoftext|>"


def test_uniform_prob_is_repeatable(ids, tokenized):
    def thoughts(epoch):
        rows = build_stage(tokenized, 4, ids, **COCONUT, uniform_prob=0.5, seed=0, epoch=epoch)
        return [count(r, ids.latent_id) for r in rows]

    assert thoughts(epoch=0) == thoughts(epoch=0)
    # with uniform_prob=1 every problem gets a stage from 0 to its number of steps
    rows = build_stage(tokenized, 4, ids, **COCONUT, uniform_prob=1.0)
    for record, row in zip(RECORDS, rows):
        assert count(row, ids.latent_id) <= 2 * len(record["steps"])


def test_prompts(ids, tokenized):
    for stage, n_thoughts in [(0, 0), (1, 2), (2, 4), (3, 6), (4, 6)]:
        rows = build_prompts(tokenized, stage, ids, **COCONUT)
        assert all(count(r, ids.latent_id) == n_thoughts for r in rows)
        for prompt, row in zip(rows, tokenized):
            assert prompt["input_ids"][: len(row["question_tokenized"])] == row["question_tokenized"]
            assert prompt["input_ids"][-1] == ids.end_id


def test_collator_aligns_first_thought(tokenizer, ids, tokenized):
    rows = build_stage(tokenized, 1, ids, **COCONUT)
    batch = Collator(tokenizer, latent_id=ids.latent_id)([rows[i] for i in range(len(rows))])

    n_rows, length = batch["input_ids"].shape
    assert batch["labels"].shape == batch["position_ids"].shape == batch["attention_mask"].shape == (n_rows, length)

    # Every row with thoughts has its first thought in the same column (the 4th record has no steps but still
    # gets thoughts at stage 1)
    columns = {row.tolist().index(ids.latent_id) for row in batch["input_ids"]}
    assert len(columns) == 1
    # Padding is never attended to or trained on
    assert (batch["labels"][batch["attention_mask"] == 0] == IGNORE_INDEX).all()


def test_collator_without_thoughts(tokenizer, ids, tokenized):
    rows = build_stage(tokenized, 0, ids, c_thought=0, max_latent_stage=0, special_markers=False)
    batch = Collator(tokenizer, latent_id=ids.latent_id)([rows[i] for i in range(len(rows))])
    # No left padding: every row starts at position 0 with its first token attended
    assert (batch["attention_mask"][:, 0] == 1).all()


# ---------------------------------------------------------------------------------------------------------------
# Same output as John's dataset.py and MyCollator


@pytest.fixture(scope="module")
def johns(tmp_path_factory):
    if not (JOHNS_DIR / "dataset.py").exists():
        pytest.skip(f"John's code not found at {JOHNS_DIR}")
    # John's dataset.py calls os.sched_getaffinity when imported, which macOS doesn't have
    patched = not hasattr(os, "sched_getaffinity")
    if patched:
        os.sched_getaffinity = lambda pid: {0}
    try:
        spec = importlib.util.spec_from_file_location("johns_dataset", JOHNS_DIR / "dataset.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if patched:
            del os.sched_getaffinity
    module.NUM_PROC = 1  # one process, as ours uses for small datasets

    path = tmp_path_factory.mktemp("johns") / "records.json"
    path.write_text(json.dumps(RECORDS))
    return module, path


SETTINGS = {
    "coconut": dict(c_thought=2, max_latent_stage=3, pad_latent_to_max=True, no_cot=False, uniform_prob=0.0),
    "coconut, no padding": dict(c_thought=2, max_latent_stage=3, pad_latent_to_max=False, no_cot=False, uniform_prob=0.0),
    "coconut, uniform_prob": dict(c_thought=2, max_latent_stage=3, pad_latent_to_max=True, no_cot=False, uniform_prob=0.5),
    "cot": dict(c_thought=0, max_latent_stage=0, pad_latent_to_max=True, no_cot=False, uniform_prob=0.0),
    "no-cot": dict(c_thought=0, max_latent_stage=0, pad_latent_to_max=True, no_cot=True, uniform_prob=0.0),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_matches_johns(johns, name, tokenizer, ids, tokenized):
    module, path = johns
    setting = SETTINGS[name]
    markers = name.startswith("coconut")
    configs = SimpleNamespace(**setting, seed=0)
    john_ids = (ids.start_id, ids.latent_id, ids.end_id)

    theirs_base = module.get_dataset(str(path), tokenizer)
    for column in ("question_tokenized", "steps_tokenized", "answer_tokenized", "idx"):
        assert theirs_base[column] == tokenized[column]

    ours_collator = Collator(tokenizer, latent_id=ids.latent_id)
    their_collator = module.MyCollator(tokenizer, latent_id=ids.latent_id)

    for stage in range(6):
        for epoch in (0, 1):
            theirs = module.get_cot_latent_dataset(
                stage, theirs_base, configs, *john_ids, no_special_marker=not markers, epoch=epoch
            )
            ours = build_stage(
                tokenized, stage, ids, **setting, special_markers=markers, seed=0, epoch=epoch
            )
            assert ours.to_list() == theirs.to_list(), f"stage {stage}, epoch {epoch}"

            ours_batch = ours_collator([ours[i] for i in range(len(ours))])
            their_batch = their_collator([theirs[i] for i in range(len(theirs))])
            assert ours_batch.keys() == their_batch.keys()
            for key in ours_batch:
                assert ours_batch[key].equal(their_batch[key]), f"{key}, stage {stage}"

        if not setting["no_cot"]:  # John's prompt builder has no No-CoT case; No-CoT runs use stage 0
            prompt_setting = {k: setting[k] for k in ("c_thought", "max_latent_stage", "pad_latent_to_max")}
            theirs = module.get_question_latent_dataset(stage, theirs_base, configs, *john_ids, no_special_marker=not markers)
            ours = build_prompts(tokenized, stage, ids, **prompt_setting, special_markers=markers)
            assert ours.to_list() == theirs.to_list(), f"prompts, stage {stage}"

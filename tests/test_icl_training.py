"""Tests for training with in-context examples (docs/icl_training.md): the examples' text, `WithExamples`, batches
with several blocks of thoughts, COCONUT on such batches, the learning-rate schedule, and the new settings.

On a tiny GPT-2 on the CPU; needs the GPT-2 tokenizer, as test_training.py.
"""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from lre.evaluation import few_shot_prefix, make_prompts
from lre.models import Coconut
from lre.training.config import TrainConfig
from lre.training.data import (
    IGNORE_INDEX,
    Collator,
    WithExamples,
    add_latent_tokens,
    build_prompts,
    build_stage,
    stage_example_text,
    thought_blocks,
    tokenize_records,
)
from lre.training.loop import learning_rate, read_log, stage_settings, train
from test_training import RECORDS, data_files, tiny_config, tiny_gpt2, tiny_model_dir, tokenizer  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
COCONUT = dict(c_thought=2, max_latent_stage=3, pad_latent_to_max=True)


def settings(method: str, **coconut) -> dict:
    cfg = TrainConfig(name="x", method=method, train_path="a", val_path="b", **coconut)
    return stage_settings(cfg)


# ---------------------------------------------------------------------------------------------------------------
# The examples' text


@pytest.mark.parametrize("method, stage, thoughts", [
    ("cot", 0, False), ("no_cot", 0, False), ("coconut", 1, True), ("coconut", 2, True), ("coconut", 4, True),
])
def test_example_is_its_own_training_sequence(tokenizer, method, stage, thoughts):
    """An example, tokenized, is the training sequence the model learns at that stage (without its end-of-text),
    then a blank line: the examples show exactly what the model itself writes."""
    ids = add_latent_tokens(tokenizer)
    s = settings(method, **(COCONUT if method == "coconut" else {}))
    rows = build_stage(tokenize_records(RECORDS[:6], tokenizer), stage, ids, **s)
    for record, row in zip(RECORDS[:6], rows):
        text = stage_example_text(record, stage, **s, thoughts=thoughts)
        expected = row["input_ids"][:-1] + tokenizer.encode("\n\n")
        assert tokenizer.encode(text) == expected


def test_coconut_examples_without_thoughts_are_answer_only():
    s = settings("coconut", **COCONUT)
    text = stage_example_text(RECORDS[1], 2, **s, thoughts=False)
    assert text == f"{RECORDS[1]['question']}\n### {RECORDS[1]['answer']}\n\n"


def test_training_examples_match_test_examples():
    """At the final stage, the training examples' text is the test prompts' text (few_shot_prefix): steps for CoT,
    answer only for No-CoT, thoughts for COCONUT with example_thoughts."""
    demos = RECORDS[:3]
    for method, steps, thoughts in (("cot", True, None), ("no_cot", False, None), ("coconut", False, 6)):
        s = settings(method, **(COCONUT if method == "coconut" else {}))
        record = {"id": "q", **RECORDS[5]}
        expected = few_shot_prefix(record, demos, 3, steps=steps, thoughts=thoughts)
        stage = 4 if method == "coconut" else 0  # CoT and No-CoT are always at stage 0
        rendered = [stage_example_text(d, stage, **s, thoughts=thoughts is not None) for d in demos]
        assert sorted(rendered) == sorted(expected.split("\n\n")[i] + "\n\n" for i in range(3))


# ---------------------------------------------------------------------------------------------------------------
# WithExamples


@pytest.fixture
def coconut_rows(tokenizer):
    ids = add_latent_tokens(tokenizer)
    return build_stage(tokenize_records(RECORDS[:12], tokenizer), 4, ids, **settings("coconut", **COCONUT))


def with_examples(rows, tokenizer, **kw):
    s = settings("coconut", **COCONUT)
    render = lambda r: stage_example_text(r, 4, **s, thoughts=True)  # noqa: E731
    return WithExamples(rows, RECORDS[:12], tokenizer, render, **{"max_shots": 3, "pool_is_rows": True, **kw})


def test_examples_are_not_trained_on(tokenizer, coconut_rows):
    data = with_examples(coconut_rows, tokenizer)
    for i in range(len(data)):
        row, plain = data[i], coconut_rows[i]
        n_extra = len(row["input_ids"]) - len(plain["input_ids"])
        assert row["input_ids"][n_extra:] == plain["input_ids"]  # GPT-2 has no start token: examples come first
        assert row["labels"][:n_extra] == [IGNORE_INDEX] * n_extra and row["labels"][n_extra:] == plain["labels"]
        assert len(row["attention_mask"]) == len(row["position_ids"]) == len(row["input_ids"])


def test_example_draw(tokenizer, coconut_rows):
    data = with_examples(coconut_rows, tokenizer, key=0)
    again = with_examples(coconut_rows, tokenizer, key=0)
    other = with_examples(coconut_rows, tokenizer, key=1)
    draws = [data.examples(i) for i in range(12)]
    assert draws == [again.examples(i) for i in range(12)]  # repeatable
    assert draws != [other.examples(i) for i in range(12)]  # a new draw each epoch
    assert all(1 <= len(d) <= 3 for d in draws)
    assert all(RECORDS[i] not in d for i, d in enumerate(draws))  # never itself
    assert all(not with_examples(coconut_rows, tokenizer, none_prob=1.0).examples(i) for i in range(12))
    some = with_examples(coconut_rows, tokenizer, none_prob=0.5)
    assert 0 < sum(not some.examples(i) for i in range(12)) < 12
    exact = with_examples(coconut_rows, tokenizer, min_shots=2, max_shots=2)
    assert all(len(exact.examples(i)) == 2 for i in range(12))


def test_start_token_stays_first(coconut_rows):
    """With a tokenizer that adds a start token (Llama), the examples go after it, as in the test prompts."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("openai-community/gpt2", use_fast=False, add_bos_token=True)
    ids = add_latent_tokens(tok)
    rows = build_stage(tokenize_records(RECORDS[:12], tok), 4, ids, **settings("coconut", **COCONUT))
    data = with_examples(rows, tok, none_prob=0.0)
    for i in range(len(data)):
        row = data[i]["input_ids"]
        assert row[0] == tok.bos_token_id and tok.bos_token_id not in row[1:-1]  # GPT-2's end-of-text is the same id


# ---------------------------------------------------------------------------------------------------------------
# Batches with several blocks of thoughts, and COCONUT on them


def multi_block_batch(tokenizer, n=6, none_prob=0.3):
    ids = add_latent_tokens(tokenizer)
    rows = build_stage(tokenize_records(RECORDS[:12], tokenizer), 4, ids, **settings("coconut", **COCONUT))
    data = with_examples(rows, tokenizer, none_prob=none_prob, max_shots=2)
    features = [data[i] for i in range(n)]
    return features, Collator(tokenizer, latent_id=ids.latent_id)(features), ids


def test_collator_aligns_every_block(tokenizer):
    features, batch, ids = multi_block_batch(tokenizer)
    rows = [r.tolist() for r in batch["input_ids"]]
    blocks = [thought_blocks(r, ids.latent_id) for r in rows]
    assert len({len(b) for b in blocks}) > 1  # rows with different numbers of examples
    for j in range(max(len(b) for b in blocks)):
        assert len({b[j] for b in blocks if len(b) > j}) == 1  # block j in the same columns in every row
    for row, b in zip(rows, blocks):
        assert all(row[start - 1] == ids.start_id for start, _ in b)  # [S] stays just before each block
    # The real tokens are each row's own, in order, with their own positions; padding isn't attended or trained
    real = batch["attention_mask"].bool()
    for i, f in enumerate(features):
        assert batch["input_ids"][i][real[i]].tolist() == f["input_ids"]
        assert batch["position_ids"][i][real[i]].tolist() == f["position_ids"]
        assert batch["labels"][i][real[i]].tolist() == f["labels"]
    assert (batch["labels"][~real] == IGNORE_INDEX).all()


def test_coconut_batch_equals_rows_alone(tokenizer):
    """Each row's loss-bearing hidden states and thoughts are the same in the padded batch as on its own, and every
    thought (the examples' too) is the hidden state of the position before it."""
    features, batch, ids = multi_block_batch(tokenizer)
    model = Coconut(tiny_gpt2(len(tokenizer)), ids.latent_id, ids.start_id, ids.end_id, tokenizer.eos_token_id).eval()
    batch = {k: v for k, v in batch.items() if k != "idx"}
    with torch.no_grad():
        out = model(**batch)
        real = batch["attention_mask"].bool()
        for i, f in enumerate(features):
            alone = model(torch.tensor([f["input_ids"]]), torch.ones(1, len(f["input_ids"]), dtype=torch.long))
            assert torch.allclose(out.hidden_states[i][real[i]], alone.hidden_states[0], atol=1e-5)
            assert torch.allclose(out.inputs_embeds[i][real[i]], alone.inputs_embeds[0], atol=1e-5)
        for row, pos in (batch["input_ids"] == ids.latent_id).nonzero().tolist():
            assert torch.allclose(out.inputs_embeds[row, pos], out.hidden_states[row, pos - 1], atol=1e-6)


def test_one_pass_per_thought_column(tokenizer):
    """Aligned blocks keep the number of passes at the number of thought columns (not rows x thoughts)."""
    _, batch, ids = multi_block_batch(tokenizer)
    columns = {c for _, c in (batch["input_ids"] == ids.latent_id).nonzero().tolist()}
    assert len(columns) == 6 * max(len(thought_blocks(r.tolist(), ids.latent_id)) for r in batch["input_ids"])


def test_test_prompts_with_thoughts(tokenizer):
    ids = add_latent_tokens(tokenizer)
    cfg = TrainConfig(name="x", method="coconut", train_path="a", val_path="b", **COCONUT)
    records = [{"id": "q", **RECORDS[5]}]
    prompt = make_prompts(records, cfg, 5, tokenizer, ids, RECORDS[:4], shots=2, example_thoughts=True)[0]
    blocks = thought_blocks(prompt, ids.latent_id)
    assert [n for _, n in blocks] == [6, 6, 6]  # two examples and the question, as at the final stage
    with pytest.raises(ValueError, match="example_thoughts"):
        make_prompts(records, replace(cfg, method="cot", c_thought=0, max_latent_stage=0), 1, tokenizer, ids,
                     RECORDS[:4], shots=2, example_thoughts=True)


# ---------------------------------------------------------------------------------------------------------------
# Learning rate and settings


def test_learning_rate():
    cfg = TrainConfig(name="x", method="cot", train_path="a", val_path="b", lr=1.0)
    assert all(learning_rate(cfg, s, 100) == 1.0 for s in range(100))  # the default: constant, no warm-up

    cosine = replace(cfg, lr_schedule="cosine", warmup_ratio=0.1)
    lrs = [learning_rate(cosine, s, 100) for s in range(100)]
    assert lrs[0] == 0.1 and lrs[9] == 1.0  # 10 warm-up steps
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:]))  # then down
    assert math.isclose(lrs[54], 0.5, abs_tol=0.02) and lrs[-1] < 0.001


def test_new_settings_are_checked():
    base = dict(name="x", train_path="a", val_path="b")
    with pytest.raises(ValueError, match="context_thoughts"):
        TrainConfig(method="cot", context_thoughts=True, **base)
    with pytest.raises(ValueError, match="lr_schedule"):
        TrainConfig(method="cot", lr_schedule="linear", **base)
    with pytest.raises(ValueError, match="max_grad_norm"):
        TrainConfig(method="cot", max_grad_norm=0.0, **base)


def test_runs_saved_before_the_new_settings_still_restart():
    cfg = TrainConfig(name="x", method="cot", train_path="a", val_path="b")
    old = {k: v for k, v in cfg.to_dict().items()
           if k not in ("lr_schedule", "warmup_ratio", "max_grad_norm", "context_max_shots", "context_none_prob",
                        "context_thoughts", "val_shots")}
    cfg.check_same_run(old)
    with pytest.raises(ValueError, match="context_max_shots"):
        replace(cfg, context_max_shots=4).check_same_run(old)


def test_train_coconut_with_examples(tmp_path, tiny_model_dir, data_files):  # noqa: F811
    """A tiny CoT run, then COCONUT from it, both with examples, the schedule, clipping and 1-example validation."""
    icl = dict(context_max_shots=2, context_none_prob=0.5, val_shots=1, lr_schedule="cosine", warmup_ratio=0.1,
               max_grad_norm=1.0)
    cot = tiny_config(tmp_path, tiny_model_dir, data_files, name="cot", num_epochs=1, save_only_improve=False, **icl)
    train(cot, device="cpu")
    coconut = tiny_config(tmp_path, tiny_model_dir, data_files, name="coconut", method="coconut", c_thought=1,
                          max_latent_stage=1, num_epochs=3, resume=1, load_best_from="cot", load_from_cot=True,
                          reset_optimizer=True, save_only_improve=False, context_thoughts=True, **icl)
    run_dir = train(coconut, device="cpu")

    log = read_log(run_dir)
    assert log[3]["final_stage"] and log[3]["val_accuracy_shots"] is not None
    assert log[3]["lr_last"] < log[2]["lr_last"]
    shot_prompt = __import__("json").loads((run_dir / "val_outputs_epoch3_1shot.json").read_text())[0]["prompt"]
    assert shot_prompt.count("<|start-latent|>") == 2  # the example's thoughts and the question's


def test_icl_configs():
    """The ICL suite and its pilot: the Llama schedule of full-llama-3.2-1b, plus the ICL settings."""
    old = {p.stem: TrainConfig.from_yaml(p) for p in (REPO / "configs/full-llama-3.2-1b").glob("*.yaml")}
    for suite in ("full-llama-3.2-1b-icl", "pilot-llama-3.2-1b-icl"):
        cfgs = {p.stem: TrainConfig.from_yaml(p) for p in (REPO / "configs" / suite).glob("*.yaml")
                if p.stem != "gsm-coconut-base"}
        assert set(cfgs) == {"gsm-cot", "gsm-no-cot", "gsm-coconut"}
        for stem, cfg in cfgs.items():
            assert cfg.name == f"{stem}-{suite}" and cfg.context_max_shots == 4 and cfg.lr_schedule == "cosine"
            assert cfg.context_thoughts == (stem == "gsm-coconut")
            assert cfg.batch_size_training * cfg.gradient_accumulation_steps == 128
            for key in ("method", "c_thought", "max_latent_stage", "epochs_per_stage", "pad_latent_to_max", "resume",
                        "reset_optimizer"):
                assert getattr(cfg, key) == getattr(old[stem], key), (suite, stem, key)
            if suite.startswith("full"):
                assert cfg.num_epochs == old[stem].num_epochs
        assert cfgs["gsm-coconut"].load_best_from == f"gsm-cot-{suite}"


# ---------------------------------------------------------------------------------------------------------------
# COCONUT from the base model, without the CoT stage (gsm-coconut-base.yaml)


def test_coconut_base_config():
    """gsm-coconut.yaml with only the starting point changed: no CoT run is loaded, stage 0 is still skipped."""
    folder = REPO / "configs/full-llama-3.2-1b-icl"
    coconut = TrainConfig.from_yaml(folder / "gsm-coconut.yaml").to_dict()
    base = TrainConfig.from_yaml(folder / "gsm-coconut-base.yaml").to_dict()
    assert base["name"] == "gsm-coconut-base-full-llama-3.2-1b-icl"
    assert base["load_best_from"] is None and base["load_model_path"] is None and not base["load_from_cot"]
    assert base["resume"] == 1
    starting_point = ("name", "load_best_from", "load_from_cot")
    assert {k: v for k, v in base.items() if k not in starting_point} == {
        k: v for k, v in coconut.items() if k not in starting_point}


def test_train_coconut_from_base(tmp_path, tiny_model_dir, data_files, capsys):  # noqa: F811
    """No CoT run: the first epoch is stage 1, from the base weights, with the thought tokens set up as for a CoT
    start; validation scores answers with and without examples at the final stage."""
    cfg = tiny_config(tmp_path, tiny_model_dir, data_files, name="coconut-base", method="coconut", c_thought=1,
                      max_latent_stage=1, num_epochs=3, resume=1, reset_optimizer=True, save_only_improve=False,
                      context_thoughts=True, context_max_shots=2, context_none_prob=0.5, val_shots=1,
                      lr_schedule="cosine", warmup_ratio=0.1, max_grad_norm=1.0)
    run_dir = train(cfg, device="cpu")
    assert "skipping the first 1 epochs without loading a checkpoint" in capsys.readouterr().out

    log = read_log(run_dir)
    assert sorted(log) == [2, 3]
    assert log[2]["stage"] == 1 and not log[2]["final_stage"]
    assert log[3]["final_stage"] and log[3]["val_accuracy"] is not None and log[3]["val_accuracy_shots"] is not None
    assert log[3]["lr_last"] < log[2]["lr_last"]


def test_coconut_base_build_model(tiny_model_dir, data_files, tmp_path):  # noqa: F811
    """Without a checkpoint, the thought tokens start as copies of "<<", as COCONUT does after CoT."""
    from transformers import AutoTokenizer

    from lre.training.loop import build_model

    cfg = tiny_config(tmp_path, tiny_model_dir, data_files, method="coconut", c_thought=1, max_latent_stage=1,
                      resume=1)
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    ids = add_latent_tokens(tok)
    table = build_model(cfg, tok, ids).base_causallm.get_input_embeddings().weight
    source = table[tok.convert_tokens_to_ids("<<")]
    for token_id in (ids.latent_id, ids.start_id, ids.end_id):
        assert torch.equal(table[token_id], source)


def test_task2_table_with_coconut_base(tmp_path):
    """scripts/task2_icl.py adds the rows "coconut-base" and "coconut-base-thoughts" when their answers exist."""
    import json
    import subprocess
    import sys

    from lre.evaluation import output_dir

    suite, rows = "s", [{"correct": c, "correct_lenient": c, "answered": True, "hit_token_limit": False,
                         "continued": False, "level": 1} for c in (True, False)]
    folders = [output_dir(tmp_path / "outputs", f"gsm-{m}-{suite}", "math", s)
               for m in ("cot", "no-cot", "coconut", "coconut-base") for s in (0, 1)]
    folders += [output_dir(tmp_path / "outputs", f"gsm-{m}-{suite}", "math", 1, "thoughts")
                for m in ("coconut", "coconut-base")]
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "meta.json").write_text("{}")

    subprocess.run([sys.executable, str(REPO / "scripts/task2_icl.py"), "--suite", suite, "--shots", "0", "1",
                    "--outputs", str(tmp_path / "outputs"), "--results", str(tmp_path / "results")], check=True)
    import pandas as pd

    table = pd.read_csv(tmp_path / "results" / suite / "task2_icl.csv")
    assert set(table["method"]) == {"cot", "no-cot", "coconut", "coconut-base", "coconut-thoughts",
                                    "coconut-base-thoughts"}
    assert (table["n"] == 2).all()

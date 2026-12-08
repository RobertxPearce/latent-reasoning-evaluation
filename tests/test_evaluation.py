"""Tests for the three tasks' code: predictions and hidden states, probes, calibration metrics, checkpoint choice, MATH
answers, held-out problems. On a tiny GPT-2 on the CPU; needs the GPT-2 tokenizer, as test_training.py."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from lre.data import boxed_number
from lre.evaluation import cross_val_confidence, few_shot_examples, few_shot_prefix, find_answer, fit_probe, load_run, make_prompts, predict_one
from lre.metrics import auroc, brier, ece, wilson_interval
from lre.training.config import TrainConfig
from lre.training.data import add_latent_tokens, tokenize_records
from lre.training.loop import best_checkpoint, train

REPO = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
DEMOS = [{"question": f"What is {i} + 1?", "answer": str(i + 1)} for i in range(10)]
RECORDS = [
    {"id": f"r{i}", "question": f"Sam has {i} apples and buys 2 more. How many?", "steps": [f"<<{i}+2={i + 2}>>"],
     "answer": str(i + 2)}
    for i in range(12)
]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Three tiny finished runs, COCONUT started from the CoT run's best checkpoint: {method: run folder}."""
    root = tmp_path_factory.mktemp("runs")
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=256, n_embd=32, n_layer=2, n_head=2)).save_pretrained(
        root / "model")
    tok.save_pretrained(root / "model")
    (root / "train.json").write_text(json.dumps(RECORDS))
    (root / "valid.json").write_text(json.dumps(RECORDS[:2]))

    common = dict(train_path=str(root / "train.json"), val_path=str(root / "valid.json"), save_path=str(root),
                  model_id=str(root / "model"), batch_size_training=4, gradient_accumulation_steps=1,
                  precision="fp32", max_new_tokens=8, save_only_improve=False, num_workers=0, log_every=0)
    cot = TrainConfig(name="cot", method="cot", num_epochs=1, **common)
    no_cot = TrainConfig(name="no-cot", method="no_cot", num_epochs=1, **common)
    coconut = TrainConfig(name="coconut", method="coconut", num_epochs=3, c_thought=2, max_latent_stage=1,
                          load_best_from="cot", load_from_cot=True, resume=1, val_gen_from_epoch=3, **common)
    return {cfg.name: train(cfg, device="cpu") for cfg in (cot, no_cot, coconut)}


@pytest.mark.parametrize("name", ["cot", "no-cot", "coconut"])
def test_predict_one(runs, name):
    cfg, epoch, model, tokenizer, tokens = load_run(runs[name], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens, DEMOS, shots=2)[0]
    row, states = predict_one(model, prompt, "2", cfg, tokenizer, tokens, CPU, max_new_tokens=6)

    assert set(states) == ({"pre_answer", "last_thought"} if name == "coconut" else {"pre_answer"})
    assert all(s.shape == (3, 32) for s in states.values())  # embeddings + 2 layers
    assert row["n_thoughts"] == (2 if name == "coconut" else 0)

    # The saved states are the model's own, at the right positions
    assert row["n_prompt_tokens"] == len(prompt) and row["n_new_tokens"] <= 6
    with torch.no_grad():
        ids = torch.tensor([prompt])
        hidden = model(input_ids=ids, attention_mask=torch.ones_like(ids)).hidden_states[0]
    if name == "coconut":
        assert np.allclose(states["last_thought"][-1], hidden[len(prompt) - 2].numpy(), atol=1e-4)


def test_few_shot_steps():
    demos = [RECORDS[3]]
    with_steps = few_shot_prefix(RECORDS[0], demos, 1, steps=True)
    without = few_shot_prefix(RECORDS[0], demos, 1)
    assert "<<3+2=5>>\n### 5\n\n" in with_steps
    assert "<<3+2=5>>" not in without and "### 5\n\n" in without


@pytest.mark.parametrize("method", ["cot", "coconut"])
@pytest.mark.parametrize("adds_start_token", [False, True])
def test_few_shot_prompt_has_one_start_token(method, adds_start_token):
    """A tokenizer that starts every encoding with a token (Llama's <|begin_of_text|>) gets it once, at the start of
    the prompt, not again between the examples and the question. GPT-2 adds none: its prompts are unchanged."""
    # The slow GPT-2 tokenizer can add a start token (id 50256), like Llama's
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", use_fast=False, add_bos_token=adds_start_token)
    tokens = add_latent_tokens(tokenizer)
    extra = dict(c_thought=1, max_latent_stage=1) if method == "coconut" else {}
    cfg = TrainConfig(name="x", method=method, train_path="t.json", val_path="v.json", **extra)
    prompt = make_prompts(RECORDS[:1], cfg, 2, tokenizer, tokens, DEMOS, shots=2)[0]

    start = [tokenizer.bos_token_id] if adds_start_token else []
    examples = tokenizer.encode(few_shot_prefix(RECORDS[0], DEMOS, 2), add_special_tokens=False)
    question = tokenizer.encode(RECORDS[0]["question"] + "\n", add_special_tokens=False)
    thoughts = [tokens.start_id, tokens.latent_id, tokens.end_id] if method == "coconut" else []
    assert prompt == start + examples + question + thoughts
    assert prompt.count(tokenizer.bos_token_id) == len(start)


@pytest.mark.parametrize("separator", ["eos", "eos_bos"])
@pytest.mark.parametrize("adds_start_token", [False, True])
@pytest.mark.parametrize("steps", [False, True])
def test_examples_as_training_sequences(separator, adds_start_token, steps):
    """With the eos separators each example is token for token a training sequence (tokenize_records), ending with
    end-of-text; eos_bos also starts each one with the start token. The question follows as without examples."""
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", use_fast=False, add_bos_token=adds_start_token)
    tokenizer.add_special_tokens({"eos_token": "<eos>"})  # GPT-2 uses one token for both: keep them apart here
    tokens = add_latent_tokens(tokenizer)
    cfg = TrainConfig(name="x", method="cot", train_path="t.json", val_path="v.json")
    demos = RECORDS[4:]
    prompt = make_prompts(RECORDS[:1], cfg, 1, tokenizer, tokens, demos, shots=2, steps=steps, separator=separator)[0]

    start = [tokenizer.bos_token_id] if adds_start_token else []
    examples = []
    for row in tokenize_records(few_shot_examples(RECORDS[0], demos, 2), tokenizer):
        question = row["question_tokenized"]
        if separator == "eos":
            question = question[len(start):]
        examples += question + [i for s in row["steps_tokenized"] for i in s] * steps + row["answer_tokenized"]
    if separator == "eos_bos":  # back-to-back training sequences: the question starts with its own start token
        examples = examples[len(start):] + start
    without = make_prompts(RECORDS[:1], cfg, 1, tokenizer, tokens)[0]
    assert prompt == start + examples + without[len(start):]
    assert prompt.count(tokenizer.eos_token_id) == 2
    assert prompt.count(tokenizer.bos_token_id) == (3 if separator == "eos_bos" else 1) * adds_start_token


def test_filler_takes_the_examples_place():
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tokens = add_latent_tokens(tokenizer)
    cfg = TrainConfig(name="x", method="no_cot", train_path="t.json", val_path="v.json")
    filler = "The fog rolled in from the sea."
    with_examples = make_prompts(RECORDS[:2], cfg, 1, tokenizer, tokens, DEMOS, shots=4)
    with_filler = make_prompts(RECORDS[:2], cfg, 1, tokenizer, tokens, DEMOS, shots=4, filler=filler)
    without = make_prompts(RECORDS[:2], cfg, 1, tokenizer, tokens)
    for examples, filled, plain in zip(with_examples, with_filler, without):
        assert len(filled) == len(examples) and filled[-len(plain):] == plain
        text = tokenizer.decode(filled[:-len(plain)])
        assert text.startswith(filler) and text.endswith("\n\n")
        assert not any(c.isdigit() for c in text)


class Scripted(torch.nn.Module):
    """A model whose answer is fixed, so the saved positions can be checked exactly."""

    def __init__(self, inner, reply):
        super().__init__()
        self.inner, self.base_causallm, self.reply = inner, inner.base_causallm, reply

    def generate(self, input_ids, output_embedding=False, **kwargs):
        ids = torch.tensor([input_ids[0].tolist() + self.reply])
        if not output_embedding:
            return ids
        return ids, self.inner.generate(input_ids, max_new_tokens=1, output_embedding=True)[1]


@pytest.mark.parametrize("name", ["cot", "no-cot", "coconut"])
@pytest.mark.parametrize("text", ["### 7", "<<5+2=7>>\n### 7"])
def test_pre_answer_position_and_probability(runs, name, text):
    cfg, epoch, model, tokenizer, tokens = load_run(runs[name], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens)[0]
    reply = tokenizer.encode(text)
    row, states = predict_one(Scripted(model, reply + [tokenizer.eos_token_id]), prompt, "7", cfg, tokenizer, tokens,
                              CPU, max_new_tokens=20)
    assert row["correct"] and row["correct_lenient"] and row["answered"] and row["n_new_tokens"] == len(reply)

    with torch.no_grad():
        ids = torch.tensor([prompt + reply])
        hidden = model(input_ids=ids, attention_mask=torch.ones_like(ids)).hidden_states[0]
        marker = len(prompt) + reply.index(tokenizer.convert_tokens_to_ids("###"))
        logits = model.base_causallm.get_output_embeddings()(hidden).log_softmax(-1)
    assert np.allclose(states["pre_answer"][-1], hidden[marker - 1].numpy(), atol=1e-4)
    # "###" predicts " 7"
    assert row["answer_prob"] == pytest.approx(logits[marker, ids[0, marker + 1]].exp().item(), rel=1e-3)


@pytest.mark.parametrize("text, scored, continued", [
    ("### 7", "### 7", False),
    ("### 7\n", "### 7", False),
    ("### 7\n\nWhat is 2 + 2?\n### 4", "### 7", True),
    ("<<5+2=7>>\n### 7\n\nNext?\n<<1+1=2>>\n### 2", "<<5+2=7>>\n### 7", True),
    ("### 7 #### 4", "### 7", True),
    ("###\n7\n\nNext?\n### 4", "###\n7", True),
    ("#### 7\nNext?\n#### 4", "#### 7", True),
    ("##### 7\nNext?\n### 4", "##### 7", True),
])
@pytest.mark.parametrize("name", ["cot", "coconut"])
def test_only_the_first_answer_counts(runs, name, text, scored, continued):
    cfg, epoch, model, tokenizer, tokens = load_run(runs[name], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens)[0]

    def run(reply):
        ids = tokenizer.encode(reply) + [tokenizer.eos_token_id]
        return predict_one(Scripted(model, ids), prompt, "7", cfg, tokenizer, tokens, CPU, max_new_tokens=60)

    row, states = run(text)
    assert row["correct"] and row["correct_lenient"] and row["answered"]
    assert row["output"] == text and row["scored_output"].rstrip() == scored and row["continued"] == continued

    # What comes after the first answer changes nothing
    short_row, short_states = run(scored)
    assert row["answer_prob"] == pytest.approx(short_row["answer_prob"], rel=1e-3)
    assert all(np.allclose(states[k], short_states[k], atol=1e-4) for k in states)


def test_wrong_first_answer_isnt_rescued_by_a_later_one(runs):
    cfg, epoch, model, tokenizer, tokens = load_run(runs["cot"], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens)[0]
    reply = tokenizer.encode("### 4\n\nWhat is 5 + 2?\n### 7")
    row, _ = predict_one(Scripted(model, reply), prompt, "7", cfg, tokenizer, tokens, CPU, max_new_tokens=60)
    assert not row["correct"] and not row["correct_lenient"]


def test_token_limit_after_a_complete_answer_is_not_a_cut_off(runs):
    cfg, epoch, model, tokenizer, tokens = load_run(runs["cot"], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens)[0]
    for text, cut_off in (("### 7\n\nWhat is 5", False), ("<<5+2=7>>\n###", True), ("<<5+2=7>>\n<<7", True)):
        reply = tokenizer.encode(text)
        row, _ = predict_one(Scripted(model, reply), prompt, "7", cfg, tokenizer, tokens, CPU, len(reply))
        assert row["hit_token_limit"] == cut_off, text


def test_marker_without_an_answer_is_unanswered(runs):
    cfg, epoch, model, tokenizer, tokens = load_run(runs["cot"], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens)[0]
    for text in ("###", "### ", "###\n\n"):
        reply = tokenizer.encode(text) + [tokenizer.eos_token_id]
        row, _ = predict_one(Scripted(model, reply), prompt, "7", cfg, tokenizer, tokens, CPU, 20)
        assert not row["answered"] and row["answer_prob"] == 0 and not row["correct"]


def test_find_answer_ignores_short_hashes():
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    assert find_answer(tok.encode("Question #1 is 5"), tok) is None
    assert find_answer([], tok) is None
    ids = tok.encode("Box #2\n### 7")
    marker, start, end = find_answer(ids, tok)
    assert tok.decode(ids[marker:start]) == "###" and tok.decode(ids[start:end]) == " 7"


def test_task3_answered_only(tmp_path):
    """A baseline that knows nothing, except that a missing answer is wrong: above chance over all problems, at chance
    over the answered ones."""
    spec = importlib.util.spec_from_file_location("task3", REPO / "scripts" / "task3_calibration.py")
    task3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task3)

    rng = np.random.default_rng(0)
    for method in task3.METHODS:
        folder = tmp_path / "outputs" / f"gsm-{method}-easy-gpt2" / "e2h"
        folder.mkdir(parents=True)
        with open(folder / "predictions.jsonl", "w") as f:
            for i in range(1500):
                answered = bool(rng.random() < 0.7) and method != "no-cot"
                f.write(json.dumps({
                    "id": f"p{i}", "n_steps": 1 + i % 5, "answered": answered,
                    "correct": answered and bool(rng.random() < 0.5), "correct_lenient": False,
                    "answer_prob": float(rng.random()) if answered else 0.0}) + "\n")
        np.savez(folder / "hidden.npz", pre_answer=rng.normal(size=(1500, 2, 4)).astype(np.float32))
        (folder / "meta.json").write_text("{}")

    argv = ["task3", "--suite", "easy-gpt2", "--outputs", str(tmp_path / "outputs"), "--results", str(tmp_path / "results")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.argv", argv)
        task3.main()

    table = pd.read_csv(tmp_path / "results" / "easy-gpt2" / "task3_calibration.csv")
    rows = table[(table["method"] == "cot") & (table["source"] == "answer_prob") & (table["group"] == "all")]
    score = rows.set_index("problems")["auroc"]
    assert score["all"] > 0.6 and abs(score["answered"] - 0.5) < 0.05
    # both problem sets are there for every row, and a method that never answers doesn't stop the script
    assert (table["problems"] == "all").sum() == (table["problems"] == "answered").sum()
    none = table[(table["method"] == "no-cot") & (table["problems"] == "answered")]
    assert (none["n"] == 0).all() and none["auroc"].isna().all()


def test_no_marker_is_wrong_with_zero_probability(runs):
    cfg, epoch, model, tokenizer, tokens = load_run(runs["cot"], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens)[0]
    for reply in (tokenizer.encode("no idea"), []):
        row, _ = predict_one(Scripted(model, reply + [tokenizer.eos_token_id]), prompt, "7", cfg, tokenizer, tokens, CPU, 20)
        assert not row["correct"] and row["answer_prob"] == 0 and not row["answered"]


def test_too_long_prompt_is_refused(runs):
    cfg, _, model, tokenizer, tokens = load_run(runs["cot"], CPU)
    with pytest.raises(ValueError, match="over the model's"):
        predict_one(model, [1] * 250, "7", cfg, tokenizer, tokens, CPU, 20)


def test_few_shot_examples_are_nested_and_repeatable():
    one, two = few_shot_prefix(RECORDS[0], DEMOS, 1), few_shot_prefix(RECORDS[0], DEMOS, 2)
    assert two.startswith(one) and two.count("###") == 2
    assert two == few_shot_prefix(RECORDS[0], DEMOS, 2)
    assert two != few_shot_prefix(RECORDS[1], DEMOS, 2)
    assert few_shot_prefix(RECORDS[0], DEMOS, 0) == ""


def test_best_checkpoint(tmp_path):
    cfg = TrainConfig(name="run", method="coconut", train_path="a", val_path="b", c_thought=2, max_latent_stage=1,
                      num_epochs=4)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()))
    log = [(1, False, 0.9), (2, True, 0.4), (3, True, 0.5), (4, True, 0.5)]
    lines = [json.dumps({"epoch": e, "final_stage": f, "val_accuracy": a}) for e, f, a in log]
    for e in range(1, 5):
        (tmp_path / f"checkpoint_{e}").touch()

    (tmp_path / "log.jsonl").write_text("\n".join(lines[:3]) + "\n")
    with pytest.raises(RuntimeError, match="3 of 4"):
        best_checkpoint(tmp_path)
    (tmp_path / "log.jsonl").write_text("\n".join(lines) + "\n")
    assert best_checkpoint(tmp_path)[0] == 3  # not epoch 1 (not final), not epoch 4 (a later tie)


def test_coconut_starts_from_best_cot_checkpoint(runs):
    saved = yaml.safe_load((runs["coconut"] / "config.yaml").read_text())
    assert saved["load_model_path"] == str(best_checkpoint(runs["cot"])[1])
    with pytest.raises(ValueError, match="load_from_cot"):
        TrainConfig(name="x", method="coconut", train_path="a", val_path="b", load_best_from="cot")


def test_finished_coconut_run_started_again_is_left_alone(runs):
    cfg = TrainConfig(**yaml.safe_load((runs["coconut"] / "config.yaml").read_text()))
    before = (runs["coconut"] / "checkpoint_3").stat().st_mtime
    train(replace(cfg, load_model_path=None), device="cpu")
    assert (runs["coconut"] / "checkpoint_3").stat().st_mtime == before


def test_metrics():
    correct = np.array([1, 1, 0, 0])
    assert auroc([0.9, 0.8, 0.2, 0.1], correct) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], correct) == 0.0
    assert auroc([0.5] * 4, correct) == 0.5
    assert auroc([0.9, 0.3, 0.5, 0.1], correct) == 0.75
    assert np.isnan(auroc([0.5, 0.5], [1, 1]))
    assert brier([1, 0], [1, 1]) == 0.5
    assert ece([1.0, 1.0, 0.0, 0.0], correct) == 0
    assert ece([0.75] * 4, [1, 1, 1, 0]) == 0
    assert ece([0.9] * 4, correct) == pytest.approx(0.4)
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4) and high == pytest.approx(0.7634, abs=1e-4)


def test_probe_finds_signal_and_only_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 40))
    y = (rng.random(600) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(int)
    new_x = rng.normal(size=(2000, 40))
    new_y = (rng.random(2000) < 1 / (1 + np.exp(-2 * new_x[:, 0]))).astype(int)
    p = fit_probe(x, y).confidence(new_x)
    assert auroc(p, new_y) > 0.8 and ece(p, new_y) < 0.1

    # With more features than problems and random labels, only leakage could give an AUROC away from 0.5
    noise, labels = rng.normal(size=(300, 400)), rng.integers(0, 2, 300)
    assert abs(auroc(cross_val_confidence(noise, labels), labels) - 0.5) < 0.12


def test_probe_ignores_constant_features():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 5)), rng.integers(0, 2, 200)
    x[:, 3] = 7.0
    probe = fit_probe(x, y)
    changed = x.copy()
    changed[:, 3] += 0.01
    assert np.allclose(probe.confidence(x), probe.confidence(changed), atol=1e-3)


@pytest.mark.parametrize("solution, expected", [
    (r"so $\boxed{12}$.", "12"),
    (r"\boxed{1} then \boxed{-3.5}", "-3.5"),
    (r"\boxed{1,\!000}", "1000"),
    (r"\boxed{\$4,\!000}", "4000"),
    (r"\boxed{58,500}", "58500"),
    (r"\boxed{\frac{1}{2}}", None),
    (r"\boxed{12,9}", None),
    (r"\boxed{x^2}", None),
    (r"\boxed{\text{Evelyn}}", None),
    (r"\boxed{5", None),
    ("no box", None),
])
def test_boxed_number(solution, expected):
    assert boxed_number(solution) == expected


def test_hold_out():
    spec = importlib.util.spec_from_file_location("prepare_data", REPO / "scripts" / "prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    examples = [{"id": i, "question": f"q{i % 15}", "steps": ["s"] if i else []} for i in range(20)]  # 5 repeats
    rest, held_out = module.hold_out(examples, 6, seed=0)
    assert len(held_out) == 6 and all(ex["steps"] for ex in held_out)
    assert not {ex["question"] for ex in rest} & {ex["question"] for ex in held_out}
    assert module.hold_out(examples, 6, seed=0)[1] == held_out


def test_shipped_configs():
    """Every config loads; each suite's COCONUT starts from its own CoT run and its data files match the suite."""
    for suite in ("easy-gpt2", "full-gpt2", "pilot-gpt2"):
        cfgs = {p.stem: TrainConfig.from_yaml(p) for p in (REPO / "configs" / suite).glob("*.yaml")}
        assert set(cfgs) == {"gsm-cot", "gsm-no-cot", "gsm-coconut"}
        for stem, cfg in cfgs.items():
            assert cfg.name == f"{stem}-{suite}"
            assert cfg.train_path.endswith("train.json" if suite == "easy-gpt2" else "train_full.json")
        coconut = cfgs["gsm-coconut"]
        assert coconut.load_best_from == f"gsm-cot-{suite}"
        assert coconut.c_thought == 2 and coconut.max_latent_stage == 3 and not coconut.save_only_improve
        # validation answers start at the first final-stage epoch, where checkpoints are chosen
        first = next(e for e in range(coconut.num_epochs) if coconut.is_final_stage(coconut.stage(e)))
        assert coconut.val_gen_from_epoch == first + 1

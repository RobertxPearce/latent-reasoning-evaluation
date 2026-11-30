"""Tests for the three tasks' code: predictions and hidden states, probes, calibration metrics, checkpoint choice, MATH
answers, held-out problems. On a tiny GPT-2 on the CPU; needs the GPT-2 tokenizer, as test_training.py."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from lre.data import boxed_number
from lre.evaluation import cross_val_confidence, few_shot_prefix, fit_probe, load_run, make_prompts, predict_one
from lre.metrics import auroc, brier, ece, wilson_interval
from lre.training.config import TrainConfig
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
    if not row["has_marker"]:
        new = tokenizer.encode(row["output"])
        assert row["n_prompt_tokens"] == len(prompt) and len(new) <= 6
    with torch.no_grad():
        ids = torch.tensor([prompt])
        hidden = model(input_ids=ids, attention_mask=torch.ones_like(ids)).hidden_states[0]
    if name == "coconut":
        assert np.allclose(states["last_thought"][-1], hidden[len(prompt) - 2].numpy(), atol=1e-4)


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
    assert row["correct"] and row["correct_lenient"] and row["has_marker"] and row["n_new_tokens"] == len(reply)

    with torch.no_grad():
        ids = torch.tensor([prompt + reply])
        hidden = model(input_ids=ids, attention_mask=torch.ones_like(ids)).hidden_states[0]
        marker = len(prompt) + reply.index(tokenizer.convert_tokens_to_ids("###"))
        logits = model.base_causallm.get_output_embeddings()(hidden).log_softmax(-1)
    assert np.allclose(states["pre_answer"][-1], hidden[marker - 1].numpy(), atol=1e-4)
    # "###" predicts " 7"
    assert row["answer_prob"] == pytest.approx(logits[marker, ids[0, marker + 1]].exp().item(), rel=1e-3)


def test_no_marker_is_wrong_with_zero_probability(runs):
    cfg, epoch, model, tokenizer, tokens = load_run(runs["cot"], CPU)
    prompt = make_prompts(RECORDS[:1], cfg, epoch, tokenizer, tokens)[0]
    for reply in (tokenizer.encode("no idea"), []):
        row, _ = predict_one(Scripted(model, reply + [tokenizer.eos_token_id]), prompt, "7", cfg, tokenizer, tokens, CPU, 20)
        assert not row["correct"] and row["answer_prob"] == 0 and not row["has_marker"]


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
    for suite in ("easy", "full", "pilot"):
        cfgs = {p.stem: TrainConfig.from_yaml(p) for p in (REPO / "configs" / suite).glob("*.yaml")}
        assert set(cfgs) == {"gsm-cot", "gsm-no-cot", "gsm-coconut"}
        for stem, cfg in cfgs.items():
            assert cfg.name == f"{stem}-{suite}"
            assert cfg.train_path.endswith("train.json" if suite == "easy" else "train_full.json")
        coconut = cfgs["gsm-coconut"]
        assert coconut.load_best_from == f"gsm-cot-{suite}"
        assert coconut.c_thought == 2 and coconut.max_latent_stage == 3 and not coconut.save_only_improve
        # validation answers start at the first final-stage epoch, where checkpoints are chosen
        first = next(e for e in range(coconut.num_epochs) if coconut.is_final_stage(coconut.stage(e)))
        assert coconut.val_gen_from_epoch == first + 1

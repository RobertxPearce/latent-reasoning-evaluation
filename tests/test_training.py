"""Tests for PlainLM, Coconut, the training config and the training loop, on a tiny GPT-2 on the CPU.

Needs the GPT-2 tokenizer (downloaded from Hugging Face on first use); the model is a tiny random one made here.
"""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from lre.models import Coconut, PlainLM, lm_loss, thought_positions
from lre.training.config import TrainConfig
from lre.training.data import Collator, add_latent_tokens, build_prompts, build_stage, tokenize_records
from lre.training.loop import RESUME_FILE, load_weights, read_log, train

JOHNS_DIR = Path(__file__).resolve().parents[2] / "johns_coconut_implementation"

RECORDS = [
    {
        "question": f"Sam has {a} apples and buys {b} more. How many apples does Sam have?",
        "steps": [f"<<{a}+{b}={a + b}>>"] + ([f"<<{a + b}*2={2 * (a + b)}>>"] if a % 2 else []),
        "answer": str(a + b),
    }
    for a, b in zip(range(1, 25), range(30, 54))
]


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    add_latent_tokens(tok)
    return tok


def tiny_gpt2(vocab_size: int) -> GPT2LMHeadModel:
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=vocab_size, n_positions=128, n_embd=32, n_layer=2, n_head=2))


def a_batch(tokenizer):
    ids = add_latent_tokens(tokenizer)
    rows = build_stage(tokenize_records(RECORDS[:4], tokenizer), 0, ids, c_thought=0, max_latent_stage=0,
                       special_markers=False)
    return Collator(tokenizer, latent_id=ids.latent_id)([rows[i] for i in range(len(rows))])


# ---------------------------------------------------------------------------------------------------------------
# PlainLM


def test_lm_loss_matches_hugging_face(tokenizer):
    model = tiny_gpt2(len(tokenizer)).eval()
    batch = a_batch(tokenizer)
    ours = PlainLM(model)(**{k: v for k, v in batch.items() if k != "idx"}).loss
    # Hugging Face's own loss computes logits everywhere, shifts, and ignores -100
    theirs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   position_ids=batch["position_ids"], labels=batch["labels"]).loss
    assert torch.allclose(ours, theirs, atol=1e-6)


def test_plain_lm_matches_johns(tokenizer):
    if not (JOHNS_DIR / "coconut.py").exists():
        pytest.skip(f"John's code not found at {JOHNS_DIR}")
    spec = importlib.util.spec_from_file_location("johns_coconut", JOHNS_DIR / "coconut.py")
    johns = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(johns)

    batch = {k: v for k, v in a_batch(tokenizer).items() if k != "idx"}
    outputs = []
    for wrapper in (PlainLM, johns.PlainLM):
        model = wrapper(tiny_gpt2(len(tokenizer))).eval()
        out = model(**batch)
        out.loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        outputs.append((out, grads))

    (ours, our_grads), (theirs, their_grads) = outputs
    assert torch.equal(ours.loss, theirs.loss)
    assert torch.equal(ours.logits, theirs.logits)
    assert torch.equal(ours.hidden_states, theirs.hidden_states)
    assert all(torch.equal(a, b) for a, b in zip(our_grads, their_grads))


def test_lm_loss_only_where_labelled(tokenizer):
    model = tiny_gpt2(len(tokenizer)).eval()
    hidden = torch.randn(1, 5, 32)
    labels = torch.tensor([[-100, -100, 7, 8, -100]])
    # positions 1 and 2 predict tokens 7 and 8
    logits = model.lm_head(hidden[0, [1, 2]])
    expected = torch.nn.functional.cross_entropy(logits, torch.tensor([7, 8]))
    assert torch.allclose(lm_loss(model, hidden, labels), expected)


# ---------------------------------------------------------------------------------------------------------------
# Config


def write_yaml(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_config_from_yaml(tmp_path):
    cfg = TrainConfig.from_yaml(write_yaml(tmp_path / "c.yaml", "name: x\nmethod: cot\ntrain_path: a\nval_path: b\n"
                                                                   "load_model_path: None\n"))
    assert cfg.load_model_path is None
    assert cfg.stage(10) == 0 and cfg.is_final_stage(0)


def test_config_rejects_typos(tmp_path):
    with pytest.raises(ValueError, match="unknown settings"):
        TrainConfig.from_yaml(write_yaml(tmp_path / "c.yaml", "name: x\nmethod: cot\ntrain_path: a\nval_path: b\n"
                                                                 "learning_rate: 0.1\n"))
    with pytest.raises(ValueError, match="method"):
        TrainConfig(name="x", method="coconutt", train_path="a", val_path="b")


def test_config_stages():
    cfg = TrainConfig(name="x", method="coconut", train_path="a", val_path="b", c_thought=2, epochs_per_stage=3,
                      max_latent_stage=3)
    assert [cfg.stage(e) for e in range(13)] == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3 + [4]
    assert [cfg.is_final_stage(s) for s in range(5)] == [False, False, False, False, True]


def test_config_check_same_run():
    cfg = TrainConfig(name="x", method="cot", train_path="a", val_path="b")
    cfg.check_same_run(replace(cfg, num_epochs=50).to_dict())  # allowed to change
    with pytest.raises(ValueError, match="lr"):
        cfg.check_same_run(replace(cfg, lr=0.5).to_dict())


# ---------------------------------------------------------------------------------------------------------------
# Training loop


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """A tiny random GPT-2 with the real GPT-2 tokenizer, saved like a Hugging Face model."""
    path = tmp_path_factory.mktemp("tiny-gpt2")
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tiny_gpt2(len(tok)).save_pretrained(path)
    tok.save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def data_files(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    (path / "train.json").write_text(json.dumps(RECORDS[:20]))
    (path / "valid.json").write_text(json.dumps(RECORDS[20:]))
    return path


def tiny_config(tmp_path, tiny_model_dir, data_files, **changes) -> TrainConfig:
    settings = dict(
        name="tiny", method="cot", model_id=str(tiny_model_dir), save_path=str(tmp_path),
        train_path=str(data_files / "train.json"), val_path=str(data_files / "valid.json"),
        num_epochs=2, batch_size_training=4, gradient_accumulation_steps=2, lr=1e-3, precision="fp32",
        max_new_tokens=8, num_workers=0, log_every=0,
    )
    settings.update(changes)
    return TrainConfig(**settings)


@pytest.mark.parametrize("method", ["cot", "no_cot"])
def test_train_writes_run_folder(tmp_path, tiny_model_dir, data_files, method):
    cfg = tiny_config(tmp_path, tiny_model_dir, data_files, method=method, save_only_improve=False)
    run_dir = train(cfg, device="cpu")

    log = read_log(run_dir)
    assert sorted(log) == [1, 2]
    assert all(r["val_accuracy"] is not None and r["final_stage"] for r in log.values())
    for name in ["config.yaml", RESUME_FILE, "checkpoint_1", "checkpoint_2", "val_outputs_epoch2.json"]:
        assert (run_dir / name).exists(), name

    outputs = json.loads((run_dir / "val_outputs_epoch2.json").read_text())
    assert len(outputs) == 4 and {"output", "extracted", "correct", "correct_lenient"} <= outputs[0].keys()
    if method == "no_cot":
        assert "<<" not in outputs[0]["prompt"]


def test_restart_gives_same_result(tmp_path, tiny_model_dir, data_files):
    """Stopping after epoch 1 and starting again ends with the same weights as never stopping."""
    straight = train(tiny_config(tmp_path / "a", tiny_model_dir, data_files), device="cpu")

    restarted_cfg = tiny_config(tmp_path / "b", tiny_model_dir, data_files)
    train(replace(restarted_cfg, num_epochs=1), device="cpu")
    restarted = train(restarted_cfg, device="cpu")

    a = torch.load(straight / RESUME_FILE, weights_only=False)
    b = torch.load(restarted / RESUME_FILE, weights_only=False)
    assert a["epoch"] == b["epoch"] == 2
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert read_log(straight)[2]["val_loss"] == read_log(restarted)[2]["val_loss"]


def test_restart_with_other_settings_is_refused(tmp_path, tiny_model_dir, data_files):
    cfg = tiny_config(tmp_path, tiny_model_dir, data_files, num_epochs=1)
    train(cfg, device="cpu")
    with pytest.raises(ValueError, match="different settings"):
        train(replace(cfg, lr=0.5), device="cpu")


def test_load_weights(tmp_path, tokenizer):
    model = PlainLM(tiny_gpt2(len(tokenizer)))
    other = PlainLM(tiny_gpt2(len(tokenizer)))
    with torch.no_grad():
        for p in other.parameters():
            p.add_(1.0)

    # John's format (keys start with "base_causallm.") and bare Hugging Face keys both load
    torch.save(other.state_dict(), tmp_path / "wrapped")
    torch.save(other.base_causallm.state_dict(), tmp_path / "bare")
    for name in ("wrapped", "bare"):
        load_weights(model, tmp_path / name)
        assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), other.state_dict().values()))

    torch.save({"base_causallm.transformer.wte.weight": torch.zeros(3)}, tmp_path / "partial")
    with pytest.raises((ValueError, RuntimeError)):
        load_weights(model, tmp_path / "partial")


# ---------------------------------------------------------------------------------------------------------------
# Review fixes (2026-11-23)


def test_config_rejects_wrong_types(tmp_path):
    base = "name: x\nmethod: cot\ntrain_path: a\nval_path: b\n"
    # YAML reads 1e-4 as text
    with pytest.raises(ValueError, match="lr must be float"):
        TrainConfig.from_yaml(write_yaml(tmp_path / "c.yaml", base + "lr: 1e-4\n"))
    # a quoted "false" is text, which Python would treat as true
    with pytest.raises(ValueError, match="save_only_improve must be bool"):
        TrainConfig.from_yaml(write_yaml(tmp_path / "c.yaml", base + 'save_only_improve: "false"\n'))
    # true/false aren't numbers
    with pytest.raises(ValueError, match="num_epochs must be int"):
        TrainConfig.from_yaml(write_yaml(tmp_path / "c.yaml", base + "num_epochs: true\n"))
    # a whole number is fine where a decimal is expected
    cfg = TrainConfig.from_yaml(write_yaml(tmp_path / "c.yaml", base + "lr: 1\nmax_train_examples: 5\n"))
    assert cfg.lr == 1.0 and type(cfg.lr) is float and cfg.max_train_examples == 5


def test_new_run_in_another_runs_folder_is_refused(tmp_path, tiny_model_dir, data_files):
    cfg = tiny_config(tmp_path, tiny_model_dir, data_files, num_epochs=1)

    # results from something else, with no config.yaml
    cfg.run_dir.mkdir(parents=True)
    (cfg.run_dir / "log.jsonl").write_text('{"epoch": 1}\n')
    with pytest.raises(FileExistsError):
        train(cfg, device="cpu")

    # results from a run with other settings, with no resume state
    (cfg.run_dir / "config.yaml").write_text(json.dumps(replace(cfg, lr=0.5).to_dict()))
    with pytest.raises(ValueError, match="different settings"):
        train(cfg, device="cpu")


def test_restart_during_first_epoch_is_allowed(tmp_path, tiny_model_dir, data_files):
    """A job stopped after saving checkpoint_1 but before the resume state: the same run starts over."""
    cfg = tiny_config(tmp_path, tiny_model_dir, data_files, num_epochs=1, save_only_improve=False)
    train(cfg, device="cpu")
    (cfg.run_dir / RESUME_FILE).unlink()
    (cfg.run_dir / "log.jsonl").unlink()

    train(cfg, device="cpu")
    assert sorted(read_log(cfg.run_dir)) == [1]


# ---------------------------------------------------------------------------------------------------------------
# Coconut


def johns_module():
    if not (JOHNS_DIR / "coconut.py").exists():
        pytest.skip(f"John's code not found at {JOHNS_DIR}")
    spec = importlib.util.spec_from_file_location("johns_coconut", JOHNS_DIR / "coconut.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def coconut(tokenizer, wrapper=Coconut) -> torch.nn.Module:
    ids = add_latent_tokens(tokenizer)
    model = wrapper(tiny_gpt2(len(tokenizer)), ids.latent_id, ids.start_id, ids.end_id, tokenizer.eos_token_id)
    model.eval()  # John's eval() returns None, so not chained
    return model


def a_coconut_batch(tokenizer, stage=4, pad_latent_to_max=False, n=6):
    """At stage 4 (above max_latent_stage 3) without pad_latent_to_max, 1-step problems get 2 thoughts and 2-step
    problems 4."""
    ids = add_latent_tokens(tokenizer)
    rows = build_stage(tokenize_records(RECORDS[:n], tokenizer), stage, ids, c_thought=2, max_latent_stage=3,
                       pad_latent_to_max=pad_latent_to_max)
    batch = Collator(tokenizer, latent_id=ids.latent_id)([rows[i] for i in range(len(rows))])
    return {k: v for k, v in batch.items() if k != "idx"}


def coconut_prompts(tokenizer, stage=3):
    ids = add_latent_tokens(tokenizer)
    prompts = build_prompts(tokenize_records(RECORDS[:4], tokenizer), stage, ids, c_thought=2, max_latent_stage=3)
    return [torch.tensor([prompts[i]["input_ids"]]) for i in range(len(prompts))]


@pytest.mark.parametrize("stage, pad_latent_to_max, counts", [(2, True, {4}), (4, True, {6}), (4, False, {2, 4})])
def test_coconut_matches_johns(tokenizer, stage, pad_latent_to_max, counts):
    """Same loss, logits, hidden states, thought vectors and gradients as John's Coconut, whose forward pass and
    gradients were checked against the official code."""
    johns = johns_module()
    batch = a_coconut_batch(tokenizer, stage, pad_latent_to_max)
    latent_id = add_latent_tokens(tokenizer).latent_id
    assert {len(p) for p in thought_positions(batch["input_ids"], latent_id)} == counts

    outputs = []
    for wrapper in (Coconut, johns.Coconut):
        model = coconut(tokenizer, wrapper)
        out = model(**batch)
        out.loss.backward()
        outputs.append((out, [p.grad.clone() for p in model.parameters()]))

    (ours, our_grads), (theirs, their_grads) = outputs
    for field in ("loss", "logits", "hidden_states", "inputs_embeds"):
        assert torch.equal(getattr(ours, field), getattr(theirs, field)), field
    assert len(our_grads) == len(their_grads)
    assert all(torch.equal(a, b) for a, b in zip(our_grads, their_grads))


def test_coconut_generate_matches_johns(tokenizer):
    johns = johns_module()
    ours, theirs = coconut(tokenizer), coconut(tokenizer, johns.Coconut)
    with torch.no_grad():
        for input_ids in coconut_prompts(tokenizer):
            mask = torch.ones_like(input_ids)
            a, a_embeds = ours.generate(input_ids, mask, max_new_tokens=10, output_embedding=True)
            b, b_embeds = theirs.generate(input_ids, mask, max_new_tokens=10, output_embedding=True)
            assert torch.equal(a, b) and torch.equal(a_embeds, b_embeds)


def test_coconut_feeds_back_hidden_states(tokenizer):
    """Without John's code: each thought's input vector is the hidden state of the position before it, and one
    plain pass over the filled-in vectors gives the same hidden states as the pass-by-pass computation."""
    model = coconut(tokenizer)
    batch = a_coconut_batch(tokenizer)
    with torch.no_grad():
        out = model(**batch)
        for row, positions in enumerate(thought_positions(batch["input_ids"], model.latent_token_id)):
            for pos in positions:
                assert torch.allclose(out.inputs_embeds[row, pos], out.hidden_states[row, pos - 1], atol=1e-6)

        one_pass = model.base_causallm.base_model(inputs_embeds=out.inputs_embeds,
                                                  attention_mask=batch["attention_mask"],
                                                  position_ids=batch["position_ids"]).last_hidden_state
    real = batch["attention_mask"].bool()  # padding positions may differ
    assert torch.allclose(one_pass[real], out.hidden_states[real], atol=1e-5)


def test_coconut_generate_is_greedy(tokenizer):
    """Without John's code: each new token is the argmax of a full forward pass over the prompt and the tokens so
    far (the official code's slow way, which recomputes the thoughts every time)."""
    model = coconut(tokenizer)
    with torch.no_grad():
        for input_ids in coconut_prompts(tokenizer):
            output = model.generate(input_ids, None, max_new_tokens=6)
            n_prompt = input_ids.shape[1]
            for t in range(n_prompt, output.shape[1]):
                prefix = output[:, :t]
                logits = model(prefix, torch.ones_like(prefix)).logits
                assert logits[0, -1].argmax().item() == output[0, t].item()


def test_coconut_without_thoughts_equals_plain_lm(tokenizer):
    batch = {k: v for k, v in a_batch(tokenizer).items() if k != "idx"}
    plain = PlainLM(tiny_gpt2(len(tokenizer))).eval()
    model = coconut(tokenizer)
    assert torch.allclose(model(**batch).loss, plain(**batch).loss, atol=1e-6)


def test_thought_positions_checks_layout():
    latent = 9
    assert thought_positions(torch.tensor([[1, 9, 9, 2], [1, 9, 2, 0]]), latent) == [[1, 2], [1]]
    assert thought_positions(torch.tensor([[1, 2, 3]]), latent) == [[]]
    # Several blocks, and blocks in different columns, are allowed (examples written with thoughts)
    assert thought_positions(torch.tensor([[1, 9, 2, 9]]), latent) == [[1, 3]]
    assert thought_positions(torch.tensor([[1, 9, 9, 2], [1, 2, 9, 9]]), latent) == [[1, 2], [2, 3]]
    with pytest.raises(ValueError, match="starts with a thought"):
        thought_positions(torch.tensor([[9, 1, 2]]), latent)


def test_coconut_loads_cot_checkpoint(tmp_path, tokenizer):
    """A CoT checkpoint (PlainLM keys) loads into Coconut; Coconut's own checkpoint has John's keys."""
    plain = PlainLM(tiny_gpt2(len(tokenizer)))
    with torch.no_grad():
        for p in plain.parameters():
            p.add_(1.0)
    torch.save(plain.state_dict(), tmp_path / "cot")

    model = coconut(tokenizer)
    load_weights(model, tmp_path / "cot")
    assert torch.equal(model.embedding.weight, plain.base_causallm.get_input_embeddings().weight)
    assert set(model.state_dict()) == set(plain.state_dict()) | {"embedding.weight"}


def test_train_coconut(tmp_path, tiny_model_dir, data_files):
    cfg = tiny_config(tmp_path, tiny_model_dir, data_files, method="coconut", c_thought=2, max_latent_stage=1,
                      epochs_per_stage=1, num_epochs=3, reset_optimizer=True, save_only_improve=False)
    run_dir = train(cfg, device="cpu")

    log = read_log(run_dir)
    assert [log[e]["stage"] for e in (1, 2, 3)] == [0, 1, 2]
    assert [log[e]["final_stage"] for e in (1, 2, 3)] == [False, False, True]
    assert [log[e]["n_thoughts"] for e in (1, 2, 3)] == [0, 2, 2]
    outputs = json.loads((run_dir / "val_outputs_epoch3.json").read_text())
    assert "<|start-latent|><|latent|><|latent|><|end-latent|>" in outputs[0]["prompt"]

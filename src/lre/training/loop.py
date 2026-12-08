# Based on COCONUT's run.py (Copyright (c) Meta Platforms, Inc. and affiliates, MIT License), as changed in
# John's version (Code/johns_coconut_implementation/run.py). The differences are listed in
# docs/implementation_differences.md.
"""
Train one run on one GPU (or the CPU, for quick tests): `train(config)`. Run it with scripts/train.py.

Each epoch: build the stage's sequences, train, compute the validation loss, and (from `val_gen_from_epoch` on)
generate answers to the validation questions and score them. Everything goes into the run folder,
<save_path>/<name>/:

    config.yaml               the settings, checked again on a restart
    log.jsonl                 one line per epoch: stage, losses, validation accuracy, ... (`read_log` reads it)
    checkpoint_<epoch>        model weights, the same format as John's (keys start with "base_causallm.")
    val_outputs_epoch<N>.json every generated validation answer
    resume_state.pt           the latest epoch's weights, optimizer state and random state, for restarts

A run started again with the same name continues after its last finished epoch, with the same optimizer state, random
state and batch order. On the CPU it ends with exactly the weights of a run that was never stopped (tested). On a GPU
some operations aren't bit-for-bit repeatable, so two runs, stopped or not, can differ by rounding noise.

Starting a run in a folder that holds a different run's results (other settings, or no config.yaml) is refused.
"""

import json
import math
import os
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

from lre.metrics import extract_answer, extract_answer_strict, is_correct, is_correct_strict
from lre.models import Coconut, PlainLM
from lre.training.config import TrainConfig
from lre.training.data import (
    Collator,
    LatentTokens,
    WithExamples,
    add_latent_tokens,
    build_prompts,
    build_stage,
    stage_example_text,
    tokenize_records,
)

RESUME_FILE = "resume_state.pt"
LOG_FILE = "log.jsonl"


def set_seed(seed: int) -> None:
    """Seed every random number generator, as John's utils.py does."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def autocast(cfg: TrainConfig, device: torch.device):
    """bfloat16 autocast with `precision: bf16`; does nothing with fp32."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.precision == "bf16")


# ---------------------------------------------------------------------------------------------------------------
# Model


def init_latent_embeddings(base: torch.nn.Module, tokenizer, tokens: LatentTokens) -> None:
    """Start the three thought tokens' embeddings (and output-layer rows) as copies of "<<", as COCONUT does."""
    source = tokenizer.convert_tokens_to_ids("<<")
    embeddings = base.get_input_embeddings().weight.data
    head = base.get_output_embeddings().weight.data
    for token_id in (tokens.latent_id, tokens.start_id, tokens.end_id):
        embeddings[token_id] = embeddings[source]
        head[token_id] = head[source]  # the same matrix in GPT-2; needed where they're separate


def load_weights(model: torch.nn.Module, path: str | Path) -> None:
    """Load a checkpoint saved by this loop or by John's run.py into `model`.

    Accepts keys with or without the "base_causallm." prefix. Raises if any of the base model's weights are
    missing or the file holds weights the model doesn't have.
    """
    saved = torch.load(path, map_location="cpu")
    target = model if any(k.startswith("base_causallm.") for k in saved) else model.base_causallm
    result = target.load_state_dict(saved, strict=False)

    missing = [k for k in result.missing_keys if target is model.base_causallm or k.startswith("base_causallm.")]
    if missing or result.unexpected_keys:
        raise ValueError(f"{path} doesn't match the model: missing {missing}, unexpected {result.unexpected_keys}")


def build_model(cfg: TrainConfig, tokenizer, tokens: LatentTokens) -> torch.nn.Module:
    """The base model with room for the thought tokens, wrapped for `cfg.method`, with `load_model_path` loaded.

    Same order as John's run.py: load the base model, grow the embedding table (every method, so all checkpoints
    have the same shape), wrap, load the checkpoint, then (COCONUT only) initialize the thought tokens unless the
    checkpoint already trained them.
    """
    base = AutoModelForCausalLM.from_pretrained(cfg.model_id)
    if len(tokenizer) > base.get_input_embeddings().weight.shape[0]:
        base.resize_token_embeddings(len(tokenizer))

    if cfg.method == "coconut":
        model = Coconut(base, tokens.latent_id, tokens.start_id, tokens.end_id, tokenizer.eos_token_id)
    else:
        model = PlainLM(base)

    if cfg.load_model_path is not None:
        load_weights(model, cfg.load_model_path)

    if cfg.method == "coconut" and (cfg.load_model_path is None or cfg.load_from_cot):
        init_latent_embeddings(base, tokenizer, tokens)

    return model


def to_save_dtype(state: dict, cfg: TrainConfig) -> dict:
    if cfg.save_dtype == "bfloat16":
        return {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state.items()}
    return state


def save_atomic(obj, path: Path) -> None:
    """Save to a temporary file, then rename: a job killed mid-save never leaves a broken file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------
# Data


def load_records(path: str | Path, limit: int | None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/prepare_data.py, and run training from the repo root")
    with open(path) as f:
        records = json.load(f)
    return records[:limit] if limit is not None else records


def stage_settings(cfg: TrainConfig) -> dict:
    """The `build_stage` settings for `cfg.method`."""
    return dict(
        c_thought=cfg.c_thought,
        max_latent_stage=cfg.max_latent_stage,
        pad_latent_to_max=cfg.pad_latent_to_max,
        no_cot=cfg.method == "no_cot",
        special_markers=cfg.method == "coconut",
    )


def prompt_settings(cfg: TrainConfig) -> dict:
    settings = stage_settings(cfg)
    del settings["no_cot"]
    return settings


def example_writer(cfg: TrainConfig, stage: int):
    """How an in-context example is written for `cfg`'s model at `stage` (lre.training.data.stage_example_text)."""
    def render(record: dict) -> str:
        return stage_example_text(record, stage, **stage_settings(cfg), thoughts=cfg.context_thoughts)
    return render


def with_examples(rows, cfg: TrainConfig, stage: int, pool: list[dict], tokenizer, key, pool_is_rows: bool):
    """`rows` with the in-context examples of `cfg` (context_* settings), or `rows` itself without them."""
    if not cfg.context_max_shots:
        return rows
    return WithExamples(rows, pool, tokenizer, example_writer(cfg, stage), max_shots=cfg.context_max_shots,
                        none_prob=cfg.context_none_prob, seed=cfg.seed, key=key, pool_is_rows=pool_is_rows)


def learning_rate(cfg: TrainConfig, step: int, total_steps: int) -> float:
    """The learning rate of optimizer step `step` (counting from 0) of `total_steps`: a linear warm-up over the first
    warmup_ratio of the steps, then constant or a cosine down to 0. With the defaults, always `lr`."""
    warmup = math.ceil(cfg.warmup_ratio * total_steps)
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    if cfg.lr_schedule == "constant":
        return cfg.lr
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def shuffle_generator(cfg: TrainConfig, epoch: int) -> torch.Generator:
    """The order of an epoch's batches depends only on (seed, epoch), so a restarted run sees the same order."""
    return torch.Generator().manual_seed(cfg.seed * 100_000 + epoch)


# ---------------------------------------------------------------------------------------------------------------
# One epoch


def optimizer_steps(n_batches: int, cfg: TrainConfig) -> int:
    """Optimizer steps in an epoch of `n_batches` batches (`train_one_epoch` also steps after the last batch)."""
    return math.ceil(n_batches / cfg.gradient_accumulation_steps)


def train_one_epoch(model, loader, optimizer, cfg: TrainConfig, device, epoch: int, first_step: int = 0,
                    total_steps: int = 1) -> float:
    """Train for one pass over `loader`; return the mean batch loss.

    As in John's run.py: each batch's loss is divided by gradient_accumulation_steps, and the optimizer steps
    every gradient_accumulation_steps batches and after the last batch. Before each step the learning rate is set
    by `learning_rate` (the run's `first_step`-th step is this epoch's first) and, with max_grad_norm, the gradient
    is clipped.
    """
    model.train()
    n_batches = len(loader)
    total = 0.0
    start = time.time()
    opt_step = first_step

    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items() if k != "idx"}
        with autocast(cfg, device):
            outputs = model(**batch)

        (outputs.loss / cfg.gradient_accumulation_steps).backward()
        if (step + 1) % cfg.gradient_accumulation_steps == 0 or step == n_batches - 1:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(cfg, opt_step, total_steps)
            if cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            opt_step += 1

        total += outputs.loss.item()
        if cfg.log_every and (step + 1) % cfg.log_every == 0:
            print(
                f"[epoch {epoch + 1}] batch {step + 1}/{n_batches}  loss {total / (step + 1):.4f}  "
                f"{time.time() - start:.0f}s",
                flush=True,
            )

    return total / n_batches


@torch.no_grad()
def validation_loss(model, loader, cfg: TrainConfig, device) -> float:
    """Mean batch loss on the validation set, as in John's run.py."""
    model.eval()
    total = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "idx"}
        with autocast(cfg, device):
            total += model(**batch).loss.item()
    return total / len(loader)


@torch.no_grad()
def generate_answers(model, prompts, records: list[dict], tokenizer, collator, cfg: TrainConfig, device) -> list[dict]:
    """Greedy answers to every prompt, one at a time (as John's run.py), scored with both rules in lre.metrics.

    The strict rule (COCONUT's exact match) is the one John's numbers use; the lenient one compares numbers.
    """
    model.eval()
    loader = DataLoader(prompts, batch_size=1, shuffle=False, collate_fn=collator)
    results = []

    for batch in loader:
        idx = batch["idx"][0].item()
        input_ids = batch["input_ids"].to(device)
        with autocast(cfg, device):
            output = model.generate(
                input_ids=input_ids,
                attention_mask=batch["attention_mask"].to(device),
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_ids = output[0][input_ids.shape[1]:].tolist()
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        gold = records[idx]["answer"]
        strict = extract_answer_strict(text)
        lenient = extract_answer(text)
        results.append({
            "idx": idx,
            "prompt": tokenizer.decode(input_ids[0]),
            "output": text,
            "new_token_ids": new_ids,
            "answer": gold,
            "extracted": strict,
            "correct": is_correct_strict(strict, gold),
            "extracted_lenient": lenient,
            "correct_lenient": is_correct(lenient, gold),
        })

    return results


# ---------------------------------------------------------------------------------------------------------------
# The run


def read_log(run_dir: str | Path) -> dict[int, dict]:
    """The run's log as {epoch: record}. If an epoch appears twice (a job stopped after logging it but before
    saving the resume state, then ran it again), the later line wins."""
    path = Path(run_dir) / LOG_FILE
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["epoch"]: r for r in records}


def best_checkpoint(run_dir: str | Path) -> tuple[int, Path]:
    """A finished run's best epoch (counting from 1) and its checkpoint: the highest strict validation accuracy among
    the final-stage epochs, ties to the earlier epoch (the rule of John's evaluate.py)."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"no run in {run_dir}: train it first")
    num_epochs = yaml.safe_load(config_path.read_text())["num_epochs"]
    log = read_log(run_dir)
    if max(log, default=0) < num_epochs:
        raise RuntimeError(f"{run_dir} has finished {max(log, default=0)} of {num_epochs} epochs: let it finish first")

    candidates = {e: r["val_accuracy"] for e, r in log.items() if r["final_stage"] and r["val_accuracy"] is not None}
    if not candidates:
        raise RuntimeError(f"{run_dir} has no validation accuracy for any final-stage epoch")
    epoch = max(sorted(candidates), key=lambda e: candidates[e])  # max keeps the first of ties
    path = run_dir / f"checkpoint_{epoch}"
    if not path.exists():
        raise FileNotFoundError(f"{path} (the best epoch, validation accuracy {candidates[epoch]}) was not saved")
    return epoch, path


def train(cfg: TrainConfig, device: torch.device | str = "auto") -> Path:
    """Train the run `cfg` describes, continuing it if its folder already has a resume state. Returns the run
    folder."""
    device = pick_device(device) if isinstance(device, str) else device
    if cfg.load_best_from:
        epoch, path = best_checkpoint(Path(cfg.save_path) / cfg.load_best_from)
        print(f"Starting from {cfg.load_best_from}'s best epoch, {epoch}", flush=True)
        cfg = replace(cfg, load_model_path=str(path))
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.yaml"
    resume_path = run_dir / RESUME_FILE
    # A folder with results in it must hold this same run (a restart); never mix two runs' logs and checkpoints.
    # Results without a resume state are fine for the same run: a job stopped during its first epoch.
    if resume_path.exists() or any(
        p.name == LOG_FILE or (p.name.startswith("checkpoint_") and not p.name.endswith(".tmp"))
        for p in run_dir.iterdir()
    ):
        if not config_path.exists():
            raise FileExistsError(
                f"{run_dir} holds results without a config.yaml, so not from this code's run {cfg.name!r}. "
                "Use a new run name, or delete the old run folder."
            )
        with open(config_path) as f:
            cfg.check_same_run(yaml.safe_load(f))
    with open(config_path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)

    set_seed(cfg.seed)
    print(f"Run {cfg.name}: method {cfg.method}, device {device}, precision {cfg.precision}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    tokens = add_latent_tokens(tokenizer)
    model = build_model(cfg, tokenizer, tokens)

    train_records = load_records(cfg.train_path, cfg.max_train_examples)
    val_records = load_records(cfg.val_path, cfg.max_val_examples)
    train_base = tokenize_records(train_records, tokenizer)
    val_base = tokenize_records(val_records, tokenizer)
    collator = Collator(tokenizer, latent_id=tokens.latent_id)
    print(f"{len(train_records):,} training and {len(val_records):,} validation problems", flush=True)

    # Where to start: after the last finished epoch of this run, else `resume`
    start_epoch, best_acc, saved = cfg.resume, 0.0, None
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        start_epoch, best_acc = saved["epoch"], saved["best_acc"]
        print(f"Continuing {run_dir} after epoch {start_epoch}", flush=True)
    elif cfg.resume and cfg.load_model_path is None:
        print(f"Warning: skipping the first {cfg.resume} epochs without loading a checkpoint", flush=True)

    model.to(device)

    def new_optimizer():
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    optimizer = None if cfg.reset_optimizer else new_optimizer()
    if saved is not None:
        if optimizer is not None:
            optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if torch.cuda.is_available() and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved

    for epoch in range(start_epoch, cfg.num_epochs):
        epoch_start = time.time()
        stage = cfg.stage(epoch)
        if cfg.reset_optimizer:
            optimizer = new_optimizer()

        train_set = build_stage(train_base, stage, tokens, **stage_settings(cfg), uniform_prob=cfg.uniform_prob,
                                seed=cfg.seed, epoch=epoch)
        # In-context examples from the other training problems, a new draw every epoch
        train_set = with_examples(train_set, cfg, stage, train_records, tokenizer, key=epoch, pool_is_rows=True)
        train_loader = DataLoader(
            train_set,
            batch_size=cfg.batch_size_training,
            sampler=RandomSampler(train_set, generator=shuffle_generator(cfg, epoch)),
            collate_fn=collator,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
        )
        val_set = build_stage(val_base, stage, tokens, **stage_settings(cfg), uniform_prob=cfg.uniform_prob,
                              seed=cfg.seed, epoch=epoch)
        val_set = with_examples(val_set, cfg, stage, train_records, tokenizer, key=f"val-{epoch}", pool_is_rows=False)
        val_loader = DataLoader(val_set, batch_size=cfg.batch_size_training, shuffle=False, collate_fn=collator,
                                num_workers=cfg.num_workers)

        # The schedule runs over every epoch this run trains (from `resume`); each epoch has as many steps
        steps_per_epoch = optimizer_steps(len(train_loader), cfg)
        total_steps = steps_per_epoch * (cfg.num_epochs - cfg.resume)
        first_step = steps_per_epoch * (epoch - cfg.resume)

        print(f"[epoch {epoch + 1}] stage {stage}, {len(train_loader):,} batches", flush=True)
        train_start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, cfg, device, epoch, first_step, total_steps)
        train_seconds = time.time() - train_start

        checkpoint = run_dir / f"checkpoint_{epoch + 1}"
        saved_checkpoint = False
        if not cfg.save_only_improve:
            save_atomic(to_save_dtype(model.state_dict(), cfg), checkpoint)
            saved_checkpoint = True

        val_start = time.time()
        val_loss = validation_loss(model, val_loader, cfg, device)

        record = {
            "epoch": epoch + 1,
            "stage": stage,
            "final_stage": cfg.is_final_stage(stage),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": None,
            "val_accuracy_lenient": None,
            "lr_last": learning_rate(cfg, first_step + steps_per_epoch - 1, total_steps),
        }

        if epoch + 1 >= cfg.val_gen_from_epoch:
            prompts = build_prompts(val_base, stage, tokens, **prompt_settings(cfg))
            results = generate_answers(model, prompts, val_records, tokenizer, collator, cfg, device)
            with open(run_dir / f"val_outputs_epoch{epoch + 1}.json", "w") as f:
                json.dump(results, f, indent=1)

            acc = sum(r["correct"] for r in results) / len(results)
            record["val_accuracy"] = acc
            record["val_accuracy_lenient"] = sum(r["correct_lenient"] for r in results) / len(results)
            record["n_thoughts"] = results[0]["prompt"].count("<|latent|>")

            if cfg.val_shots:
                # The same examples every epoch (key "val"), so the epochs compare; not used to choose a checkpoint
                shot_prompts = WithExamples(prompts, train_records, tokenizer, example_writer(cfg, stage),
                                            max_shots=cfg.val_shots, min_shots=cfg.val_shots, seed=cfg.seed,
                                            key="val")
                shot_results = generate_answers(model, shot_prompts, val_records, tokenizer, collator, cfg, device)
                with open(run_dir / f"val_outputs_epoch{epoch + 1}_{cfg.val_shots}shot.json", "w") as f:
                    json.dump(shot_results, f, indent=1)
                record["val_accuracy_shots"] = sum(r["correct"] for r in shot_results) / len(shot_results)

            if cfg.save_only_improve and acc > best_acc:
                save_atomic(to_save_dtype(model.state_dict(), cfg), checkpoint)
                saved_checkpoint = True
            best_acc = max(best_acc, acc)

        record["checkpoint_saved"] = saved_checkpoint
        record["seconds"] = round(time.time() - epoch_start, 1)
        # For run/lambda/estimate.py: training (batches only, without saving) and validation (loss and answers)
        record["train_seconds"] = round(train_seconds, 1)
        record["val_seconds"] = round(time.time() - val_start, 1)
        record["n_batches"] = len(train_loader)
        if device.type == "cuda":
            record["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

        # The log line first: if the job stops before the resume state is saved, the epoch runs again and its
        # second line replaces the first (read_log)
        with open(run_dir / LOG_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")
        save_atomic(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": None if cfg.reset_optimizer else optimizer.state_dict(),
                "best_acc": best_acc,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            resume_path,
        )

        print(
            f"[epoch {epoch + 1}] train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
            f"val accuracy {record['val_accuracy']}  ({record['seconds']}s)",
            flush=True,
        )

    return run_dir


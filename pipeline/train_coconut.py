"""Trains the COCONUT model the penalty experiments start from: the public GPT-2 on written steps (CoT), then COCONUT's
curriculum from the best CoT checkpoint.

Settings: batch size 128 (4 micro-batches of 32), AdamW at a constant rate 1e-4 with weight decay 0.01 (COCONUT: a new
optimizer every epoch, as in its official settings), bf16 autocast with fp32 weights, seed 0, 6 thoughts (2 per step, 3
stages, padded). Stopping: no validation gain for 3 epochs, at most 25 epochs for CoT; for COCONUT 3 epochs per stage,
then at most 15 final-stage epochs. The model kept is the best on validation (COCONUT: among final-stage epochs).

Usage (from this folder; one GPU via CUDA_VISIBLE_DEVICES; make_split.py first): python train_coconut.py
Writes outputs/coconut/gpt2-124m/{cot,coconut}/ (checkpoint_<epoch>, curves.json, done.json) and results.json (test
accuracies). The full state is saved at every epoch's end: run it again to continue after an interruption.
COCONUT's checkpoint_12 (the end of stage 3) is kept too: train_long.py starts from it.
"""

import json
import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from common import (CURRICULUM, DATA, DEVICE, FINAL_STAGE, MAX_NEW_TOKENS, REPO, SEED, atomic_json, atomic_torch_save,
                    autocast, build_model, normal_answer)
from dataset import MyCollator, get_cot_latent_dataset, get_dataset, get_question_latent_dataset
from utils import Config

RUN = REPO / "outputs/coconut/gpt2-124m"
MICRO_BATCH, ACCUMULATION, RATE = 32, 4, 1e-4
EPOCHS_PER_STAGE, MAX_FINAL_EPOCHS, MAX_COT_EPOCHS, PATIENCE = 3, 15, 25, 3
FIRST_FINAL = EPOCHS_PER_STAGE * FINAL_STAGE  # COCONUT's first final-stage epoch (0-based; stage 0 is the CoT model)


class Evaluator:
    """Greedy answers, one question at a time, on a fixed set of problems in the format of one stage."""

    def __init__(self, path, tok, ids, thoughts):
        self.tok, self.ids, self.thoughts = tok, ids, thoughts
        self.base_dataset = get_dataset(path, tok)
        self.gold = [normal_answer(d["answer"]) for d in json.load(open(path))]
        self.collator = MyCollator(tok, latent_id=ids[2], label_pad_token_id=-100)

    @torch.no_grad()
    def accuracy(self, model, stage):
        model.eval()
        start, end, latent = self.ids
        prompts = get_question_latent_dataset(stage, self.base_dataset, Config(dict(CURRICULUM)), start, latent, end,
                                              no_special_marker=not self.thoughts)
        right = 0
        for i in range(len(prompts)):
            batch = self.collator([dict(prompts[i])])
            ids, mask = batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE)
            with autocast():
                out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False, pad_token_id=self.tok.pad_token_id)
            text = self.tok.decode(out[0], skip_special_tokens=True)
            right += normal_answer(text.split("#")[-1]) == self.gold[i]
        return right / len(prompts)


def train_phase(method, start=None):
    """Trains "cot", or "coconut" from the checkpoint `start`; returns its summary (also in done.json)."""
    folder = RUN / method
    done, state_path = folder / "done.json", folder / "state.pt"
    if done.exists():
        return json.load(open(done))
    folder.mkdir(parents=True, exist_ok=True)
    thoughts = method == "coconut"
    first_epoch = EPOCHS_PER_STAGE if thoughts else 0
    last_epoch = FIRST_FINAL + MAX_FINAL_EPOCHS if thoughts else MAX_COT_EPOCHS
    model, tok, ids = build_model(thoughts, start)
    start_id, end_id, latent_id = ids
    base_dataset = get_dataset(DATA / "train.json", tok)
    valid = Evaluator(DATA / "valid.json", tok, ids, thoughts)
    collator = MyCollator(tok, latent_id=latent_id, label_pad_token_id=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    epoch, best_accuracy, best_epoch, stale, curve = first_epoch, -1.0, None, 0, {}

    if state_path.exists():
        s = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        epoch, best_accuracy, best_epoch, stale, curve = s["progress"]
        random.setstate(s["python_random"])
        np.random.set_state(s["numpy_random"])
        torch.set_rng_state(s["torch_random"])
        if s["cuda_random"] is not None:
            torch.cuda.set_rng_state_all(s["cuda_random"])
        print(f"{method}: continuing at epoch {epoch}", flush=True)

    dataset, dataset_stage = None, None
    while epoch < last_epoch and stale < PATIENCE:
        stage = epoch // EPOCHS_PER_STAGE if thoughts else 0
        if stage != dataset_stage:
            dataset = get_cot_latent_dataset(stage, base_dataset, Config(dict(CURRICULUM)), start_id, latent_id, end_id,
                                             no_special_marker=not thoughts)
            dataset_stage = stage
        if thoughts:
            optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
        order = np.random.default_rng([SEED, epoch]).permutation(len(dataset)).tolist()
        n_micro = math.ceil(len(dataset) / MICRO_BATCH)
        loader = DataLoader(Subset(dataset, order), batch_size=MICRO_BATCH, collate_fn=collator, num_workers=1,
                            pin_memory=DEVICE == "cuda", generator=torch.Generator().manual_seed(SEED))
        model.train()
        for micro_step, batch in enumerate(loader):
            with autocast():
                loss = model(**{k: v.to(DEVICE) for k, v in batch.items() if k != "idx"}).loss
            (loss / ACCUMULATION).backward()
            if (micro_step + 1) % ACCUMULATION == 0 or micro_step == n_micro - 1:
                optimizer.step()
                optimizer.zero_grad()
            if micro_step % 1000 == 0:
                print(f"{method} epoch {epoch + 1} micro-step {micro_step}/{n_micro} loss {loss.item():.4f}", flush=True)

        accuracy = valid.accuracy(model, stage)
        curve[epoch + 1] = accuracy
        print(f"{method} epoch {epoch + 1} stage {stage} validation accuracy {accuracy:.3f}", flush=True)
        if not thoughts or epoch >= FIRST_FINAL:  # COCONUT's earlier stages neither stop the run nor give its model
            if accuracy > best_accuracy:
                best_accuracy, best_epoch, stale = accuracy, epoch + 1, 0
            else:
                stale += 1
        atomic_torch_save(model.state_dict(), folder / f"checkpoint_{epoch + 1}")
        epoch += 1
        atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "progress": (epoch, best_accuracy, best_epoch, stale, curve),
                           "python_random": random.getstate(), "numpy_random": np.random.get_state(),
                           "torch_random": torch.get_rng_state(),
                           "cuda_random": torch.cuda.get_rng_state_all() if DEVICE == "cuda" else None}, state_path)
        atomic_json(curve, folder / "curves.json")
        for path in folder.glob("checkpoint_*"):
            if int(path.name.split("_")[1]) not in {best_epoch, FIRST_FINAL if thoughts else None}:
                path.unlink()

    summary = {"best_epoch": best_epoch, "best_val_accuracy": best_accuracy, "epochs_run": epoch - first_epoch}
    atomic_json(summary, done)
    state_path.unlink()
    return summary


def test_accuracy(method, checkpoint):
    thoughts = method == "coconut"
    model, tok, ids = build_model(thoughts, checkpoint)
    if thoughts:  # build_model resets the marker tokens; a trained checkpoint's must stay as trained
        model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    return Evaluator(DATA / "test.json", tok, ids, thoughts).accuracy(model, FINAL_STAGE if thoughts else 0)


def main():
    methods, start = {}, None
    for method in ("cot", "coconut"):
        summary = train_phase(method, start)
        start = RUN / method / f"checkpoint_{summary['best_epoch']}"
        methods[method] = {**summary, "accuracy": test_accuracy(method, start)}
    atomic_json({"methods": methods}, RUN / "results.json")
    print(json.dumps(methods, indent=1))


if __name__ == "__main__":
    main()

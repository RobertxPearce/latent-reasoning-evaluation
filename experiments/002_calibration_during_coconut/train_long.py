"""The penalty during the final stage: COCONUT's whole final stage (0-based epochs 12-24) from checkpoint_12 of
train_coconut.py (the end of stage 3), with a penalty added to the usual loss, or none (the control).

Training follows train_coconut.py: each optimizer step, the usual COCONUT loss on 128 training problems (4 micro-batches
of 32; per epoch the order np.random.default_rng([seed, epoch]).permutation), AdamW at a constant rate 1e-4 with weight
decay 0.01 and a fresh optimizer every epoch, bf16 autocast, dropout 0.1.

Added each step, the penalty pass: the step's first 16 problems run again with dropout off and the gold "### answer"
appended. From it:
- y = 1 if the model's most likely next token is the gold one at every token of "### answer" and at the end token
  (teacher-forced; no gradient), else 0;
- thought 6 = the top-layer output at the 5th latent position (fed back as the 6th thought's input); a linear probe on
  the standardized thought 6 gives the logit z and the confidence c = sigmoid(z);
- q = the product over the same tokens of the most likely token's probability (exactly the probability of the model's
  own greedy answer when y = 1).
Methods (lambda x penalty is added to the step's loss):
- control: nothing (the pass still runs, without gradient, for the logs);
- margin: -(mean c over y = 1 - mean c over y = 0); 0 if the 16 are all right or all wrong;
- brier_own: mean (q - y)^2.
--detach: in the penalty pass only, each fed-back thought is detached before it becomes the next position's input.
The probe is refitted on A1 (2,000 held-out problems, never penalized) at every quarter epoch by lib.fit_probe.
lambda = r x median over 20 steps of the usual loss's gradient norm / median of the penalty's gradient norm, over all
weights, at checkpoint_12 on seed 0's first 20 steps (--measure-lambda writes outputs/002/lambda.json).

Logged: per step the loss and the penalty batch's y, z and log q (steps/epoch_<e>.jsonl); at every refit, on A2 (2,000
other held-out problems, never penalized), the share answered right and the refitted probe's AUROC (refits.json); at
each epoch's end the validation accuracy (curves.json). Stop rule: a NaN loss, or validation accuracy more than 8 points
below the controls' mean at the same epoch for 2 epochs in a row (stopped.json), so run the controls first or alongside.
At epochs 24.25, 24.5, 24.75 and 25: greedy answers and thoughts on GSM8k test (eval_<epoch>.pt).

Usage (from this folder; one GPU via CUDA_VISIBLE_DEVICES; train_coconut.py first):
  python train_long.py --measure-lambda
  python train_long.py --method control --seed 0
  python train_long.py --method margin --r 1 --seed 0 [--detach]
  python train_long.py --method brier_own --r 1 --seed 0
Writes outputs/002/runs/<run>/; after a crash it continues from the last finished epoch (state.pt, which at the end
holds the final model). result.json is written last.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import datasets
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/001_calibration_through_thoughts"))
import lib  # noqa: E402
import measures  # noqa: E402
from lib import common  # noqa: E402
from train import Probe, grad_norm, margin_penalty, penalty_pass, scan, to_device, write_json_once  # noqa: E402
from dataset import MyCollator, get_cot_latent_dataset, get_dataset  # noqa: E402  (the pipeline, via lib's path)
from utils import Config  # noqa: E402

OUT = REPO / "outputs/002"
START = REPO / "outputs/coconut/gpt2-124m/coconut/checkpoint_12"
FIRST, LAST = 12, 25  # 0-based epochs 12..24; the model after epoch e is "epoch e + 1"
MICRO, ACC, PEN, RATE, N_LAMBDA = 32, 4, 16, 1e-4, 20
STOP_GAP = 0.08


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["control", "margin", "brier_own"], default="control")
    p.add_argument("--r", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--detach", action="store_true")
    p.add_argument("--measure-lambda", action="store_true")
    return p.parse_args()


def run_name(a):
    if a.method == "control":
        return f"control_s{a.seed}"
    return f"{a.method}_r{a.r:g}" + "_detached" * a.detach + f"_s{a.seed}"


# --- Data ------------------------------------------------------------------------------------------------------------


def final_stage(path, tok, ids):
    start_id, end_id, latent_id = ids
    return get_cot_latent_dataset(common.FINAL_STAGE, get_dataset(path, tok), Config(dict(common.CURRICULUM)),
                                  start_id, latent_id, end_id)


def train_dataset(tok, ids):
    """The final-stage training set (question, start marker, six latents, end marker, "### answer"), cached on disk once
    (the first run builds it; the others memory-map it)."""
    path = OUT / "data/train_stage4"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        final_stage(common.DATA / "train.json", tok, ids).save_to_disk(str(tmp))
        os.replace(tmp, path)
    return datasets.load_from_disk(str(path))


def held_datasets(tok, ids):
    """A1 and A2 (the fixed halves of heldout_A) in the final-stage format, with the gold answer."""
    pool = lib.problems("heldout_A")
    return {name: final_stage(write_json_once([pool[i] for i in idx], OUT / "data" / f"{name}.json"), tok, ids)
            for name, idx in zip(("A1", "A2"), lib.halves(len(pool)))}


# --- The penalty and its probe -----------------------------------------------------------------------------------------


def penalty(method, probe, v6, logq, y):
    z = probe.z(v6)
    if method == "margin":
        return margin_penalty(z, y), z
    if method == "brier_own":
        return ((logq.exp() - y) ** 2).mean(), z
    return z.sum() * 0.0, z


def refit(model, held, collator, latent_id):
    """The probe for the next quarter epoch, fitted on A1, and the log row: on A2, the share answered right and the new
    probe's AUROC."""
    X1, _, y1 = scan(model, held["A1"], collator, latent_id)
    X2, _, y2 = scan(model, held["A2"], collator, latent_id)
    probe = Probe(*lib.fit_probe(X1, y1))
    return probe, {"A2_label_accuracy": float(y2.mean()),
                   "A2_auroc_new": measures.auroc(probe.z(X2.to(common.DEVICE)).cpu(), y2)}


def measure_lambda(model, ids, collator, train_ds, held):
    """Gradient norms at checkpoint_12 over seed 0's first 20 steps of epoch 12: the usual loss (mean over the step's
    128 problems, dropout on) and each penalty on the step's first 16."""
    torch.manual_seed(0)
    probe = refit(model, held, collator, ids[2])[0]
    order = np.random.default_rng([0, FIRST]).permutation(len(train_ds)).tolist()
    norms = {"usual": [], "margin": [], "brier_own": []}
    model.train()
    for k in range(N_LAMBDA):
        items = order[k * MICRO * ACC: (k + 1) * MICRO * ACC]
        model.zero_grad(set_to_none=True)
        for m in range(ACC):
            with common.autocast():
                loss = model(**to_device(collator([train_ds[i] for i in items[m * MICRO: (m + 1) * MICRO]]))).loss
            (loss / ACC).backward()
        norms["usual"].append(grad_norm(model))
        for method in ("margin", "brier_own"):
            model.zero_grad(set_to_none=True)
            v6, logq, y = penalty_pass(model, to_device(collator([train_ds[i] for i in items[:PEN]])), ids[2])
            penalty(method, probe, v6, logq, y)[0].backward()
            norms[method].append(grad_norm(model))
    median = {k: float(np.median(v)) for k, v in norms.items()}
    result = {"lambda_per_unit_r": {k: median["usual"] / median[k] for k in ("margin", "brier_own")},
              "median_grad_norm": median, "grad_norms": norms}
    common.atomic_json(result, OUT / "lambda.json")
    print(json.dumps(result["lambda_per_unit_r"]), flush=True)


# --- Training ----------------------------------------------------------------------------------------------------------


def controls_mean(epoch):
    """The controls' mean validation accuracy at this epoch's end, over the controls that have reached it."""
    values = [r["val_accuracy"] for path in (OUT / "runs").glob("control_s*/curves.json")
              for r in json.load(open(path)) if r["epoch"] == epoch]
    return sum(values) / len(values) if values else None


def main():
    a = args_()
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    name = run_name(a)
    folder = OUT / "runs" / name
    if (folder / "result.json").exists() and not a.measure_lambda:
        print(f"{name}: already done")
        return
    model, tok, ids = lib.load(START)
    latent_id = ids[2]
    collator = MyCollator(tok, latent_id=latent_id, label_pad_token_id=-100)
    train_ds = train_dataset(tok, ids)
    held = held_datasets(tok, ids)
    if a.measure_lambda:
        return measure_lambda(model, ids, collator, train_ds, held)
    lam = 0.0
    if a.method != "control":
        lam = a.r * json.load(open(OUT / "lambda.json"))["lambda_per_unit_r"][a.method]
    test, valid = lib.problems("test"), lib.problems("valid")
    (folder / "steps").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)  # after loading: build_model resets the seeds to 0
    random.seed(a.seed)
    np.random.seed(a.seed)
    epoch, curves, refits, test_accuracy, below = FIRST, [], [], {}, 0
    if (folder / "state.pt").exists():
        state = torch.load(folder / "state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        epoch, curves, refits, test_accuracy, below = state["progress"]
        probe = Probe(**state["probe"])
        random.setstate(state["python_random"])
        np.random.set_state(state["numpy_random"])
        torch.set_rng_state(state["torch_random"])
        torch.cuda.set_rng_state_all(state["cuda_random"])
        del state
        print(f"{name}: continuing at epoch {epoch}", flush=True)
    else:
        probe, row = refit(model, held, collator, latent_id)
        refits.append({"epoch": float(FIRST), **row})
    model.train()

    def evaluate_test(point):
        model.eval()
        r = lib.evaluate(model, tok, ids, test)
        model.train()
        torch.save({"test": r}, folder / f"eval_{point:g}.pt")
        test_accuracy[f"{point:g}"] = float(r["right"].mean())

    while epoch < LAST:
        t0 = time.time()
        order = np.random.default_rng([a.seed, epoch]).permutation(len(train_ds)).tolist()
        n_micro = math.ceil(len(train_ds) / MICRO)
        quarters = {min(n_micro - 1, round(n_micro * q / 4 / ACC) * ACC - 1): q / 4 for q in (1, 2, 3)}
        optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)  # fresh every epoch (official)
        loader = DataLoader(Subset(train_ds, order), batch_size=MICRO, collate_fn=collator, num_workers=1,
                            pin_memory=True, generator=torch.Generator().manual_seed(0))
        steps, losses = [], []
        for micro_step, batch in enumerate(loader):
            with common.autocast():
                out = model(**to_device(batch))
            (out.loss / ACC).backward()
            losses.append(out.loss.item())
            if not ((micro_step + 1) % ACC == 0 or micro_step == n_micro - 1):
                continue
            step = micro_step // ACC
            items = order[step * MICRO * ACC: step * MICRO * ACC + PEN]
            pen_batch = to_device(collator([train_ds[i] for i in items]))
            with torch.set_grad_enabled(a.method != "control"):
                v6, logq, y = penalty_pass(model, pen_batch, latent_id, detach=a.detach)
                pen, z = penalty(a.method, probe, v6, logq, y)
                if a.method != "control":
                    (lam * pen).backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            loss, losses = sum(losses) / len(losses), []
            steps.append({"step": step, "loss": loss, "penalty": float(pen.detach()), "items": items, "y": y.tolist(),
                          "z": z.detach().float().cpu().tolist(), "logq": logq.detach().cpu().tolist()})
            if not math.isfinite(loss) or not math.isfinite(steps[-1]["penalty"]):
                common.atomic_json({"reason": "NaN loss or penalty", "epoch": epoch, "step": step}, folder / "stopped.json")
                print(f"{name}: stopped, NaN at epoch {epoch} step {step}", flush=True)
                return
            if step % 100 == 0:
                print(f"{name} epoch {epoch} step {step} loss {loss:.4f} penalty {steps[-1]['penalty']:.4f} "
                      f"seconds {time.time() - t0:.0f}", flush=True)
            if micro_step in quarters:
                point = epoch + quarters[micro_step]
                probe, row = refit(model, held, collator, latent_id)
                refits.append({"epoch": point, **row})
                if epoch == LAST - 1:
                    evaluate_test(point)
        with open(folder / "steps" / f"epoch_{epoch}.jsonl", "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in steps)
        epoch += 1
        model.eval()
        accuracy = float(lib.evaluate(model, tok, ids, valid)["right"].mean())
        model.train()
        control = controls_mean(epoch) if a.method != "control" else None
        below = below + 1 if control is not None and accuracy < control - STOP_GAP else 0
        curves.append({"epoch": epoch, "val_accuracy": accuracy, "controls_mean": control})
        print(json.dumps(curves[-1]), flush=True)
        probe, row = refit(model, held, collator, latent_id)  # the epoch's 4th quarter
        refits.append({"epoch": float(epoch), **row})
        if epoch == LAST:
            evaluate_test(epoch)
        common.atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "probe": probe.state(),
                                  "progress": (epoch, curves, refits, test_accuracy, below),
                                  "python_random": random.getstate(), "numpy_random": np.random.get_state(),
                                  "torch_random": torch.get_rng_state(),
                                  "cuda_random": torch.cuda.get_rng_state_all()}, folder / "state.pt")
        common.atomic_json(curves, folder / "curves.json")
        common.atomic_json(refits, folder / "refits.json")
        if below >= 2:
            common.atomic_json({"reason": f"validation more than {STOP_GAP} below the controls' mean for 2 epochs",
                                "epoch": epoch}, folder / "stopped.json")
            print(f"{name}: stopped by the validation rule at epoch {epoch}", flush=True)
            return

    result = {"run": name, "args": vars(a), "lambda": lam, "test_accuracy": test_accuracy}
    common.atomic_json(result, folder / "result.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

"""The penalty after training: a trained COCONUT model continues for a few hundred steps with the margin penalty sent
through thought 6, or without it (the control); then greedy answers and thoughts on the evaluation sets.

Each step: the usual COCONUT loss on 128 training problems (4 micro-batches of 32, final-stage format: question, start
marker, six thoughts, end marker, "### answer"), then lambda x the penalty on 16 problems from A2. A2 gets no answer
loss: a forward pass without dropout gives thought 6 (the top-layer output at latent 5, with its gradient) and the
label y (1 when every token of "### gold" and the end token is the most likely one, teacher-forced; no gradient). A
linear probe on the standardized thought 6, fitted on A1 with the starting model and then fixed, gives z and the
confidence c = sigmoid(z).
- penalty = -(mean c on right - mean c on wrong).
- lambda = r x (mean gradient norm of the usual loss) / (mean gradient norm of the penalty), both over the same 20
  batches at the start, written by --measure-lambda.
- --detach cuts the gradient's path through the fed-back thoughts in the penalty's forward pass only.
- The same seed gives the same training batches, penalty batches and dropout masks in every arm.

Usage (from this folder; one GPU via CUDA_VISIBLE_DEVICES; train_coconut.py first):
  python train.py --measure-lambda
  python train.py --penalty margin --r 1 --decay 100 --seed 0 [--detach]
  python train.py --penalty none --decay 100 --seed 0          (the control: same steps, lambda = 0)
Writes outputs/001/runs/<run>/: result.json (settings, lambda, training log, accuracies; written last), eval.pt (per
evaluation set: right, answer, logp, states = question token and thoughts 1-6) and penalty_log.pt (per step: A2
indices, labels, probe logits). rerun001.py runs the same code from the long-trained model.
"""

import argparse
import json
import os
import random
import time

import torch
from torch.utils.data import DataLoader

import lib
from lib import common

from dataset import MyCollator, get_cot_latent_dataset, get_dataset  # noqa: E402  (pipeline, via lib's path)
from utils import Config  # noqa: E402

OUT = lib.REPO / "outputs/001"
START = None  # the starting checkpoint; None: the short-trained model (lib.short_trained)
MICRO, ACC, PEN_BATCH, RATE, N_LAMBDA = 32, 4, 16, 1e-4, 20
EVAL_SETS = ["test", "heldout_C"]


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--penalty", choices=["margin", "none"], default="none")
    p.add_argument("--r", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--decay", type=int, default=0, help="linear decay of the rate to 0 over the last N steps")
    p.add_argument("--detach", action="store_true")
    p.add_argument("--measure-lambda", action="store_true")
    return p.parse_args()


def run_name(a):
    if a.measure_lambda:
        return "gpt2_lambda"
    name = f"gpt2_control_s{a.seed}" if a.penalty == "none" else (
        f"gpt2_margin_frozen_r{a.r:g}_s{a.seed}" + "_detached" * a.detach)
    return name + f"_t{a.steps}" * (a.steps != 300) + f"_d{a.decay}" * (a.decay > 0)


def write_json_once(data, path):
    if not path.exists():
        common.atomic_json(data, path)
    return path


def datasets(a, tok, ids):
    """Final-stage datasets: the training subset (one pass over (steps + 2) x 128 problems, the same for every run), and
    A1 and A2 (fixed halves of heldout_A)."""
    start_id, end_id, latent_id = ids
    folder = OUT / "data"
    folder.mkdir(parents=True, exist_ok=True)
    n_train = (max(a.steps, N_LAMBDA) + 2) * MICRO * ACC
    pool = lib.problems("heldout_A")
    a1, a2 = lib.halves(len(pool))
    paths = {"train": write_json_once(random.Random(0).sample(lib.problems("train"), n_train),
                                      folder / f"gpt2_train_{n_train}.json"),
             "A1": write_json_once([pool[i] for i in a1], folder / "gpt2_A1.json"),
             "A2": write_json_once([pool[i] for i in a2], folder / "gpt2_A2.json")}
    return {k: get_cot_latent_dataset(common.FINAL_STAGE, get_dataset(v, tok), Config(dict(common.CURRICULUM)),
                                      start_id, latent_id, end_id) for k, v in paths.items()}


def to_device(batch):
    return {k: v.to(common.DEVICE) for k, v in batch.items() if k != "idx"}


def penalty_pass(model, batch, latent_id, detach=False):
    """Forward without dropout over a final-stage batch with the gold answer: thought 6 (B x d) and log q (B), with
    gradient unless the caller disables it, and the label y (B, no gradient). log q = the sum over the answer's tokens
    and the end token of the log-probability of the most likely token. With detach, every fed-back thought is cut from
    the gradient."""
    model.eval()
    model.thought_input = (lambda v: v.detach()) if detach else None
    try:
        with common.autocast():
            out = model(batch["input_ids"], batch["attention_mask"], None, batch["position_ids"])
    finally:
        model.thought_input = None
        model.train()
    h = out.hidden_states
    first = int((batch["input_ids"][0] == latent_id).nonzero()[0])
    assert (batch["input_ids"][:, first: first + lib.N_LATENT] == latent_id).all(), "latents not aligned"
    v6 = h[:, first + lib.N_LATENT - 2].float()  # latent 5's output = thought 6
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    logp = torch.log_softmax(model.base_causallm.get_output_embeddings()(h[:, :-1][mask]).float(), -1)
    top = logp.max(-1)
    hit = torch.ones_like(mask)
    hit[mask] = top.indices == labels[mask]
    y = hit.all(1).float()
    logq = torch.zeros(len(mask), dtype=logp.dtype, device=logp.device).index_add(0, mask.nonzero()[:, 0], top.values)
    return v6, logq, y.detach()


def margin_penalty(z, y):
    """-(mean c on right - mean c on wrong), c = sigmoid(z); 0 if the batch is all right or all wrong."""
    c = torch.sigmoid(z)
    right, wrong = y > 0.5, y < 0.5
    if not right.any() or not wrong.any():
        return z.sum() * 0.0
    return -(c[right].mean() - c[wrong].mean())


class Probe:
    """Linear probe on standardized thought 6: z = ((x - mu) / sd) . w + b."""

    def __init__(self, mu, sd, w, b, l2):
        self.mu, self.sd, self.w, self.b = (t.float().to(common.DEVICE) for t in (mu, sd, w, b))
        self.l2 = l2

    def z(self, v):
        return ((v - self.mu) / self.sd) @ self.w + self.b

    def state(self):
        return {k: getattr(self, k).cpu() for k in ("mu", "sd", "w", "b")} | {"l2": self.l2}


@torch.no_grad()
def scan(model, ds, collator, latent_id):
    """thought 6, log q and y for every problem of a held-out set (no gradient)."""
    rows = [[t.cpu() for t in penalty_pass(model, to_device(batch), latent_id)]
            for batch in DataLoader(ds, batch_size=64, collate_fn=collator)]
    return [torch.cat(column) for column in zip(*rows)]


def grad_norm(model):
    return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in model.parameters() if p.grad is not None)))


def main():
    a = args_()
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    name = run_name(a)
    folder = OUT / "runs" / name
    if (folder / "result.json").exists():
        print(f"{name}: already done")
        return
    folder.mkdir(parents=True, exist_ok=True)
    start = START or lib.short_trained()
    model, tok, ids = lib.load(start)
    latent_id = ids[2]
    torch.manual_seed(a.seed)  # after loading: build_model resets the seeds to 0
    random.seed(a.seed)
    ds = datasets(a, tok, ids)
    collator = MyCollator(tok, latent_id=latent_id, label_pad_token_id=-100)
    train_iter = iter(DataLoader(ds["train"], batch_size=MICRO, shuffle=True, collate_fn=collator,
                                 generator=torch.Generator().manual_seed(2 * a.seed)))
    pen_loader = DataLoader(ds["A2"], batch_size=PEN_BATCH, shuffle=True, collate_fn=collator, drop_last=True,
                            generator=torch.Generator().manual_seed(2 * a.seed + 1))

    def penalty_batches():
        while True:
            yield from pen_loader

    pen_iter = penalty_batches()

    def usual_loss_grads():
        losses = []
        for _ in range(ACC):
            with common.autocast():
                loss = model(**to_device(next(train_iter))).loss
            (loss / ACC).backward()
            losses.append(float(loss.detach()))
        return sum(losses) / ACC

    model.train()
    X1, _, y1 = scan(model, ds["A1"], collator, latent_id)
    probe = Probe(*lib.fit_probe(X1, y1))
    lambda_path = OUT / "runs/gpt2_lambda/result.json"

    if a.measure_lambda:  # gradient norms at the start, over the same N_LAMBDA batches (seed 0's order)
        usual, penalty = [], []
        for _ in range(N_LAMBDA):
            model.zero_grad(set_to_none=True)
            usual_loss_grads()
            usual.append(grad_norm(model))
            model.zero_grad(set_to_none=True)
            v6, _, y = penalty_pass(model, to_device(next(pen_iter)), latent_id)
            margin_penalty(probe.z(v6), y).backward()
            penalty.append(grad_norm(model))
        result = {"grad_norm_usual": usual, "grad_norm_penalty": penalty,
                  "lambda_per_unit_r": {"margin": sum(usual) / sum(penalty)}}
        common.atomic_json(result, lambda_path)
        print(json.dumps(result["lambda_per_unit_r"]))
        return

    lam = a.r * json.load(open(lambda_path))["lambda_per_unit_r"]["margin"] if a.penalty == "margin" else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    # rate factor for optimizer step e (0-based): 1, then (with --decay N) linearly down to 1/N over the last N steps
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: 1.0 if e < a.steps - a.decay else max(a.steps - e, 0) / max(a.decay, 1))
    log, pen_log, t0 = [], [], time.time()
    for step in range(1, a.steps + 1):
        loss = usual_loss_grads()
        batch = next(pen_iter)
        idx, batch = batch["idx"], to_device(batch)
        with torch.set_grad_enabled(a.penalty != "none"):  # the control runs the pass only for the log
            v6, _, y = penalty_pass(model, batch, latent_id, detach=a.detach)
            z = probe.z(v6)
            pen = margin_penalty(z, y)
            if a.penalty != "none":
                (lam * pen).backward()
        opt.step()
        schedule.step()
        opt.zero_grad(set_to_none=True)
        pen_log.append({"step": step, "idx": idx.tolist(), "y": y.tolist(), "z": z.detach().float().cpu().tolist()})
        if step % 25 == 0 or step == 1:
            log.append({"step": step, "seconds": round(time.time() - t0, 1), "loss": round(loss, 4),
                        "penalty": round(float(pen.detach()), 4), "penalty_batch_accuracy": float(y.mean())})
            print(json.dumps(log[-1]), flush=True)

    model.eval()
    evals = {s: lib.evaluate(model, tok, ids, lib.problems(s)) for s in EVAL_SETS}
    torch.save({"sets": evals}, folder / "eval.pt")
    torch.save(pen_log, folder / "penalty_log.pt")
    result = {"run": name, "args": vars(a), "lambda": lam, "start": str(start), "log": log,
              "accuracy": {s: float(r["right"].mean()) for s, r in evals.items()}}
    common.atomic_json(result, folder / "result.json")
    print(json.dumps({k: v for k, v in result.items() if k != "log"}))


if __name__ == "__main__":
    main()

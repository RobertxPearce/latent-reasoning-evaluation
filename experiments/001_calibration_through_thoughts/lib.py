"""Shared by both penalty experiments: the problem sets, loading a COCONUT model, and batched greedy answers with their
probabilities and thought vectors.

Positions in a COCONUT prompt (question, <|start-latent|>, six <|latent|>, <|end-latent|>), all top layer:
- thought k (k = 1..6): the output at the position before latent k, the vector fed back as latent k's input
  (thought 1 is the output at the start marker, thought 6 the output at latent 5);
- the question token: the output at the last question token (the newline before the start marker).

Prompts are left-padded so they all end at the same index. COCONUT keeps its first generated token even if it is the end
token, then stops at the end token; at most 128 new tokens. The answer is the text after the last "#" of the decoded
prompt and answer, through common.normal_answer.
"""

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
import common  # noqa: E402
import measures  # noqa: E402

N_LATENT = 6


def short_trained():
    """The COCONUT model of train_coconut.py: its best validation checkpoint (2 final-stage epochs)."""
    run = REPO / "outputs/coconut/gpt2-124m"
    best = json.load(open(run / "results.json"))["methods"]["coconut"]["best_epoch"]
    return run / "coconut" / f"checkpoint_{best}"


def load(checkpoint):
    """build_model, then reload the checkpoint: build_model resets the trained marker-token embeddings."""
    model, tok, ids = common.build_model(thoughts=True, start=checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=common.DEVICE))
    model.eval()
    return model, tok, ids


def problems(name):
    """A problem set of make_split.py: train, valid, test, heldout_A (the probe's and the penalty's), heldout_C."""
    return json.load(open(common.DATA / f"{name}.json"))


def halves(n):
    """A fixed random split of range(n) into two halves (A1: fit the probe, A2: the penalty's problems)."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    return sorted(perm[: n // 2]), sorted(perm[n // 2:])


def fit_probe(X, y):
    """The probe the penalty trains against: (mu, sd, w, b, l2), see measures.fit_probe."""
    inner = torch.empty(len(y), dtype=torch.long)
    inner[torch.randperm(len(y), generator=torch.Generator().manual_seed(0))] = torch.arange(len(y)) % 3
    return measures.fit_probe(X, y, inner)


def left_pad(prompts, pad_id):
    """input_ids, attention_mask, position_ids for prompts padded on the left to one length (pads: mask 0, position 0)."""
    n = max(len(p) for p in prompts)
    ids = torch.tensor([[pad_id] * (n - len(p)) + p for p in prompts])
    mask = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in prompts])
    pos = torch.tensor([[0] * (n - len(p)) + list(range(len(p))) for p in prompts])
    return ids.to(common.DEVICE), mask.to(common.DEVICE), pos.to(common.DEVICE)


@torch.no_grad()
def greedy(model, tok, mask, pos, kv, logits):
    """Greedy continuation of left-padded prompts from their cache. Returns per row the kept new tokens and the log-
    probability of every generated token (the end token's is included when it is generated)."""
    B = logits.shape[0]
    tokens, lps, done = [[] for _ in range(B)], [[] for _ in range(B)], [False] * B
    pos = pos[:, -1].clone()
    for step in range(common.MAX_NEW_TOKENS):
        z = logits.float()
        nxt = z.argmax(-1)
        lp = (z.gather(1, nxt[:, None])[:, 0] - torch.logsumexp(z, -1)).tolist()
        for b, token in enumerate(nxt.tolist()):
            if done[b]:
                continue
            lps[b].append(lp[b])
            if token == tok.eos_token_id and step > 0:
                done[b] = True
            else:
                tokens[b].append(token)
        if all(done):
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        pos = pos + 1
        with common.autocast():
            out = model.base_causallm(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos[:, None],
                                      past_key_values=kv, use_cache=True)
        kv, logits = out.past_key_values, out.logits[:, -1]
    return tokens, lps


@torch.no_grad()
def evaluate(model, tok, ids, probs, batch=128):
    """Greedy answers on a problem set. Returns per problem: right (0/1), answer, logp (the log-probability of all
    generated tokens) and states (N x 7 x d: the question token, then thoughts 1-6)."""
    start_id, end_id, latent_id = ids
    out = {"right": [], "answer": [], "logp": [], "states": []}
    for s in range(0, len(probs), batch):
        chunk = probs[s: s + batch]
        prompts = [tok.encode(p["question"] + "\n") + [start_id] + [latent_id] * N_LATENT + [end_id] for p in chunk]
        x, mask, pos = left_pad(prompts, tok.pad_token_id)
        with common.autocast():
            run = model(x, mask, None, pos)
        h = run.hidden_states
        out["states"].append(torch.stack([h[:, h.shape[1] - 9 + k] for k in range(N_LATENT + 1)], 1).half().cpu())
        new, lps = greedy(model, tok, mask, pos, run.past_key_values, run.logits[:, -1])
        for p, prompt, t, lp in zip(chunk, prompts, new, lps):
            text = tok.decode(prompt + t, skip_special_tokens=True)
            answer = common.normal_answer(text.split("#")[-1])
            out["right"].append(int(answer == common.normal_answer(p["answer"])))
            out["answer"].append(answer)
            out["logp"].append(sum(lp))
    return {"right": torch.tensor(out["right"], dtype=torch.float64), "answer": out["answer"],
            "logp": torch.tensor(out["logp"], dtype=torch.float64), "states": torch.cat(out["states"])}

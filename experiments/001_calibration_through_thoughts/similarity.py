"""How close two problems are, by shared word 3-grams with every number replaced by one symbol (used by make_split.py).

For problems q and t with 3-gram sets G(q), G(t): overlap(q, t) = max(|G(q) ∩ G(t)| / |G(q)|, |G(q) ∩ G(t)| / |G(t)|),
the larger of the two containments.

3-grams are hashed into 2^20 buckets so that counts can be computed on the GPU as sparse-dense matrix products; with
about 40 3-grams per problem, a false shared bucket between two problems happens about 0.002 times per pair."""

import re
import zlib

import numpy as np
import torch

BUCKETS = 2**20


def grams(text):
    """The set of three-word sequences, lowercase, every number replaced by one symbol."""
    words = ["#" if t[0].isdigit() else t for t in re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", text.lower())]
    return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}


def buckets(texts):
    """Each text's sorted array of distinct hashed 3-gram buckets."""
    out = []
    for text in texts:
        b = {zlib.crc32(g.encode()) % BUCKETS for g in grams(text)}
        out.append(np.array(sorted(b), dtype=np.int64))
    return out


def sparse_rows(rows, device):
    """A (len(rows) x BUCKETS) binary CSR matrix."""
    lengths = np.array([len(r) for r in rows])
    crow = torch.tensor(np.concatenate([[0], np.cumsum(lengths)]), dtype=torch.int64)
    col = torch.tensor(np.concatenate(rows) if len(rows) else np.zeros(0, np.int64), dtype=torch.int64)
    val = torch.ones(len(col), dtype=torch.float32)
    return torch.sparse_csr_tensor(crow, col, val, size=(len(rows), BUCKETS)).to(device), torch.tensor(lengths)


def max_overlap(query_rows, train_rows, chunk=2048, device="cuda", exclude=None, keep_above=None):
    """For each query, its highest overlap with any training problem and that problem's index. `exclude[i]` is a
    training index to skip for query i (itself). If keep_above is set, also returns every (query, train, overlap) pair
    with overlap >= keep_above."""
    train, train_len = sparse_rows(train_rows, device)
    train_len = train_len.to(device).float()
    best = np.zeros(len(query_rows), dtype=np.float32)
    best_at = np.zeros(len(query_rows), dtype=np.int64)
    pairs = []
    for start in range(0, len(query_rows), chunk):
        rows = query_rows[start : start + chunk]
        q = torch.zeros(len(rows), BUCKETS, device=device, dtype=torch.float32)
        for i, r in enumerate(rows):
            q[i, torch.as_tensor(r, device=device)] = 1.0
        shared = torch.sparse.mm(train, q.T).T  # (queries in chunk) x (training problems)
        q_len = q.sum(1, keepdim=True).clamp(min=1)
        overlap = torch.maximum(shared / q_len, shared / train_len.clamp(min=1)[None, :])
        if exclude is not None:
            idx = torch.arange(len(rows), device=device)
            overlap[idx, torch.as_tensor(exclude[start : start + len(rows)], device=device)] = -1.0
        value, at = overlap.max(1)
        best[start : start + len(rows)] = value.cpu().numpy()
        best_at[start : start + len(rows)] = at.cpu().numpy()
        if keep_above is not None:
            qi, ti = torch.nonzero(overlap >= keep_above, as_tuple=True)
            pairs.append(np.stack([(qi + start).cpu().numpy(), ti.cpu().numpy(),
                                   overlap[qi, ti].cpu().numpy().astype(np.float32)], 1))
        del q, shared, overlap
    return (best, best_at, np.concatenate(pairs) if pairs else None) if keep_above is not None else (best, best_at)

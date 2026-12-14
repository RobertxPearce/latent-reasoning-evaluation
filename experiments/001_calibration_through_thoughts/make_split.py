"""Builds the GSM8k-Aug split used by both experiments (data/gsm_calib/): held-out problems, with every near neighbour
(overlap >= 0.40) removed from training.

Why: GSM8k-Aug's 385,620 training problems contain many rewordings of the same core question, so a problem held out at
random usually keeps near copies of itself in training.

Overlap (similarity.py): the larger 3-gram containment of two questions, numbers masked. Near neighbours: overlap >=
TAU = 0.40; in the examples we read, pairs at 0.43-0.52 were the same core question reworded, pairs near 0.3 were not.
Clusters of near neighbours chain together (at 0.40 one connected component holds 48% of all problems), so instead:

1. The 2,000 problems held out by an earlier split (data/gsm_next) come first: their near neighbours leave training.
2. Candidates are visited in a random order (seed 0). A candidate is taken unless it is already out of training; when
   taken, it and all of its near neighbours leave training. So no two problems held out here are near neighbours, and no
   held-out problem has a near neighbour in training. Quotas per step count keep each set's mix of solution lengths
   equal to GSM8k-Aug's.
3. Sets, filled in this order: C (evaluation, 1,200), B (600, a spare set), A (4,000: half fits the probes, half is the
   penalty's problems).

Needs data/gsm_train.json (GSM8k-Aug's training problems as COCONUT's preprocessing writes them: question, steps,
answer) and data/gsm_next/{heldout_valid_500,heldout_test_1500,valid,test}.json, in the same format.
Writes data/gsm_calib/{train,valid,test,heldout_A,heldout_B,heldout_C}.json and prints the checks.
Usage (from this folder; one GPU): python make_split.py"""

import collections
import json
import random
from pathlib import Path

import numpy as np

from similarity import buckets, max_overlap

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "gsm_calib"
TAU = 0.40
SEED = 0
SIZES = {"C": 1200, "B": 600, "A": 4000}


def normal(question):
    return " ".join(question.split())


def step_bucket(ex):
    return min(len(ex["steps"]), 6)


def neighbours(pairs, n):
    """Each problem's near neighbours (overlap >= TAU), from the directed pair list."""
    pairs = pairs[pairs[:, 2] >= TAU][:, :2].astype(np.int64)
    pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]
    starts = np.searchsorted(pairs[:, 0], np.arange(n + 1))
    return lambda i: pairs[starts[i] : starts[i + 1], 1]


def main():
    aug = json.load(open(DATA / "gsm_train.json"))
    n = len(aug)
    grams = buckets([ex["question"] for ex in aug])
    _, _, pairs = max_overlap(grams, grams, exclude=np.arange(n), keep_above=TAU)  # about 12 minutes on a GPU
    near = neighbours(pairs, n)

    where = collections.defaultdict(list)
    for i, ex in enumerate(aug):
        where[normal(ex["question"])].append(i)
    earlier = [ex for name in ("heldout_valid_500", "heldout_test_1500")
               for ex in json.load(open(DATA / f"gsm_next/{name}.json"))]
    first = sorted({i for ex in earlier for i in where[normal(ex["question"])]})

    out = np.zeros(n, bool)  # out of training
    for i in first:
        out[i] = True
        out[near(i)] = True

    population = collections.Counter(step_bucket(ex) for ex in aug)
    order = list(range(n))
    random.Random(SEED).shuffle(order)
    held = {"earlier": first}
    position = 0
    for name, size in SIZES.items():
        exact = {b: size * k / n for b, k in population.items()}
        quota = {b: int(x) for b, x in exact.items()}
        for b in sorted(exact, key=lambda b: quota[b] - exact[b])[: size - sum(quota.values())]:  # largest remainders
            quota[b] += 1
        taken = []
        for i in order[position:]:
            position += 1
            if out[i] or quota[step_bucket(aug[i])] == 0:
                continue
            taken.append(i)
            quota[step_bucket(aug[i])] -= 1
            out[i] = True
            out[near(i)] = True
            if len(taken) == size:
                break
        assert len(taken) == size, f"{name}: only {len(taken)} of {size}"
        held[name] = sorted(taken)
    train_idx = np.flatnonzero(~out)
    train = [aug[i] for i in train_idx]

    # Checks, recomputed from the questions rather than trusted from the construction
    used = sorted(i for v in held.values() for i in v)
    assert len(used) == len(set(used)), "a problem is in two held-out sets"
    best, _ = max_overlap([grams[i] for i in used], [grams[i] for i in train_idx])
    among, _ = max_overlap([grams[i] for i in used], [grams[i] for i in used], exclude=np.arange(len(used)))
    test = json.load(open(DATA / "gsm_next/test.json"))
    test_best, _ = max_overlap(buckets([ex["question"] for ex in test]), [grams[i] for i in train_idx])
    earlier_questions = {normal(ex["question"]) for ex in earlier}
    assert not any(normal(ex["question"]) in earlier_questions for ex in train), "an earlier held-out problem is in training"
    is_c = np.isin(used, held["C"])

    def quantiles(x):
        return {f"{p}%": round(float(np.quantile(x, p / 100)), 3) for p in (50, 90, 99)}

    report = {
        "tau": TAU, "seed": SEED, "gsm8k_aug_problems": n,
        "held-out problems": {k: len(v) for k, v in held.items()},
        "removed from training": int(out.sum()), "training problems": len(train),
        "highest overlap of a held-out problem with training (must be < tau)": round(float(best.max()), 3),
        "highest overlap between two held-out problems, the earlier 2,000 excluded (must be < tau)":
            round(float(among[~np.isin(used, first)].max()), 3),
        "C: highest overlap with training": quantiles(best[is_c]),
        "GSM8k test: highest overlap with training": quantiles(test_best),
        "GSM8k test: share at or above tau": round(float((test_best >= TAU).mean()), 3),
        "step-count mix (share of problems with 1..6+ steps)": {
            name: {b: round(sum(step_bucket(aug[i]) == b for i in idx) / len(idx), 3) for b in range(1, 7)}
            for name, idx in [("GSM8k-Aug", range(n)), *held.items()]},
    }
    assert report["highest overlap of a held-out problem with training (must be < tau)"] < TAU

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(train, open(OUT / "train.json", "w"))
    for name in ("valid", "test"):
        json.dump(json.load(open(DATA / f"gsm_next/{name}.json")), open(OUT / f"{name}.json", "w"))
    for name in SIZES:
        json.dump([aug[i] for i in held[name]], open(OUT / f"heldout_{name}.json", "w"))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

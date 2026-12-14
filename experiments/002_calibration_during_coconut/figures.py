"""Section 5's three figures (PNG and PDF in figures/).

Usage (from this folder): python figures.py [penalty_after_training | penalty_final_stage | penalty_confidences]
(all three if none is named). penalty_after_training reads analyze.py's results (short, long_300, long_1000,
long_2500); the other two read the runs' logs.
"""

import json
import math
import random
import sys
import textwrap
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "outputs/002/runs"
RERUN_RUNS = HERE.parents[1] / "outputs/002/rerun001/runs"
OUT = HERE / "figures"
GRAY, TEAL, BLUE = "#8c8c8c", "#138d7f", "#9cc4f2"
SETS = [("test", "GSM8k test (1,319 problems)", TEAL, "o"),
        ("heldout_C", "Held-out GSM8K-Aug (1,200 problems)", "#d98c1f", "s")]
LAST_STAGE = [  # (run name without the seed, label, color, seeds)
    ("margin_r0.1", "Margin penalty, r = 0.1", BLUE, range(5)),
    ("margin_r0.3", "Margin penalty, r = 0.3", "#5c9fea", range(2)),
    ("margin_r1", "Margin penalty, r = 1", "#257de0", range(2)),
    ("margin_r3", "Margin penalty, r = 3", "#0b3d91", range(2)),
    ("margin_r1_detached", "Margin penalty, r = 1, thoughts detached", "#f47230", range(2)),
    ("brier_own_r1", "Brier on the answer probability, r = 1", "#9b3fc4", range(2)),
]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.axisbelow": True})


def frame(fig, title, subtitle, left, room=0.0, bottom=None):
    """Bold takeaway title and a grey subtitle of at most two lines on top; `room` (inches) above the panels for their
    titles; `bottom` (inches) below them for a legend."""
    lines = textwrap.wrap(subtitle, 150)
    h = fig.get_figheight()
    fig.subplots_adjust(left=left, right=0.98, top=1 - (0.5 + 0.15 * len(lines) + room) / h,
                        **({} if bottom is None else {"bottom": bottom / h}))
    fig.text(0.01, 0.995, title, ha="left", va="top", fontweight="bold", fontsize=10, transform=fig.transFigure)
    fig.text(0.01, 0.995 - 0.3 / h, "\n".join(lines), ha="left", va="top", fontsize=8, color="#666666",
             transform=fig.transFigure, linespacing=1.3)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    print("wrote", OUT / f"{name}.png")


def change_axes(axes, rows):
    """The two change-from-control panels shared by the first two figures: AUROC, and accuracy in points."""
    for ax, xlabel in zip(axes, ["Change in AUROC of a probe on the last thought", "Change in accuracy (points)"]):
        ax.axvline(0, color="#a0a0a0", lw=0.8, zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(rows[::-1])


def penalty_after_training():
    """Penalty minus control after training: the fresh probe's AUROC and accuracy on GSM8k test and held-out set C."""
    rows = [("short", "Short full-thought training, 300 steps"), ("long_300", "Long full-thought training, 300 steps"),
            ("long_1000", "Long full-thought training, 1,000 steps"),
            ("long_2500", "Long full-thought training, 2,500 steps")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 0.55 * len(rows) + 1.9), sharey=True, gridspec_kw={"wspace": 0.1})
    for i, (name, _) in enumerate(rows):
        result = json.load(open(HERE / "results" / f"{name}.json"))
        for k, (s, plain, color, marker) in enumerate(SETS):
            y = len(rows) - 1 - i + 0.14 * (1 - 2 * k)
            for ax, measure, scale in zip(axes, ("auroc", "accuracy"), (1, 100)):
                d = result[s]["penalty minus control"][measure]
                ax.plot([x * scale for x in d["ci95"]], [y, y], color=color, lw=1.6, solid_capstyle="butt")
                ax.scatter([d["difference"] * scale], [y], color=color, marker=marker, s=28, zorder=3,
                           label=plain if i == 0 else None)
    change_axes(axes, [label for _, label in rows])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    frame(fig, "Penalty after training slightly improves AUROC but lowers accuracy", "Change relative to no penalty, "
          "starting from COCONUT after 2 (short) or 13 (long) epochs with all six thoughts. Bars show 95% intervals.",
          left=0.25, room=0.05, bottom=0.95)
    save(fig, "penalty_after_training")


def penalty_final_stage():
    """Each penalty trained through the final stage against the control with its seed, from refits.json: on A2, the
    AUROC of the probe refitted on A1 and the share answered right, each averaged over the 4 refits of the run's last
    epoch, minus the control's at the same refits. One dot per seed."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 0.5 * len(LAST_STAGE) + 1.9), sharey=True, gridspec_kw={"wspace": 0.1})
    labels = []
    for i, (m, plain, color, seeds) in enumerate(LAST_STAGE):
        epochs = set()
        for seed in seeds:
            pen = json.load(open(RUNS / f"{m}_s{seed}" / "refits.json"))
            con = {r["epoch"]: r for r in json.load(open(RUNS / f"control_s{seed}" / "refits.json"))}
            last = [r for r in pen if r["epoch"] > pen[-1]["epoch"] - 1]
            assert len(last) == 4, (m, seed)
            epochs.add(round(pen[-1]["epoch"]) - 12)  # the final stage starts after epoch 12
            for ax, key, scale in zip(axes, ("A2_auroc_new", "A2_label_accuracy"), (1, 100)):
                v = scale * sum(r[key] - con[r["epoch"]][key] for r in last) / 4
                ax.scatter([v], [len(LAST_STAGE) - 1 - i], color=color, s=30, zorder=3, edgecolor="white", lw=0.5)
        ended = "all 13 epochs" if epochs == {13} else f"stopped after {' and '.join(map(str, sorted(epochs)))} epochs"
        labels.append(f"{plain}\n{ended}, {len(seeds)} seeds")
    change_axes(axes, labels)
    for ax in axes:
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, max(hi, -0.08 * lo))  # keep 0 inside, with a little room right of it
    frame(fig, "Penalties during the final stage lower accuracy and do not improve AUROC", "Change relative to no "
          "penalty (same seed) over each run's final epoch, on 2,000 held-out GSM8K-Aug problems. Each dot is one seed.",
          left=0.3, room=0.05)
    save(fig, "penalty_final_stage")


N_MICRO = math.ceil(340_784 / 32)  # micro-batches per epoch
REFIT_STEPS = [0] + [round(N_MICRO * q / 16) for q in (1, 2, 3)]  # steps of an epoch right after a probe refit
LATE = range(19, 25)  # the last six epochs


def step_measures(z, y):
    """One penalty step, from the in-force probe's logits z and the labels y of its 16 problems (c = sigmoid(z)):
    separation (mean c on right minus mean c on wrong), AUROC of z (ties count half), and the share of c below 0.05 or
    above 0.95. The first two are None when the 16 are all right or all wrong."""
    c = [1 / (1 + math.exp(-v)) for v in z]
    extreme = sum(ci < 0.05 or ci > 0.95 for ci in c) / len(c)
    right = [(v, ci) for v, ci, yi in zip(z, c, y) if yi > 0.5]
    wrong = [(v, ci) for v, ci, yi in zip(z, c, y) if yi < 0.5]
    if not right or not wrong:
        return None, None, extreme
    sep = sum(ci for _, ci in right) / len(right) - sum(ci for _, ci in wrong) / len(wrong)
    auroc = sum((a > b) + 0.5 * (a == b) for a, _ in right for b, _ in wrong) / (len(right) * len(wrong))
    return sep, auroc, extreme


def quarters(run):
    """The late epochs' quarter epochs (24): for each, a list over its steps of (steps since the refit, separation,
    AUROC, extreme share)."""
    out = []
    for e in LATE:
        rows = [json.loads(x) for x in open(RUNS / run / "steps" / f"epoch_{e}.jsonl")]
        assert [r["step"] for r in rows] == list(range(2663)), (run, e)
        for q in range(4):
            start, end = REFIT_STEPS[q], (REFIT_STEPS + [len(rows)])[q + 1]
            out.append([(r["step"] - start, *step_measures(r["z"], r["y"])) for r in rows[start:end]])
    return out


def mean_ci(units, stat, n_boot=1000):
    """stat(units) and its 95% percentile interval from resampling the units (here quarter epochs or refits)."""
    rng = random.Random(0)
    boots = sorted(stat([rng.choice(units) for _ in units]) for _ in range(n_boot))
    return stat(units), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def binned(units, k, edges, scale):
    """Per bin of steps [lo, hi): the mean of measure k (1 separation, 2 AUROC, 3 extreme share) over all the units'
    steps in the bin, with a 95% interval from resampling the units (seeds or quarter epochs)."""
    per = [[(sum(x[k] for x in u if lo <= x[0] < hi and x[k] is not None),
             sum(1 for x in u if lo <= x[0] < hi and x[k] is not None)) for lo, hi in zip(edges, edges[1:])]
           for u in units]
    return [mean_ci([p[b] for p in per], lambda us: scale * sum(v for v, _ in us) / sum(n for _, n in us))
            for b in range(len(edges) - 1)]


def penalty_confidences():
    """The probe the margin penalty trains against, on each step's 16 penalty problems: the share of its confidences
    below 0.05 or above 0.95, and their AUROC. Top: after long training (300 steps, seeds 0-9; one probe throughout).
    Bottom: the last six epochs of the final stage (margin r = 0.1 and its controls, seeds 0 and 1), by steps since the
    quarter-epoch refit. Bins of 20 steps; bands: 95% intervals over seeds (top) or quarter epochs (bottom)."""

    def after(arm):
        out = []
        for i in range(10):
            log = torch.load(RERUN_RUNS / f"gpt2_{arm}_s{i}_d100" / "penalty_log.pt", weights_only=False)
            assert [r["step"] for r in log] == list(range(1, 301))
            out.append([(r["step"] - 1, *step_measures(r["z"], r["y"])) for r in log])
        return out

    rows = [("After training", list(range(0, 301, 20)),
             [(after("control"), "No penalty", GRAY), (after("margin_frozen_r1"), "Margin penalty after training, "
                                                       "r = 1", TEAL)], "Training steps (one probe throughout)"),
            ("During COCONUT's final stage", list(range(0, 641, 20)) + [666],
             [(quarters(f"{m}_s0") + quarters(f"{m}_s1"), plain, color) for m, plain, color in
              (("control", "No penalty", GRAY), ("margin_r0.1", "Margin penalty during the final stage, r = 0.1",
                                                 BLUE))], "Training steps since the probe was refitted")]
    panels = [(3, "Confidences below 5%\nor above 95% (%)", 100, (0, 100)), (2, "AUROC of the confidences", 1, (0.8, 1.0))]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), gridspec_kw={"wspace": 0.25, "hspace": 0.6})
    for row, (name, edges, arms, xlabel) in zip(axes, rows):
        xs = [(lo + 1 + hi) / 2 for lo, hi in zip(edges, edges[1:])]
        for units, plain, color in arms:
            for ax, (k, ylabel, scale, lim) in zip(row, panels):
                pts = binned(units, k, edges, scale)
                ax.fill_between(xs, [p[1] for p in pts], [p[2] for p in pts], color=color, alpha=0.3, lw=0)
                ax.plot(xs, [p[0] for p in pts], color=color, lw=1.6, label=plain)
                ax.set_ylabel(ylabel)
                ax.set_ylim(*lim)
                ax.set_xlim(0, edges[-1])
                ax.set_xlabel(xlabel)
        row[0].set_title(name, loc="left", fontweight="bold", fontsize=9.5)
    for ax, (_, _, _, lim), frac in zip(axes[0], panels, (0.3, 0.97)):  # 125 batches of 16 per pass over A2
        ax.axvline(125.5, color="#a0a0a0", lw=0.9, ls=":", zorder=1)
        ax.text(130, lim[0] + frac * (lim[1] - lim[0]), "all subsequent\nproblems are repeats", fontsize=7.5,
                color="#666666", va="center" if frac < 0.5 else "top")
    handles, labels = [], []
    for ax in axes[:, 0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    frame(fig, "The margin penalty makes confidences extreme and improves AUROC only on repeated problems",
          "Confidence of the penalty's probe on each training step's penalty problems. Shaded bands show 95% intervals.",
          left=0.09, room=0.2, bottom=1.0)
    save(fig, "penalty_confidences")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["penalty_after_training", "penalty_final_stage", "penalty_confidences"]:
        globals()[name]()

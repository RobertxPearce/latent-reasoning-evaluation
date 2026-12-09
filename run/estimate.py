"""How long, and how much, task 2 with Llama 3.2 1B would take, from the Llama pilot's timings.

    python run/estimate.py                 # after python run/pilots/pilot_llama.py
    python run/estimate.py --price 2.59    # the $ per hour of the GPU the pilot ran on
    python run/estimate.py --pilot pilot-llama-3.2-1b-icl --full full-llama-3.2-1b-icl

Assumes the full Llama runs use the schedule of configs/full-llama-3.2-1b/ (epochs, curriculum, validation) on all of
GSM8k-Aug, and that task 2 then tests each model on MATH and on E2H-GSM8K with every number of examples in SHOTS
(run/common.py), as run/task2_icl/task2_llama.py does.

Training: each epoch's measured training time (the pilot's last epoch at the same curriculum stage) times the ratio of
full to pilot problems, plus validation scaled by the number of validation problems, plus building the epoch's data
and saving checkpoints (the pilot's measured time, not scaled: a small underestimate). Testing: the pilot's seconds
per problem, which include loading the model, so that part is an overestimate. Only valid for the GPU the pilot ran
on, and best when the pilot and the full runs have the same batch size.
"""

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from common import METHODS, REPO_ROOT, SHOTS

sys.path.insert(0, str(REPO_ROOT / "src"))
from lre.training.config import TrainConfig  # noqa: E402
from lre.training.loop import read_log  # noqa: E402

PILOT_SUITE = "pilot-llama-3.2-1b"  # the defaults; --pilot and --full change them
FULL_SUITE = "full-llama-3.2-1b"
STEP_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)  (\S+)(.*)$")
TEST_FILES = {"math": "data/math.json", "e2h": "data/e2h_gsm8k.json"}


def n_records(path: str) -> int:
    return len(json.loads((REPO_ROOT / path).read_text()))


def stage_key(cfg: TrainConfig, stage: int) -> int:
    """Every stage after the last replaced step trains the same sequences: one key for all of them."""
    return min(stage, cfg.max_latent_stage + 1) if cfg.method == "coconut" else 0


def training_hours(method: str) -> tuple[float, float]:
    """(hours to train the full model, the pilot's peak GPU memory in GB)."""
    pilot_cfg = TrainConfig.from_yaml(REPO_ROOT / f"configs/{PILOT_SUITE}/{method}.yaml")
    full_cfg = TrainConfig.from_yaml(REPO_ROOT / f"configs/{FULL_SUITE}/{method}.yaml")
    log = read_log(REPO_ROOT / pilot_cfg.save_path / pilot_cfg.name)
    if not log or "train_seconds" not in log[max(log)]:
        raise SystemExit(f"no timings for {pilot_cfg.name}: run python run/pilots/pilot_llama.py first")

    # The pilot's last epoch at each stage (the first epoch of a run also warms up the GPU)
    measured = {stage_key(pilot_cfg, r["stage"]): r for _, r in sorted(log.items())}

    n_val_pilot = n_records(pilot_cfg.val_path)
    if pilot_cfg.max_val_examples is not None:
        n_val_pilot = min(n_val_pilot, pilot_cfg.max_val_examples)
    if pilot_cfg.batch_size_training != full_cfg.batch_size_training:
        print(f"Warning: {method}'s pilot batch size isn't the full run's: the estimate is rougher")
    # Scaled by problems, so that it still holds roughly when the batch sizes differ
    pilot_problems = min(n_records(pilot_cfg.train_path), pilot_cfg.max_train_examples or math.inf)
    train_scale = n_records(full_cfg.train_path) / pilot_problems
    val_scale = n_records(full_cfg.val_path) / n_val_pilot

    seconds = 0.0
    for epoch in range(full_cfg.resume, full_cfg.num_epochs):
        key = stage_key(full_cfg, full_cfg.stage(epoch))
        if key not in measured:
            raise SystemExit(f"the pilot of {method} has no epoch at stage {key}")
        r = measured[key]
        other = r["seconds"] - r["train_seconds"] - r["val_seconds"]  # building the epoch's data, saving checkpoints
        seconds += r["train_seconds"] * train_scale + r["val_seconds"] * val_scale + other
    peak = max((r.get("peak_gpu_gb") or 0) for r in log.values())
    return seconds / 3600, peak


def seconds_per_problem() -> dict[tuple[str, str], float]:
    """{(method, data): seconds per problem} from the pilot's predict steps, in any job log in logs/ (the pilot's own
    is logs/pilot_llama.log or logs/pilot_llama_icl.log; before run/ was reorganized, logs/<pilot suite>.log)."""
    paths = sorted((REPO_ROOT / "logs").glob("*.log"))
    per = defaultdict(list)
    for path in paths:
        steps = [m.groups() for m in map(STEP_LINE.match, path.read_text(errors="replace").splitlines()) if m]
        for (start, script, args), (end, _, _) in zip(steps, steps[1:]):
            argv = args.split()
            if script != "scripts/predict.py":
                continue
            run = argv[0]
            if run.startswith(f"{PILOT_SUITE}/"):
                method = run.removeprefix(f"{PILOT_SUITE}/")
            elif run.startswith("gsm-") and run.endswith(f"-{PILOT_SUITE}"):  # logs from before the runs were renamed
                method = run.removeprefix("gsm-").removesuffix(f"-{PILOT_SUITE}")
            else:
                continue
            data, limit = argv[argv.index("--data") + 1], int(argv[argv.index("--limit") + 1])
            took = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
            if took < 2 * 3600:  # longer: the job stopped there and was started again later
                per[(method, data)].append(took / limit)
    if not per:
        raise SystemExit(f"no timed tests of {PILOT_SUITE} in logs/: run its pilot first (run/pilots/)")
    return {k: sum(v) / len(v) for k, v in per.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--price", type=float, default=1.99, help="$ per GPU-hour of the GPU the pilot ran on")
    parser.add_argument("--pilot", default=PILOT_SUITE, help="the pilot suite (configs/<suite>/)")
    parser.add_argument("--full", default=FULL_SUITE, help="the suite to estimate (configs/<suite>/)")
    args = parser.parse_args()
    globals().update(PILOT_SUITE=args.pilot, FULL_SUITE=args.full)

    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU here"
    except ImportError:
        gpu = "unknown"
    print(f"Estimate for {FULL_SUITE} from {PILOT_SUITE} ({gpu}; only valid for the GPU the pilot ran on)\n")

    per_problem = seconds_per_problem()
    total = 0.0
    print(f"{'':10} {'train h':>8} {'test h':>7} {'peak GB':>8}")
    for method in METHODS:
        train_h, peak = training_hours(method)
        test_h = sum(per_problem.get((method, data), 0) * n_records(path) * len(SHOTS)
                     for data, path in TEST_FILES.items()) / 3600
        total += train_h + test_h
        print(f"{method:10} {train_h:8.1f} {test_h:7.1f} {peak:8.1f}")

    print(f"\nGPU time: {total:.0f} h, ${total * args.price:,.0f} at ${args.price:.2f}/h")
    print(f"With 20% more for setup and idle time: {total * 1.2:.0f} h, ${total * 1.2 * args.price:,.0f}")


if __name__ == "__main__":
    main()

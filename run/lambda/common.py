"""Shared by the scripts in run/lambda/: the steps of the three tasks, and how each step is run."""

from __future__ import annotations  # an old Python should reach the message about it, in `job`

import fcntl
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
METHODS = ("cot", "no-cot", "coconut")  # COCONUT last: it starts from the CoT model


def setting(name: str) -> str:
    """A setting from run/slurm/config.sh, so that Lambda and the cluster always use the same ones."""
    text = (REPO_ROOT / "run/slurm/config.sh").read_text()
    match = re.search(rf'^{name}="?([^"#\n]*)"?', text, re.MULTILINE)
    if match is None:
        raise SystemExit(f"{name} not found in run/slurm/config.sh")
    return match.group(1).strip()


N_CALIBRATION = int(setting("N_CALIBRATION"))
SHOTS = setting("SHOTS").split()


@contextmanager
def job(name: str, offline: bool = True, gpu: bool = True):
    """Gives a function that runs one Python file: run("scripts/train.py", "configs/easy-gpt2/gsm-cot.yaml").

    Everything is shown on the screen and added to logs/<name>.log. The first step that fails stops the job. Prints
    "<NAME> OK" at the end, only if every step worked. Only one job can run at a time: two would write to the same
    folders. `offline`: use the files setup.py downloaded.
    """
    os.chdir(REPO_ROOT)  # so it can be started from any folder
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("wrong Python. Run first:  source ~/miniforge3/bin/activate lre")
    if gpu and not os.environ.get("ALLOW_CPU"):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("PyTorch sees no GPU: training would run on the CPU for weeks")

    # /tmp: the lock is for this machine. Each step inherits it, so it is held for as long as any step is running.
    lock = open("/tmp/lre-job.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another job is running on this machine: wait for it, or stop it with Ctrl+C in its window")

    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src")] + [p for p in [env.get("PYTHONPATH")] if p])
    if offline:
        env["HF_HUB_OFFLINE"] = "1"

    Path("logs").mkdir(exist_ok=True)
    with open(f"logs/{name}.log", "ab") as log:

        def write(data: bytes) -> None:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
            log.write(data)
            log.flush()

        def run(script: str, *args) -> None:
            command = [sys.executable, script, *map(str, args)]
            write(f"\n{datetime.now():%Y-%m-%d %H:%M:%S}  {script} {' '.join(command[2:])}\n".encode())
            step = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    pass_fds=[lock.fileno()])
            try:
                while data := step.stdout.read1():
                    write(data)
                code = step.wait()
            except KeyboardInterrupt:  # Ctrl+C reaches the step too: let it end before giving up the lock
                step.wait()
                write(f"\n{name.upper()} STOPPED. Run the same command again to continue.\n".encode())
                raise SystemExit(130)
            if code != 0:
                write(f"\n{name.upper()} FAILED in {script}. Fix the cause, then run the same command again.\n".encode())
                raise SystemExit(1)

        yield run
        write(f"\n{name.upper()} OK\n".encode())


def check_data() -> None:
    """Stop unless setup.py has finished, with the current N_CALIBRATION."""
    data = REPO_ROOT / "data"
    if not (data / "math_demos.json").exists() or not (data / "config.json").exists():
        raise SystemExit("data/ isn't ready. Run first:  python run/lambda/setup.py")
    made_with = json.loads((data / "config.json").read_text()).get("n_calibration", 0)
    if made_with != N_CALIBRATION:
        raise SystemExit(
            f"data/ was made with N_CALIBRATION={made_with}, but run/slurm/config.sh says {N_CALIBRATION}. Set it back, "
            "or make the data again (which means training every model again)."
        )


# The steps of each part. `limit`: only the first N problems (the pilot).


def limit_args(limit: int | None) -> list:
    return [] if limit is None else ["--limit", limit]


def train(run, suite: str) -> None:
    check_data()
    for method in METHODS:
        run("scripts/train.py", f"configs/{suite}/gsm-{method}.yaml")


def task1(run, suite: str = "easy-gpt2", limit: int | None = None) -> None:
    for method in METHODS:
        run("scripts/predict.py", f"gsm-{method}-{suite}", "--data", "e2h", *limit_args(limit))
    run("scripts/task1_generalization.py", "--suite", suite)


def task2(run, suite: str = "full-gpt2", limit: int | None = None) -> None:
    for method in METHODS:
        for shots in SHOTS:
            run("scripts/predict.py", f"gsm-{method}-{suite}", "--data", "math", "--shots", shots, *limit_args(limit))
    run("scripts/task2_icl.py", "--suite", suite, "--shots", *SHOTS)


def task3(run, suite: str, limit: int | None = None) -> None:
    for method in METHODS:
        run("scripts/predict.py", f"gsm-{method}-{suite}", "--data", "e2h", *limit_args(limit))
        if N_CALIBRATION > 0:
            run("scripts/predict.py", f"gsm-{method}-{suite}", "--data", "calibration", *limit_args(limit))

    fit = ["--fit-on", "calibration" if N_CALIBRATION > 0 else "cv"]
    if N_CALIBRATION > 0 and suite.startswith("easy-"):
        # The easy models' probe is fit on the lengths they were trained on, then tested on longer problems
        fit += ["--fit-max-steps", 2]
    # Task 2's MATH outputs exist for the full models only (and the pilot's)
    math = [] if suite.startswith("easy-") else ["--shots", *SHOTS]
    run("scripts/task3_calibration.py", "--suite", suite, *fit, *math)

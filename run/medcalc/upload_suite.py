"""Send a finished suite's best checkpoints and its answers from the Mac to a GPU machine, to test the models there
without training them again. Run on the Mac, from anywhere, after the repo is cloned on the GPU machine:

    python run/medcalc/upload_suite.py full-llama-3.2-1b --vast --ip 213.181.111.2 --port 41234
    python run/medcalc/upload_suite.py full-llama-3.2-1b --ip 150.136.64.243            # Lambda

The same machines and options as run/save_results.py (Lambda: ubuntu, /lambda/nfs/lre/latent-reasoning-evaluation,
~/.ssh/macbook-lambda.pem; vast.ai: root, ~/latent-reasoning-evaluation).

Sends, for CoT, No-CoT and COCONUT:
    checkpoints/<suite>/<method>/   config.yaml, log.jsonl and the best checkpoint (~5 GB each for Llama 3.2 1B)
    outputs/<suite>/<method>/       every answer already made, so scripts/predict.py skips those tests
Each checkpoint's modification time is then set on the GPU machine to the one its answers record (the Mac's copies
lost the fraction of a second), as predict.py checks it. If the copy stops, run the same command again.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for save_results.py
from save_results import LAMBDA, METHODS, REPO, VAST  # noqa: E402


def recorded_checkpoint(suite: str, method: str) -> tuple[str, float]:
    """(checkpoint file name, modification time) that every answer of this model was made with."""
    metas = [json.loads(p.read_text()) for p in (REPO / "outputs" / suite / method).glob("*/meta.json")]
    found = {(f"checkpoint_{m['epoch']}", m["checkpoint_mtime"]) for m in metas}
    if len(found) != 1:
        raise SystemExit(f"outputs/{suite}/{method} has answers from {len(found)} checkpoints, not one: {found}")
    return found.pop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", help="e.g. full-llama-3.2-1b")
    parser.add_argument("--ip", required=True)
    parser.add_argument("--vast", action="store_true", help="a vast.ai instance instead of Lambda")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--user")
    parser.add_argument("--root", help="the repo's folder on the GPU machine")
    parser.add_argument("--key", help="the SSH key file")
    args = parser.parse_args()
    preset = VAST if args.vast else LAMBDA
    user, root, key = args.user or preset["user"], args.root or preset["root"], args.key or preset["key"]

    host = f"{user}@{args.ip}"
    shell = ["ssh", "-p", str(args.port)] + (["-i", str(Path(key).expanduser())] if key else [])

    def remote(command: str) -> str:
        result = subprocess.run([*shell, host, f"cd {root} && {command}"], stdout=subprocess.PIPE, text=True)
        if result.returncode:
            raise SystemExit("that failed on the GPU machine (see the message above)")
        return result.stdout

    remote("test -f pyproject.toml || { echo 'the repo is not cloned there'; exit 1; }")
    if not remote("command -v rsync || true").strip():
        raise SystemExit("rsync isn't installed on the GPU machine: run there  apt-get install -y rsync")

    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # keep the Mac awake until this ends
    plan = {m: recorded_checkpoint(args.suite, m) for m in METHODS}
    for method, (checkpoint, mtime) in plan.items():
        run = f"{args.suite}/{method}"
        folder = REPO / "checkpoints" / run
        files = [folder / "config.yaml", folder / "log.jsonl", folder / checkpoint]
        for f in files:
            if not f.exists():
                raise SystemExit(f"{f} not found on the Mac")
        remote(f"mkdir -p checkpoints/{run} outputs/{run}")
        print(f"Sending {run}: {checkpoint} and its answers", flush=True)
        for sources, target in ((files, f"checkpoints/{run}/"),
                                ([f"{REPO / 'outputs' / run}/"], f"outputs/{run}/")):
            sent = subprocess.run(["rsync", "-rt", "--partial", "--progress", "-e", shlex.join(shell),
                                   *map(str, sources), f"{host}:{root}/{target}"])
            if sent.returncode:
                raise SystemExit("the copy stopped. Run the same command again to continue")
        # Set and read back by Python, as predict.py reads it
        path = f"checkpoints/{run}/{checkpoint}"
        there = float(remote(f"python3 -c \"import os; os.utime('{path}', ({mtime!r}, {mtime!r})); "
                             f"print(repr(os.stat('{path}').st_mtime))\""))
        if there != mtime:
            raise SystemExit(f"{run}/{checkpoint}: modification time {there!r} there, the answers say {mtime!r}")

    print("\nUPLOAD OK. On the GPU machine:  python run/medcalc/medcalc_llama.py")


if __name__ == "__main__":
    main()

"""Runs a list of jobs on one GPU, a few at a time, each pinned to its own CPU cores.

Usage (from this folder): python launch.py SCRIPT JOBS --gpu N --slots K [--cores C] [--first-core F]
  SCRIPT: e.g. 001_calibration_through_thoughts/train.py. JOBS: a text file, one argument string for it per line:
    001_calibration_through_thoughts/jobs/short.txt       for 001's train.py
    002_calibration_during_coconut/jobs/long.txt          for rerun001.py
    002_calibration_during_coconut/jobs/final_stage.txt   for train_long.py
  Run the script with --measure-lambda first. Finished runs are skipped, so a list can be started again.
Each job's output goes to outputs/logs/.
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("script", type=Path)
    p.add_argument("jobs", type=Path)
    p.add_argument("--gpu", required=True)
    p.add_argument("--slots", type=int, required=True)
    p.add_argument("--cores", type=int, default=6)
    p.add_argument("--first-core", type=int, default=0)
    a = p.parse_args()
    logs = Path(__file__).resolve().parents[1] / "outputs/logs"
    logs.mkdir(parents=True, exist_ok=True)
    todo = queue.Queue()
    for line in a.jobs.read_text().splitlines():
        todo.put(line)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu}

    def worker(slot):
        first = a.first_core + slot * a.cores
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            with open(logs / f"{a.script.stem}_{job.replace('--', '').replace(' ', '_')}.log", "a") as f:
                code = subprocess.call(["taskset", "-c", f"{first}-{first + a.cores - 1}", sys.executable,
                                        a.script.name, *job.split()],
                                       cwd=a.script.resolve().parent, env=env, stdout=f, stderr=subprocess.STDOUT)
            print(f"exit {code}: {job}", flush=True)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(a.slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()

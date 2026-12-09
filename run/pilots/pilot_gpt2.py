"""Everything on tiny data, to check that it all runs. Its numbers mean nothing.  python run/pilots/pilot_gpt2.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import job, task1, task2, task3, train  # noqa: E402

if __name__ == "__main__":
    with job() as run:
        train(run, "pilot-gpt2")
        task1(run, "pilot-gpt2", limit=30)
        task2(run, "pilot-gpt2", limit=30)
        task3(run, "pilot-gpt2", limit=30)

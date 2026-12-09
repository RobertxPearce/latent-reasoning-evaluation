"""Task 2, in-context learning: train the 3 full-data models, test them on MATH.  python run/task2_icl/task2_gpt2.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import job, task2, train  # noqa: E402

if __name__ == "__main__":
    with job() as run:
        train(run, "full-gpt2")
        task2(run)

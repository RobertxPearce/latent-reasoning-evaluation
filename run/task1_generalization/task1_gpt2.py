"""Task 1, easy-to-hard generalization: train the 3 easy models, test them on E2H.  python run/task1_generalization/task1_gpt2.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import job, task1, train  # noqa: E402

if __name__ == "__main__":
    with job() as run:
        train(run, "easy-gpt2")
        task1(run)

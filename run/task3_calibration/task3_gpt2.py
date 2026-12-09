"""Task 3, calibration: confidence probes on finished models. Trains no language models.

    python run/task3_calibration/task3_gpt2.py easy-gpt2              the easy models (after task 1)
    python run/task3_calibration/task3_gpt2.py full-gpt2              the full-data models (after task 2)
    python run/task3_calibration/task3_gpt2.py easy-gpt2 full-gpt2    both
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import job, task3  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suites", nargs="+", choices=["easy-gpt2", "full-gpt2"])
    args = parser.parse_args()

    with job() as run:
        for suite in args.suites:
            task3(run, suite)

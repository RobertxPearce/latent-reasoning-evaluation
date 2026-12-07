"""Task 3, calibration: confidence probes on finished models. Trains no language models.

    python run/lambda/task3.py easy-gpt2              the easy models (after task 1)
    python run/lambda/task3.py full-gpt2              the full-data models (after task 2)
    python run/lambda/task3.py easy-gpt2 full-gpt2    both
"""

import argparse

from common import job, task3

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suites", nargs="+", choices=["easy-gpt2", "full-gpt2"])
    args = parser.parse_args()

    with job("task3") as run:
        for suite in args.suites:
            task3(run, suite)

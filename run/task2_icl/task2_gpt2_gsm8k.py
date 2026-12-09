"""Task 2 on GSM8K: the full-data models on E2H with examples. No training.  python run/task2_icl/task2_gpt2_gsm8k.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import METHODS, job  # noqa: E402

SHOTS = ("1", "2", "4")  # with no examples, the E2H scores are already there (tasks 1 and 3)

if __name__ == "__main__":
    with job() as run:
        for method in METHODS:
            for shots in SHOTS:
                run("scripts/predict.py", f"gsm-{method}-full-gpt2", "--data", "e2h", "--shots", shots)
        run("scripts/task2_icl.py", "--suite", "full-gpt2", "--data", "e2h", "--shots", "0", *SHOTS)

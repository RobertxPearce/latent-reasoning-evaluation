"""Task 2 on GSM8K: the full-data models on E2H with examples. No training.  python run/lambda/task2_gsm8k.py"""

from common import METHODS, job

SHOTS = ("1", "2", "4")  # with no examples, the E2H scores are already there (tasks 1 and 3)

if __name__ == "__main__":
    with job("task2_gsm8k") as run:
        for method in METHODS:
            for shots in SHOTS:
                run("scripts/predict.py", f"gsm-{method}-full-gpt2", "--data", "e2h", "--shots", shots)
        run("scripts/task2_icl.py", "--suite", "full-gpt2", "--data", "e2h", "--shots", "0", *SHOTS)

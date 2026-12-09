"""COCONUT from the base Llama 3.2 1B, without the CoT stage (configs/full-llama-3.2-1b-icl/gsm-coconut-base.yaml):
train it, then test it as task2_llama_icl.py tests the suite's COCONUT, with 0, 1, 2 and 4 examples on MATH and on
E2H-GSM8K, with answer-only examples and with examples written with thoughts.  python run/task2_icl/task2_llama_icl_coconut_base.py

Run it after task2_llama_icl.py, on the same machine: then the Task 2 tables are made again with its rows added
("coconut-base", "coconut-base-thoughts"). On a machine without the suite's other answers, the tables are left
for later (scripts/task2_icl.py on the Mac, once everything is copied there). ~20-22 h on an A100 80 GB. If it
stops, run it again: finished epochs and tests are kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import REPO_ROOT, SHOTS, check_data, job  # noqa: E402

SUITE = "full-llama-3.2-1b-icl"
RUN = f"gsm-coconut-base-{SUITE}"
SUITE_RUNS = [f"gsm-{method}-{SUITE}" for method in ("cot", "no-cot", "coconut")]

if __name__ == "__main__":
    with job(offline=False) as run:
        check_data()
        run("scripts/train.py", f"configs/{SUITE}/gsm-coconut-base.yaml")
        for data in ("math", "e2h"):
            for shots in SHOTS:
                run("scripts/predict.py", RUN, "--data", data, "--shots", shots)
                if int(shots):
                    run("scripts/predict.py", RUN, "--data", data, "--shots", shots, "--example-thoughts")

        if all((REPO_ROOT / "outputs" / r).is_dir() for r in SUITE_RUNS):
            for data in ("math", "e2h"):
                run("scripts/task2_icl.py", "--suite", SUITE, "--data", data, "--shots", *SHOTS)
        else:
            print(f"The suite's other answers aren't here: make the tables on the Mac with scripts/task2_icl.py "
                  f"--suite {SUITE} (--data math and --data e2h) once everything is copied", flush=True)

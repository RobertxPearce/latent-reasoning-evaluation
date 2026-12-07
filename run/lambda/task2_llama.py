"""Task 2 with Llama 3.2 1B: train the 3 models on all of GSM8k-Aug (configs/full-llama-3.2-1b/), then test them with 0, 1, 2
and 4 examples on MATH and on E2H-GSM8K.  python run/lambda/task2_llama.py

Needs `hf auth login` with access to meta-llama/Llama-3.2-1B, after python run/lambda/setup.py. Writes
results/full-llama-3.2-1b/task2_icl.csv (MATH) and task2_icl_e2h.csv (E2H-GSM8K). If it stops, run it again: finished
epochs and tests are kept.
"""

from common import METHODS, SHOTS, job, train

SUITE = "full-llama-3.2-1b"

if __name__ == "__main__":
    with job("task2_llama", offline=False) as run:
        train(run, SUITE)
        for data in ("math", "e2h"):
            for method in METHODS:
                for shots in SHOTS:
                    run("scripts/predict.py", f"gsm-{method}-{SUITE}", "--data", data, "--shots", shots)
            run("scripts/task2_icl.py", "--suite", SUITE, "--data", data, "--shots", *SHOTS)

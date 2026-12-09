"""Task 2 with Llama 3.2 1B trained to use in-context examples (configs/full-llama-3.2-1b-icl/, docs/icl_training.md):
train the 3 models on all of GSM8k-Aug, then test them with 0, 1, 2 and 4 examples on MATH and on E2H-GSM8K. COCONUT
is tested twice with examples: answer-only examples (as the other suites) and examples written with thoughts (as it
was trained).  python run/task2_icl/task2_llama_icl.py

Run run/pilots/pilot_llama_icl.py first. Needs `hf auth login` with access to meta-llama/Llama-3.2-1B, after
python run/setup.py. Writes results/full-llama-3.2-1b-icl/task2_icl.csv (MATH) and task2_icl_e2h.csv
(E2H-GSM8K). If it stops, run it again: finished epochs and tests are kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import METHODS, SHOTS, job, train  # noqa: E402

SUITE = "full-llama-3.2-1b-icl"

if __name__ == "__main__":
    with job(offline=False) as run:
        train(run, SUITE)
        for data in ("math", "e2h"):
            for method in METHODS:
                for shots in SHOTS:
                    run("scripts/predict.py", f"gsm-{method}-{SUITE}", "--data", data, "--shots", shots)
                    if method == "coconut" and int(shots):
                        run("scripts/predict.py", f"gsm-{method}-{SUITE}", "--data", data, "--shots", shots,
                            "--example-thoughts")
            run("scripts/task2_icl.py", "--suite", SUITE, "--data", data, "--shots", *SHOTS)

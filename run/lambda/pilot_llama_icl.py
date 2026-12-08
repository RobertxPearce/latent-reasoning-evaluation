"""Pilot of the ICL-trained Llama suite (configs/pilot-llama-3.2-1b-icl/): train the 3 models briefly on 4,000 problems
and test them on a few, to check that everything runs and fits in memory, then estimate the full run's cost. Its
accuracies mean nothing. ~30-45 min.  python run/lambda/pilot_llama_icl.py

Needs access to meta-llama/Llama-3.2-1B (hf auth login), after python run/lambda/setup.py. A different GPU price:
    python run/lambda/estimate.py --pilot pilot-llama-3.2-1b-icl --full full-llama-3.2-1b-icl --price 2.59
"""

from common import METHODS, SHOTS, job, train

SUITE = "pilot-llama-3.2-1b-icl"
LIMIT = 30  # problems per test

if __name__ == "__main__":
    with job(SUITE, offline=False) as run:
        run("run/lambda/pilot_llama.py", "--download")
        train(run, SUITE)
        for method in METHODS:
            for data in ("math", "e2h"):
                for shots in SHOTS:
                    run("scripts/predict.py", f"gsm-{method}-{SUITE}", "--data", data, "--shots", shots,
                        "--limit", LIMIT)
                    if method == "coconut" and int(shots):
                        run("scripts/predict.py", f"gsm-{method}-{SUITE}", "--data", data, "--shots", shots,
                            "--limit", LIMIT, "--example-thoughts")
        # Also ends the last predict step in the log, which estimate.py times
        run("scripts/task2_icl.py", "--suite", SUITE, "--shots", *SHOTS)
        run("run/lambda/estimate.py", "--pilot", SUITE, "--full", "full-llama-3.2-1b-icl")

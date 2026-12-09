"""Llama 3.2 1B pilot: train the 3 models briefly and test them on a few problems, to measure speed and memory, then
estimate task 2's cost with Llama. Its accuracies mean nothing. ~20-30 min.  python run/pilots/pilot_llama.py

Needs access to meta-llama/Llama-3.2-1B on Hugging Face (accept the license on its page), and on this machine:
    hf auth login
After python run/setup.py. A different GPU price:  python run/estimate.py --price 2.59
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import METHODS, SHOTS, job, train  # noqa: E402

MODEL = "meta-llama/Llama-3.2-1B"
SUITE = "pilot-llama-3.2-1b"
LIMIT = 30  # problems per test
DOWNLOAD = "--download"  # this file runs itself with it, so that the download is a step like the others

if sys.argv[1:] == [DOWNLOAD]:
    from huggingface_hub.errors import GatedRepoError
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(MODEL)
        AutoModelForCausalLM.from_pretrained(MODEL)
    except (GatedRepoError, OSError) as e:
        raise SystemExit(f"{e}\n\nCan't download {MODEL}: accept its license on huggingface.co, then run  hf auth login")
    print(f"{MODEL} downloaded")

elif __name__ == "__main__":
    with job(offline=False) as run:
        run("run/pilots/pilot_llama.py", DOWNLOAD)
        train(run, SUITE)
        for method in METHODS:
            for data in ("math", "e2h"):
                for shots in SHOTS:
                    run("scripts/predict.py", f"gsm-{method}-{SUITE}", "--data", data, "--shots", shots,
                        "--limit", LIMIT)
        # Also ends the last predict step in the log, which estimate.py times
        run("scripts/task2_icl.py", "--suite", SUITE, "--shots", *SHOTS)
        run("run/estimate.py")

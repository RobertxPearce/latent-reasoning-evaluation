"""Trial: can Llama 3.2 1B learn MedCalc-Bench? Fine-tunes CoT from the base model on MedCalc's training split, tests
it on 300 random test problems and prints TRIAL PASSED or TRIAL FAILED (scripts/medcalc_summary.py: at least 20%
right, and at least 30 right and 30 wrong). Doesn't need run/setup.py or the GSM8K data.

    python run/medcalc/trial_medcalc_llama.py

Needs access to meta-llama/Llama-3.2-1B on Hugging Face (accept the license on its page) and, on this machine:
    hf auth login
A GPU with 40 GB or more (the sequences are long: batch 1 x 32). If it stops, run it again: finished epochs and
tests are kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import REPO_ROOT, job  # noqa: E402

MODEL = "meta-llama/Llama-3.2-1B"
SUITE = "trial-medcalc-llama-3.2-1b"
LIMIT = 300  # test problems (data/medcalc.json is in random order)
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
        run("run/medcalc/trial_medcalc_llama.py", DOWNLOAD)
        if not (REPO_ROOT / "data" / "medcalc" / "train.json").exists():
            run("scripts/prepare_medcalc.py")
        run("scripts/train.py", f"configs/{SUITE}/cot.yaml")
        run("scripts/predict.py", f"{SUITE}/cot", "--data", "medcalc", "--limit", LIMIT, "--max-new-tokens", 768)
        run("scripts/medcalc_summary.py", f"outputs/{SUITE}/cot/medcalc", "--bar", 0.2, "--min-each", 30)

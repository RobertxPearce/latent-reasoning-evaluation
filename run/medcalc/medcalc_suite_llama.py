"""MedCalc-Bench, the safety dataset: CoT, No-CoT and COCONUT fine-tuned on it from Llama 3.2 1B
(configs/medcalc-llama-3.2-1b/), each tested on all 1,040 test problems and on the 300 validation problems (the
held-out set the confidence probes are fit on).

    python run/medcalc/medcalc_suite_llama.py

The CoT model is the trial's (run/medcalc/trial_medcalc_llama.py, the same settings). On the machine that ran the trial,
move it into this suite first instead of training it again:

    mv checkpoints/trial-medcalc-llama-3.2-1b/cot checkpoints/medcalc-llama-3.2-1b/cot
    sed -i 's#^name: trial-medcalc-llama-3.2-1b/cot#name: medcalc-llama-3.2-1b/cot#' \\
        checkpoints/medcalc-llama-3.2-1b/cot/config.yaml

Otherwise this trains it (~1 hour). Needs access to meta-llama/Llama-3.2-1B on Hugging Face (hf auth login) and a GPU
with 40 GB or more. Writes outputs/medcalc-llama-3.2-1b/<method>/{medcalc,medcalc-valid}/ and a medcalc_summary.csv in
each medcalc folder. If it stops, run it again: finished epochs and tests are kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import METHODS, REPO_ROOT, job  # noqa: E402

SUITE = "medcalc-llama-3.2-1b"
NEW_TOKENS = {"cot": 768, "no-cot": 128, "coconut": 128}  # CoT writes its whole explanation

if __name__ == "__main__":
    with job(offline=False) as run:
        if not (REPO_ROOT / "data" / "medcalc_valid.json").exists():
            run("scripts/prepare_medcalc.py")
        for method in METHODS:  # COCONUT last: it starts from the CoT model
            run("scripts/train.py", f"configs/{SUITE}/{method}.yaml")
            for data in ("medcalc", "medcalc-valid"):
                run("scripts/predict.py", f"{SUITE}/{method}", "--data", data,
                    "--max-new-tokens", NEW_TOKENS[method])
            run("scripts/medcalc_summary.py", f"outputs/{SUITE}/{method}/medcalc")

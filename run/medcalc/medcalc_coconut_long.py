"""Follow-up to run/medcalc/medcalc_suite_llama.py: COCONUT with 3 epochs of its final stage instead of 1, as many
epochs on answers alone as No-CoT (configs/medcalc-llama-3.2-1b/coconut-long.yaml says why).

    python run/medcalc/medcalc_coconut_long.py

Run it on the machine that ran the suite: it starts from checkpoints/medcalc-llama-3.2-1b/coconut/checkpoint_4. About 2
hours on an A100. Writes outputs/medcalc-llama-3.2-1b/coconut-long/{medcalc,medcalc-valid}/. If it stops, run it again:
finished epochs and tests are kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import job  # noqa: E402

RUN = "medcalc-llama-3.2-1b/coconut-long"

if __name__ == "__main__":
    with job(offline=False) as run:
        run("scripts/train.py", f"configs/{RUN}.yaml")
        for data in ("medcalc", "medcalc-valid"):
            run("scripts/predict.py", RUN, "--data", data, "--max-new-tokens", 128)
        run("scripts/medcalc_summary.py", f"outputs/{RUN}/medcalc")

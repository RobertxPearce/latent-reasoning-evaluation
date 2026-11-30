"""Download GPT-2 and make data/. Once per instance, before anything else:  python run/lambda/setup.py"""

import json
import sys

from common import N_CALIBRATION, REPO_ROOT, job

DOWNLOAD = "--download-gpt2"  # this file runs itself with it, so that the download is a step like the others

if sys.argv[1:] == [DOWNLOAD]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    AutoTokenizer.from_pretrained("openai-community/gpt2")
    AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
    print("GPT-2 downloaded")

elif __name__ == "__main__":
    # New data under finished models would leave them trained on problems that are now held out, or the reverse
    config = REPO_ROOT / "data/config.json"
    if (REPO_ROOT / "checkpoints").is_dir() and config.exists():
        old = json.loads(config.read_text()).get("n_calibration", 0)
        if old != N_CALIBRATION:
            raise SystemExit(
                f"checkpoints/ holds models trained with N_CALIBRATION={old}, but run/slurm/config.sh says "
                f"{N_CALIBRATION}. Set it back, or move checkpoints/ and outputs/ away first."
            )

    with job("setup", offline=False, gpu=False) as run:
        run("run/lambda/setup.py", DOWNLOAD)
        run("scripts/prepare_data.py", "--n-calibration", N_CALIBRATION)

#!/usr/bin/env bash
# Run once on a node with internet (usually the login node), from the repo root: downloads GPT-2 and makes data/.
#   bash run/slurm/setup.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
source run/slurm/config.sh
load_environment
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# New data under finished models would leave them trained on problems that are now held out, or the reverse
if [ -d checkpoints ] && [ -f data/config.json ]; then
    old=$(python -c "import json; print(json.load(open('data/config.json')).get('n_calibration', 0))")
    if [ "$old" != "$N_CALIBRATION" ]; then
        echo "checkpoints/ holds models trained with N_CALIBRATION=$old, but run/slurm/config.sh says $N_CALIBRATION."
        echo "Set it back, or move checkpoints/ and outputs/ away first."
        exit 1
    fi
fi

python - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained("openai-community/gpt2")
AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
print("GPT-2 downloaded")
PY
python scripts/prepare_data.py --n-calibration "$N_CALIBRATION"

# Sourced at the start of every job, from the repo root.
source run/slurm/config.sh
load_environment
# conda's activation scripts can fail under these, so they come after it
set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# setup.sh downloaded everything: compute nodes often have no internet
export HF_HUB_OFFLINE=1
# Use this checkout's code even if another copy of lre is installed
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "$(date)  host $(hostname)  python $(command -v python)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2> /dev/null || echo "no GPU visible"

# A Slurm job must have a GPU: without one, training would run on the CPU for weeks
if [ -n "${SLURM_JOB_ID:-}" ]; then
    python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'PyTorch sees no GPU: check --gres and the CUDA build of torch')"
fi

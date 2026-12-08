#!/usr/bin/env bash
# First step on a new Lambda (or vast.ai) instance: conda and the `lre` environment. Run from the repo root:
#   bash run/lambda/install.sh
#   source ~/miniforge3/bin/activate lre
# This one is bash because it installs the Python that the other scripts run on.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# vast.ai's images (root, no sudo) may lack these; Lambda has them. rsync: save_results.py copies with it
missing=$(for tool in wget rsync tmux; do command -v $tool >/dev/null || echo $tool; done)
if [ -n "$missing" ]; then
    if [ "$(id -u)" = 0 ]; then apt-get update && apt-get install -y $missing; else sudo apt-get install -y $missing; fi
fi

CONDA=$HOME/miniforge3
if [ ! -x "$CONDA/bin/conda" ]; then
    installer=$(mktemp -d)/miniforge.sh
    wget -O "$installer" "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash "$installer" -b -p "$CONDA"
fi
if [ ! -x "$CONDA/envs/lre/bin/python" ]; then
    "$CONDA/bin/conda" create -n lre python=3.12 -y
fi

PYTHON=$CONDA/envs/lre/bin/python
"$PYTHON" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$PYTHON" -m pip install -e ".[dev]"
mkdir -p logs
"$PYTHON" -m pip freeze > "logs/versions-$(date +%Y%m%d-%H%M%S).txt"  # for reproducing the run
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'PyTorch sees no GPU'; print('GPU:', torch.cuda.get_device_name())"

echo "INSTALL OK. Now run:  source ~/miniforge3/bin/activate lre"

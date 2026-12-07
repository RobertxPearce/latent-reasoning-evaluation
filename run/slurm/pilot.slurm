#!/usr/bin/env bash
#SBATCH --open-mode=append
# Everything on tiny data, in one job: trains the three pilot models and runs the three tasks on a few problems.
# Run it before the real jobs. Its numbers mean nothing.
[ -f run/slurm/common.sh ] || { echo "run this from the repo root"; exit 1; }
source run/slurm/common.sh

for method in cot no-cot coconut; do
    python scripts/train.py "configs/pilot-gpt2/gsm-$method.yaml"
done
export LIMIT=${LIMIT:-30}
SUITE=pilot-gpt2 bash run/slurm/task1_generalization.slurm
SUITE=pilot-gpt2 bash run/slurm/task2_icl.slurm
SUITES=pilot-gpt2 bash run/slurm/task3_calibration.slurm
echo "PILOT OK"

#!/usr/bin/env bash
#SBATCH --open-mode=append
# Everything on tiny data, in one job: trains the three pilot models and runs the three tasks on a few problems.
# Run it before the real jobs. Its numbers mean nothing.
[ -f slurm/common.sh ] || { echo "run this from the repo root"; exit 1; }
source slurm/common.sh

for method in cot no-cot coconut; do
    python scripts/train.py "configs/pilot/gsm-$method.yaml"
done
export LIMIT=${LIMIT:-30}
SUITE=pilot bash slurm/task1_generalization.slurm
SUITE=pilot bash slurm/task2_icl.slurm
SUITES=pilot bash slurm/task3_calibration.slurm
echo "PILOT OK"

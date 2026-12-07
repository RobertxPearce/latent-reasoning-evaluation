#!/usr/bin/env bash
#SBATCH --open-mode=append
# Task 1, easy-to-hard generalization: the easy models on E2H-GSM8K. Needs the three easy runs to be finished.
[ -f run/slurm/common.sh ] || { echo "run this from the repo root"; exit 1; }
source run/slurm/common.sh

SUITE=${SUITE:-easy-gpt2}
LIMIT=${LIMIT:-}   # only the first N problems (the pilot)

for method in cot no-cot coconut; do
    python scripts/predict.py "gsm-$method-$SUITE" --data e2h ${LIMIT:+--limit "$LIMIT"}
done
python scripts/task1_generalization.py --suite "$SUITE"

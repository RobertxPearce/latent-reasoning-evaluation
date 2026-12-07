#!/usr/bin/env bash
#SBATCH --open-mode=append
# Task 2, in-context learning: the full-data models on MATH with 0, 1, 2, 4 examples. Needs the three full runs.
[ -f run/slurm/common.sh ] || { echo "run this from the repo root"; exit 1; }
source run/slurm/common.sh

SUITE=${SUITE:-full-gpt2}
LIMIT=${LIMIT:-}   # only the first N problems (the pilot)

for method in cot no-cot coconut; do
    for shots in $SHOTS; do
        python scripts/predict.py "gsm-$method-$SUITE" --data math --shots "$shots" ${LIMIT:+--limit "$LIMIT"}
    done
done
python scripts/task2_icl.py --suite "$SUITE" --shots $SHOTS

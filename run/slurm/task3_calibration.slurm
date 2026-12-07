#!/usr/bin/env bash
#SBATCH --open-mode=append
# Task 3, calibration: confidence probes on the models of tasks 1 and 2. Runs after both, and reuses their outputs.
[ -f run/slurm/common.sh ] || { echo "run this from the repo root"; exit 1; }
source run/slurm/common.sh

SUITES=${SUITES:-easy-gpt2 full-gpt2}
LIMIT=${LIMIT:-}   # only the first N problems (the pilot)

for suite in $SUITES; do
    for method in cot no-cot coconut; do
        python scripts/predict.py "gsm-$method-$suite" --data e2h ${LIMIT:+--limit "$LIMIT"}
        if [ "$N_CALIBRATION" -gt 0 ]; then
            python scripts/predict.py "gsm-$method-$suite" --data calibration ${LIMIT:+--limit "$LIMIT"}
        fi
    done

    fit="--fit-on cv"
    if [ "$N_CALIBRATION" -gt 0 ]; then
        fit="--fit-on calibration"
        # The easy models' probe is fit on the lengths they were trained on, then tested on longer problems
        if [[ "$suite" == easy-* ]]; then fit="$fit --fit-max-steps 2"; fi
    fi
    # Task 2's MATH outputs exist for the full models only (and the pilot's)
    math=""
    if [[ "$suite" != easy-* ]]; then math="--shots $SHOTS"; fi
    python scripts/task3_calibration.py --suite "$suite" $fit $math
done

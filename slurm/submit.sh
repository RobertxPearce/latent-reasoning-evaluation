#!/usr/bin/env bash
# Submit jobs, each waiting for the ones it needs:
#   bash slurm/submit.sh pilot   everything on tiny data, one job: run this first
#   bash slurm/submit.sh task1   train the 3 easy models, then task 1
#   bash slurm/submit.sh task2   train the 3 full models, then task 2
#   bash slurm/submit.sh task3   task 3 alone (tasks 1 and 2 finished)
#   bash slurm/submit.sh all     tasks 1, 2 and 3
# Finished work is skipped, so the same command can be run again after a failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/config.sh

usage() { sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 1; }

# submit NAME TIME DEPENDENCIES SCRIPT [ARGS]: prints the job ID. DEPENDENCIES: job IDs joined by ":", or "".
# singleton: never two jobs with the same name at once, which would write to the same folder.
submit() {
    local name=$1 time=$2 after=$3
    shift 3
    sbatch --parsable --job-name="lre-$name" --time="$time" --output="logs/$name.log" --chdir="$PWD" \
        --kill-on-invalid-dep=yes --dependency="${after:+afterok:$after,}singleton" \
        "${SBATCH_FLAGS[@]}" "$@" | cut -d ';' -f 1
}

# Trains a suite's three models: CoT and No-CoT side by side, COCONUT after CoT. Sets TRAINED to their job IDs.
train_suite() {
    local suite=$1 cot nocot coconut
    cot=$(submit "train-cot-$suite" "$TRAIN_TIME" "" slurm/train.slurm "configs/$suite/gsm-cot.yaml")
    nocot=$(submit "train-no-cot-$suite" "$TRAIN_TIME" "" slurm/train.slurm "configs/$suite/gsm-no-cot.yaml")
    coconut=$(submit "train-coconut-$suite" "$TRAIN_TIME" "$cot" slurm/train.slurm "configs/$suite/gsm-coconut.yaml")
    TRAINED="$cot:$nocot:$coconut"
    echo "train $suite: cot $cot, no-cot $nocot, coconut $coconut (after cot)"
}

task1() { train_suite easy; TASK1=$(submit task1 "$TASK_TIME" "$TRAINED" slurm/task1_generalization.slurm); echo "task 1: $TASK1"; }
task2() { train_suite full; TASK2=$(submit task2 "$TASK_TIME" "$TRAINED" slurm/task2_icl.slurm); echo "task 2: $TASK2"; }
task3() { TASK3=$(submit task3 "$TASK_TIME" "${1:-}" slurm/task3_calibration.slurm); echo "task 3: $TASK3"; }

[ $# -eq 1 ] || usage
mkdir -p logs
if [ ! -f data/math_demos.json ]; then
    echo "data/ isn't ready: run  bash slurm/setup.sh  first (on a node with internet)"
    exit 1
fi

case $1 in
    pilot) PILOT=$(submit pilot 02:00:00 "" slurm/pilot.slurm); echo "pilot: $PILOT" ;;
    task1) task1 ;;
    task2) task2 ;;
    task3) task3 ;;
    all)   task1; task2; task3 "$TASK1:$TASK2" ;;
    *)     usage ;;
esac

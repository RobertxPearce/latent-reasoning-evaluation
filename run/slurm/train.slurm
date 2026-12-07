#!/usr/bin/env bash
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
# Train one run:  sbatch run/slurm/train.slurm configs/easy-gpt2/gsm-cot.yaml   (submit.sh does this with the right flags)
#
# Three minutes before the time limit Slurm sends USR1: the job stops Python and puts itself back in the queue, under
# the same job ID, so jobs that wait for it keep waiting. Training continues after the last finished epoch.
[ -f run/slurm/common.sh ] || { echo "run this from the repo root"; exit 1; }
source run/slurm/common.sh

CONFIG=$1
LOG=$(python -c "import sys; from lre.training.config import TrainConfig; print(TrainConfig.from_yaml(sys.argv[1]).run_dir / 'log.jsonl')" "$CONFIG")
lines() { if [ -f "$LOG" ]; then wc -l < "$LOG" | tr -d ' '; else echo 0; fi; }
BEFORE=$(lines)

requeue() {
    echo "$(date)  time limit: $(($(lines) - BEFORE)) epochs finished in this job"
    kill "$PID" 2> /dev/null || true
    wait "$PID" 2> /dev/null || true
    if [ "$(lines)" -eq "$BEFORE" ]; then
        echo "No epoch finished, so requeueing would never end. Raise TRAIN_TIME in run/slurm/config.sh."
        exit 1
    fi
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}

# In the background: bash only handles a signal while it waits, not while a command runs in the foreground
python scripts/train.py "$CONFIG" &
PID=$!
trap requeue USR1
wait "$PID"

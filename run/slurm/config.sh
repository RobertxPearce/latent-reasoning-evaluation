# Cluster settings: the only file to edit. Sourced by the other scripts in run/slurm/. run/lambda/ reads N_CALIBRATION
# and SHOTS from here too.

# Flags for every job. Partition and account are required on most clusters: fill them in.
SBATCH_FLAGS=(
    # --partition=CHANGE_ME
    # --account=CHANGE_ME
    --gres=gpu:1
    --cpus-per-task=8
    --mem=48G
)

# Time limits. A training job that reaches its limit puts itself back in the queue and continues after its last
# finished epoch, so this only has to be long enough for one epoch plus validation.
TRAIN_TIME=24:00:00
TASK_TIME=08:00:00

# How a job gets its Python: module loads, conda, ...
load_environment() {
    # module load anaconda
    if command -v conda > /dev/null; then
        eval "$(conda shell.bash hook)"
        conda activate lre
    fi
}

# Problems held out for task 3's probes. 0: no held-out problems, the probes are cross-validated inside E2H.
# Decide before training: changing it changes the training data, so every model must be trained again.
N_CALIBRATION=5000

# Task 2: numbers of in-context examples
SHOTS="0 1 2 4"

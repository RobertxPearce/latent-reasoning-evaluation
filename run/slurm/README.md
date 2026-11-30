# Slurm

## Setup

```bash
git clone https://github.com/RobertxPearce/latent-reasoning-evaluation.git
cd latent-reasoning-evaluation

conda create -n lre python=3.12 -y
conda activate lre
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
```

Set the partition and account in `run/slurm/config.sh`, then download the data on a node with internet:

```bash
bash run/slurm/setup.sh
```

## Run

```bash
bash run/slurm/submit.sh pilot     # quick test, run first
bash run/slurm/submit.sh task1     # generalization
bash run/slurm/submit.sh task2     # in-context learning
bash run/slurm/submit.sh task3     # calibration, after tasks 1 and 2
bash run/slurm/submit.sh all       # tasks 1-3
```

The pilot log should end with `PILOT OK`. If a job fails, run the same command again and it continues where it left off.

```bash
squeue -u $USER
tail -f logs/train-cot-easy.log
```

Logs are in `logs/`, tables in `results/`, and predictions in `outputs/`.

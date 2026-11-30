# Lambda

Use a 1x A100 instance with a filesystem attached.

## Setup

```bash
tmux new -s lre
cd /lambda/nfs/<filesystem>
git clone https://github.com/RobertxPearce/latent-reasoning-evaluation.git
cd latent-reasoning-evaluation

bash run/lambda/install.sh
source ~/miniforge3/bin/activate lre
python run/lambda/setup.py
```

## Run

```bash
python run/lambda/pilot.py          # quick test, ~5 min
python run/lambda/task1.py          # generalization, ~13 h
python run/lambda/task2.py          # in-context learning, ~24 h
python run/lambda/task3.py easy     # calibration, after task 1
python run/lambda/task3.py full     # calibration, after task 2
```

Run one at a time. If one stops, run it again and it continues where it left off.

Detach from tmux with `Ctrl+b`, `d`. To come back:

```bash
tmux attach -t lre
```

Logs are in `logs/`, tables in `results/`, and predictions in `outputs/`.

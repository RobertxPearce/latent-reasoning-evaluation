"""
Train one run from a config file. Run from the repo root (the configs' paths are relative to it):

    python scripts/train.py configs/easy-gpt2/gsm-cot.yaml

Everything goes into <save_path>/<name>/ (checkpoints/gsm-cot-easy-gpt2/ for the example). Running the same command again
continues the run after its last finished epoch, so a job stopped by a time limit can simply be started again.

    --device cpu    train on the CPU (quick tests; the default is the GPU when there is one)
"""

import argparse

from lre.training.config import TrainConfig
from lre.training.loop import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="a YAML file in configs/")
    parser.add_argument("--device", default="auto", help="cuda, cpu or mps (default: cuda if available, else cpu)")
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    run_dir = train(cfg, device=args.device)
    print(f"Done: {run_dir}")


if __name__ == "__main__":
    main()

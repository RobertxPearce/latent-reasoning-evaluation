"""The penalty after training, from the long-trained model: experiment 001's train.py with only the starting checkpoint
(the control of train_long.py, seed 0, after 13 final-stage epochs) and the output folder swapped.

Usage (from this folder; one GPU via CUDA_VISIBLE_DEVICES; train_long.py --method control --seed 0 first):
  python rerun001.py --measure-lambda
  python rerun001.py --penalty margin --r 1 --decay 100 --seed 0 [--steps 1000]     (seeds 0-9; 300, 1,000, 2,500 steps)
  python rerun001.py --penalty none --decay 100 --seed 0 [--steps 1000]
Writes outputs/002/rerun001/runs/<run>/, laid out as train.py's.
"""

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/001_calibration_through_thoughts"))
import train  # noqa: E402

OUT = REPO / "outputs/002/rerun001"
START = OUT / "start_model.pt"

if __name__ == "__main__":
    if not START.exists():
        state = torch.load(REPO / "outputs/002/runs/control_s0/state.pt", map_location="cpu", weights_only=False)
        assert state["epoch"] == 25, f"the control is at epoch {state['epoch']}, not 25"
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save(state["model"], START)
    train.START, train.OUT = START, OUT
    train.main()

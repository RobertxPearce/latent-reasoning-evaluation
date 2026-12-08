"""Where scripts/predict.py writes its files, and reading them back for the analysis."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lre.metrics import wilson_interval


def output_dir(root: str | Path, run: str, data: str, shots: int = 0, variant: str = "") -> Path:
    """outputs/<run>/e2h, outputs/<run>/calibration, outputs/<run>/math-4shot, outputs/<run>/e2h-4shot, ...; with a
    `variant` (COCONUT's examples written with thoughts: "thoughts"), outputs/<run>/e2h-4shot-thoughts."""
    name = f"{data}-{shots}shot" if data == "math" or shots else data
    return Path(root) / run / (f"{name}-{variant}" if variant else name)


def load_predictions(folder: str | Path) -> pd.DataFrame:
    """One row per problem. Raises if scripts/predict.py hasn't finished this folder (it writes meta.json last)."""
    folder = Path(folder)
    if not (folder / "meta.json").exists():
        raise FileNotFoundError(f"no finished predictions in {folder}: run scripts/predict.py")
    with open(folder / "predictions.jsonl") as f:
        return pd.DataFrame([json.loads(line) for line in f])


def load_hidden(folder: str | Path, position: str, layer: int) -> np.ndarray | None:
    """Hidden states (problems, width) in the order of `load_predictions`; None if the run has no such position."""
    with np.load(Path(folder) / "hidden.npz") as f:
        return f[position][:, layer] if position in f.files else None


def accuracy_row(df: pd.DataFrame) -> dict:
    """Accuracy with both scoring rules and 95% Wilson intervals; the shares of problems that got
    an answer ("###" and something after it), whose answer was cut off, and where the model wrote on after its answer."""
    row = {"n": len(df)}
    for column, name in (("correct", "strict"), ("correct_lenient", "lenient")):
        k = int(df[column].sum())
        low, high = wilson_interval(k, len(df))
        row |= {f"acc_{name}": k / len(df), f"acc_{name}_low": low, f"acc_{name}_high": high}
    return row | {
        "answered_rate": df["answered"].mean(),
        "cut_off_rate": df["hit_token_limit"].mean(),
        "continued_rate": df["continued"].mean(),
    }

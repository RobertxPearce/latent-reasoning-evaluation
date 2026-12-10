# scripts

Each script does one step and exits. Run them from the repo root with the `lre` environment active. The scripts in
`run/` call these in order; use them directly to redo a single step.

- `prepare_data.py`: Downloads the datasets and makes everything in `data/`. Run once per machine.
- `train.py`: Trains one model from a config and saves it to `checkpoints/<suite>/<method>/`. Run it again to
  continue a stopped run.
- `predict.py`: Runs a trained model on one test set (`--data e2h`, `math` or `calibration`, `--shots` for
  in-context examples) and saves its answers to `outputs/`. Skips tests that are already done.
- `task1_generalization.py`, `task2_icl.py`, `task3_calibration.py`: Make a task's tables in `results/<suite>/` from
  the answers in `outputs/`.
- `icl_checks.py`: Extra checks on why in-context examples hurt the Llama models.

```bash
python scripts/prepare_data.py --n-calibration 5000
python scripts/train.py configs/full-gpt2/cot.yaml
python scripts/predict.py full-gpt2/cot --data math --shots 4
python scripts/task1_generalization.py --suite easy-gpt2
python scripts/task2_icl.py --suite full-gpt2 --data math --shots 0 1 2 4
python scripts/task3_calibration.py --suite full-gpt2 --fit-on calibration --shots 0 1 2 4
python scripts/icl_checks.py --summary
```

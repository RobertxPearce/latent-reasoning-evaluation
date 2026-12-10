# tests

Tests for the `lre` package and the scripts.

- `test_data.py`: Loading the datasets, the splits, and the COCONUT and CODI formats.
- `test_training_data.py`: The token sequences for each method and curriculum stage.
- `test_training.py`: The models, the configs and the training loop, including restarts.
- `test_icl_training.py`: Training with in-context examples.
- `test_evaluation.py`: Predictions, probes, calibration metrics and checkpoint choice.
- `test_metrics.py`: Pulling the answer out of a model's text and scoring it.

```bash
pytest
pytest tests/test_training.py
```

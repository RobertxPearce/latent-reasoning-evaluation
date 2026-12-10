# checkpoints

The trained models, in `checkpoints/<suite>/<method>/`, made by `scripts/train.py`.

- `config.yaml`: The settings the run was trained with.
- `log.jsonl`: One line per epoch with the loss and validation accuracy.
- `checkpoint_<epoch>`: The model weights after that epoch. `scripts/predict.py` uses the best one.
- `val_outputs_epoch<N>.json`: The validation answers after that epoch.
- `resume_state.pt`: Lets a stopped run continue when you run the same training command again.

```bash
tail -1 checkpoints/full-gpt2/cot/log.jsonl
```

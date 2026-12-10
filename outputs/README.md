# outputs

Each model's answers on each test set, in `outputs/<suite>/<method>/<test set>/`, made by `scripts/predict.py`.

Test sets: `e2h`, `calibration`, `math-<N>shot` and `e2h-<N>shot` (with N in-context examples), and `-thoughts` at
the end for COCONUT with examples written with thoughts. Each folder has:

- `predictions.jsonl`: One line per problem with the model's text, its answer, and whether it is correct.
- `meta.json`: The settings used. If they still match, running `predict.py` again skips the test.
- `hidden.npz`: The hidden states at every layer right before the answer, for the task 3 probes.

`outputs/<suite>/icl_checks/` Holds the answers from `scripts/icl_checks.py`.

```bash
python scripts/predict.py full-gpt2/cot --data math --shots 4
```

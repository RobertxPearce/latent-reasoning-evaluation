# results

The final tables, one folder per suite, made by the task scripts from the answers in `outputs/`.

- `task1_generalization.csv`: Task 1, accuracy by steps, question length and difficulty.
- `task2_icl.csv`, `task2_icl_e2h.csv`: Task 2, accuracy on MATH and on E2H-GSM8K for each number of examples.
- `task3_calibration.csv`: Task 3, calibration metrics for each model and test set.
- `task3_confidences.csv`: Task 3, the probe's confidence for every problem.
- `icl_checks.csv`: The extra in-context checks on the Llama models.

To remake a table:

```bash
python scripts/task2_icl.py --suite full-gpt2 --data math --shots 0 1 2 4
```

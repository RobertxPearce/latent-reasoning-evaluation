# data

The training and test files, all made by one command. Not kept in git.

- `coconut/`: Training files in COCONUT's format. `train.json` and `valid.json` have the 1-2 step problems
  (`easy-gpt2`), `train_full.json` and `valid_full.json` have all problems, `test_e2h.json` is E2H-GSM8K.
- `codi/`: The same problems in CODI's format.
- `e2h_gsm8k.json`: The 1,319 E2H-GSM8K test problems with their difficulty ratings.
- `math.json`: MATH test problems (levels 1-2) for task 2.
- `math_demos.json`: MATH training problems used as in-context examples.
- `calibration.json`: 5,000 problems held out of training. Task 3 fits its probes on them, and task 2 takes its
  E2H-GSM8K examples from them.
- `config.json`: The settings the files were made with.

```bash
python scripts/prepare_data.py --n-calibration 5000
```

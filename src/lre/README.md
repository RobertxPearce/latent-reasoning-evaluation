# lre

The shared code used by `scripts/`, `run/` and the notebooks.

## data/

Getting the datasets into the files the models use.

- `load.py`: Loads GSM8k-Aug, E2H-GSM8K and MATH from Hugging Face into one record format (question, steps, answer).
- `splits.py`: Picks the easy problems (by number of steps) and splits off a validation set.
- `formats.py`: Writes the records in COCONUT's and CODI's file formats.

## training/

Training one model.

- `config.py`: `TrainConfig`, The settings of one run, read from a YAML file in `configs/`. Also checks that a restarted run uses the same settings.
- `data.py`: Turns problems into token sequences for each method and curriculum stage (how many steps are replaced by thoughts), adds the thought tokens, and adds in-context examples when a config asks for them.
- `loop.py`: The training loop. Builds the model, trains epoch by epoch, runs validation, saves checkpoints and the log, and continues a stopped run. Also picks a run's best checkpoint.

## models/

- `coconut.py`: The two model wrappers. `PlainLM` is a normal language model, used for CoT and No-CoT. `Coconut` adds continuous thoughts: at each thought position it feeds the model's last hidden state back in as the next input instead of a word.

## evaluation/

Testing trained models and reading the results.

- `predict.py`: Loads a run's best checkpoint, builds the prompts (with in-context examples if asked), generates answers, and saves each answer with its hidden states.
- `probe.py`: The task 3 confidence probe, a logistic regression from a hidden state to the chance the answer is correct, with cross-validation.
- `results.py`: Where answers are saved, loading them back, and accuracy with 95% intervals.

## metrics/

Scoring answers.

- `answers.py`: Pulls the final number out of the model's text and checks it against the correct answer, with a strict rule (COCONUT's) and a lenient one.
- `calibration.py`: How well confidence matches correctness: AUROC, Brier score, ECE, and Wilson intervals.

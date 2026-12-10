# configs

Training settings, one folder per suite and one file per method. Each file sets the model, data, epochs, batch size
and learning rate for one run. Its `name` (`<suite>/<method>`) is where the run is saved in `checkpoints/`.

Methods:

- `cot.yaml`: Chain of thought. The model writes its reasoning steps, then the answer.
- `no-cot.yaml`: The model gives the answer directly.
- `coconut.yaml`: COCONUT. Starts from the suite's CoT model and replaces the written steps with latent thoughts,
  one stage at a time, so train `cot.yaml` first.
- `coconut-base.yaml`: COCONUT from the base model instead of CoT (only in `full-llama-3.2-1b-icl`).

Suites:

- `easy-gpt2`: GPT-2 trained on 1-2 step problems (tasks 1 and 3).
- `full-gpt2`: GPT-2 trained on all problems (tasks 2 and 3).
- `full-llama-3.2-1b`: Llama 3.2 1B trained on all problems (task 2).
- `full-llama-3.2-1b-icl`: The same, trained with in-context examples (task 2).
- `pilot-*`: Short test runs, used by `run/pilots/`.

```bash
python scripts/train.py configs/full-gpt2/cot.yaml
```

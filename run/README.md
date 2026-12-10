# run

Scripts that run a whole experiment on a GPU: train a suite's models, test them, and write the tables. Each
one calls the steps in `scripts/` in order and writes `logs/<script name>.log`, which ends with `OK` when it worked.

## Setup (once per machine)

- `install.sh`: Installs conda and the `lre` environment with PyTorch for the GPU.
- `setup.py`: Downloads GPT-2 and makes `data/`. For Llama, first accept the license at
  https://huggingface.co/meta-llama/Llama-3.2-1B and run `hf auth login`.

```bash
bash run/install.sh
source ~/miniforge3/bin/activate lre
python run/setup.py
```

## Experiments

- `task1_generalization/task1_gpt2.py`: Trains GPT-2 on 1-2 step problems (`easy-gpt2`) and tests it on harder ones.
  About 13 hours.
- `task2_icl/task2_gpt2.py`: Trains GPT-2 on all problems (`full-gpt2`) and tests it on MATH with 0-4 in-context
  examples. About 24 hours.
- `task2_icl/task2_gpt2_gsm8k.py`: Tests the `full-gpt2` models on E2H-GSM8K with examples. No training.
- `task2_icl/task2_llama.py`: The same task 2 for Llama 3.2 1B (`full-llama-3.2-1b`). About 20 hours.
- `task2_icl/task2_llama_icl.py`: Llama trained with in-context examples (`full-llama-3.2-1b-icl`).
- `task2_icl/task2_llama_icl_coconut_base.py`: Optional, COCONUT from the base model instead of CoT. Run after
  `task2_llama_icl.py` on the same machine.
- `task3_calibration/task3_gpt2.py`: Confidence probes on the finished GPT-2 models. Run after tasks 1 and 2.

```bash
python run/task2_icl/task2_llama_icl.py
python run/task3_calibration/task3_gpt2.py easy-gpt2 full-gpt2
```

## Pilots

Short test runs that check a setup works and fits in memory before a full run.

- `pilots/pilot_gpt2.py`, `pilots/pilot_llama.py`, `pilots/pilot_llama_icl.py`
- `estimate.py`: Shows a pilot's estimate again, for example at another price per hour.

```bash
python run/pilots/pilot_llama_icl.py
python run/estimate.py --pilot pilot-llama-3.2-1b-icl --full full-llama-3.2-1b-icl --price 2.59
```

## Copying results to the Mac

`save_results.py` Copies a finished suite's checkpoints, outputs, tables and logs into this repo and checks every
file. Run it on the Mac and wait for `ALL FILES OK`. Add `--all` to copy every checkpoint, not just the best.

```bash
python run/save_results.py full-gpt2 --ip <ip>                          # Lambda
python run/save_results.py full-gpt2 --vast --ip <ip> --port <port>     # vast.ai
```

`common.py` Holds the shared settings and steps; it isn't run directly.

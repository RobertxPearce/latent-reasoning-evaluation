# notebooks

Analysis and figures, one notebook per run, in folders that match `run/`.

- `dataset_exploration.ipynb`: The datasets (GSM8K, GSM8k-Aug, E2H-GSM8K, MATH, E2H-AMC): fields, examples, steps
  and difficulty.
- `task1_generalization/task1_gpt2.ipynb`: Task 1 for GPT-2, accuracy on harder problems and training curves.
- `task2_icl/task2_gpt2.ipynb`: Task 2 for GPT-2, accuracy with 0-4 in-context examples.
- `task2_icl/task2_llama.ipynb`: Task 2 for Llama 3.2 1B, compared with GPT-2.
- `task2_icl/task2_llama_icl.ipynb`: Task 2 for Llama 3.2 1B trained with examples (`full-llama-3.2-1b-icl`),
  compared with the first Llama run.
- `task3_calibration/task3_gpt2.ipynb`: Task 3 for GPT-2, how well the confidence probes match accuracy.


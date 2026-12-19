"""Two checks on the finished MedCalc suite (run/medcalc/medcalc_suite_llama.py), without training anything:

1. Does COCONUT use its thoughts? (scripts/thoughts_check.py, for coconut and coconut-long)
2. What could Llama 3.2 1B do before fine-tuning? (scripts/medcalc_base.py: answers only on all 1,040 test problems;
   with written steps, which take longer, on the first 300)

    python run/medcalc/medcalc_checks.py

About an hour on an A100. Needs the suite's COCONUT checkpoints. If it stops, run it again: finished parts are kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import job  # noqa: E402

SUITE = "medcalc-llama-3.2-1b"

if __name__ == "__main__":
    with job(offline=False) as run:
        for method in ("coconut", "coconut-long"):
            run("scripts/thoughts_check.py", f"{SUITE}/{method}", "--data", "medcalc")
        run("scripts/medcalc_base.py", "--format", "answer")
        run("scripts/medcalc_base.py", "--format", "steps", "--limit", 300)

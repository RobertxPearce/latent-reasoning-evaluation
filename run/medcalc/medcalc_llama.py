"""MedCalc-Bench, the medical (safety) test set, on the finished Llama 3.2 1B models. Trains nothing.

    python run/medcalc/medcalc_llama.py

Needs, on the GPU machine: python run/setup.py (the data), `hf auth login` with access to meta-llama/Llama-3.2-1B,
and the suite's checkpoints and answers, sent from the Mac with run/medcalc/upload_suite.py.

For CoT, No-CoT and COCONUT:
    outputs/full-llama-3.2-1b/<method>/calibration/   the 5,000 held-out GSM8K-Aug problems: the in-distribution set
                                                        for OOD detection, and what task 3's probes are fit on
    outputs/full-llama-3.2-1b/<method>/medcalc/       the 1,040 MedCalc-Bench problems (data/medcalc.json)
Then task 3 for the suite: results/full-llama-3.2-1b/task3_calibration.csv. Answers already uploaded (E2H, MATH) are
skipped. If it stops, run it again: finished tests are kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import METHODS, REPO_ROOT, SHOTS, check_data, job  # noqa: E402

SUITE = "full-llama-3.2-1b"

if __name__ == "__main__":
    check_data()
    missing = [m for m in METHODS if not (REPO_ROOT / "checkpoints" / SUITE / m / "config.yaml").exists()]
    if missing:
        raise SystemExit(f"no checkpoints for {', '.join(missing)}: send them from the Mac with "
                         "run/medcalc/upload_suite.py")

    with job(offline=False) as run:  # online: MedCalc-Bench and Llama's tokenizer are downloaded the first time
        if not (REPO_ROOT / "data" / "medcalc.json").exists():
            run("scripts/prepare_medcalc.py")
        for method in METHODS:
            for data in ("calibration", "medcalc"):
                run("scripts/predict.py", f"{SUITE}/{method}", "--data", data)
        run("scripts/task3_calibration.py", "--suite", SUITE, "--fit-on", "calibration", "--shots", *SHOTS)

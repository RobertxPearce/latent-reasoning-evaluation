"""More experiments on MedCalc-Bench after the suite (medcalc_suite_llama.py) and its checks (medcalc_checks.py), the
most useful first, so that stopping early loses the least:

1. Sampled answers as a confidence (scripts/sample_answers.py), for CoT, No-CoT and COCONUT.        ~1 hour
2. COCONUT with a slower curriculum, 6 stages (configs/medcalc-llama-3.2-1b/coconut-6stage.yaml),
   tested as the others and with its thoughts changed (scripts/thoughts_check.py).                  ~5 hours
3. The whole suite again with another seed (configs/medcalc-llama-3.2-1b-seed1/). CoT's test last.  ~6 hours

    python run/medcalc/medcalc_extra.py
    python run/medcalc/medcalc_extra.py --until 2026-12-12T23:45   # start no part that can't finish by then (UTC)

Needs the suite's outputs and checkpoints. If it stops, run it again: finished parts are kept.
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run/, for common.py
from common import REPO_ROOT, job  # noqa: E402

SUITE, SEED = "medcalc-llama-3.2-1b", "medcalc-llama-3.2-1b-seed1"
NEW_TOKENS = {"cot": 768, "no-cot": 128, "coconut": 128}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--until", type=lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc), default=None)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]

    with job(offline=False) as run:
        def fits(hours: float, part: str) -> bool:
            ok = args.until is None or datetime.now(timezone.utc) + timedelta(hours=hours) <= args.until
            if not ok:
                print(f"SKIPPED {part}: it needs about {hours} h, past {args.until}", flush=True)
            return ok

        def train(name: str) -> None:
            """Train unless it's finished. Its resume state (up to 15 GB) isn't needed afterwards."""
            done = REPO_ROOT / "checkpoints" / name / "FINISHED"
            if not done.exists():
                run("scripts/train.py", f"configs/{name}.yaml")
                done.touch()
                (done.parent / "resume_state.pt").unlink(missing_ok=True)

        def test(name: str, tokens: int, sets=("medcalc", "medcalc-valid")) -> None:
            for data in sets:
                run("scripts/predict.py", name, "--data", data, "--max-new-tokens", tokens)

        for method in ("cot", "no-cot", "coconut"):
            if fits(0.9 if method == "cot" else 0.3, f"sampled answers, {method}"):
                run("scripts/sample_answers.py", f"{SUITE}/{method}", "--data", "medcalc",
                    "--max-new-tokens", NEW_TOKENS[method], "--batch", 40)

        if fits(5.5, "the slower curriculum"):
            train(f"{SUITE}/coconut-6stage")
            test(f"{SUITE}/coconut-6stage", 128)
            run("scripts/thoughts_check.py", f"{SUITE}/coconut-6stage", "--data", "medcalc")

        if fits(1.1, "seed 1, CoT"):
            train(f"{SEED}/cot")
            if fits(1.1, "seed 1, No-CoT"):
                train(f"{SEED}/no-cot")
                test(f"{SEED}/no-cot", 128)
            if fits(2.6, "seed 1, COCONUT"):
                train(f"{SEED}/coconut")
                test(f"{SEED}/coconut", 128)
                run("scripts/thoughts_check.py", f"{SEED}/coconut", "--data", "medcalc")
            if fits(2.1, "seed 1, CoT's test"):
                test(f"{SEED}/cot", 768, ("medcalc",))


if __name__ == "__main__":
    main()

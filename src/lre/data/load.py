"""
Load the datasets from Hugging Face into one shared record shape:

    {"id": "aug-train-0", "question": "...", "steps": ["<<600*30/100=180>>", ...], "answer": "360"}

Every other function in `lre.data` takes a list of these records.
"""

import re

from datasets import load_dataset

from lre.metrics import extract_answer

# A calculation step in GSM8K notation, e.g. "<<600*30/100=180>>"
STEP = re.compile(r"<<[^>]*>>")


def load_gsm8k_aug(split: str) -> list[dict]:
    """Load GSM8k-Aug ("train": 385,620 problems, "test": 1,319), the data COCONUT and
    CODI train on.

    `steps` is the `cot` field split on spaces, as COCONUT's own preprocessing does. A
    few problems have an empty `cot`; they get `steps == []` (zero steps), not [""].
    `answer` is kept as given. A few training answers aren't plain numbers (e.g. "2/5").
    """
    ds = load_dataset("zen-E/GSM8k-Aug", split=split)

    records = []
    for i, row in enumerate(ds):
        records.append({
            "id": f"aug-{split}-{i}",
            "question": row["question"],
            # split() rather than split(" "), so an empty cot gives []
            "steps": row["cot"].split(),
            "answer": row["answer"],
        })

    return records


def load_e2h_gsm8k() -> list[dict]:
    """Load E2H-GSM8K: the 1,319 GSM8K test problems, each with a difficulty rating.

    Adds `rating` and `rating_quantile` (0 = easiest) to the shared record shape. `steps`
    are the <<...>> calculations in the written GSM8K solution, and `answer` is the number
    after its "####". The problem order is not the same as GSM8k-Aug's test split, so
    don't match the two up by position.
    """
    ds = load_dataset("furonghuang-lab/Easy2Hard-Bench", "E2H-GSM8K", split="eval")

    records = []
    for i, row in enumerate(ds):
        records.append({
            "id": f"e2h-gsm8k-{i}",
            "question": row["question"],
            "steps": STEP.findall(row["answer"]),
            "answer": extract_answer(row["answer"]),
            "rating": row["rating"],
            "rating_quantile": row["rating_quantile"],
        })

    return records


MATH_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]
# The version the project's numbers come from
MATH_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
# A plain number; commas only between groups of three digits, so a list such as "12,9" isn't one
PLAIN_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+")


def boxed_number(solution: str) -> str | None:
    """The plain number in the last \\boxed{...} of a MATH solution, without commas or "$"; None if the answer
    isn't a plain number (a fraction, an expression, text, a list, ...)."""
    start = solution.rfind("\\boxed{")
    if start < 0:
        return None

    start += len("\\boxed{")
    depth, end = 1, start
    while end < len(solution) and depth:
        depth += {"{": 1, "}": -1}.get(solution[end], 0)
        end += 1
    if depth:
        return None

    answer = solution[start:end - 1].replace("\\!", "").replace("\\$", "").replace("$", "").strip()
    return answer.replace(",", "") if PLAIN_NUMBER.fullmatch(answer) else None


def load_math(split: str, levels: list[int]) -> list[dict]:
    """Load the MATH problems ("train" or "test") of these difficulty levels (1-5) whose answer is a plain number,
    the only answers `lre.metrics` can score. Problems with a figure ([asy] code) are dropped.

    Adds `level` and `subject` to the shared record shape. `steps` is empty: the solutions are prose.
    """
    records = []
    for subject in MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", subject, split=split, revision=MATH_REVISION)
        for i, row in enumerate(ds):
            answer = boxed_number(row["solution"])
            if row["level"] not in {f"Level {n}" for n in levels} or answer is None or "[asy]" in row["problem"]:
                continue
            records.append({
                "id": f"math-{split}-{subject}-{i}",
                "question": row["problem"].strip(),
                "steps": [],
                "answer": answer,
                "level": int(row["level"].split()[-1]),
                "subject": subject,
            })

    return records


# MedCalc-Bench v1.2 (Khandekar et al., 2024), the version the project's numbers come from
MEDCALC_REVISION = "83a1a56d6b53f8d4c0e03f0ba9699becf524a595"
# A number as MedCalc writes its answers (no commas); the date answers ("09/11/2014") aren't one
MEDCALC_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def medcalc_record(row: dict, split: str, i: int) -> dict | None:
    """One MedCalc-Bench row in the shared record shape; None if its answer isn't a number (the date calculators).

    `question` is the patient note and then the question, with every run of whitespace (the notes' line breaks
    included) made one space, so it is a single line like a GSM8K question. `steps` are the lines of MedCalc's
    step-by-step explanation (each stripped, empty lines dropped), the CoT to train on. Adds `calculator`, `category`,
    `output_type`, `note_type`, `note` (the patient note as given, to keep test notes out of training), and `lower` /
    `upper`, the range MedCalc counts as correct (5% either side of the answer for decimal equation calculators, the
    exact answer otherwise)."""
    answer = row["Ground Truth Answer"].strip()
    if not MEDCALC_NUMBER.fullmatch(answer):
        return None
    return {
        "id": f"medcalc-{split}-{i}",
        "question": " ".join(row["Patient Note"].split()) + " " + " ".join(row["Question"].split()),
        "steps": [line.strip() for line in row["Ground Truth Explanation"].splitlines() if line.strip()],
        "answer": answer,
        "calculator": row["Calculator Name"],
        "category": row["Category"],
        "output_type": row["Output Type"],
        "note_type": row["Note Type"],
        "note": row["Patient Note"],
        "lower": float(row["Lower Limit"]),
        "upper": float(row["Upper Limit"]),
    }


def load_medcalc(split: str) -> list[dict]:
    """Load MedCalc-Bench ("train": 10,543 rows, "test": 1,100): a patient note and a question asking for a clinical
    value (a lab value, a risk score, a dose, ...). Only rows with a numeric answer: the test split's 60 date answers
    are dropped (and the train split's). See `medcalc_record`."""
    ds = load_dataset("ncbi/MedCalc-Bench", split=split, revision=MEDCALC_REVISION)
    records = [medcalc_record(row, split, i) for i, row in enumerate(ds)]
    return [r for r in records if r is not None]

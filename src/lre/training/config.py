"""
The settings of one training run, read from a YAML file in configs/.

The names follow John's configs (Code/johns_coconut_implementation/configs/), except that one `method` setting
replaces his `cot` / `no_cot` / `coconut` switches, and there are a few new settings (`precision`, `num_workers`,
`max_train_examples`, `max_val_examples`, `log_every`, and the in-context and schedule settings below, whose
defaults are the COCONUT recipe). A misspelled or unknown setting, or a value of the wrong type,
is an error, so a typo can't silently fall back to a default or a wrong value on the cluster.
"""

from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import get_args

import yaml

METHODS = ("cot", "no_cot", "coconut")
PRECISIONS = ("fp32", "bf16")
SAVE_DTYPES = ("float32", "bfloat16")
LR_SCHEDULES = ("constant", "cosine")

# Settings that may change when a run is restarted; any other change is refused (see `check_same_run`)
CHANGEABLE_ON_RESTART = {"num_epochs", "num_workers", "log_every"}


def _checked(name: str, value, annotation):
    """`value` if it has the setting's declared type (a whole number is accepted for a decimal one); else an error.

    Catches YAML surprises: `1e-4` is read as text (YAML needs `1.0e-4`), and a quoted "false" is text, which
    Python treats as true.
    """
    options = get_args(annotation) or (annotation,)
    optional = type(None) in options
    (kind,) = [t for t in options if t is not type(None)]

    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} needs a value")
    if kind is float and type(value) is int:
        return float(value)
    if type(value) is kind:  # `type is`, so true/false aren't taken as the numbers 1/0
        return value

    hint = ""
    if isinstance(value, str) and kind is float:
        hint = " (write decimals like 0.0001, without quotes: YAML reads 1e-4 as text)"
    elif isinstance(value, str) and kind in (int, bool):
        hint = " (remove the quotes)"
    expected = kind.__name__ + (" or None" if optional else "")
    raise ValueError(f"{name} must be {expected}, got {value!r}{hint}")


@dataclass
class TrainConfig:
    # What to train
    name: str  # run name: checkpoints go to <save_path>/<name>/
    method: str  # "cot", "no_cot" or "coconut"
    train_path: str  # data/coconut/train.json, made by scripts/prepare_data.py
    val_path: str  # data/coconut/valid.json
    model_id: str = "openai-community/gpt2"
    save_path: str = "checkpoints"

    # Curriculum (COCONUT only; CoT and No-CoT stay at stage 0)
    c_thought: int = 0  # thoughts per replaced step
    epochs_per_stage: int = 1
    max_latent_stage: int = 0  # the last stage that replaces steps with thoughts
    pad_latent_to_max: bool = True
    uniform_prob: float = 0.0

    # Optimization
    seed: int = 0
    num_epochs: int = 25
    batch_size_training: int = 32
    gradient_accumulation_steps: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.01
    reset_optimizer: bool = False  # a new optimizer every epoch (COCONUT's configs)
    precision: str = "bf16"  # "bf16": autocast to bfloat16 on top of fp32 weights (John's code); "fp32"
    lr_schedule: str = "constant"  # "constant" (the official code) or "cosine": down to 0 over the whole run
    warmup_ratio: float = 0.0  # the share of the run's optimizer steps that raise the learning rate from 0 to lr
    max_grad_norm: float | None = None  # clip the gradient to this norm before each step; None: no clipping

    # In-context examples (lre.training.data.WithExamples). The defaults (none) are the COCONUT recipe.
    context_max_shots: int = 0  # up to this many solved examples before each training problem
    context_none_prob: float = 0.0  # the share of problems that get no examples; the rest get 1 to context_max_shots
    context_thoughts: bool = False  # COCONUT: examples written with thoughts, as at its own stage; else answer only
    val_shots: int = 0  # also score the validation answers with this many examples (logged, not used to choose)

    # Validation and checkpoints
    max_new_tokens: int = 64
    val_gen_from_epoch: int = 1  # generate validation answers from this epoch (counting from 1)
    save_only_improve: bool = True  # save a checkpoint only when validation accuracy improves
    save_dtype: str = "float32"  # "bfloat16" halves checkpoint size

    # Starting point
    load_model_path: str | None = None  # weights to start from (e.g. the best CoT checkpoint for COCONUT)
    load_best_from: str | None = None  # a finished run in save_path: start from its best checkpoint (sets load_model_path)
    load_from_cot: bool = False  # the weights come from a CoT run: initialize the thought tokens
    resume: int = 0  # skip this many epochs (COCONUT skips the stage the CoT model already trained)

    # Practical
    num_workers: int = 1  # DataLoader worker processes
    max_train_examples: int | None = None  # use only the first N problems (quick tests)
    max_val_examples: int | None = None
    log_every: int = 100  # print the training loss every N batches

    def __post_init__(self):
        for f in fields(self):
            setattr(self, f.name, _checked(f.name, getattr(self, f.name), f.type))

        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if self.save_dtype not in SAVE_DTYPES:
            raise ValueError(f"save_dtype must be one of {SAVE_DTYPES}, got {self.save_dtype!r}")
        if self.method != "coconut" and (self.c_thought or self.max_latent_stage):
            raise ValueError(f"c_thought and max_latent_stage must be 0 for method {self.method!r}")
        if self.epochs_per_stage < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("epochs_per_stage and gradient_accumulation_steps must be at least 1")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {self.lr_schedule!r}")
        if not 0 <= self.warmup_ratio < 1 or not 0 <= self.context_none_prob <= 1:
            raise ValueError("warmup_ratio must be in [0, 1) and context_none_prob in [0, 1]")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive (or None for no clipping)")
        if self.context_max_shots < 0 or self.val_shots < 0:
            raise ValueError("context_max_shots and val_shots can't be negative")
        if self.context_thoughts and self.method != "coconut":
            raise ValueError("context_thoughts is for COCONUT runs")
        if self.load_best_from and not (self.method == "coconut" and self.load_from_cot):
            raise ValueError("load_best_from is for COCONUT runs that start from a CoT run: set load_from_cot: true")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with open(path) as f:
            settings = yaml.safe_load(f)

        known = {f.name for f in fields(cls)}
        unknown = set(settings) - known
        if unknown:
            raise ValueError(f"unknown settings in {path}: {sorted(unknown)}")

        # John's configs write "None" for no value
        settings = {k: (None if v == "None" else v) for k, v in settings.items()}
        return cls(**settings)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def run_dir(self) -> Path:
        return Path(self.save_path) / self.name

    def stage(self, epoch: int) -> int:
        """Curriculum stage of `epoch` (counting from 0). Always 0 for CoT and No-CoT."""
        if self.method == "coconut":
            return epoch // self.epochs_per_stage
        return 0

    def is_final_stage(self, stage: int) -> bool:
        """True once every step is replaced and the number of thoughts no longer changes.

        Defined from the settings alone, not from the training data's step counts as John's evaluate.py does: on
        the easy split his formula ends the curriculum at stage 2, this at stage 4. Every CoT and No-CoT epoch is final.
        """
        return self.method != "coconut" or stage > self.max_latent_stage

    def check_same_run(self, saved: dict) -> None:
        """Raise if a restart's settings differ from the saved run's, except for CHANGEABLE_ON_RESTART. A setting the
        saved run doesn't have (it was added to the code later) counts as its default."""
        current = self.to_dict()
        defaults = {f.name: f.default for f in fields(self) if f.default is not MISSING}
        saved = {k: saved.get(k, defaults.get(k)) for k in current}
        changed = {
            k: (saved[k], current[k])
            for k in current
            if k not in CHANGEABLE_ON_RESTART and saved[k] != current[k]
        }
        if changed:
            details = ", ".join(f"{k}: {old!r} -> {new!r}" for k, (old, new) in changed.items())
            raise ValueError(
                f"{self.run_dir} holds a run with different settings ({details}). "
                "Use a new run name, or delete the old run folder."
            )

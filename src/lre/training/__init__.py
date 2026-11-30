"""Train COCONUT, CoT and No-CoT models on the files `scripts/prepare_data.py` writes."""

from .data import (
    Collator,
    LatentTokens,
    add_latent_tokens,
    build_prompts,
    build_stage,
    tokenize_records,
)

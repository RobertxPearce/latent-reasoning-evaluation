"""Shared by the COCONUT training and the penalty experiments: folders, fixed settings, building the model, saving."""

import gc
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from coconut import Coconut, PlainLM
from utils import set_seed

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/gsm_calib"  # written by make_split.py
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "openai-community/gpt2"
SEED = 0
MAX_NEW_TOKENS = 128
CURRICULUM = {
    "c_thought": 2,  # thoughts per replaced step
    "max_latent_stage": 3,
    "pad_latent_to_max": True,
    "uniform_prob": 0.0,
    "seed": SEED,
    "no_cot": False,
}
FINAL_STAGE = CURRICULUM["max_latent_stage"] + 1  # every written step replaced by the 6 thoughts


def atomic_json(data, path):
    temporary = Path(f"{path}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data))
    os.replace(temporary, path)


def atomic_torch_save(data, path):
    temporary = Path(f"{path}.tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)
    gc.collect()  # torch.save leaves a reference cycle that otherwise keeps what it saved in GPU memory


def build_model(thoughts, start=None):
    """GPT-2 as COCONUT's code builds it, in fp32: three marker tokens added, a checkpoint loaded if given, and the
    marker tokens' input and output rows set from `<<` when thoughts are used. Returns (model, tokenizer, (start, end,
    latent) token ids)."""
    set_seed(SEED)  # growing the embedding table draws at random
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    for token in ("<|start-latent|>", "<|end-latent|>", "<|latent|>"):
        tok.add_tokens(token)
    start_id, end_id, latent_id = tok.convert_tokens_to_ids(["<|start-latent|>", "<|end-latent|>", "<|latent|>"])
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    base.resize_token_embeddings(len(tok))
    if start is not None:
        state = torch.load(start, map_location="cpu")
        state = {k.removeprefix("base_causallm."): v for k, v in state.items() if k != "embedding.weight"}
        missing, unexpected = base.load_state_dict(state, strict=False)
        tied = {n for n, p in base.named_parameters()}
        assert not unexpected and not [k for k in missing if k in tied], (missing, unexpected)
    if thoughts:
        source = tok.convert_tokens_to_ids("<<")
        for token_id in (latent_id, start_id, end_id):
            base.get_input_embeddings().weight.data[token_id] = base.get_input_embeddings().weight.data[source]
            base.get_output_embeddings().weight.data[token_id] = base.get_output_embeddings().weight.data[source]
    model = Coconut(base, latent_id, start_id, end_id, tok.eos_token_id) if thoughts else PlainLM(base)
    return model.to(DEVICE), tok, (start_id, end_id, latent_id)


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16) if DEVICE == "cuda" else torch.autocast("cpu", enabled=False)


def normal_answer(answer):
    return answer.replace(",", "").strip().lower().rstrip(".")

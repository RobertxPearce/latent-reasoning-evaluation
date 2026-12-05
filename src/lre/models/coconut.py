# Based on COCONUT's coconut.py (Copyright (c) Meta Platforms, Inc. and affiliates, MIT License), as changed in
# John's version (Code/johns_coconut_implementation/coconut.py). The differences are listed in
# docs/implementation_differences.md.
"""
The models the training loop runs.

- `PlainLM`: a Hugging Face causal LM for runs without continuous thoughts (CoT, No-CoT).
- `Coconut`: the same model with continuous thoughts. The input at each `<|latent|>` position is the last-layer
  hidden state of the position before it.

Both return `Outputs` and compute the loss with `lm_loss`, which applies the output layer only where there is a
training target. The loss is the same as computing logits everywhere, without a batch x length x vocabulary tensor.
"""

from collections import namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lre.training.data import IGNORE_INDEX

# loss: training loss (None without labels); inputs_embeds: COCONUT's input vectors (None for PlainLM);
# logits: the last position's only (apply base_causallm.get_output_embeddings() to `hidden_states` for others);
# past_key_values: the key/value cache; hidden_states: last-layer hidden states at every position
Outputs = namedtuple("Outputs", ["loss", "inputs_embeds", "logits", "past_key_values", "hidden_states"])


def lm_loss(base_causallm: nn.Module, hidden_states: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy, averaged over the positions whose label is not IGNORE_INDEX.

    The output layer runs in the autocast precision, the loss itself in fp32.
    """
    mask = labels[:, 1:] != IGNORE_INDEX
    logits = base_causallm.get_output_embeddings()(hidden_states[:, :-1][mask])
    return F.cross_entropy(logits.float(), labels[:, 1:][mask])


class PlainLM(nn.Module):
    """A causal LM without continuous thoughts, for CoT and No-CoT.

    The wrapped model is `self.base_causallm`, so checkpoint keys start with "base_causallm.", as John's and the
    COCONUT model's do: a CoT checkpoint loads straight into a COCONUT model.
    """

    def __init__(self, base_causallm: nn.Module):
        super().__init__()
        self.base_causallm = base_causallm

    def forward(self, input_ids, attention_mask, labels=None, position_ids=None, **kwargs) -> Outputs:
        out = self.base_causallm.base_model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids
        )
        hidden = out.last_hidden_state
        loss = lm_loss(self.base_causallm, hidden, labels) if labels is not None else None

        return Outputs(
            loss=loss,
            inputs_embeds=None,
            logits=self.base_causallm.get_output_embeddings()(hidden[:, -1:]),
            past_key_values=out.past_key_values,
            hidden_states=hidden,
        )

    def generate(self, **kwargs) -> torch.Tensor:
        """Hugging Face's `generate`: the prompt followed by the new tokens."""
        return self.base_causallm.generate(**kwargs)


def thought_positions(input_ids: torch.Tensor, latent_id: int) -> list[list[int]]:
    """Each row's `<|latent|>` positions, in order.

    Raises ValueError unless every row's thoughts are consecutive and start at the same position, after at least
    one token. This is how `Collator` lays out a batch, and `Coconut.forward` relies on it: each pass computes one
    thought for the whole batch. (John's code assumes the same layout without checking it.)
    """
    positions = [[] for _ in range(input_ids.shape[0])]
    for row, pos in (input_ids == latent_id).nonzero().tolist():  # row by row, positions in order
        positions[row].append(pos)

    starts = {p[0] for p in positions if p}
    consecutive = all(p == list(range(p[0], p[0] + len(p))) for p in positions if p)
    if len(starts) > 1 or not consecutive or 0 in starts:
        raise ValueError(
            "each row's thoughts must be consecutive, after at least one token, and start at the same position in "
            "every row: build the batch with lre.training.data.Collator"
        )
    return positions


class Coconut(nn.Module):
    """A causal LM with continuous thoughts (COCONUT).

    The input vector at each `<|latent|>` position is replaced by the last-layer hidden state of the position before
    it. A batch whose rows have at most n thoughts takes n + 1 passes through the model: the first runs up to the
    first thought, each of the next n - 1 computes one more thought, and the last runs from the last thought to the
    end. The key/value cache carries everything already computed, and gradients flow back through every thought.

    Like `PlainLM`, the wrapped model is `self.base_causallm`. The input embedding table is also registered as
    `self.embedding` (the same tensor), so a checkpoint has the same keys as one from John's code, and either code
    loads the other's.
    """

    def __init__(self, base_causallm: nn.Module, latent_token_id: int, start_latent_id: int, end_latent_id: int,
                 eos_token_id: int):
        super().__init__()
        self.base_causallm = base_causallm
        self.latent_token_id = latent_token_id
        self.start_latent_id = start_latent_id
        self.end_latent_id = end_latent_id
        self.eos_token_id = eos_token_id
        self.embedding = base_causallm.get_input_embeddings()

    def forward(self, input_ids, attention_mask, labels=None, position_ids=None, **kwargs) -> Outputs:
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)

        positions = thought_positions(input_ids, self.latent_token_id)
        n_thoughts = max(len(p) for p in positions)
        inputs_embeds = self.embedding(input_ids)

        # Pass k computes the positions [start, end): up to the k-th thought (exclusive), then the rest
        first = next((p[0] for p in positions if p), 0)
        ends = [first + k for k in range(n_thoughts)] + [input_ids.shape[1]]

        hidden_parts, cache, start = [], None, 0
        for k, end in enumerate(ends):
            out = self.base_causallm.base_model(
                inputs_embeds=inputs_embeds[:, start:end],
                attention_mask=attention_mask[:, :end],  # the cache holds positions [0, start)
                position_ids=position_ids[:, start:end],
                past_key_values=cache,
                use_cache=True,
            )
            hidden_parts.append(out.last_hidden_state)
            cache = out.past_key_values

            if k < n_thoughts:
                # Fill thought k (at position `end`) of every row that has one with the hidden state just before it.
                # index_put makes a new tensor, so the vectors used by earlier passes stay as they were.
                rows = torch.tensor([i for i, p in enumerate(positions) if len(p) > k], device=input_ids.device)
                fed = out.last_hidden_state[rows, -1].to(inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.index_put((rows, torch.full_like(rows, end)), fed)
            start = end

        hidden = torch.cat(hidden_parts, dim=1)
        loss = lm_loss(self.base_causallm, hidden, labels) if labels is not None else None

        return Outputs(
            loss=loss,
            inputs_embeds=inputs_embeds,
            logits=self.base_causallm.get_output_embeddings()(hidden[:, -1:]),
            past_key_values=out.past_key_values,
            hidden_states=hidden,
        )

    def generate(self, input_ids, attention_mask=None, max_new_tokens=16, output_embedding=False, **kwargs):
        """Greedy answer to one prompt: the prompt followed by the new tokens, as a (1, length) tensor on the CPU.

        The prompt and its thoughts take one `forward`; each new token then takes one pass from the cache. As in
        the official code, the first new token is always kept, and generation stops before the end-of-text token.

        `attention_mask` is ignored (one prompt has no padding), and so are other Hugging Face arguments such as
        `do_sample` and `pad_token_id`: decoding is always greedy. With `output_embedding=True`, also returns the
        input vectors with the thoughts filled in, for analysis.
        """
        if input_ids.shape[0] != 1:
            raise ValueError(f"Coconut.generate takes one prompt at a time, got a batch of {input_ids.shape[0]}")

        device = input_ids.device
        out = self.forward(
            input_ids,
            torch.ones_like(input_ids),
            position_ids=torch.arange(input_ids.shape[1], device=device).unsqueeze(0),
        )
        tokens = input_ids[0].tolist()
        next_token = out.logits[0, -1].argmax().item()
        tokens.append(next_token)

        cache = out.past_key_values
        for _ in range(max_new_tokens - 1):
            step = self.base_causallm(
                input_ids=torch.tensor([[next_token]], device=device), past_key_values=cache, use_cache=True
            )
            cache = step.past_key_values
            next_token = step.logits[0, -1].argmax().item()
            if next_token == self.eos_token_id:
                break
            tokens.append(next_token)

        ids = torch.tensor(tokens).view(1, -1)
        return (ids, out.inputs_embeds) if output_embedding else ids

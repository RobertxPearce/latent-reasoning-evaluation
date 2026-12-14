# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""COCONUT's model wrapper (official code of Hao et al., COLM 2025), with our changes marked
`[modified]`.

`Coconut` runs any Hugging Face causal LM with continuous thoughts: the input at each thought position is the previous
position's last-layer hidden state, computed one pass per thought while the key/value cache holds everything before
it. `PlainLM` wraps the same model for runs without thoughts (CoT). Both apply the LM head only at labelled
positions (`lm_loss`), which saves memory with large vocabularies. The cache is passed on exactly as the model returned
it, because its kind depends on the family in transformers 4.51: GPT-2 returns tuples, the others a `DynamicCache`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import namedtuple
from transformers.models.gpt2 import GPT2LMHeadModel

# [modified] + cache; + last-layer hidden states of every position; `logits` only for the last position
# (apply the LM head, base_causallm.get_output_embeddings(), to `hidden_states` for other positions)
Outputs = namedtuple("Outputs", ["loss", "inputs_embeds", "logits", "past_key_values", "hidden_states"])
MAX_N_LATENT = 8


def lm_loss(base_causallm, hidden_states, labels):
    """[modified] Next-token cross-entropy, applying the LM head only where labels are set (not -100).
    Same value as computing logits at every position, without a (batch x length x 152k vocabulary) tensor."""
    mask = labels[:, 1:] != -100
    logits = base_causallm.get_output_embeddings()(hidden_states[:, :-1][mask])
    return F.cross_entropy(logits.float(), labels[:, 1:][mask])


class PlainLM(nn.Module):
    """[modified] The base model for runs without continuous thoughts (CoT), with the same memory-saving loss as Coconut."""

    def __init__(self, base_causallm):
        super().__init__()
        self.base_causallm = base_causallm

    def forward(self, input_ids, attention_mask, labels, position_ids, **kwargs):
        out = self.base_causallm.base_model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        hidden = out.last_hidden_state
        loss = lm_loss(self.base_causallm, hidden, labels) if labels is not None else None
        return Outputs(loss=loss, inputs_embeds=None,
                       logits=self.base_causallm.get_output_embeddings()(hidden[:, -1:]), past_key_values=out.past_key_values,
                       hidden_states=hidden)

    def generate(self, **kwargs):
        return self.base_causallm.generate(**kwargs)


class Coconut(nn.Module):

    def __init__(
        self,
        base_causallm,
        latent_token_id,
        start_latent_id,
        end_latent_id,
        eos_token_id,
        thought_input=None,
    ):

        super(Coconut, self).__init__()
        # [added] optional map applied to each fed-back state before it fills a latent slot (used to
        # detach thoughts from the penalty's gradient); None = the raw last-layer state, as published
        self.thought_input = thought_input
        self.gen_forward_cnt = 0
        self.base_causallm = base_causallm
        self.latent_token_id = latent_token_id
        self.eos_token_id = eos_token_id
        self.start_latent_id = start_latent_id
        self.end_latent_id = end_latent_id

        # tested with GPT2 and Llama3
        if isinstance(self.base_causallm, GPT2LMHeadModel):
            self.embedding = self.base_causallm.transformer.get_input_embeddings()
        else:
            self.embedding = self.base_causallm.get_input_embeddings()

    def forward(self, input_ids, attention_mask, labels, position_ids, **kwargs):

        # [modified] run the decoder only (`base_causallm.base_model`: `.model` in Qwen2/Llama, `.transformer` in
        # GPT-2) and keep its
        # last-layer hidden states; the LM head is applied afterwards only where it is needed (lm_loss)
        last_hidden = []

        latent_indices = (
            input_ids == self.latent_token_id
        ).nonzero()  # (num_latent_tokens_in_the_batch, 2)

        # [modified] one GPU->CPU copy instead of one .item() call per latent token
        latent_pairs = latent_indices.tolist()
        latent_lists = [
            [pos for b, pos in latent_pairs if b == i]
            for i in range(input_ids.shape[0])
        ]  # bs, num_latent_tokens_in_the_instance (difference across the batch)

        max_n_latents = max([len(l) for l in latent_lists])

        next_compute_range = (0, input_ids.shape[1])
        inputs_embeds = self.embedding(input_ids)

        if max_n_latents > 0:
            next_compute_range = (0, latent_indices[:, 1].min().item())
            # before the earliest latent token position

        kv_cache = None

        for pass_idx in range(max_n_latents):

            if kv_cache is None:
                # first forward pass
                outputs = self.base_causallm.base_model(
                    inputs_embeds=inputs_embeds[
                        :, next_compute_range[0] : next_compute_range[1], :
                    ],
                    attention_mask=attention_mask[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    position_ids=position_ids[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    use_cache=True,
                )
                hidden_states_offset = 0

            else:
                # [modified] reuse the cache as returned. The official code cut each (key, value) tuple down to the
                # positions before this pass, which removed nothing: the cache ends exactly where this pass begins.
                outputs = self.base_causallm.base_model(
                    inputs_embeds=inputs_embeds[
                        :, next_compute_range[0] : next_compute_range[1], :
                    ],
                    attention_mask=attention_mask[:, : next_compute_range[1]],
                    position_ids=position_ids[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    past_key_values=kv_cache,
                    use_cache=True,
                )

                hidden_states_offset = next_compute_range[0]
                # when we use kv_cache for the first k tokens
                # in `outputs.hidden_states`, [0, k) will be skipped
                # so we need to keep this offset to correctly use the last hidden states

            last_hidden.append(outputs.last_hidden_state)

            next_compute_range = (
                next_compute_range[1],
                (
                    input_ids.shape[1]
                    if pass_idx + 1 >= max_n_latents
                    else next_compute_range[1] + 1
                ),
            )

            hidden_states = outputs.last_hidden_state  # Get the last layer hidden states
            kv_cache = outputs.past_key_values

            # feedback the continuous thoughts to the input_embeds

            # first decide the positions to feedback
            filling_indices = [
                (instance_idx, mask_list[pass_idx])
                for instance_idx, mask_list in enumerate(latent_lists)
                if len(mask_list) > pass_idx
            ]

            # [modified] replace each latent slot with the preceding last hidden state.
            # The original split inputs_embeds into per-position tensors and re-stacked
            # them (slow, memory-heavy); index_put is the same out-of-place replacement.
            batch_idx = torch.tensor([b for b, _ in filling_indices], device=input_ids.device)
            token_idx = torch.tensor([t for _, t in filling_indices], device=input_ids.device)
            fed = hidden_states[batch_idx, token_idx - 1 - hidden_states_offset, :]
            inputs_embeds = inputs_embeds.index_put(
                (batch_idx, token_idx),
                fed if self.thought_input is None else self.thought_input(fed),
            )

        # final pass
        outputs = self.base_causallm.base_model(
            inputs_embeds=inputs_embeds[
                :, next_compute_range[0] : next_compute_range[1], :
            ],
            attention_mask=attention_mask[:, : next_compute_range[1]],
            position_ids=position_ids[:, next_compute_range[0] : next_compute_range[1]],
            past_key_values=kv_cache,  # [modified] as above; None when there are no thoughts
            use_cache=True,
        )

        last_hidden.append(outputs.last_hidden_state)

        self.gen_forward_cnt += max_n_latents + 1

        last_hidden = torch.cat(last_hidden, dim=-2)
        loss = lm_loss(self.base_causallm, last_hidden, labels) if labels is not None else None

        return Outputs(loss=loss, inputs_embeds=inputs_embeds, logits=self.base_causallm.get_output_embeddings()(last_hidden[:, -1:]),
                       past_key_values=outputs.past_key_values, hidden_states=last_hidden)

    def train(self):
        self.base_causallm.train()

    def eval(self):
        self.base_causallm.eval()

    def generate(
        self,
        input_ids,
        attention_mask,  # attention_mask is not used
        max_new_tokens=16,
        output_embedding=False,
        synced_gpus=False,
        **kwargs
    ):

        self.gen_forward_cnt = 0

        assert input_ids.shape[0] == 1, "only support batch_size == 1 now"

        tokens = input_ids[0].detach().tolist()

        outputs = self.forward(
            input_ids,
            torch.ones_like(input_ids, device=input_ids.device),
            None,  # [modified] no labels: no loss needed
            torch.arange(
                0, input_ids.shape[1], dtype=torch.long, device=input_ids.device
            ).reshape(1, -1),
        )
        inputs_embeds = outputs.inputs_embeds

        # get the first token using the current hidden state
        next_token = torch.argmax(outputs.logits[0, -1]).item()
        tokens.append(next_token)

        # [modified] continue from the cache of the full sequence (prompt + continuous thoughts)
        # instead of re-running the whole sequence for every new token; same greedy result, much faster.
        # The official code fed the embedding of each new token, which is what input_ids does here.
        past_key_values = outputs.past_key_values
        new_inputs_embeds = None
        for _ in range(max_new_tokens - 1):
            out = self.base_causallm(
                input_ids=torch.tensor([[next_token]], device=input_ids.device),
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            self.gen_forward_cnt += 1
            next_token = torch.argmax(out.logits[0, -1]).item()
            if next_token == self.eos_token_id:
                break
            tokens.append(next_token)

        if synced_gpus:
            # in FSDP, the number of forward pass need to be the same across devices
            while (
                self.gen_forward_cnt < max_new_tokens + MAX_N_LATENT
            ):  # leave some room for latent tokens
                self.gen_forward_cnt += 1
                _ = self.base_causallm(inputs_embeds=new_inputs_embeds)

        if output_embedding:
            # for analysis purpose (thought embeddings; the generated tokens are not included)
            return torch.tensor(tokens).view(1, -1), inputs_embeds

        else:
            return torch.tensor(tokens).view(1, -1)

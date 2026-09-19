"""Greedy output with a pending token that is not yet committed to KV."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Generation:
    token_ids: tuple[int, ...]
    committed_tokens: int
    pending_token: int | None
    stopped_on_eos: bool


@torch.inference_mode()
def generate(engine, prompt_ids, *, max_new_tokens, capacity=None, eos_token_ids=()):
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    engine.validate_ids(prompt_ids)
    # One input validation sync, never a new per-step sync beyond greedy output.
    if bool((prompt_ids < 0).any()) or bool(
        (prompt_ids >= engine.weights.dims.vocab_size).any()
    ):
        raise ValueError("prompt token outside vocabulary")
    eos = frozenset(eos_token_ids)
    if any(
        type(t) is not int or not 0 <= t < engine.weights.dims.vocab_size for t in eos
    ):
        raise ValueError("EOS token outside vocabulary")
    required = prompt_ids.numel() + max(0, max_new_tokens - 1)
    if capacity is None:
        capacity = required
    if type(capacity) is not int or capacity < required:
        raise ValueError(
            "capacity cannot hold the prompt and consumed generated tokens"
        )
    if max_new_tokens == 0:
        return Generation((), 0, None, False)
    output = []
    stopped = False
    with engine.new_request(capacity) as state:
        logits = engine.prefill(prompt_ids, state)
        for step in range(max_new_tokens):
            pending = int(logits[-1].argmax().item())
            output.append(pending)
            stopped = pending in eos
            if stopped or step + 1 == max_new_tokens:
                break
            logits = engine.decode(
                torch.tensor([pending], device=prompt_ids.device, dtype=torch.long),
                state,
            )
        committed = state.cache.len
    return Generation(tuple(output), committed, pending, stopped)

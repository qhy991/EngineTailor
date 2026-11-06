#!/usr/bin/env python3
"""#200 round-12 bounded lever: text-token compression via tokenizer cap.

mflux tokenizes the prompt with a 2048-token cap and ``truncation=True``
(``Qwen21WeightDefinition.get_tokenizers``).  The user's 3.6k-character
Chinese infographic prompt is 3178 raw tokens, so it is already truncated to
2048 before the text encoder runs — and that 2048-token text stream drives
both the one-time ``text_cache`` build and the key length of every image
denoise step.  Lowering the cap (e.g. to 512) shortens the text stream and
therefore the per-step cross-attention key sequence, at the cost of prompt
semantics.  This candidate only changes ``tokenizer.max_length``; the text
encoder, transformer math and sampler are untouched.

Quality protocol: reviewed-tolerance-v1 + A007 four-case semantic review, per
issue #200.  The A007 prompts are all well under the cap, so they should be
bit-exact; the long-zh case is the one that actually exercises the lever and
must be reviewed separately.
"""
from __future__ import annotations

_STATS = {"installed": False, "calls": 0, "original_max_length": None,
          "candidate_max_length": None, "prompt_lengths": []}


def install(mode, model=None, max_length: int = 512):
    """Cap the LanguageTokenizer's max_length before prompt encoding."""
    if model is None:
        raise RuntimeError("token-cap requires the live model to reach its tokenizer")
    tokenizer = model.tokenizers.get("qwen21")
    if tokenizer is None:
        raise RuntimeError("model has no 'qwen21' tokenizer to cap")
    original = int(getattr(tokenizer, "max_length", 0) or 0)
    if original <= 0:
        raise RuntimeError("tokenizer has no positive max_length to cap")
    tokenizer.max_length = int(max_length)
    _STATS.update({
        "installed": True,
        "mode": mode,
        "original_max_length": original,
        "candidate_max_length": int(max_length),
        "tokenizer_class": type(tokenizer).__name__,
    })
    return dict(_STATS)


def observe(prompt_chars: int, encoder_tokens: int, valid_tokens: int) -> None:
    _STATS["calls"] += 1
    _STATS["prompt_lengths"].append({
        "prompt_chars": int(prompt_chars),
        "encoder_tokens": int(encoder_tokens),
        "valid_tokens": int(valid_tokens),
    })


def stats() -> dict:
    return dict(_STATS)

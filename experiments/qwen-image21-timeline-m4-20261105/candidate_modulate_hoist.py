#!/usr/bin/env python3
"""Candidate for #194 round 9 / #175 item #7: elementwise fusion (modulate).

Hypothesis
----------
``Qwen21Transformer._image_forward`` broadcasts one ``mod1``/``mod2`` pair and
hands the *same* tensors to all 32 ``Qwen21TransformerBlock`` instances.  Each
block then re-evaluates four elementwise terms on those shared tensors::

    attn_input = norm1(x) * (1 + scale1)      # (1 + scale1)
    h = h + tanh(gate1) * attn(...)           # tanh(gate1)
    ...                                        # (1 + scale2), tanh(gate2)

i.e. 4 x 32 = 128 identical elementwise evaluations per denoise step, each
operating on a ``(1, N, inner)`` bf16 tensor (N=4096, inner=3072 -> 25 MB).
If MLX's whole-step ``mx.compile`` does *not* common-subexpression-eliminate
them, removing 124 redundant kernels/step is worth real GPU time; if it does,
the compiled graph is unchanged and the candidate is an A/A.

This module installs a class-level monkey patch *before*
``measure.install_patches()``, so the identical per-block ``stage("block")``
recorder and signposts time both arms.  The pinned mflux site-packages are
never modified on disk.

Numerics: bit-exact by construction.  The hoisted path computes the very same
operators on the very same inputs, once instead of 32 times, and each block
consumes the resulting arrays; no op order or dtype changes.
"""

from __future__ import annotations

import gc

import mlx.core as mx
from mlx import nn

# Trace-time accounting (mx.compile runs the Python body at trace only).
_STATS: dict = {"mode": None, "installed": False, "patched_transformers": 0,
                "trace_calls": 0, "terms_traced": 0}
_INSTALLED = False


def _live_transformers(model=None) -> list:
    """Every live ``Qwen21Transformer``; it is not its own subclass, so
    ``__subclasses__()`` misses the instance we actually run."""
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import (
        Qwen21Transformer,
    )

    found: list = []
    seen: set[int] = set()
    direct = getattr(model, "transformer", None)
    if direct is not None:
        found.append(direct)
        seen.add(id(direct))
    for obj in gc.get_objects():
        try:
            if isinstance(obj, Qwen21Transformer) and id(obj) not in seen:
                found.append(obj)
                seen.add(id(obj))
        except Exception:  # a broken/untracked object must not abort install
            continue
    return found


def image_forward_hoisted(
    self,
    hidden_states,
    key_text,
    value_text,
    st1,
    gt1,
    st2,
    gt2,
    rope_cos,
    rope_sin,
):
    """``Qwen21TransformerBlock.image_forward`` with the four shared
    modulation terms passed in instead of recomputed per block.

    Body is the upstream image_forward minus:
        scale1, gate1 = mx.split(mod1, 2, ...)
        scale2, gate2 = mx.split(mod2, 2, ...)
        ... (1 + scale1) ... nn.tanh(gate1) ...
    """
    attn_input = self.img_norm1(hidden_states) * st1
    hidden_states = hidden_states + gt1 * self.attn.image_attention(
        attn_input, key_text, value_text, rope_cos, rope_sin
    )

    mlp_input = self.img_norm2(hidden_states) * st2
    hidden_states = hidden_states + gt2 * self.img_mlp(mlp_input)
    return hidden_states


def hoisted_image_forward(self, hidden_states, timestep, text_kvs, rope_cos, rope_sin):
    """Upstream ``_image_forward`` with the four shared elementwise terms
    hoisted out of the 32-block loop."""
    _STATS["trace_calls"] += 1
    num_image_tokens = hidden_states.shape[1]
    timestep_rows = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)])
    temb = self.time_text_embed(timestep_rows)
    modulation = self.modulation(temb)
    mod1, mod2 = mx.split(modulation, 2, axis=-1)
    # image tokens read the sampled-t row (row 0)
    mod1 = mx.broadcast_to(mod1[0][None, None, :], (1, num_image_tokens, mod1.shape[-1]))
    mod2 = mx.broadcast_to(mod2[0][None, None, :], (1, num_image_tokens, mod2.shape[-1]))

    # ---- the lever: compute the block-shared modulation terms once --------
    scale1, gate1 = mx.split(mod1, 2, axis=-1)
    scale2, gate2 = mx.split(mod2, 2, axis=-1)
    st1 = 1 + scale1
    gt1 = nn.tanh(gate1)
    st2 = 1 + scale2
    gt2 = nn.tanh(gate2)
    _STATS["terms_traced"] += 4

    hidden_states = self.img_in(hidden_states)
    for block, (key_text, value_text) in zip(self.transformer_blocks, text_kvs):
        hidden_states = block.image_forward_hoisted(
            hidden_states, key_text, value_text, st1, gt1, st2, gt2, rope_cos, rope_sin
        )

    scale = self.norm_out.linear(nn.silu(temb))
    scale = mx.broadcast_to(scale[0][None, None, :], (1, num_image_tokens, scale.shape[-1]))
    hidden_states = self.proj_out(self.norm_out(hidden_states, scale))
    return hidden_states


def install(mode: str, model=None) -> dict:
    """Patch ``Qwen21Transformer`` for ``mode``.  Returns an install receipt."""
    global _INSTALLED
    if mode in (None, "", "none"):
        return {"mode": "none", "installed": False, "patched_transformers": 0}
    if mode != "modulate-hoist":
        raise ValueError(f"unknown candidate mode: {mode!r}")
    if _INSTALLED:
        return stats()

    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import (
        Qwen21Transformer,
    )
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer_block import (
        Qwen21TransformerBlock,
    )

    Qwen21Transformer._image_forward = hoisted_image_forward
    Qwen21TransformerBlock.image_forward_hoisted = image_forward_hoisted

    # Force any pre-existing compiled captures to retrace through the patched
    # body; inference_projections clears them anyway, but install must not
    # depend on that ordering.
    live = _live_transformers(model)
    for transformer in live:
        transformer._image_step_fn = None
        transformer._step_fn = None

    _STATS.update(mode=mode, installed=True, patched_transformers=len(live))
    _INSTALLED = True
    return stats()


def stats() -> dict:
    return dict(_STATS)

#!/usr/bin/env python3
"""#200 round-12 diagnostic: forced-eval per-phase GPU attribution.

The production image step is a single ``mx.compile``d graph, so the
software-axis ``attention``/``mlp`` spans only price graph construction and
cannot say where a long prompt's extra per-step time lands.  This diagnostic
arm:

1. replaces ``mx.compile`` with the identity, so ``mx.eval`` is legal inside
   the image step (``mx.compile`` forbids ``mx.eval`` in its body);
2. wraps ``Qwen21TransformerBlock.image_forward`` and inserts ``mx.eval``
   after the attention output and after the MLP output, recording GPU wall
   time per phase per (step, block).

Both arms of a comparison must install this candidate; it is a diagnostic,
not a performance arm.  The step-cache must be disabled for this arm so the
32 ``image_forward`` calls per denoise step line up with the inferred step
index.  Peak memory and swap still come from the harness receipt.
"""
from __future__ import annotations

import time

_ORIGINAL_COMPILE = None
_INSTALLED = False
_IMAGE_FORWARD_CALLS = 0
_STEP_PHASES: dict[int, dict] = {}


def install(mode, model=None):
    """Bypass mx.compile and instrument Qwen21TransformerBlock.image_forward."""
    global _ORIGINAL_COMPILE, _INSTALLED
    if _INSTALLED:
        return stats()
    import mlx.core as mx

    _ORIGINAL_COMPILE = mx.compile
    # Identity compile: the image step (and any other compiled region) runs
    # eager, so the eval boundaries below synchronize real GPU work.
    mx.compile = lambda fn, *args, **kwargs: fn

    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer_block import (
        Qwen21TransformerBlock,
    )

    def measured_image_forward(self, hidden_states, key_text, value_text,
                                mod1, mod2, rope_cos, rope_sin):
        global _IMAGE_FORWARD_CALLS
        t0 = time.perf_counter()
        scale1, gate1 = mx.split(mod1, 2, axis=-1)
        scale2, gate2 = mx.split(mod2, 2, axis=-1)

        attn_input = self.img_norm1(hidden_states) * (1 + scale1)
        attn_out = self.attn.image_attention(attn_input, key_text, value_text,
                                              rope_cos, rope_sin)
        # Drain norm1 + qkv qmm + concat + sdpa + out qmm.
        mx.eval(attn_out)
        t1 = time.perf_counter()

        hidden_states = hidden_states + mx.tanh(gate1) * attn_out
        mlp_input = self.img_norm2(hidden_states) * (1 + scale2)
        mlp_out = self.img_mlp(mlp_input)
        # Drain residual1 + norm2 + gate/proj/out qmm + swiglu.
        mx.eval(mlp_out)
        t2 = time.perf_counter()

        hidden_states = hidden_states + mx.tanh(gate2) * mlp_out
        t3 = time.perf_counter()

        # 32 image_forward calls per denoise step when the step-cache is off;
        # infer step/block without importing the harness.
        call = _IMAGE_FORWARD_CALLS
        _IMAGE_FORWARD_CALLS += 1
        step = call // 32
        row = _STEP_PHASES.setdefault(step, {
            "attn_ms": 0.0,
            "mlp_ms": 0.0,
            "other_ms": 0.0,
            "total_ms": 0.0,
            "blocks": 0,
            "text_kv_tokens": int(key_text.shape[2]),
            "image_tokens": int(hidden_states.shape[1]),
        })
        attn_ms = (t1 - t0) * 1000.0
        mlp_ms = (t2 - t1) * 1000.0
        total_ms = (t3 - t0) * 1000.0
        row["attn_ms"] += attn_ms
        row["mlp_ms"] += mlp_ms
        row["other_ms"] += max(0.0, total_ms - attn_ms - mlp_ms)
        row["total_ms"] += total_ms
        row["blocks"] += 1
        return hidden_states

    Qwen21TransformerBlock.image_forward = measured_image_forward
    _INSTALLED = True
    return {
        "mode": mode,
        "installed": True,
        "compile_bypassed": True,
        "original_compile": getattr(_ORIGINAL_COMPILE, "__name__",
                                     str(_ORIGINAL_COMPILE)),
        "patched": "Qwen21TransformerBlock.image_forward",
    }


def stats() -> dict:
    steps = []
    for step in sorted(_STEP_PHASES):
        row = _STEP_PHASES[step]
        steps.append({
            "step": step,
            **{k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in row.items()},
        })
    attn = sum(r["attn_ms"] for r in _STEP_PHASES.values())
    mlp = sum(r["mlp_ms"] for r in _STEP_PHASES.values())
    other = sum(r["other_ms"] for r in _STEP_PHASES.values())
    total = attn + mlp + other
    return {
        "installed": _INSTALLED,
        "image_forward_calls": _IMAGE_FORWARD_CALLS,
        "steps_measured": len(_STEP_PHASES),
        "phase_totals_ms": {
            "attention": round(attn, 4),
            "mlp": round(mlp, 4),
            "other": round(other, 4),
            "total": round(total, 4),
        },
        "phase_shares": {
            "attention": round(attn / total, 6) if total else None,
            "mlp": round(mlp / total, 6) if total else None,
            "other": round(other / total, 6) if total else None,
        },
        "per_step": steps,
    }

#!/usr/bin/env python3
"""Candidate for #178 / #175 item #4: compile the text-cache forward.

Hypothesis (STATUS.md): the 32 uncompiled text blocks in
``Qwen21Transformer._build_text_cache`` leave the GPU idle for ~5.07 s inside
one ``mx.eval`` because the CPU cannot supply the ~640 lazy primitives fast
enough.  Folding the whole text forward into one ``mx.compile`` graph should
collapse that per-primitive host cost and keep the GPU busy.

This module installs a class-level monkey patch *before*
``measure.install_patches()``, so the existing ``text_cache`` signpost and the
Chrome recorder time the candidate with the **identical instrument** used for
the baseline.  The pinned mflux site-packages are never modified on disk.

Numerics: the compiled body is the unchanged ``_build_text_cache`` loop (same
operators, same order, same dtypes).  The only structural difference is that
the in-body ``mx.eval`` is hoisted into the wrapper — MLX raises
``ValueError: Attempting to eval an array during function transformations`` if
``mx.eval`` runs inside a traced/compiled function — and the wrapper evaluates
the *same* array set (final text hidden stream + every block's K/V).  Expected
result: RGB-identical to the frozen reference (A/A control).

Falsifiers (STATUS.md §3):
  1. ``text_cache`` window stays ~6.7 s with ~5 s GPU idle -> not submission;
  2. fresh-process ``process_seconds`` does not drop -> compile-once cost ate
     the saving, so a shorter generate window is not a gain;
  3. RGB no longer matches the frozen reference -> numerics changed.
"""

from __future__ import annotations

import gc
import time

import mlx.core as mx

# id(transformer) -> {"fn": compiled fn, "fn_call_seconds": [...], ...}
_STATE: dict[int, dict] = {}
# Durable per-transformer accounting.  _STATE is popped by _clear_inference_
# projections() at inference_projections().__exit__ (mflux qwen_image_21.py:124
# wraps the whole loop), so a receipt written after generate would otherwise
# report compiled_transformers: 0 even though the candidate ran.  _HISTORY is
# never popped.
_HISTORY: list[dict] = []
# Number of patched_build() invocations; never reset, survives clear.
_TEXT_CACHE_CALLS = 0
# Transformers whose class-level build was actually replaced.  Kept separately
# from _STATE because _STATE is only populated on the first compiled call.
_PATCHED: set[int] = set()
_MODE: str | None = None
_COMPILE_WRAP_SECONDS = 0.0
_INSTALL_SECONDS = 0.0
_ORIGINAL_BUILD = None
_ORIGINAL_CLEAR = None


def _rusage_keys() -> tuple[str, ...]:
    return ("ru_utime", "ru_stime", "ru_minflt", "ru_majflt",
            "ru_nswap", "ru_nvcsw", "ru_nivcsw")


def _rusage_now() -> dict[str, float]:
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {k: getattr(r, k) for k in _rusage_keys()}


def _make_body(transformer):
    """Exact ``_build_text_cache`` body, minus its trailing ``mx.eval``.

    Returns ``(final_hidden_states, text_kvs)`` so the wrapper can evaluate the
    identical array set the baseline evaluates.
    """

    def body(encoder_hidden_states, rope_cos, rope_sin):
        text_len = encoder_hidden_states.shape[1]
        timestep_rows = mx.zeros((2,), dtype=mx.float32)
        temb = transformer.time_text_embed(timestep_rows)
        modulation = transformer.modulation(temb)
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        mod1 = mx.broadcast_to(mod1[1][None, None, :], (1, text_len, mod1.shape[-1]))
        mod2 = mx.broadcast_to(mod2[1][None, None, :], (1, text_len, mod2.shape[-1]))

        hidden_states = transformer.txt_in(encoder_hidden_states)
        text_kvs = []
        for block in transformer.transformer_blocks:
            hidden_states, key_text, value_text = block.text_forward(
                hidden_states, mod1, mod2, rope_cos[:text_len], rope_sin[:text_len]
            )
            text_kvs.append((key_text, value_text))
        return hidden_states, text_kvs

    return body


def _compiled_for(transformer):
    state = _STATE.get(id(transformer))
    if state is not None:
        return state
    global _COMPILE_WRAP_SECONDS
    started = time.perf_counter()
    fn = mx.compile(_make_body(transformer))
    _COMPILE_WRAP_SECONDS += time.perf_counter() - started
    record = {"transformer_type": type(transformer).__name__,
              "fn": fn, "fn_call_seconds": [], "rusage_first_fn": None,
              "first_fn_call": False, "cleared_by_inference_projections": False}
    _STATE[id(transformer)] = record
    _HISTORY.append(record)
    return record


def _live_transformers(model=None) -> list:
    """Every live ``Qwen21Transformer``; ``Qwen21Transformer`` is not its own
    subclass, so ``__subclasses__()`` misses the instance we actually run."""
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


def install(mode: str, model=None) -> dict:
    """Patch ``Qwen21Transformer`` for ``mode``.  Returns an install receipt.

    ``model`` is the just-constructed ``QwenImage21``; passing it is what makes
    the patch reach the live instance.  The ``gc`` sweep is a fallback for any
    other transformer in the process.
    """
    global _MODE, _ORIGINAL_BUILD, _ORIGINAL_CLEAR, _INSTALL_SECONDS
    if mode in (None, "", "none"):
        return {"mode": "none", "installed": False, "patched_transformers": 0}
    if mode != "compile-whole":
        raise ValueError(f"unknown candidate mode: {mode!r}")
    if _ORIGINAL_BUILD is not None:
        return {"mode": mode, "installed": True, "already_installed": True,
                "patched_transformers": len(_PATCHED)}

    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import (
        Qwen21Transformer,
    )

    started = time.perf_counter()
    _MODE = mode
    _ORIGINAL_BUILD = Qwen21Transformer._build_text_cache
    _ORIGINAL_CLEAR = Qwen21Transformer._clear_inference_projections

    def patched_build(self, encoder_hidden_states, rope_cos, rope_sin, geometry):
        global _TEXT_CACHE_CALLS
        _TEXT_CACHE_CALLS += 1
        state = _compiled_for(self)
        _PATCHED.add(id(self))
        ru0 = _rusage_now()
        fn_started = time.perf_counter()
        hidden_states, text_kvs = state["fn"](encoder_hidden_states, rope_cos, rope_sin)
        fn_elapsed = time.perf_counter() - fn_started
        state["fn_call_seconds"].append(fn_elapsed)
        if not state["first_fn_call"]:
            state["first_fn_call"] = True
            now = _rusage_now()
            state["rusage_first_fn"] = {k: now[k] - ru0[k] for k in ru0}
        # Same array set the baseline evaluates (final hidden stream + 32 K/V).
        arrays = [hidden_states]
        for key_text, value_text in text_kvs:
            arrays.extend((key_text, value_text))
        mx.eval(*arrays)
        return {"embedding": encoder_hidden_states, "geometry": geometry,
                "text_kvs": text_kvs}

    def patched_clear(self, *args, **kwargs):
        # The compiled graph captures weights as constants; a later generation
        # (different inference snapshot / adapters) must retrace.  Drop the
        # active entry but keep the durable history so the receipt still proves
        # the candidate executed.
        record = _STATE.pop(id(self), None)
        if record is not None:
            record["cleared_by_inference_projections"] = True
        return _ORIGINAL_CLEAR(self, *args, **kwargs)

    Qwen21Transformer._build_text_cache = patched_build
    Qwen21Transformer._clear_inference_projections = patched_clear

    targets = _live_transformers(model)
    # The class patch is installed; record which instances it can reach so the
    # receipt can prove the candidate was not a no-op.
    for transformer in targets:
        _PATCHED.add(id(transformer))

    _INSTALL_SECONDS = time.perf_counter() - started
    return {
        "mode": mode,
        "installed": True,
        "install_seconds": _INSTALL_SECONDS,
        "patched_transformers": len(_PATCHED),
        "transformer_types": [type(t).__name__ for t in targets],
    }


def stats() -> dict:
    per_transformer = []
    for state in _HISTORY:
        calls = state["fn_call_seconds"]
        per_transformer.append({
            "transformer_type": state["transformer_type"],
            "fn_calls": len(calls),
            "fn_call_seconds": [round(x, 6) for x in calls],
            "first_fn_call_seconds": round(calls[0], 6) if calls else None,
            "rusage_first_fn": state["rusage_first_fn"],
            "cleared_by_inference_projections": state["cleared_by_inference_projections"],
        })
    return {
        "mode": _MODE,
        "installed": _ORIGINAL_BUILD is not None,
        "install_seconds": round(_INSTALL_SECONDS, 6),
        "compile_wrap_seconds": round(_COMPILE_WRAP_SECONDS, 6),
        "patched_transformers": len(_PATCHED),
        "compiled_transformers": len(_HISTORY),
        "text_cache_calls": _TEXT_CACHE_CALLS,
        "per_transformer": per_transformer,
        "note": "patched_transformers is set at install; compiled_transformers "
                "and text_cache_calls prove patched_build() executed (the "
                "active _STATE entry is popped by inference_projections "
                "__exit__, so accounting lives in _HISTORY). fn_call_seconds "
                "excludes mx.eval (eval is timed by measure.py); the first "
                "call includes mx.compile tracing.",
    }

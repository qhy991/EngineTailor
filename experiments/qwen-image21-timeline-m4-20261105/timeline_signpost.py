"""Env-gated Python bridge to the os_signpost C shim.

The shim must be compiled separately (``signpost_shim.c``). This module is the
only thing the measurement harness imports: with ``QWENIMG_SIGNPOST`` unset it
performs no dylib load and every ``begin`` returns ``None`` immediately, so an
ordinary (trace-off, signpost-off) run pays one boolean check per span.

Span contract: ``begin(kind[, value])`` returns an opaque signpost id (``None``
when disabled); ``end(kind, id)`` closes it. Callers keep begin/end balanced in
a ``finally`` so early returns cannot leave an interval open.
"""

from __future__ import annotations

import ctypes
import os

# kind -> (shim symbol prefix, whether begin takes one int argument)
_TABLE: dict[str, tuple[str, bool]] = {
    "anchor": ("qsp_anchor", False),
    "request": ("qsp_request", False),
    "prompt_encode": ("qsp_prompt_encode", False),
    "projection_pack": ("qsp_projection_pack", False),
    "text_cache": ("qsp_text_cache", False),
    "step": ("qsp_step", True),
    "block": ("qsp_block", True),
    "text_block": ("qsp_text_block", True),
    "attention": ("qsp_attention", True),
    "text_attn": ("qsp_text_attn", True),
    "mlp": ("qsp_mlp", True),
    "final_norm": ("qsp_final_norm", False),
    "proj_head": ("qsp_proj_head", False),
    "vae": ("qsp_vae", False),
    "to_image": ("qsp_to_image", False),
    "eval": ("qsp_eval", False),
}

LIB = None
ENABLED = False
CALLS = 0  # ctypes calls made; reports instrumentation traffic
MISSING: str | None = None


def _load() -> None:
    global LIB, ENABLED, MISSING
    if os.environ.get("QWENIMG_SIGNPOST", "") != "1":
        return
    path = os.environ.get("QWENIMG_SIGNPOST_DYLIB", "")
    if not path:
        MISSING = "QWENIMG_SIGNPOST_DYLIB is unset"
        return
    try:
        lib = ctypes.CDLL(path)
    except OSError as exc:
        MISSING = f"cannot load {path}: {exc}"
        return
    for prefix, takes_int in _TABLE.values():
        begin = getattr(lib, f"{prefix}_begin")
        end = getattr(lib, f"{prefix}_end")
        if takes_int:
            begin.argtypes = [ctypes.c_int]
        else:
            begin.argtypes = []
        begin.restype = ctypes.c_uint64
        end.argtypes = [ctypes.c_uint64]
        end.restype = None
    LIB = lib
    ENABLED = True


def begin(kind: str, value: int = 0) -> int | None:
    """Emit an interval begin; returns the id to pass to :func:`end`."""
    global CALLS
    if LIB is None:
        return None
    prefix, takes_int = _TABLE[kind]
    fn = getattr(LIB, f"{prefix}_begin")
    CALLS += 1
    if takes_int:
        return int(fn(ctypes.c_int(int(value))))
    return int(fn())


def end(kind: str, signpost_id: int | None) -> None:
    """Emit the matching interval end. No-op when disabled or id is None."""
    global CALLS
    if LIB is None or signpost_id is None:
        return
    prefix, _ = _TABLE[kind]
    fn = getattr(LIB, f"{prefix}_end")
    CALLS += 1
    fn(ctypes.c_uint64(int(signpost_id)))


def close() -> None:
    """Release the loaded handle (called at process teardown, never required)."""
    global LIB, ENABLED
    LIB = None
    ENABLED = False


_load()

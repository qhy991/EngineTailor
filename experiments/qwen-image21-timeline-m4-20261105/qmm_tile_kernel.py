#!/usr/bin/env python3
"""Candidate for #188 round 6: retile the affine qmm kernel (BM/BK/BN only).

Selection/mechanism/falsifier were frozen in the issue *before* this module
was measured (issue comment on qhy991/EngineTailor#188):

* **Selection**: qmm tile/group micro-tune (candidate pool item 1).  qmm is
  92.3 % of stage time (146.0 ms per transformer block at M=1024), and the
  stock M4 kernel runs at 3.06 TFLOP/s = 92.9 % of the measured BF16 GEMM
  ceiling.  Only tile/group parameters may change -- no math change.
* **Mechanism**: MLX 0.32.3 non-NAX ``qmm()`` hardcodes ``BM=BN=BK=32`` and
  routes ``affine_qmm_t`` to the precompiled ``mlx.metallib``.  Each
  threadgroup loads one dequantized weight tile and uses it for ``BM`` rows,
  so doubling ``BM`` halves the number of threadgroups that reload the same
  weight tile (weight traffic ~ halves) while activation traffic and the
  per-output FP32 accumulation order are unchanged.  ``qmm_t_impl`` is a
  header template, so it can be instantiated with other tiles from a
  repo-local ``mx.fast.metal_kernel`` -- no MLX wheel rebuild and no edit of
  the pinned site-packages.
* **Falsifier** (frozen, issue comment): op-level A/A not bit-exact, or the
  chosen tile not faster on the real shapes; end-to-end trace-OFF paired
  AB/BA not positive in both pairs; RGB != frozen reference; any per-case
  regression or peak-memory/swap regression -> STOP.

This module installs a monkey patch on ``mlx.core.quantized_matmul``.  The
baseline arm is the unpatched ``measure.py`` path (``--candidate none``), so
the rollback path is the same function the candidate replaces.  The patch is
installed in the harness, never in the pinned mflux/MLX site-packages.

Eligibility is deliberately narrow: affine-int4, group 64, bf16, 2-D,
``transpose=True``, with ``M >= 512``, ``K >= 1024``, ``N >= 1024`` and the
tile divides the shape.  That selects exactly the seven image-token
projections per transformer block (4096/12288 dims, M=1024 or 2304) and
leaves the text-cache (M=55), modulation (M=2) and input/output heads alone.
Every ineligible call falls through to the original ``mx.quantized_matmul``.

The retiled kernel is built from MLX's own installed headers, read-only and
recursively inlined in-process (``#include "..."`` expanded, ``#pragma once``
dropped).  ``metal::utils()`` is auto-prepended by ``mx.fast.metal_kernel``,
matching MLX's own ``quantized.metal`` include order.  Header inlining and
the Metal JIT compile are lazy: they run on the candidate's first tiled
call, so they land in the first denoise eval and are counted as a real,
per-process candidate cost in the paired receipts -- never hidden warmup.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import mlx.core as mx

MODE_RE = re.compile(r"^qmm-bm(\d+)-bk(\d+)-bn(\d+)$")
QUOTED_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$')

# Files MLX itself concatenates for the affine qmm (quantized.metal):
# metal::gemm() + metal::quantized_utils() + metal::quantized(); the leading
# metal::utils() is prepended automatically by mx.fast.metal_kernel.
ROOT_HEADERS = (
    "mlx/backend/metal/kernels/steel/gemm/gemm.h",
    "mlx/backend/metal/kernels/quantized_utils.h",
    "mlx/backend/metal/kernels/quantized.h",
)

# Same body as the stock affine_qmm_t entry, parameterised on BM/BK/BN.
# Attribute names must appear literally so metal_kernel appends them to the
# generated kernel signature.
SOURCE = r"""
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  uint3 tid = threadgroup_position_in_grid;
  uint lid = thread_index_in_threadgroup;
  uint simd_gid = simdgroup_index_in_threadgroup;
  uint simd_lid = thread_index_in_simdgroup;
  qmm_t_impl<T, group_size, bits, aligned_N, BM, BK, BN>(
      w, scales, biases, x, y, Xs, Ws,
      kdim, ndim, mdim, kdim,
      tid, lid, simd_gid, simd_lid);
"""

_ORIGINAL = None
_MODE: str | None = None
_TILES: tuple[int, int, int] | None = None
_INSTALLED = False
_HEADER: str | None = None
_HEADER_INLINE_MS = 0.0
_KERNELS: dict[tuple[int, int, int, str], object] = {}
_COUNTS: dict[str, int] = {}
_FALLBACK: dict[str, int] = {}
_FIRST_CALL_BUILD_MS: float | None = None
_FIRST_CALL_TOTAL_MS: float | None = None
_COMPILED_SOURCES = 0


def parse_mode(mode: str) -> tuple[int, int, int]:
    """``qmm-bm<BM>-bk<BK>-bn<BN>`` -> (BM, BK, BN)."""
    match = MODE_RE.match(mode)
    if not match:
        raise ValueError(
            f"unsupported candidate mode {mode!r}; expected qmm-bm<BM>-bk<BK>-bn<BN>")
    bm, bk, bn = (int(part) for part in match.groups())
    if bm <= 0 or bk <= 0 or bn <= 0:
        raise ValueError(f"tile dimensions must be positive in {mode!r}")
    # qmm_t_impl static asserts (MLX 0.32.3 quantized.h): BK >= SIMD_SIZE
    # (32) and BK % SIMD_SIZE == 0, so BK is 32 or 64 for our group size.
    if bk < 32 or bk % 32:
        raise ValueError(f"BK must be >= 32 and a multiple of 32 in {mode!r}")
    # QuantizedBlockLoader: 2*BN <= group_size (64) -> BN <= 32.
    if bn > 32:
        raise ValueError(f"BN must be <= 32 for group_size=64 in {mode!r}")
    return bm, bk, bn


def _inline_header() -> str:
    """Recursively inline MLX's installed kernel headers, read-only."""
    include_root = Path(mx.__file__).resolve().parent / "include"
    memo: dict[str, str] = {}
    seen: set[str] = set()

    def inline(rel: str) -> str:
        # The seen guard must precede the memo: a memoized file already in the
        # current include chain must not be appended a second time.
        if rel in seen:
            return ""
        seen.add(rel)
        if rel in memo:
            return memo[rel]
        text = (include_root / rel).read_text(encoding="utf-8")
        out: list[str] = []
        for line in text.splitlines(keepends=False):
            match = QUOTED_INCLUDE.match(line)
            if match:
                child = match.group(1)
                if child.endswith(".h"):
                    out.append(inline(child))
                continue  # quoted includes are expanded, not preserved
            if "#pragma once" in line:
                continue
            out.append(line)  # angle includes (<metal_*>) are preserved
        joined = "\n".join(out)
        memo[rel] = joined
        return joined

    return "\n".join(inline(rel) for rel in ROOT_HEADERS)


def _ensure_header() -> str:
    global _HEADER, _HEADER_INLINE_MS
    if _HEADER is None:
        started = time.perf_counter()
        _HEADER = _inline_header()
        _HEADER_INLINE_MS = (time.perf_counter() - started) * 1e3
    return _HEADER


def _get_kernel(bm: int, bk: int, bn: int, dtype: mx.Dtype):
    global _COMPILED_SOURCES
    key = (bm, bk, bn, str(dtype))
    if key not in _KERNELS:
        _COMPILED_SOURCES += 1
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"affine_qmm_tile_bm{bm}_bk{bk}_bn{bn}",
            input_names=["w", "scales", "biases", "x", "kdim", "ndim", "mdim"],
            output_names=["y"],
            source=SOURCE,
            header=_ensure_header(),
        )
    return _KERNELS[key]


def _eligible(x, w, scales, biases, transpose, group_size, bits, mode) -> str | None:
    """Return None when the call may be retiled, else a fallback reason.

    mflux feeds mflux ``nn.QuantizedLinear`` a (batch, tokens, hidden) tensor,
    so ``x.ndim == 3`` in the real model.  MLX's own ``QuantizedMatmul::eval_gpu``
    then computes ``M = x.size() / K`` for a row-contiguous x with a 2-D
    weight (``non_batched`` rule) -- the batch dimension is flattened into M.
    We apply exactly that rule after ``mx.contiguous(x)`` in
    :func:`retiled_matmul`, which is the Python-side equivalent of MLX's
    ``ensure_row_contiguous_matrix`` (last-two-dims contiguous) plus its
    row-contiguity requirement for ``non_batched``.
    """
    if mode != "affine":
        return "mode_not_affine"
    if not transpose:
        return "not_transpose"
    if scales is None:
        return "no_scales"
    if biases is None:
        return "no_biases"
    if x.ndim < 2 or w.ndim != 2:
        return "not_matrix"
    if w.dtype != mx.uint32:
        return "weight_not_uint32"
    if x.dtype != mx.bfloat16 or scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        return "dtype_not_bf16"
    # Affine mode defaults (MLX ops.cpp quantization_params_from_mode).
    if (64 if group_size is None else group_size) != 64:
        return "not_gs64"
    if (4 if bits is None else bits) != 4:
        return "not_b4"
    k = x.shape[-1]
    m = x.size // k
    n = w.shape[0]
    bm, bk, bn = _TILES
    if m < 512 or k < 1024 or n < 1024:
        return "shape_below_image_projection_floor"
    if m % bm:
        return "M_not_divisible_by_BM"
    if k % bk:
        return "K_not_divisible_by_BK"
    if n % bn:
        return "N_not_divisible_by_BN"
    if n % 8:
        return "N_not_multiple_of_8_for_aligned_N"
    return None


def retiled_matmul(x, w, scales, biases, tiles: tuple[int, int, int], stream=None):
    """Run the retiled kernel for ``tiles=(BM, BK, BN)``; returns the output.

    Public so the op-level probe drives the *same* dispatch the end-to-end
    patch uses (probe and e2e must not be two different implementations).

    ``x`` may have leading batch dims; it is made row-contiguous and treated
    as ``(x.size // K, K)`` rows, matching MLX's ``non_batched`` qmm path
    (grid ``B = out.size / M / N = 1``).  The returned array keeps
    ``x.shape[:-1] + (N,)``.
    """
    bm, bk, bn = tiles
    x = mx.contiguous(x)  # no-op when already row-contiguous
    m = x.size // x.shape[-1]
    k = x.shape[-1]
    n = w.shape[0]
    tg = (32, 2, 2)  # stock qmm dispatch group_dims(32, wn=2, wm=2)
    grid = (((n + bn - 1) // bn) * tg[0],
            ((m + bm - 1) // bm) * tg[1], 1 * tg[2])
    out = _get_kernel(bm, bk, bn, x.dtype)(
        inputs=[w, scales, biases, x,
                mx.array(k, mx.int32), mx.array(n, mx.int32), mx.array(m, mx.int32)],
        output_shapes=[tuple(x.shape[:-1]) + (n,)], output_dtypes=[x.dtype],
        grid=grid, threadgroup=tg,
        template=[("T", x.dtype), ("group_size", 64), ("bits", 4),
                  ("aligned_N", True), ("BM", bm), ("BK", bk), ("BN", bn)],
        stream=stream,
    )[0]
    return out


def _quantized_matmul(x, w, scales=None, biases=None, transpose=True,
                      group_size=None, bits=None, mode="affine", *, stream=None):
    """Drop-in ``mx.quantized_matmul``; retiles eligible calls, else stock."""
    global _FIRST_CALL_BUILD_MS, _FIRST_CALL_TOTAL_MS
    reason = _eligible(x, w, scales, biases, transpose, group_size, bits, mode)
    if reason is not None:
        _FALLBACK[reason] = _FALLBACK.get(reason, 0) + 1
        return _ORIGINAL(x, w, scales, biases=biases, transpose=transpose,
                         group_size=group_size, bits=bits, mode=mode, stream=stream)

    tiles = _TILES
    started = time.perf_counter()
    out = retiled_matmul(x, w, scales, biases, tiles, stream=stream)
    build_ms = (time.perf_counter() - started) * 1e3
    if _FIRST_CALL_BUILD_MS is None:
        _FIRST_CALL_BUILD_MS = build_ms
        _FIRST_CALL_TOTAL_MS = build_ms  # + first eval, filled by probe/e2e
    _COUNTS["tiled_calls"] = _COUNTS.get("tiled_calls", 0) + 1
    return out


def install(mode: str, trace=None) -> None:
    """Patch ``mlx.core.quantized_matmul`` for ``mode`` before model load."""
    global _ORIGINAL, _MODE, _TILES, _INSTALLED
    tiles = parse_mode(mode)
    if _INSTALLED:
        if _MODE == mode:
            return
        raise RuntimeError(f"qmm tile candidate already installed as {_MODE}, "
                           f"cannot switch to {mode} in one process")
    _ORIGINAL = mx.quantized_matmul
    _MODE = mode
    _TILES = tiles
    mx.quantized_matmul = _quantized_matmul
    _INSTALLED = True
    _COUNTS["install_calls"] = _COUNTS.get("install_calls", 0) + 1


def uninstall() -> None:
    """Restore the original op (harness use only; the ``none`` arm never calls this)."""
    global _INSTALLED, _MODE, _TILES
    if _INSTALLED and _ORIGINAL is not None:
        mx.quantized_matmul = _ORIGINAL
    _INSTALLED = False
    _MODE = None
    _TILES = None


def stats() -> dict:
    """Receipt record for ``measure.py``; call at end of the process."""
    return {
        "mode": _MODE,
        "tiles": list(_TILES) if _TILES else None,
        "installed": _INSTALLED,
        "header_inline_ms": round(_HEADER_INLINE_MS, 3),
        "header_chars": len(_HEADER) if _HEADER is not None else 0,
        "compiled_sources": _COMPILED_SOURCES,
        "kernel_objects": len(_KERNELS),
        "tiled_calls": _COUNTS.get("tiled_calls", 0),
        "fallback_calls": sum(_FALLBACK.values()),
        "fallback_reasons": dict(sorted(_FALLBACK.items())),
        "first_call_build_ms": (None if _FIRST_CALL_BUILD_MS is None
                                else round(_FIRST_CALL_BUILD_MS, 3)),
    }

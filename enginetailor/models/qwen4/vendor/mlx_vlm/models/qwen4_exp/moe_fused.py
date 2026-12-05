# SPDX-License-Identifier: Apache-2.0
"""Bit-exact MXFP8 routed gate+up gather with fused SwiGLU epilogue (Apple M5 Ultra).

Exact transcription of MLX v0.32.4 (SHA 36969c09):
  - ``fp_quantized.h:333-420`` (``fp_qmv_fast_impl<bfloat16_t, 32, 8, false, false>``):
    8 elements/thread (2 uint32 packs of 4 FP8 E4M3 weights), 32 lanes/simdgroup
    (block_size=256), 1 FP8 E8M0 scale per 4 lanes (group_size=32), FP32 per-block
    accumulation ``result += scale * sum_{i=0..7}(x[i] * dequant_e4m3(w[i]))`` under
    default FP contraction, followed by ``simd_sum`` and ``static_cast<bfloat16_t>``.
  - ``fp8.h:3-80`` (``fp8_e4m3`` and ``fp8_e8m0`` conversion operators verbatim).
  - ``unary_ops.h:308-314`` + ``mlx_vlm.models.switch_layers.swiglu``:
    ``#pragma clang fp contract(off)`` in the epilogue only; exact BF16
    ``Sigmoid`` (``y = 1 / (1 + precise::exp(abs(g))); g < 0 ? y : 1 - y``),
    ``silu = g * sigmoid(g)``, ``out = silu * u``.

Each simdgroup computes ``RPS`` gate rows and their matching ``RPS`` up rows of
one selected expert, sharing the ``x_thread[8]`` load across both halves and
fusing SwiGLU directly in lane 0 with zero threadgroup memory or barriers. This
removes the separate compiled SwiGLU dispatch (40 dependent dispatches/token) and
its intermediate ``[1, 1, 8, 1, 1024]`` BF16 write/read, while binding a verified
zero-copy offset-0 one-expert view of the stacked expert weights so MLX's 50 MB
command-buffer cap does not force an extra commit before ``down_proj``.

Geometry variants (selected via ``QWEN4_OPT_MXFP8_SWIGLU_VARIANT``; all verified
50/50 random + 280/280 hard-magnitude = 330/330 bit-exact ``uint16`` array_equal
plus E=256 boundary experts):
  - ``nsg2_rps1`` (DEFAULT, KEPT; NSG=2, RPS=1, 64 threads/TG, 2 rows/SG,
    2048 TGs): half register footprint and 2x finer grid for dual-die load
    balance on ``applegpu_g17d``; 1-block paired screen vs tip c32b13eb:
    9.480 -> 8.996 ms (-0.485 ms, +5.11%), 100.0% top-1 on e1k/e4k/e16k,
    64.36 GB peak (+0.00 GB).
  - ``nsg2_rps2`` (KEPT alternative, non-default; NSG=2, RPS=2, 64 threads/TG,
    4 rows/SG, 1024 TGs): exact stock work-per-simdgroup and grid size; 1-block
    paired screen: 9.445 -> 9.093 ms (-0.352 ms, +3.72%), 100.0% top-1;
    superseded by ``nsg2_rps1``.
  - ``nsg4_rps2`` (KEPT alternative, non-default; NSG=4, RPS=2, 128 threads/TG,
    4 rows/SG, 512 TGs): 2x wider threadgroup sharing ``x`` across 4 simdgroups,
    half TG count; 1-block paired screen: 9.466 -> 9.134 ms (-0.333 ms, +3.51%),
    100.0% top-1; superseded by ``nsg2_rps1``.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np

VARIANTS: dict[str, tuple[int, int]] = {
    "nsg2_rps2": (2, 2),
    "nsg2_rps1": (2, 1),
    "nsg4_rps2": (4, 2),
}

_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct fp8_e4m3 {
  operator float16_t() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }

  operator float() thread {
    return static_cast<float>(this->operator float16_t());
  }

  uint8_t bits;
};

struct fp8_e8m0 {
  operator float() thread {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint32_t>(bits) << 23));
    return as_type<float>(out);
  }

  uint8_t bits;
};

inline float dequantize_e8m0(uint8_t s) {
  return float(*(thread fp8_e8m0*)(&s));
}

inline float dequantize_e4m3(uint8_t x) {
  return float(*(thread fp8_e4m3*)(&x));
}

inline float mxfp8_qdot8(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale) {
  float accum = 0.0f;
  for (int i = 0; i < 8; i++) {
    accum += x_thread[i] * dequantize_e4m3(w[i]);
  }
  return scale * accum;
}

#pragma clang fp contract(off)
inline bfloat16_t mxfp8_exact_sigmoid_bf16(bfloat16_t x) {
  bfloat16_t y = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + metal::precise::exp(metal::abs(x)));
  return (x < bfloat16_t(0.0f)) ? y : (bfloat16_t(1.0f) - y);
}

inline bfloat16_t mxfp8_exact_swiglu_bf16(bfloat16_t g, bfloat16_t u) {
  bfloat16_t silu_g = g * mxfp8_exact_sigmoid_bf16(g);
  return silu_g * u;
}
#pragma clang fp contract(on)
"""

_SOURCE = r"""
    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;
    constexpr int ROWS_PER_TG = NSG * RPS;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint slot = threadgroup_position_in_grid.z;
    const int out_row = int(threadgroup_position_in_grid.y) * ROWS_PER_TG
        + int(simd_gid) * RPS;

    const size_t expert = size_t(rhs[slot]);
    const size_t in_vec_size_w = size_t(K);
    const size_t in_vec_size_g = size_t(K / 32);

    const size_t expert_w_off = expert * (size_t(2 * NI) * in_vec_size_w);
    const size_t expert_s_off = expert * (size_t(2 * NI) * in_vec_size_g);

    const device uint8_t* wg = (const device uint8_t*)w
        + expert_w_off + size_t(out_row) * in_vec_size_w + simd_lid * 8;
    const device uint8_t* wu = wg + size_t(NI) * in_vec_size_w;

    const device uint8_t* sg = scales
        + expert_s_off + size_t(out_row) * in_vec_size_g + (simd_lid / SCALE_STEP_PER_THREAD);
    const device uint8_t* su = sg + size_t(NI) * in_vec_size_g;

    const device bfloat16_t* xp = x + simd_lid * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    thread float res_g[RPS] = {0};
    thread float res_u[RPS] = {0};

    for (int k = 0; k < K; k += BLOCK_SIZE) {
      #pragma unroll
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < RPS; row++) {
        const device uint8_t* wlg = wg + size_t(row) * in_vec_size_w;
        float scg = dequantize_e8m0(sg[size_t(row) * in_vec_size_g]);
        res_g[row] += mxfp8_qdot8(wlg, x_thread, scg);

        const device uint8_t* wlu = wu + size_t(row) * in_vec_size_w;
        float scu = dequantize_e8m0(su[size_t(row) * in_vec_size_g]);
        res_u[row] += mxfp8_qdot8(wlu, x_thread, scu);
      }
      wg += BLOCK_SIZE;
      wu += BLOCK_SIZE;
      sg += BLOCK_SIZE / 32;
      su += BLOCK_SIZE / 32;
      xp += BLOCK_SIZE;
    }

    device bfloat16_t* yp = y + size_t(slot) * size_t(NI) + out_row;
    for (int row = 0; row < RPS; row++) {
      float vg = simd_sum(res_g[row]);
      float vu = simd_sum(res_u[row]);
      if (simd_lid == 0) {
        yp[row] = mxfp8_exact_swiglu_bf16(
            static_cast<bfloat16_t>(vg), static_cast<bfloat16_t>(vu));
      }
    }
"""

_KERNEL: Any = None


def _get_kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="omlx_qwen4_mxfp8_gather_gate_up_swiglu",
            input_names=["x", "w", "scales", "rhs"],
            output_names=["y"],
            header=_HEADER,
            source=_SOURCE,
            ensure_row_contiguous=True,
        )
    return _KERNEL


def _address(a: mx.array) -> int:
    return np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data


def _expert_view(a: mx.array) -> mx.array:
    """Return ``a[:1]`` when it provably aliases ``a`` at offset 0, else ``a``."""
    view = a[:1]
    mx.eval(view)
    whole, first = memoryview(a), memoryview(view)
    if whole.c_contiguous and first.c_contiguous and _address(view) == _address(a):
        return view
    return a


def build_mxfp8_plan(switch_mlp: Any) -> tuple | None:
    """Extract and validate MXFP8 operands for one ``SwitchGLU`` block, or None."""
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU

    if switch_mlp is None or getattr(switch_mlp, "training", False):
        return None
    if type(switch_mlp.get("activation")) is not SwiGLU:
        return None
    gate_up = switch_mlp.get("gate_up_proj")
    down = switch_mlp.get("down_proj")
    if type(gate_up) is not QuantizedSwitchLinear or type(down) is not QuantizedSwitchLinear:
        return None
    if "bias" in gate_up or "bias" in down:
        return None
    if gate_up.get("biases") is not None or down.get("biases") is not None:
        return None
    if (gate_up.mode, gate_up.bits, gate_up.group_size) != ("mxfp8", 8, 32):
        return None
    if (down.mode, down.bits, down.group_size) != ("mxfp8", 8, 32):
        return None

    gw = gate_up["weight"]
    gs = gate_up["scales"]
    dw = down["weight"]
    ds = down["scales"]
    if gw.ndim != 3 or gs.ndim != 3 or dw.ndim != 3 or ds.ndim != 3:
        return None
    if gw.dtype != mx.uint32 or gs.dtype != mx.uint8:
        return None
    n_experts, two_ni, k_words = (int(v) for v in gw.shape)
    if two_ni % 16 != 0:
        return None
    ni = two_ni // 2
    k = k_words * 4
    if k % 256 != 0 or gs.shape != (n_experts, two_ni, k // 32):
        return None
    if dw.shape[0] != n_experts or dw.shape[2] * 4 != ni:
        return None

    gw_view = _expert_view(gw)
    gs_view = _expert_view(gs)
    # Retain parent gw/gs alongside their offset-0 views so buffers remain resident.
    return (gw, gs, gw_view, gs_view, dw, ds, k, ni)


def mxfp8_gather_gate_up_swiglu(
    x: mx.array,
    gw: mx.array,
    gs: mx.array,
    inds: mx.array,
    *,
    k: int,
    ni: int,
    variant: str = "nsg2_rps1",
) -> mx.array:
    """Run fused MXFP8 gate+up gather with bit-exact BF16 SwiGLU epilogue."""
    nsg, rps = VARIANTS.get(variant, (2, 1))
    rows_per_tg = nsg * rps
    top_k = int(inds.shape[-1])
    n_y_tgs = ni // rows_per_tg
    return _get_kernel()(
        inputs=[x, gw, gs, inds],
        template=[("K", k), ("NI", ni), ("NSG", nsg), ("RPS", rps)],
        grid=(32, n_y_tgs * nsg, top_k),
        threadgroup=(32, nsg, 1),
        output_shapes=[(1, 1, top_k, 1, ni)],
        output_dtypes=[mx.bfloat16],
    )[0]


def routed_mxfp8_swiglu(
    plan: tuple,
    x: mx.array,
    inds: mx.array,
    *,
    variant: str = "nsg2_rps1",
    use_view: bool = True,
) -> mx.array:
    """Fused MXFP8 gate+up+SwiGLU followed by stock MXFP8 ``down_proj`` gather."""
    gw, gs, gw_view, gs_view, dw, ds, k, ni = plan
    x_act = mxfp8_gather_gate_up_swiglu(
        x,
        gw_view if use_view else gw,
        gs_view if use_view else gs,
        inds,
        k=k,
        ni=ni,
        variant=variant,
    )
    out = mx.gather_qmm(
        x_act,
        dw,
        ds,
        None,
        rhs_indices=inds,
        transpose=True,
        group_size=32,
        bits=8,
        mode="mxfp8",
        sorted_indices=False,
    )
    return out.squeeze(-2)

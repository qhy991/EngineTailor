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

# Seam 1 (down_proj + combine) and Seam 2 (down_proj + shared SwiGLU +
# shared down_proj + combine) variants, selected via
# ``QWEN4_OPT_MOE_DOWN_COMBINE_VARIANT``. All verified 50/50 random +
# 280/280 hard-magnitude (40/40 at 1e-4, 1e-3, 1e-2, 0.05, 50, 100, 1000)
# = 330/330 bit-exact ``uint16`` array_equal against tip 41f75e14 (including
# E=256 boundary and duplicate experts):
#   - ``down_shared_combine_rps2`` (DEFAULT, KEPT; Seam 2, RPS=2, 1024 TGs,
#     9 SGs/TG = 288 threads): fuses MXFP8 down_proj (offset-0 view, removing
#     40 forced 50-MB command-buffer flushes/token) + shared SwiGLU + shared
#     down_proj + fused_moe_combine into 1 launch/layer (-120 launches/token);
#     1-block paired screen vs tip 41f75e14: 8.981 -> 8.770 ms (-0.211 ms,
#     +2.35%), 100.0% top-1 on e1k/e4k/e16k, 64.36 GB peak (+0.00 GB).
#   - ``down_combine_rps2`` (KEPT ablation, non-default; Seam 1, RPS=2,
#     1024 TGs, 8 SGs/TG = 256 threads): fuses MXFP8 down_proj (offset-0 view)
#     + fused_moe_combine while leaving shared SwiGLU + shared down_proj
#     separate (-40 launches/token, -40 CB flushes/token); 1-block paired
#     screen: 8.984 -> 8.810 ms (-0.174 ms, +1.94%), 100.0% top-1; superseded
#     by ``down_shared_combine_rps2``.
#   - ``down_shared_combine_rps4`` (KEPT alternative, non-default; Seam 2,
#     RPS=4, 512 TGs, 9 SGs/TG = 288 threads): half grid, double rows/SG;
#     1-block paired screen: 8.985 -> 8.883 ms (-0.102 ms, +1.14%), 100.0%
#     top-1; higher register pressure / coarser dual-die balance on g17d;
#     superseded by ``down_shared_combine_rps2``.
DOWN_COMBINE_VARIANTS: dict[str, tuple[str, int]] = {
    "down_combine_rps2": ("seam1", 2),
    "down_shared_combine_rps2": ("seam2", 2),
    "down_shared_combine_rps4": ("seam2", 4),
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

inline bfloat16_t moe_exact_combine_gate_bf16(bfloat16_t gate_val) {
  const float g = float(gate_val);
  const bfloat16_t e = bfloat16_t(1.0f + float(bfloat16_t(metal::precise::exp(metal::abs(g)))));
  const bfloat16_t y = bfloat16_t(metal::precise::divide(1.0f, float(e)));
  return g < 0.0f ? y : bfloat16_t(1.0f - float(y));
}

inline bfloat16_t moe_exact_combine_row_bf16(
    const threadgroup bfloat16_t* part,
    int row_offset,
    int rps,
    int top_k,
    const device bfloat16_t* scores,
    bfloat16_t shared_val,
    bfloat16_t gate_val) {
  bfloat16_t lane[8];
  for (int l = 0; l < 8; ++l) {
    lane[l] = bfloat16_t(0.0f);
  }
  for (int j = 0; j < top_k; ++j) {
    const bfloat16_t p = bfloat16_t(float(part[j * rps + row_offset]) * float(scores[j]));
    lane[j % 8] = bfloat16_t(float(p) + float(lane[j % 8]));
  }
  bfloat16_t acc = lane[0];
  for (int l = 1; l < 8; ++l) {
    acc = bfloat16_t(float(lane[l]) + float(acc));
  }
  const bfloat16_t s = moe_exact_combine_gate_bf16(gate_val);
  const bfloat16_t sh = bfloat16_t(float(s) * float(shared_val));
  return bfloat16_t(float(acc) + float(sh));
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

_DOWN_COMBINE_SOURCE = r"""
    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(threadgroup_position_in_grid.y) * RPS;
    const int slot = int(simd_gid);

    threadgroup bfloat16_t part[TOPK * RPS];

    const size_t expert = size_t(rhs[slot]);
    const size_t in_vec_size_w = size_t(K);
    const size_t in_vec_size_g = size_t(K / 32);

    const device uint8_t* ws = (const device uint8_t*)w
        + expert * (size_t(N) * in_vec_size_w)
        + size_t(out_row) * in_vec_size_w
        + simd_lid * 8;
    const device uint8_t* sc = scales
        + expert * (size_t(N) * in_vec_size_g)
        + size_t(out_row) * in_vec_size_g
        + (simd_lid / SCALE_STEP_PER_THREAD);
    const device bfloat16_t* xp = x_act + size_t(slot) * size_t(K) + simd_lid * VALUES_PER_THREAD;

    thread float x_thread[VALUES_PER_THREAD];
    thread float res[RPS] = {0};

    for (int k = 0; k < K; k += BLOCK_SIZE) {
      #pragma unroll
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < RPS; row++) {
        const device uint8_t* wl = ws + size_t(row) * in_vec_size_w;
        float s = dequantize_e8m0(sc[size_t(row) * in_vec_size_g]);
        res[row] += mxfp8_qdot8(wl, x_thread, s);
      }
      ws += BLOCK_SIZE;
      sc += BLOCK_SIZE / 32;
      xp += BLOCK_SIZE;
    }

    for (int row = 0; row < RPS; row++) {
      float v = simd_sum(res[row]);
      if (simd_lid == 0) {
        part[slot * RPS + row] = static_cast<bfloat16_t>(v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int r = int(simd_lid);
      const int h = out_row + r;
      out[h] = moe_exact_combine_row_bf16(
          part, r, RPS, TOPK, scores, shared_down[h], gate[0]);
    }
"""

_DOWN_SHARED_COMBINE_SOURCE = r"""
    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;
    constexpr int NPART = TOPK + 1;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(threadgroup_position_in_grid.y) * RPS;
    const int slot = int(simd_gid);

    threadgroup bfloat16_t part[NPART * RPS];

    if (slot == TOPK) {
      const device bfloat16_t* sg = proj + S1;
      const device bfloat16_t* su = proj + S2;
      const device bfloat16_t* mp = w_sdown + size_t(out_row) * size_t(KS);
      thread float result[RPS] = {0.0f};
      thread float v_coeff[4];
      thread bfloat16_t inter[4];

      for (int iter = 0; iter < KS / 128; ++iter) {
        const int bn = int(simd_lid) * 4 + iter * 128;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          v_coeff[tn] = float(mxfp8_exact_swiglu_bf16(sg[bn + tn], su[bn + tn]));
        }
        int mat_offset = 0;
        #pragma unroll
        for (int row = 0; row < RPS; ++row) {
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            inter[tn] = mp[mat_offset + bn + tn];
          }
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            result[row] += float(inter[tn]) * v_coeff[tn];
          }
          mat_offset += KS;
        }
      }
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
          result[row] += simd_shuffle_down(result[row], sn);
        }
        if (simd_lid == 0) {
          part[TOPK * RPS + row] = static_cast<bfloat16_t>(result[row]);
        }
      }
    } else {
      const size_t expert = size_t(rhs[slot]);
      const size_t in_vec_size_w = size_t(K);
      const size_t in_vec_size_g = size_t(K / 32);

      const device uint8_t* ws = (const device uint8_t*)w
          + expert * (size_t(N) * in_vec_size_w)
          + size_t(out_row) * in_vec_size_w
          + simd_lid * 8;
      const device uint8_t* sc = scales
          + expert * (size_t(N) * in_vec_size_g)
          + size_t(out_row) * in_vec_size_g
          + (simd_lid / SCALE_STEP_PER_THREAD);
      const device bfloat16_t* xp = x_act + size_t(slot) * size_t(K) + simd_lid * VALUES_PER_THREAD;

      thread float x_thread[VALUES_PER_THREAD];
      thread float res[RPS] = {0};

      for (int k = 0; k < K; k += BLOCK_SIZE) {
        #pragma unroll
        for (int i = 0; i < VALUES_PER_THREAD; i++) {
          x_thread[i] = xp[i];
        }
        for (int row = 0; row < RPS; row++) {
          const device uint8_t* wl = ws + size_t(row) * in_vec_size_w;
          float s = dequantize_e8m0(sc[size_t(row) * in_vec_size_g]);
          res[row] += mxfp8_qdot8(wl, x_thread, s);
        }
        ws += BLOCK_SIZE;
        sc += BLOCK_SIZE / 32;
        xp += BLOCK_SIZE;
      }

      for (int row = 0; row < RPS; row++) {
        float v = simd_sum(res[row]);
        if (simd_lid == 0) {
          part[slot * RPS + row] = static_cast<bfloat16_t>(v);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int r = int(simd_lid);
      const int h = out_row + r;
      out[h] = moe_exact_combine_row_bf16(
          part, r, RPS, TOPK, scores, part[TOPK * RPS + r], proj[S3]);
    }
"""

_DOWN_SHARED_W8_COMBINE_SOURCE = r"""
    constexpr int SIMD_SIZE = 32;
    constexpr int VALUES_PER_THREAD = 8;
    constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;
    constexpr int NPART = TOPK + 1;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(threadgroup_position_in_grid.y) * RPS;
    const int slot = int(simd_gid);

    threadgroup bfloat16_t part[NPART * RPS];

    if (slot == TOPK) {
      // Affine W8 quantized shared_down: w_sq is uint32 [N, KS/4] viewed as uint8 [N, KS],
      // w_ss/w_sb are bfloat16 [N, KS/GS]. KS=512, 32 lanes * 4 elems * 4 iters = 512.
      const device bfloat16_t* sg = sgu_buf + SG_OFF;
      const device bfloat16_t* su = sgu_buf + SU_OFF;
      const device uint8_t* wq = (const device uint8_t*)w_sq + size_t(out_row) * size_t(KS);
      const size_t n_groups = size_t(KS / GS);
      const device bfloat16_t* wss = w_ss + size_t(out_row) * n_groups;
      const device bfloat16_t* wsb = w_sb + size_t(out_row) * n_groups;
      thread float result[RPS] = {0.0f};
      thread float v_coeff[4];

      for (int iter = 0; iter < KS / 128; ++iter) {
        const int bn = int(simd_lid) * 4 + iter * 128;
        const int g = bn / GS;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          v_coeff[tn] = float(mxfp8_exact_swiglu_bf16(sg[bn + tn], su[bn + tn]));
        }
        #pragma unroll
        for (int row = 0; row < RPS; ++row) {
          const device uint8_t* wrow = wq + size_t(row) * size_t(KS) + bn;
          const float sc = float(wss[size_t(row) * n_groups + g]);
          const float bi = float(wsb[size_t(row) * n_groups + g]);
          float dot_q = 0.0f;
          float sum_x = 0.0f;
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            dot_q += float(wrow[tn]) * v_coeff[tn];
            sum_x += v_coeff[tn];
          }
          result[row] += sc * dot_q + bi * sum_x;
        }
      }
      #pragma unroll
      for (int row = 0; row < RPS; ++row) {
        float v = simd_sum(result[row]);
        if (simd_lid == 0) {
          part[TOPK * RPS + row] = static_cast<bfloat16_t>(v);
        }
      }
    } else {
      const size_t expert = size_t(rhs[slot]);
      const size_t in_vec_size_w = size_t(K);
      const size_t in_vec_size_g = size_t(K / 32);

      const device uint8_t* ws = (const device uint8_t*)w
          + expert * (size_t(N) * in_vec_size_w)
          + size_t(out_row) * in_vec_size_w
          + simd_lid * 8;
      const device uint8_t* sc = scales
          + expert * (size_t(N) * in_vec_size_g)
          + size_t(out_row) * in_vec_size_g
          + (simd_lid / SCALE_STEP_PER_THREAD);
      const device bfloat16_t* xp = x_act + size_t(slot) * size_t(K) + simd_lid * VALUES_PER_THREAD;

      thread float x_thread[VALUES_PER_THREAD];
      thread float res[RPS] = {0};

      for (int k = 0; k < K; k += BLOCK_SIZE) {
        #pragma unroll
        for (int i = 0; i < VALUES_PER_THREAD; i++) {
          x_thread[i] = xp[i];
        }
        for (int row = 0; row < RPS; row++) {
          const device uint8_t* wl = ws + size_t(row) * in_vec_size_w;
          float s = dequantize_e8m0(sc[size_t(row) * in_vec_size_g]);
          res[row] += mxfp8_qdot8(wl, x_thread, s);
        }
        ws += BLOCK_SIZE;
        sc += BLOCK_SIZE / 32;
        xp += BLOCK_SIZE;
      }

      for (int row = 0; row < RPS; row++) {
        float v = simd_sum(res[row]);
        if (simd_lid == 0) {
          part[slot * RPS + row] = static_cast<bfloat16_t>(v);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int r = int(simd_lid);
      const int h = out_row + r;
      out[h] = moe_exact_combine_row_bf16(
          part, r, RPS, TOPK, scores, part[TOPK * RPS + r], gate_buf[GATE_OFF]);
    }
"""

_KERNEL: Any = None
_DOWN_COMBINE_KERNEL: Any = None
_DOWN_SHARED_COMBINE_KERNEL: Any = None
_DOWN_SHARED_W8_COMBINE_KERNEL: Any = None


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


def _get_down_combine_kernel():
    global _DOWN_COMBINE_KERNEL
    if _DOWN_COMBINE_KERNEL is None:
        _DOWN_COMBINE_KERNEL = mx.fast.metal_kernel(
            name="omlx_qwen4_mxfp8_down_combine",
            input_names=["x_act", "w", "scales", "rhs", "scores", "shared_down", "gate"],
            output_names=["out"],
            header=_HEADER,
            source=_DOWN_COMBINE_SOURCE,
            ensure_row_contiguous=True,
        )
    return _DOWN_COMBINE_KERNEL


def _get_down_shared_combine_kernel():
    global _DOWN_SHARED_COMBINE_KERNEL
    if _DOWN_SHARED_COMBINE_KERNEL is None:
        _DOWN_SHARED_COMBINE_KERNEL = mx.fast.metal_kernel(
            name="omlx_qwen4_mxfp8_down_shared_combine",
            input_names=["x_act", "w", "scales", "rhs", "scores", "proj", "w_sdown"],
            output_names=["out"],
            header=_HEADER,
            source=_DOWN_SHARED_COMBINE_SOURCE,
            ensure_row_contiguous=True,
        )
    return _DOWN_SHARED_COMBINE_KERNEL


def _get_down_shared_w8_combine_kernel():
    global _DOWN_SHARED_W8_COMBINE_KERNEL
    if _DOWN_SHARED_W8_COMBINE_KERNEL is None:
        _DOWN_SHARED_W8_COMBINE_KERNEL = mx.fast.metal_kernel(
            name="omlx_qwen4_mxfp8_down_shared_w8_combine",
            input_names=[
                "x_act", "w", "scales", "rhs", "scores",
                "sgu_buf", "gate_buf", "w_sq", "w_ss", "w_sb",
            ],
            output_names=["out"],
            header=_HEADER,
            source=_DOWN_SHARED_W8_COMBINE_SOURCE,
            ensure_row_contiguous=True,
        )
    return _DOWN_SHARED_W8_COMBINE_KERNEL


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

    n_out = int(dw.shape[1])
    down_ok = (
        dw.dtype == mx.uint32
        and ds.dtype == mx.uint8
        and ni % 256 == 0
        and n_out % 8 == 0
        and ds.shape == (n_experts, n_out, ni // 32)
    )

    gw_view = _expert_view(gw)
    gs_view = _expert_view(gs)
    dw_view = _expert_view(dw) if down_ok else dw
    ds_view = _expert_view(ds) if down_ok else ds
    # Retain parent gw/gs/dw/ds alongside their offset-0 views so buffers remain resident.
    return (gw, gs, gw_view, gs_view, dw, ds, dw_view, ds_view, k, ni, n_out, down_ok)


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
    gw, gs, gw_view, gs_view, dw, ds, _dw_view, _ds_view, k, ni, _n_out, _down_ok = plan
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


def mxfp8_down_combine(
    x_act: mx.array,
    dw: mx.array,
    ds: mx.array,
    inds: mx.array,
    scores: mx.array,
    shared_down: mx.array,
    gate: mx.array,
    *,
    ni: int,
    n_out: int,
    rps: int = 2,
) -> mx.array:
    """Seam 1: fused MXFP8 ``down_proj`` gather + bit-exact ``fused_moe_combine``."""
    top_k = int(inds.shape[-1])
    n_y_tgs = n_out // rps
    return _get_down_combine_kernel()(
        inputs=[x_act, dw, ds, inds, scores, shared_down, gate],
        template=[("K", ni), ("N", n_out), ("TOPK", top_k), ("RPS", rps)],
        grid=(32, n_y_tgs * top_k, 1),
        threadgroup=(32, top_k, 1),
        output_shapes=[(1, 1, n_out)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mxfp8_down_shared_combine(
    x_act: mx.array,
    dw: mx.array,
    ds: mx.array,
    inds: mx.array,
    scores: mx.array,
    proj: mx.array,
    w_sdown: mx.array,
    *,
    ni: int,
    ks: int,
    n_out: int,
    s1: int,
    s2: int,
    s3: int,
    rps: int = 2,
) -> mx.array:
    """Seam 2: fused MXFP8 ``down_proj`` + shared SwiGLU + shared ``down_proj`` + combine."""
    top_k = int(inds.shape[-1])
    npart = top_k + 1
    n_y_tgs = n_out // rps
    return _get_down_shared_combine_kernel()(
        inputs=[x_act, dw, ds, inds, scores, proj, w_sdown],
        template=[
            ("K", ni),
            ("KS", ks),
            ("N", n_out),
            ("TOPK", top_k),
            ("RPS", rps),
            ("S1", s1),
            ("S2", s2),
            ("S3", s3),
        ],
        grid=(32, n_y_tgs * npart, 1),
        threadgroup=(32, npart, 1),
        output_shapes=[(1, 1, n_out)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mxfp8_down_shared_w8_combine(
    x_act: mx.array,
    dw: mx.array,
    ds: mx.array,
    inds: mx.array,
    scores: mx.array,
    sgu_buf: mx.array,
    gate_buf: mx.array,
    q_sdown: tuple[mx.array, mx.array, mx.array],
    *,
    ni: int,
    ks: int,
    gs: int,
    n_out: int,
    sg_off: int,
    su_off: int,
    gate_off: int,
    rps: int = 2,
) -> mx.array:
    """Seam 2-W8: fused MXFP8 ``down_proj`` + shared SwiGLU + affine W8 shared ``down_proj`` + combine."""
    top_k = int(inds.shape[-1])
    npart = top_k + 1
    n_y_tgs = n_out // rps
    w_sq, w_ss, w_sb = q_sdown
    return _get_down_shared_w8_combine_kernel()(
        inputs=[x_act, dw, ds, inds, scores, sgu_buf, gate_buf, w_sq, w_ss, w_sb],
        template=[
            ("K", ni),
            ("KS", ks),
            ("GS", gs),
            ("N", n_out),
            ("TOPK", top_k),
            ("RPS", rps),
            ("SG_OFF", sg_off),
            ("SU_OFF", su_off),
            ("GATE_OFF", gate_off),
        ],
        grid=(32, n_y_tgs * npart, 1),
        threadgroup=(32, npart, 1),
        output_shapes=[(1, 1, n_out)],
        output_dtypes=[mx.bfloat16],
    )[0]


def routed_mxfp8_down_shared_w8_combine(
    plan: tuple,
    x: mx.array,
    inds: mx.array,
    scores: mx.array,
    sgu_buf: mx.array,
    gate_buf: mx.array,
    q_sdown: tuple[mx.array, mx.array, mx.array],
    *,
    ks: int,
    gs: int,
    sg_off: int,
    su_off: int,
    gate_off: int,
    shared_swiglu_fn: Any,
    gate_up_variant: str = "nsg2_rps1",
    down_variant: str = "down_shared_combine_rps2",
    sdown_mode: str = "seam2",
    use_view: bool = True,
) -> mx.array | None:
    """Opt-in W8 shared-expert combine: fused Seam 2-W8 or Seam 1 + quantized_matmul."""
    gw, gs_routed, gw_view, gs_view, dw, ds, dw_view, ds_view, k, ni, n_out, down_ok = plan
    top_k = int(inds.shape[-1])
    if (
        not down_ok
        or top_k not in (8, 10)
        or x.dtype != mx.bfloat16
        or scores.dtype != mx.bfloat16
        or sgu_buf.dtype != mx.bfloat16
        or gate_buf.dtype != mx.bfloat16
    ):
        return None
    _seam, rps = DOWN_COMBINE_VARIANTS.get(down_variant, ("seam2", 2))
    if n_out % rps != 0:
        return None

    x_act = mxfp8_gather_gate_up_swiglu(
        x,
        gw_view if use_view else gw,
        gs_view if use_view else gs_routed,
        inds,
        k=k,
        ni=ni,
        variant=gate_up_variant,
    )
    dw_arg = dw_view if use_view else dw
    ds_arg = ds_view if use_view else ds

    if sdown_mode == "seam2" and ks % 128 == 0 and gs in (32, 64, 128) and ks % gs == 0:
        return mxfp8_down_shared_w8_combine(
            x_act,
            dw_arg,
            ds_arg,
            inds,
            scores,
            sgu_buf,
            gate_buf,
            q_sdown,
            ni=ni,
            ks=ks,
            gs=gs,
            n_out=n_out,
            sg_off=sg_off,
            su_off=su_off,
            gate_off=gate_off,
            rps=rps,
        )

    sg = sgu_buf[..., sg_off : sg_off + ks]
    su = sgu_buf[..., su_off : su_off + ks]
    gate = gate_buf[..., gate_off : gate_off + 1]
    shared_down = mx.quantized_matmul(
        shared_swiglu_fn(sg, su),
        *q_sdown,
        transpose=True,
        group_size=gs,
        bits=8,
        mode="affine",
    )
    return mxfp8_down_combine(
        x_act,
        dw_arg,
        ds_arg,
        inds,
        scores,
        shared_down,
        gate,
        ni=ni,
        n_out=n_out,
        rps=rps,
    )


def routed_mxfp8_down_combine(
    plan: tuple,
    x: mx.array,
    inds: mx.array,
    scores: mx.array,
    proj: mx.array,
    w_sdown: mx.array,
    s1: int,
    s2: int,
    s3: int,
    shared_swiglu_fn: Any,
    *,
    gate_up_variant: str = "nsg2_rps1",
    down_variant: str = "down_shared_combine_rps2",
    use_view: bool = True,
) -> mx.array | None:
    """Run fused gate+up+SwiGLU followed by fused down+combine (Seam 1 or Seam 2).

    Returns None when shapes/dtypes fall outside the bit-exact kernel preconditions
    so callers can fall back to the stock tip path without altering numerics.
    """
    gw, gs, gw_view, gs_view, dw, ds, dw_view, ds_view, k, ni, n_out, down_ok = plan
    top_k = int(inds.shape[-1])
    if (
        not down_ok
        or top_k not in (8, 10)
        or x.dtype != mx.bfloat16
        or scores.dtype != mx.bfloat16
        or proj.dtype != mx.bfloat16
        or proj.shape[-1] != s3 + 1
    ):
        return None
    seam, rps = DOWN_COMBINE_VARIANTS.get(down_variant, ("seam2", 2))
    if n_out % rps != 0:
        return None

    x_act = mxfp8_gather_gate_up_swiglu(
        x,
        gw_view if use_view else gw,
        gs_view if use_view else gs,
        inds,
        k=k,
        ni=ni,
        variant=gate_up_variant,
    )
    dw_arg = dw_view if use_view else dw
    ds_arg = ds_view if use_view else ds

    if seam == "seam2":
        ks = s2 - s1
        if (
            s3 - s2 == ks
            and w_sdown.ndim == 2
            and w_sdown.dtype == mx.bfloat16
            and w_sdown.shape == (n_out, ks)
            and 64 < ks < 16 * n_out
            and ks % 128 == 0
        ):
            return mxfp8_down_shared_combine(
                x_act,
                dw_arg,
                ds_arg,
                inds,
                scores,
                proj,
                w_sdown,
                ni=ni,
                ks=ks,
                n_out=n_out,
                s1=s1,
                s2=s2,
                s3=s3,
                rps=rps,
            )

    sg = proj[..., s1:s2]
    su = proj[..., s2:s3]
    gate = proj[..., s3:]
    shared_down = shared_swiglu_fn(sg, su) @ w_sdown.T
    return mxfp8_down_combine(
        x_act,
        dw_arg,
        ds_arg,
        inds,
        scores,
        shared_down,
        gate,
        ni=ni,
        n_out=n_out,
        rps=rps,
    )

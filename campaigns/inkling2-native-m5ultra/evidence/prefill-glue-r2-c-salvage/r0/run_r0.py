"""R0: Capture real prefill inputs (e1k, e10k first/mid/last, e100k first/mid/last), verify exact
array_equal for every candidate prefill glue fusion BEFORE timing, time each model-free in a
dependent chain (single CB, best of >= 7), and write runs/native-prefill-glue-r2-c/r0/price.json."""
from __future__ import annotations

import collections
import datetime as dt
import gc
import json
import os
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from enginetailor.models.inkling2 import native
from enginetailor.models.inkling2.vendor import kernels, model_impl

PROMPTS = Path("enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json")
OUT_JSON = Path("runs/native-prefill-glue-r2-c/r0/price.json")


def thermal_level() -> int:
    try:
        out = subprocess.check_output(
            ["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], text=True
        ).strip()
        return int(out.split()[-1])
    except Exception:
        return -1


# ---------------------------------------------------------------------------
# Candidate Metal kernels (R0 prototypes; exact, array_equal checked before timing)
# ---------------------------------------------------------------------------

# C1b: Vectorized moe_swiglu_scaled (V=4 output pairs = 8 contiguous bf16s = 16B load per thread)
_MOE_SWIGLU_V4_HEADER = """
#pragma clang fp contract(off)
"""

_MOE_SWIGLU_V4_SOURCE = """
    const uint j4 = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    const uint j0 = j4 * 4;
    if (j0 >= I) return;
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    T sb = T(1);
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        sb = static_cast<T>(s13);
    }
    // 16-byte coalesced load of 8 contiguous bfloats (4 interleaved gate/up pairs),
    // unpacked via ushort/as_type<T> (avoids strict-aliasing UB on thread T*).
    const uint4 packed = *(const device uint4*)(y + size_t(p) * (2 * I) + 2 * j0);
    ushort raw[8];
    raw[0] = ushort(packed.x & 0xFFFFu);
    raw[1] = ushort(packed.x >> 16);
    raw[2] = ushort(packed.y & 0xFFFFu);
    raw[3] = ushort(packed.y >> 16);
    raw[4] = ushort(packed.z & 0xFFFFu);
    raw[5] = ushort(packed.z >> 16);
    raw[6] = ushort(packed.w & 0xFFFFu);
    raw[7] = ushort(packed.w >> 16);
    ushort out_raw[4];
    for (int k = 0; k < 4; ++k) {
        const T gv_t = as_type<T>(raw[2 * k]);
        const T uv_t = as_type<T>(raw[2 * k + 1]);
        float g, u;
        if (HAS_S) {
            const T yg = gv_t * sb;
            const T yu = uv_t * sb;
            g = static_cast<float>(yg);
            u = static_cast<float>(yu);
        } else {
            g = static_cast<float>(gv_t);
            u = static_cast<float>(uv_t);
        }
        const float a0 = g / gc;
        const float a1 = metal::precise::tanh(a0);
        const float a2 = a1 * gc;
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sg = (g < 0) ? sy : 1.0f - sy;
        const float a3 = a2 * sg;
        const float b0 = u / uc;
        const float b1 = metal::precise::tanh(b0);
        const float b2 = b1 * uc;
        out_raw[k] = as_type<ushort>(static_cast<T>(a3 * b2));
    }
    uint2 out_p;
    out_p.x = uint(out_raw[0]) | (uint(out_raw[1]) << 16);
    out_p.y = uint(out_raw[2]) | (uint(out_raw[3]) << 16);
    *(device uint2*)(act + size_t(p) * I + j0) = out_p;
"""

_k_swiglu_v4 = None


def cand_moe_swiglu_v4(y, idx, gs, c, gcap, ucap):
    global _k_swiglu_v4
    if _k_swiglu_v4 is None:
        _k_swiglu_v4 = mx.fast.metal_kernel(
            name="et_r0_moe_swiglu_v4",
            input_names=["y", "idx", "gs", "c", "gcap", "ucap"],
            output_names=["act"],
            header=_MOE_SWIGLU_V4_HEADER,
            source=_MOE_SWIGLU_V4_SOURCE,
        )
    two_i = y.shape[-1]
    half = two_i // 2
    pairs = y.size // two_i
    has_s = gs is not None
    gcap = gcap.reshape(1)
    ucap = ucap.reshape(1)
    gx = half // 4
    tg_x = 144 if gx % 144 == 0 else min(256, gx)
    out = _k_swiglu_v4(
        inputs=[
            y.reshape(pairs, two_i),
            idx.reshape(-1).astype(mx.uint32),
            gs if has_s else gcap,
            c if has_s else gcap,
            gcap,
            ucap,
        ],
        template=[("T", y.dtype), ("I", int(half)), ("HAS_S", bool(has_s))],
        grid=(gx, pairs, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(pairs, half)],
        output_dtypes=[y.dtype],
    )[0]
    return out.reshape(*y.shape[:-1], half)


# C2b: Fused prefill_mix_tail + rms_norm_fused (eliminates 56.6MB/18.9MB FP32 round-trip + norm launch)
# Note: mix_elem runs with fp contract(off) (exact match to prefill_mix_tail), while RMS sum
# acc += xi * xi runs in default contraction mode (exact match to _RMS_SOURCE / MLX rms_single_row)!
_MIX_TAIL_RMS_HEADER = """
inline float et_mix_elem_no_fma(float g_in, float f_in, float xv, float mv) {
#pragma clang fp contract(off)
    const float gain = metal::precise::tanh(g_in);
    const float forget = metal::precise::tanh(f_in);
    const float a = 1.0f - forget;
    const float b = a * xv;
    const float c = gain * mv;
    return b + c;
}
"""

_MIX_TAIL_RMS_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int ib = int(gid) / rows;
    const int ri = int(gid) - ib * rows;
    const int bi = ri / L;
    const int li = ri - bi * L;
    const int c0 = int(lid) * NR;

    const device float* gp = gates + size_t(ib) * size_t(gates_strides[0])
                           + size_t(ri) * size_t(gates_strides[1]);
    const int gc = int(gates_strides[2]);
    const device float* xp = x + size_t(ib) * size_t(x_strides[0])
                           + size_t(bi) * size_t(x_strides[1])
                           + size_t(li) * size_t(x_strides[2]);
    const int xc = int(x_strides[3]);
    const device float* mp = msg + size_t(ib) * size_t(msg_strides[0])
                           + size_t(bi) * size_t(msg_strides[1])
                           + size_t(li) * size_t(msg_strides[2]);
    const int mc = int(msg_strides[3]);

    float xv[NR];
    float acc = 0.0f;
    if (c0 + NR <= D) {
        if (gc == 1 && xc == 1 && mc == 1) {
            const float4 g4 = *(const device float4*)(gp + c0);
            const float4 f4 = *(const device float4*)(gp + D + c0);
            const float4 x4 = *(const device float4*)(xp + c0);
            const float4 m4 = *(const device float4*)(mp + c0);
            for (int i = 0; i < NR; ++i) {
                float xi = et_mix_elem_no_fma(g4[i], f4[i], x4[i], m4[i]);
                xv[i] = xi;
                acc += xi * xi;
            }
        } else {
            for (int i = 0; i < NR; ++i) {
                const int ji = c0 + i;
                float xi = et_mix_elem_no_fma(gp[ji * gc], gp[(D + ji) * gc],
                                              xp[ji * xc], mp[ji * mc]);
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            const int ji = c0 + i;
            if (ji < D) {
                float xi = et_mix_elem_no_fma(gp[ji * gc], gp[(D + ji) * gc],
                                              xp[ji * xc], mp[ji * mc]);
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device TW* wp = (MULTI_W ? (ib == 0 ? w0 : (ib == 1 ? w1 : w2)) : w0) + c0;
    device TO* outr = out + size_t(gid) * D + c0;
    if (c0 + NR <= D) {
        for (int i = 0; i < NR; ++i) {
            const float wi = static_cast<float>(wp[i]);
            const float t = xv[i] * local_inv_mean[0];
            outr[i] = static_cast<TO>(wi * t);
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                const float wi = static_cast<float>(wp[i]);
                const float t = xv[i] * local_inv_mean[0];
                outr[i] = static_cast<TO>(wi * t);
            }
        }
    }
"""

_k_mix_tail_rms = None


def cand_prefill_mix_tail_rms(gates, x, msg, w0, eps, out_dtype, w1=None, w2=None):
    global _k_mix_tail_rms
    if _k_mix_tail_rms is None:
        _k_mix_tail_rms = mx.fast.metal_kernel(
            name="et_r0_prefill_mix_tail_rms",
            input_names=["gates", "x", "msg", "w0", "w1", "w2", "eps"],
            output_names=["out"],
            header=_MIX_TAIL_RMS_HEADER,
            source=_MIX_TAIL_RMS_SOURCE,
            ensure_row_contiguous=False,
        )
    n, b, length, d = x.shape
    rows = b * length
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    multi_w = w1 is not None and w2 is not None
    eps_a = eps if isinstance(eps, mx.array) else mx.array([float(eps)], dtype=mx.float32)
    return _k_mix_tail_rms(
        inputs=[gates, x, msg, w0, w1 if multi_w else w0, w2 if multi_w else w0, eps_a],
        template=[("D", int(d)), ("TW", w0.dtype), ("TO", out_dtype), ("MULTI_W", bool(multi_w))],
        grid=(n * rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[out_dtype],
    )[0]


# C2c: Vectorized + sliding-dedup prefill_mix_head (when x_strides[0] == 0 on N=3 sliding,
# compute x's RMS once and write s=0,2,4; plus float4 loads when stride == 1!)
_MIX_HEAD_OPT_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint gid = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int N = int(x_shape[0]);
    const int L = int(x_shape[2]);
    const int rows = int(x_shape[1]) * L;
    const int c0 = int(lid) * NR;

    // If DEDUP_X: gid in [0, (N + 1) * rows): slot 0..N-1 = msg[0..N-1], slot N = shared x!
    int is_msg, ii, r;
    if (DEDUP_X) {
        const int slot = int(gid) / rows;
        r = int(gid) - slot * rows;
        if (slot < N) {
            is_msg = 1;
            ii = slot;
        } else {
            is_msg = 0;
            ii = 0;
        }
    } else {
        const int s = int(gid) / rows;
        r = int(gid) - s * rows;
        is_msg = s & 1;
        ii = s >> 1;
    }
    const int bi = r / L;
    const int li = r - bi * L;
    const device float* src;
    int es;
    if (is_msg) {
        src = msg + size_t(ii) * size_t(msg_strides[0]) + size_t(bi) * size_t(msg_strides[1])
              + size_t(li) * size_t(msg_strides[2]);
        es = int(msg_strides[3]);
    } else {
        src = x + size_t(ii) * size_t(x_strides[0]) + size_t(bi) * size_t(x_strides[1])
              + size_t(li) * size_t(x_strides[2]);
        es = int(x_strides[3]);
    }
    float xv[NR];
    float acc = 0.0f;
    if (c0 + NR <= D) {
        if (es == 1) {
            const float4 v4 = *(const device float4*)(src + c0);
            for (int i = 0; i < NR; ++i) {
                float xi = v4[i];
                xv[i] = xi;
                acc += xi * xi;
            }
        } else {
            for (int i = 0; i < NR; ++i) {
                float xi = src[(c0 + i) * es];
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                float xi = src[(c0 + i) * es];
                xv[i] = xi;
                acc += xi * xi;
            }
        }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) local_sums[simd_lane_id] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv_mean[0];
    if (c0 + NR <= D) {
        float4 ov;
        for (int i = 0; i < NR; ++i) {
            ov[i] = static_cast<float>(static_cast<TB>(xv[i] * inv));
        }
        if (DEDUP_X && !is_msg) {
            for (int k = 0; k < N; ++k) {
                const size_t s_out = size_t(2 * k) * size_t(rows) + size_t(r);
                *(device float4*)(out + s_out * D + c0) = ov;
            }
        } else {
            const size_t s_out = size_t(2 * ii + is_msg) * size_t(rows) + size_t(r);
            *(device float4*)(out + s_out * D + c0) = ov;
        }
    } else {
        for (int i = 0; i < NR; ++i) {
            if (c0 + i < D) {
                float o = static_cast<float>(static_cast<TB>(xv[i] * inv));
                if (DEDUP_X && !is_msg) {
                    for (int k = 0; k < N; ++k) {
                        const size_t s_out = size_t(2 * k) * size_t(rows) + size_t(r);
                        out[s_out * D + c0 + i] = o;
                    }
                } else {
                    const size_t s_out = size_t(2 * ii + is_msg) * size_t(rows) + size_t(r);
                    out[s_out * D + c0 + i] = o;
                }
            }
        }
    }
"""

_k_mix_head_opt = None


def cand_prefill_mix_head_opt(x, msg, eps=1e-6, dedup_x=False):
    global _k_mix_head_opt
    if _k_mix_head_opt is None:
        _k_mix_head_opt = mx.fast.metal_kernel(
            name="et_r0_prefill_mix_head_opt",
            input_names=["x", "msg", "eps"],
            output_names=["out"],
            source=_MIX_HEAD_OPT_SOURCE,
            ensure_row_contiguous=False,
        )
    n, b, length, d = x.shape
    rows = b * length
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    eps_a = eps if isinstance(eps, mx.array) else mx.array([float(eps)], dtype=mx.float32)
    slots = (n + 1) if dedup_x else (2 * n)
    return _k_mix_head_opt(
        inputs=[x, msg, eps_a],
        template=[("D", int(d)), ("TB", mx.bfloat16), ("DEDUP_X", bool(dedup_x))],
        grid=(slots * rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(2 * n, rows, d)],
        output_dtypes=[mx.float32],
    )[0]


# C3b: attn_res with sv[NS][HI] cached in registers, NO qq[Q][HI] register bloat (read query from L1)
_k_attn_res_sv: dict = {}


def cand_attn_res_sv(blocks_list, partial_n, query, scale):
    blocks = len(blocks_list)
    queries = query.shape[0]
    key = (blocks, queries)
    kern = _k_attn_res_sv.get(key)
    if kern is None:
        srcs = [f"b{i}" for i in range(blocks)] + ["p"]
        ns = len(srcs)
        ld = "\n".join(f"        sv[{i}][j] = {name}[base + h];" for i, name in enumerate(srcs))
        dots = "\n".join(f"            acc[{i} * Q + qi] += sv[{i}][j] * qv;" for i in range(ns))
        mix = " + ".join(f"w[{i} * Q + qi] * sv[{i}][j]" for i in range(ns))
        source = f"""
    constexpr uint NS = {ns};
    constexpr uint HI = H / TG;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    size_t base = (size_t)row * H;
    float sv[NS][HI];
    float acc[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
    for (uint j = 0; j < HI; ++j) {{
        uint h = tid + j * TG;
{ld}
        for (uint qi = 0; qi < Q; ++qi) {{
            float qv = query[qi * H + h];
{dots}
        }}
    }}
    threadgroup float red[NS * Q][TG / 32];
    for (uint i = 0; i < NS * Q; ++i) {{
        float s = simd_sum(acc[i]);
        if (lane == 0) red[i][sg] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) {{
        float t = 0.0f;
        for (uint g = 0; g < TG / 32; ++g) t += red[i][g];
        w[i] = t * scale[0];
    }}
    for (uint qi = 0; qi < Q; ++qi) {{
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {{
            w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);
            z += w[n * Q + qi];
        }}
        for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;
    }}
    for (uint j = 0; j < HI; ++j) {{
        uint h = tid + j * TG;
        for (uint qi = 0; qi < Q; ++qi) {{
            out[((size_t)row * Q + qi) * H + h] = {mix};
        }}
    }}
"""
        kern = mx.fast.metal_kernel(
            name=f"et_r0_attn_res_sv_{blocks}_{queries}",
            input_names=[*srcs, "query", "scale"],
            output_names=["out"],
            source=source,
        )
        _k_attn_res_sv[key] = kern
    b, length, hidden = partial_n.shape
    rows = b * length
    sc = scale if isinstance(scale, mx.array) else mx.array([float(scale)], dtype=mx.float32)
    return kern(
        inputs=[*blocks_list, partial_n, query, sc],
        template=[("H", hidden), ("Q", queries), ("TG", 256)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, length, queries, hidden)],
        output_dtypes=[mx.float32],
    )[0]


# C3a: existing kernels._attn_res_kernel(..., regs=True) directly for L=2048
def cand_attn_res_regs_existing(blocks_list, partial_n, query, scale):
    b, length, hidden = partial_n.shape
    rows = b * length
    sc = scale if isinstance(scale, mx.array) else mx.array([float(scale)], dtype=mx.float32)
    kern = kernels._attn_res_kernel(len(blocks_list), query.shape[0], True)
    return kern(
        inputs=[*blocks_list, partial_n, query, sc],
        template=[("H", hidden), ("Q", query.shape[0]), ("TG", 256)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, length, query.shape[0], hidden)],
        output_dtypes=[mx.float32],
    )[0]


# C4a: Fused prefill_static_conv + prefill_residual_out (mode 2 in _post)
_CONV_RES_OUT_HEADER = """
#pragma clang fp contract(off)
"""
_CONV_RES_OUT_SOURCE = """
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (c >= C) return;
    const int L = int(x_shape[1]);
    const int ci = int(c);
    const int ti = int(t);
    const int xr = int(x_strides[1]);
    const int xc = int(x_strides[2]);
    const int sr = int(state_strides[1]);
    const int sc = int(state_strides[2]);
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    float xv[K];
    for (int j = 0; j < K; j++) {
      const int r = ti + j;
      xv[j] = r < K - 1 ? static_cast<float>(state[r * sr + ci * sc])
                        : static_cast<float>(x[(r - (K - 1)) * xr + ci * xc]);
    }
    float acc = static_cast<float>(w[ci * wr]) * xv[0];
    for (int j = 1; j < K; j++) {
      const float p = static_cast<float>(w[ci * wr + j * wc]) * xv[j];
      acc = acc + p;
    }
    float o = static_cast<float>(static_cast<TW>(acc));
    o = o + xv[K - 1];
    o = o * scale[0];
    const TO m_val = static_cast<TO>(o);
    const size_t idx = size_t(ti) * C + c;
    out[idx] = static_cast<TO>(res[idx] + static_cast<float>(m_val));
    if (ti >= L - (K - 1)) {
      nstate[size_t(ti - (L - (K - 1))) * C + c] = xv[K - 1];
    }
"""
_k_conv_res_out = None


def cand_conv_res_out(x, w, state, scale, res):
    global _k_conv_res_out
    if _k_conv_res_out is None:
        _k_conv_res_out = mx.fast.metal_kernel(
            name="et_r0_prefill_conv_res_out",
            input_names=["x", "w", "state", "scale", "res"],
            output_names=["out", "nstate"],
            header=_CONV_RES_OUT_HEADER,
            source=_CONV_RES_OUT_SOURCE,
            ensure_row_contiguous=False,
        )
    _, length, c = x.shape
    k = w.shape[-1]
    sc = scale if isinstance(scale, mx.array) else mx.array([float(scale)], dtype=mx.float32)
    return _k_conv_res_out(
        inputs=[x, w, state, sc, res],
        template=[("C", int(c)), ("K", int(k)), ("TW", w.dtype), ("TO", x.dtype)],
        grid=(c, length, 1),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[x.shape, (1, k - 1, c)],
        output_dtypes=[x.dtype, mx.float32],
    )


# C4b: Fused prefill_static_conv + prefill_residual_rms (mode 1 in _post)
# Conv math in helper with contract(off); RMS sum acc += xi * xi in default contraction!
_CONV_RES_RMS_HEADER = """
template <int K, typename TW, typename TO>
inline TO et_sconv_elem_no_fma(const device TO* x, const device TW* w, const device float* state,
                               int ti, int ci, int xr, int xc, int sr, int sc, int wr, int wc,
                               float scale_v, thread float& xf_out) {
#pragma clang fp contract(off)
    float xv[K];
    for (int j = 0; j < K; ++j) {
        const int r = ti + j;
        xv[j] = r < K - 1 ? state[r * sr + ci * sc]
                          : static_cast<float>(x[(r - (K - 1)) * xr + ci * xc]);
    }
    xf_out = xv[K - 1];
    float acc = static_cast<float>(w[ci * wr]) * xv[0];
    for (int j = 1; j < K; ++j) {
        const float p = static_cast<float>(w[ci * wr + j * wc]) * xv[j];
        acc = acc + p;
    }
    float o = static_cast<float>(static_cast<TW>(acc));
    o = o + xv[K - 1];
    o = o * scale_v;
    return static_cast<TO>(o);
}
"""

_CONV_RES_RMS_SOURCE = """
    constexpr int NR = 4;
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const uint ti_u = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int L = int(x_shape[1]);
    const int ti = int(ti_u);
    const int xr = int(x_strides[1]);
    const int xc = int(x_strides[2]);
    const int sr = int(state_strides[1]);
    const int sc = int(state_strides[2]);
    const int wr = int(w_strides[0]);
    const int wc = int(w_strides[1]);
    const float scale_v = scale[0];
    const float eps_v = eps[0];
    const int c0 = int(lid) * NR;
    const size_t base = size_t(ti) * D + c0;
    const bool save_state = ti >= L - (K - 1);
    const size_t st_base = save_state ? (size_t(ti - (L - (K - 1))) * D + c0) : 0;

    float rv[NR];
    float acc = 0.0f;
    for (int i = 0; i < NR; ++i) {
        const int ci = c0 + i;
        if (ci < D) {
            float xf = 0.0f;
            const TO av = et_sconv_elem_no_fma<K, TW, TO>(
                x, w, state, ti, ci, xr, xc, sr, sc, wr, wc, scale_v, xf);
            if (save_state) {
                nstate[st_base + i] = xf;
            }
            const float xi = BOUNDARY ? static_cast<float>(av)
                                      : static_cast<float>(h[base + i]) + static_cast<float>(av);
            rv[i] = xi;
            acc += xi * xi;
        }
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) local_sums[simd_lane_id] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / D + eps_v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NR; ++i) {
        if (c0 + i < D) {
            res[base + i] = rv[i];
            const float t = rv[i] * local_inv_mean[0];
            nrm[base + i] = 1.0f * t;
        }
    }
"""
_k_conv_res_rms = None


def cand_conv_res_rms(x, w, state, scale, h, boundary, eps=1e-6):
    global _k_conv_res_rms
    if _k_conv_res_rms is None:
        _k_conv_res_rms = mx.fast.metal_kernel(
            name="et_r0_prefill_conv_res_rms",
            input_names=["x", "w", "state", "scale", "h", "eps"],
            output_names=["res", "nrm", "nstate"],
            header=_CONV_RES_RMS_HEADER,
            source=_CONV_RES_RMS_SOURCE,
            ensure_row_contiguous=False,
        )
    _, length, d = x.shape
    k = w.shape[-1]
    tg = 32 * ((((d + 3) // 4) + 31) // 32)
    sc = scale if isinstance(scale, mx.array) else mx.array([float(scale)], dtype=mx.float32)
    eps_a = eps if isinstance(eps, mx.array) else mx.array([float(eps)], dtype=mx.float32)
    return _k_conv_res_rms(
        inputs=[x, w, state, sc, h, eps_a],
        template=[
            ("D", int(d)), ("K", int(k)), ("TW", w.dtype), ("TO", x.dtype),
            ("BOUNDARY", bool(boundary)),
        ],
        grid=(length * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[h.shape, h.shape, (1, k - 1, d)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )


# C5a: Vectorized uint4 (8 bf16 = 16B) gather_sort_x replacing x.flatten(0, -3)[order // m]
_GATHER_SORT_X_SOURCE = """
    const uint c8 = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    if (c8 * 8 >= H) return;
    const uint src_row = order[p] / M;
    const device uint4* src = (const device uint4*)(x + size_t(src_row) * H + c8 * 8);
    device uint4* dst = (device uint4*)(out + size_t(p) * H + c8 * 8);
    dst[0] = src[0];
"""
_k_gather_sort_x = None


def cand_gather_sort_x(x_flat, order, m):
    global _k_gather_sort_x
    if _k_gather_sort_x is None:
        _k_gather_sort_x = mx.fast.metal_kernel(
            name="et_r0_gather_sort_x",
            input_names=["x", "order"],
            output_names=["out"],
            source=_GATHER_SORT_X_SOURCE,
        )
    pairs = order.size
    h = x_flat.shape[-1]
    gx = h // 8
    tg_x = 144 if gx % 144 == 0 else min(256, gx)
    return _k_gather_sort_x(
        inputs=[x_flat, order],
        template=[("H", int(h)), ("M", int(m))],
        grid=(gx, pairs, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(pairs, 1, h)],
        output_dtypes=[x_flat.dtype],
    )[0]


# C5b: Vectorized prefill_gate_out (4 channels per thread, 32-bit offsets, explicit ushort/as_type)
_GATE_OUT_V4_HEADER = """
#pragma clang fp contract(off)
"""
_GATE_OUT_V4_SOURCE = """
    const uint c4 = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint c0 = c4 * 4;
    if (c0 >= uint(C)) return;
    const int L = int(gate_shape[1]);
    const int ri = int(r);
    const int bi = ri / L;
    const int li = ri - bi * L;
    const int hi = int(c0) / HD;
    const int di = int(c0) - hi * HD;
    const device T* ap = attn + size_t(bi) * size_t(attn_strides[0])
                       + size_t(hi) * size_t(attn_strides[1])
                       + size_t(li) * size_t(attn_strides[2]) + di;
    const device T* gp = gate + size_t(bi) * size_t(gate_strides[0])
                       + size_t(li) * size_t(gate_strides[1]) + int(c0);
    const uint2 a_p = *(const device uint2*)ap;
    const uint2 g_p = *(const device uint2*)gp;
    ushort ar[4] = {ushort(a_p.x & 0xFFFFu), ushort(a_p.x >> 16),
                    ushort(a_p.y & 0xFFFFu), ushort(a_p.y >> 16)};
    ushort gr[4] = {ushort(g_p.x & 0xFFFFu), ushort(g_p.x >> 16),
                    ushort(g_p.y & 0xFFFFu), ushort(g_p.y >> 16)};
    ushort ov[4];
    for (int k = 0; k < 4; ++k) {
        const float o = static_cast<float>(as_type<T>(ar[k]));
        const float g = static_cast<float>(as_type<T>(gr[k]));
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sg = (g < 0) ? y : 1.0f - y;
        ov[k] = as_type<ushort>(static_cast<T>(o * sg));
    }
    uint2 out_p;
    out_p.x = uint(ov[0]) | (uint(ov[1]) << 16);
    out_p.y = uint(ov[2]) | (uint(ov[3]) << 16);
    *(device uint2*)(out + size_t(r) * C + c0) = out_p;
"""
_k_gate_out_v4 = None


def cand_gate_out_v4(attn, gate):
    global _k_gate_out_v4
    if _k_gate_out_v4 is None:
        _k_gate_out_v4 = mx.fast.metal_kernel(
            name="et_r0_prefill_gate_out_v4",
            input_names=["attn", "gate"],
            output_names=["out"],
            header=_GATE_OUT_V4_HEADER,
            source=_GATE_OUT_V4_SOURCE,
            ensure_row_contiguous=False,
        )
    b, nh, length, hd = attn.shape
    c = nh * hd
    return _k_gate_out_v4(
        inputs=[attn, gate],
        template=[("C", int(c)), ("HD", int(hd)), ("T", gate.dtype)],
        grid=(c // 4, b * length, 1),
        threadgroup=(min(256, c // 4), 1, 1),
        output_shapes=[(b, length, c)],
        output_dtypes=[gate.dtype],
    )[0]


# C5c: moe_combine_sorted with vec=8 (uint4 loads) + fused gs[inds]*c (eliminating w2.post_scale)
_MOE_COMBINE_V8_HEADER = """
#pragma clang fp contract(off)
"""
_MOE_COMBINE_V8_SOURCE = """
    const uint j8 = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint j = j8 * 8;
    if (j >= HD) return;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < TOPK; ++k) {
        const uint pair = t * TOPK + k;
        const uint sp = inv[pair];
        float w = weights[pair];
        if (HAS_S2) {
            const float s2 = static_cast<float>(gs[inds[pair]]) * static_cast<float>(c[0]);
            w = w * s2;
        }
        const uint4 zp = *(const device uint4*)(z + size_t(sp) * HD + j);
        const thread T* zv = (const thread T*)&zp;
        for (int e = 0; e < 8; ++e) {
            const float prod = static_cast<float>(zv[e]) * w;
            acc[e] = acc[e] + prod;
        }
    }
    T ov[8];
    for (int e = 0; e < 8; ++e) ov[e] = static_cast<T>(acc[e]);
    *(device uint4*)(out + size_t(t) * HD + j) = *(const thread uint4*)ov;
"""
_k_moe_combine_v8 = None


def cand_moe_combine_v8(z, inv, weights, inds, gs, c):
    global _k_moe_combine_v8
    if _k_moe_combine_v8 is None:
        _k_moe_combine_v8 = mx.fast.metal_kernel(
            name="et_r0_moe_combine_v8",
            input_names=["z", "inv", "weights", "inds", "gs", "c"],
            output_names=["out"],
            header=_MOE_COMBINE_V8_HEADER,
            source=_MOE_COMBINE_V8_SOURCE,
        )
    rows, top_k = weights.shape
    hd = z.shape[-1]
    has_s2 = gs is not None
    return _k_moe_combine_v8(
        inputs=[
            z.reshape(rows * top_k, hd),
            inv.reshape(-1).astype(mx.uint32),
            weights,
            inds.reshape(-1).astype(mx.uint32),
            gs if has_s2 else weights,
            c if has_s2 else weights,
        ],
        template=[("T", z.dtype), ("HD", int(hd)), ("TOPK", int(top_k)), ("HAS_S2", bool(has_s2))],
        grid=(hd // 8, rows, 1),
        threadgroup=(min(256, hd // 8), 1, 1),
        output_shapes=[(rows, hd)],
        output_dtypes=[z.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Dependent-chain single-CB timer
# ---------------------------------------------------------------------------
def time_dependent_chain(fn_with_dep, n_iters=10, trials=7):
    """Run ``fn_with_dep(dep_f32_scalar)`` in a genuine dependent chain of length ``n_iters``
    inside ONE command buffer (one mx.eval). Each iteration receives a 1-element f32 zero
    derived from the previous iteration's output, enforcing strict serialization without changing
    any values. Returns best per-iteration time in microseconds (net of link overhead)."""
    # Measure link overhead alone once (best of 7)
    def run_once(fn, k):
        dep = mx.array([0.0], dtype=mx.float32)
        for _ in range(k):
            out = fn(dep)
            dep = out.reshape(-1)[:1].astype(mx.float32) * 0.0
        mx.eval(dep)

    # Warmup
    for _ in range(2):
        run_once(fn_with_dep, 2)

    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        run_once(fn_with_dep, n_iters)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6 / n_iters)
    return min(times), sorted(times)[len(times) // 2], times


def time_pair_interleaved(stock_fn, cand_fn, n_iters=10, trials=7):
    """Interleaved S C C S ... timing, best of ``trials`` each."""
    # Warmup both
    for fn in (stock_fn, cand_fn):
        for _ in range(2):
            dep = mx.array([0.0], dtype=mx.float32)
            for _ in range(2):
                out = fn(dep)
                dep = out.reshape(-1)[:1].astype(mx.float32) * 0.0
            mx.eval(dep)

    s_times, c_times = [], []
    for t in range(trials):
        order = (("S", stock_fn), ("C", cand_fn)) if (t % 2 == 0) else (("C", cand_fn), ("S", stock_fn))
        for tag, fn in order:
            t0 = time.perf_counter()
            dep = mx.array([0.0], dtype=mx.float32)
            for _ in range(n_iters):
                out = fn(dep)
                dep = out.reshape(-1)[:1].astype(mx.float32) * 0.0
            mx.eval(dep)
            dt_us = (time.perf_counter() - t0) * 1e6 / n_iters
            if tag == "S":
                s_times.append(dt_us)
            else:
                c_times.append(dt_us)
    # Also measure bare link op cost (best of 7)
    link_times = []
    dummy = mx.zeros((1,), dtype=mx.float32)
    mx.eval(dummy)
    for _ in range(trials):
        t0 = time.perf_counter()
        dep = dummy
        for _ in range(n_iters):
            dep = dep * 0.0
        mx.eval(dep)
        link_times.append((time.perf_counter() - t0) * 1e6 / n_iters)
    link_us = min(link_times)
    s_best = min(s_times) - link_us
    c_best = min(c_times) - link_us
    return {
        "stock_best_us": round(s_best, 2),
        "cand_best_us": round(c_best, 2),
        "delta_us": round(s_best - c_best, 2),
        "speedup_pct": round(100.0 * (s_best - c_best) / s_best, 2) if s_best > 0 else 0.0,
        "stock_med_us": round(sorted(s_times)[len(s_times) // 2] - link_us, 2),
        "cand_med_us": round(sorted(c_times)[len(c_times) // 2] - link_us, 2),
        "link_us": round(link_us, 2),
    }


def main():
    t_start = time.perf_counter()
    therm_start = thermal_level()
    spec = json.loads(PROMPTS.read_text())
    model, tok, _ = native.load("/Users/infini-studio/ApxInf-Model/Inkling-2-Mini")

    prompt_ids = {}
    for p in spec["prompts"]:
        messages = [
            {"role": "system", "content": spec["system"]},
            {"role": "user", "content": spec["instruction"] + p["text"]},
        ]
        prompt_ids[p["id"]] = native.prompt_ids(tok, messages)

    # Capture real inputs from e1k (chunk 0), e10k (chunks 0, 2, 4), e100k (chunks 0, 24, 49)
    # and count exact e100k calls per candidate site!
    captured = {}  # chunk_tag -> dict of site_name -> tuple of arrays
    e100k_counts = collections.Counter()

    # Non-mutating hook state
    hook_state = {"active_tag": None, "counting_e100k": False}

    # Wrap key methods read-only to capture inputs and count calls without changing behavior
    orig_experts_call = model_impl.Inkling2Experts.__call__
    orig_mix_messages = model_impl._mix_messages
    orig_attn_res_mix = kernels.attn_res_mix
    orig_prefill_static_conv = kernels.prefill_static_conv
    orig_prefill_gate_out = kernels.prefill_gate_out
    orig_layer_pre = model_impl.Inkling2Layer._pre
    orig_layer_post = model_impl.Inkling2Layer._post

    def hooked_experts_call(self, x, inds, weights, verify=False):
        tag = hook_state["active_tag"]
        is_pf = inds.size >= 64 and not verify
        if hook_state["counting_e100k"] and is_pf:
            e100k_counts[f"moe_{self.w13.mode}"] += 1
        if tag is not None and is_pf:
            key = f"moe_{self.w13.mode}"
            if key not in captured[tag]:
                xe = mx.expand_dims(x, (-2, -3))
                xe_s, idx_s, inv_s = model_impl._gather_sort(xe, inds)
                y = self.w13(xe_s, idx_s, True, None)
                s13 = self.w13.post_scale(idx_s)
                y_sc = y * s13[..., None, None].astype(y.dtype) if s13 is not None else y
                act = model_impl._softcapped_swiglu(y_sc[..., 0::2], y_sc[..., 1::2], self._gcap, self._ucap)
                z = self.w2(act, idx_s, True, None)
                order = mx.argsort(inds.flatten())
                gs13 = self.w13.global_scale if self.w13.mode == "nvfp4" else None
                gs2 = self.w2.global_scale if self.w2.mode == "nvfp4" else None
                # Materialize captured snapshot
                to_eval = [x, inds, weights, y, idx_s, inv_s, z, order]
                if gs13 is not None:
                    to_eval.extend([gs13, gs2])
                mx.eval(*to_eval)
                captured[tag][key] = {
                    "x": x, "inds": inds, "weights": weights, "y": y, "idx": idx_s,
                    "inv": inv_s, "z": z, "order": order, "gs13": gs13, "gs2": gs2,
                    "gcap": self._gcap, "ucap": self._ucap, "mode": self.w13.mode,
                }
        return orig_experts_call(self, x, inds, weights, verify=verify)

    def hooked_attn_res_mix(blocks, partial_n, query, scale, regs=False):
        tag = hook_state["active_tag"]
        is_pf = partial_n.shape[1] > model_impl._COMPILED_MAX_TOKENS
        if hook_state["counting_e100k"] and is_pf:
            e100k_counts[f"attn_res_{len(blocks)}_{query.shape[0]}"] += 1
        if tag is not None and is_pf:
            key = f"attn_res_{len(blocks)}_{query.shape[0]}"
            if key not in captured[tag]:
                bl = [b.astype(mx.float32) for b in blocks]
                pn = partial_n.astype(mx.float32)
                q = query.astype(mx.float32)
                mx.eval(*bl, pn, q)
                captured[tag][key] = {"blocks": bl, "partial_n": pn, "query": q, "scale": float(scale)}
        return orig_attn_res_mix(blocks, partial_n, query, scale, regs=regs)

    def hooked_layer_pre(self, h, blocks, ks, vs, tau=None, messages=None, verify=False):
        tag = hook_state["active_tag"]
        is_pf = h.shape[1] > model_impl._COMPILED_MAX_TOKENS and not verify
        if hook_state["counting_e100k"] and is_pf and messages is not None:
            e100k_counts[f"mix_pre_{'sw' if self.sliding else 'fu'}"] += 1
        if tag is not None and is_pf and messages is not None and self.layer_idx != 0:
            key = f"mix_pre_{'sw' if self.sliding else 'fu'}"
            if key not in captured[tag]:
                h_n = kernels.rms_norm_fused(h, None, 1e-6, mx.float32, mx.float32)
                mixed = self.attn_input(blocks, h_n)
                if self.sliding:
                    xq = xk = xv = mixed[:, :, 0]
                else:
                    xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
                x_in = mx.stack([xq, xk, xv])
                msg = messages[:, :, :3].transpose(2, 0, 1, 3)
                z = kernels.prefill_mix_head(x_in, msg)
                n, b, length, hidden = x_in.shape
                rows = b * length
                low = (z @ self.loop_down[:3].reshape(2 * n, hidden, -1)).reshape(n, 2, rows, -1).sum(axis=1)
                low = low.astype(mx.bfloat16).astype(mx.float32)
                gates = low @ self.loop_gain_forget[:3]
                if self.sliding:
                    ws = (self.attn_norm.weight, None, None)
                    eps = self.attn_norm.eps
                else:
                    ws = (self.q_input_norm.weight, self.k_input_norm.weight, self.v_input_norm.weight)
                    eps = self.q_input_norm.eps
                mx.eval(mixed, msg, gates, x_in)
                captured[tag][key] = {
                    "sliding": self.sliding, "mixed": mixed, "x_in": x_in, "msg": msg,
                    "gates": gates, "ws": ws, "eps": float(eps), "dtype": h.dtype,
                }
        return orig_layer_pre(self, h, blocks, ks, vs, tau=tau, messages=messages, verify=verify)

    def hooked_layer_post(self, out, gate, h, mlp_blocks, s2, s3, messages=None, verify=False):
        tag = hook_state["active_tag"]
        is_pf = h.shape[1] > model_impl._COMPILED_MAX_TOKENS and not verify
        if hook_state["counting_e100k"] and is_pf:
            e100k_counts["post_visit"] += 1
            e100k_counts[f"post_boundary_{int(self.is_boundary)}"] += 1
            if messages is not None:
                e100k_counts["mix_post"] += 1
        if tag is not None and is_pf:
            # Capture gate_out, conv+res_rms, conv+res_out, mix_post
            if "gate_out" not in captured[tag]:
                mx.eval(out, gate)
                captured[tag]["gate_out"] = {"attn": out, "gate": gate}
            if f"conv_res_rms_b{int(self.is_boundary)}" not in captured[tag]:
                a = self.attn.output(out, gate, False, True)
                mx.eval(a, h, s2)
                captured[tag][f"conv_res_rms_b{int(self.is_boundary)}"] = {
                    "a": a, "w": self.attn_conv, "s2": s2, "scale": float(self._conv_scale),
                    "h": h, "boundary": bool(self.is_boundary),
                }
            if messages is not None and "mix_post" not in captured[tag]:
                a = self.attn.output(out, gate, False, True)
                a_c, _ = kernels.prefill_static_conv(a, self.attn_conv, s2, self._conv_scale)
                residual, r_n = kernels.prefill_residual_rms(h, a_c, self.is_boundary)
                y = self.mlp_input(mlp_blocks, r_n)[:, :, 0]
                x_in = y[None]
                msg = messages[None, :, :, 3]
                z = kernels.prefill_mix_head(x_in, msg)
                n, b, length, hidden = x_in.shape
                rows = b * length
                low = (z @ self.loop_down[3:].reshape(2 * n, hidden, -1)).reshape(n, 2, rows, -1).sum(axis=1)
                low = low.astype(mx.bfloat16).astype(mx.float32)
                gates = low @ self.loop_gain_forget[3:]
                mx.eval(x_in, msg, gates, residual)
                captured[tag]["mix_post"] = {
                    "x_in": x_in, "msg": msg, "gates": gates,
                    "w0": self.mlp_norm.weight, "eps": float(self.mlp_norm.eps), "dtype": h.dtype,
                }
                if "conv_res_out" not in captured[tag]:
                    y_mix = kernels.prefill_mix_tail(gates, x_in, msg)[0]
                    xm = kernels.rms_norm_fused(y_mix, self.mlp_norm.weight, self.mlp_norm.eps, h.dtype)
                    m_in = self.mlp(xm, False)
                    mx.eval(m_in, s3, residual)
                    captured[tag]["conv_res_out"] = {
                        "m": m_in, "w": self.mlp_conv, "s3": s3, "scale": float(self._conv_scale),
                        "res": residual, "dtype": h.dtype,
                    }
        return orig_layer_post(self, out, gate, h, mlp_blocks, s2, s3, messages=messages, verify=verify)

    model_impl.Inkling2Experts.__call__ = hooked_experts_call
    kernels.attn_res_mix = hooked_attn_res_mix
    model_impl.Inkling2Layer._pre = hooked_layer_pre
    model_impl.Inkling2Layer._post = hooked_layer_post

    def run_prefill_capture(pid: str, capture_chunks: set[int], count_e100k: bool = False):
        ids = prompt_ids[pid]
        prompt = mx.array([list(ids)])
        n_prompt = prompt.shape[1]
        cache = model.make_cache()
        native._reserve_kv_capacity(model, cache, n_prompt + 16)
        chunk_idx = 0
        t0 = time.perf_counter()
        for i in range(0, n_prompt - 1, 2048):
            j = min(i + 2048, n_prompt - 1)
            chunk = prompt[:, i:j]
            tag = f"{pid}_c{chunk_idx}_L{j - i}" if chunk_idx in capture_chunks else None
            if tag is not None:
                captured[tag] = {}
            hook_state["active_tag"] = tag
            hook_state["counting_e100k"] = count_e100k
            model(chunk, cache=cache)
            mx.eval([c.state for c in cache])
            chunk_idx += 1
        hook_state["active_tag"] = None
        hook_state["counting_e100k"] = False
        dt_s = time.perf_counter() - t0
        print(f"Captured {pid}: {chunk_idx} chunks in {dt_s:.2f}s, peak={mx.get_peak_memory()/2**30:.2f}GB", flush=True)
        del cache
        mx.clear_cache()

    try:
        mx.reset_peak_memory()
        run_prefill_capture("e1k", {0}, count_e100k=False)
        run_prefill_capture("e10k", {0, 2, 4}, count_e100k=False)
        run_prefill_capture("e100k", {0, 24, 49}, count_e100k=True)
    finally:
        model_impl.Inkling2Experts.__call__ = orig_experts_call
        kernels.attn_res_mix = orig_attn_res_mix
        model_impl.Inkling2Layer._pre = orig_layer_pre
        model_impl.Inkling2Layer._post = orig_layer_post

    peak_capture_gb = mx.get_peak_memory() / 2**30
    print("e100k counts:", dict(e100k_counts), flush=True)
    print("captured chunks:", list(captured.keys()), flush=True)

    # Release the model before model-free timing!
    del model
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    # Representative timing chunk: e100k mid chunk (L=2048)
    t_tag = [k for k in captured if k.startswith("e100k_c24_")][0]
    all_tags = list(captured.keys())
    nvfp4_inv = model_impl._NVFP4_INV

    results = {}

    def record(cid, desc, calls_e100k, eq_all, timing):
        saved_s = (timing["delta_us"] * calls_e100k / 1e6) if eq_all else 0.0
        results[cid] = {
            "description": desc,
            "e100k_calls": int(calls_e100k),
            "array_equal_all_chunks": bool(eq_all),
            "chunks_checked": len(all_tags),
            "timing": timing,
            "e100k_saved_s": round(saved_s, 4),
            "peak_memory_gb": round(mx.get_peak_memory() / 2**30, 3),
            "thermal_level": thermal_level(),
        }
        print(
            f"  [{cid:22s}] eq={str(eq_all):5s}  stock={timing['stock_best_us']:7.1f}us  "
            f"cand={timing['cand_best_us']:7.1f}us  delta={timing['delta_us']:+7.1f}us "
            f"({timing['speedup_pct']:+5.1f}%)  x{calls_e100k:4d} => {saved_s:+.4f}s",
            flush=True,
        )

    # --- C1a & C1b: MoE NVFP4 (y*s13 + swiglu) and MXFP8 (swiglu) ---
    for mode_key, cid_a, cid_b in [
        ("moe_nvfp4", "C1a_swiglu_nvfp4_base", "C1b_swiglu_nvfp4_v4"),
        ("moe_mxfp8", "C1c_swiglu_mxfp8_base", "C1d_swiglu_mxfp8_v4"),
    ]:
        def ref_swiglu(d, dep=None):
            gcap = d["gcap"] if dep is None else (d["gcap"] + dep[0])
            y = d["y"]
            if d["gs13"] is not None:
                s13 = d["gs13"][d["idx"]] * (1.0 / model_impl._NVFP4_DENOMINATOR)
                y = y * s13[..., None, None].astype(y.dtype)
            return model_impl._softcapped_swiglu(y[..., 0::2], y[..., 1::2], gcap, d["ucap"])

        def run_base(d, dep=None):
            gcap = d["gcap"] if dep is None else (d["gcap"] + dep[0])
            c_in = nvfp4_inv if d["gs13"] is not None else None
            return kernels.moe_swiglu_scaled(d["y"], d["idx"], d["gs13"], c_in, gcap, d["ucap"])

        def run_v4(d, dep=None):
            gcap = d["gcap"] if dep is None else (d["gcap"] + dep[0])
            c_in = nvfp4_inv if d["gs13"] is not None else None
            return cand_moe_swiglu_v4(d["y"], d["idx"], d["gs13"], c_in, gcap, d["ucap"])

        eq_a = all(bool(mx.array_equal(ref_swiglu(captured[t][mode_key]), run_base(captured[t][mode_key])).item()) for t in all_tags)
        eq_b = all(bool(mx.array_equal(ref_swiglu(captured[t][mode_key]), run_v4(captured[t][mode_key])).item()) for t in all_tags)
        td = captured[t_tag][mode_key]
        tm_a = time_pair_interleaved(lambda dep: ref_swiglu(td, dep), lambda dep: run_base(td, dep), n_iters=8)
        tm_b = time_pair_interleaved(lambda dep: ref_swiglu(td, dep), lambda dep: run_v4(td, dep), n_iters=8)
        record(cid_a, f"MoE {mode_key}: existing kernels.moe_swiglu_scaled", e100k_counts[mode_key], eq_a, tm_a)
        record(cid_b, f"MoE {mode_key}: vectorized uint4 moe_swiglu_v4", e100k_counts[mode_key], eq_b, tm_b)

    # --- C2a: x_in view eliminating mx.stack([xq, xk, xv]) (gg1_copyfloat32float32) ---
    for sub, cnt_key in [("mix_pre_sw", "mix_pre_sw"), ("mix_pre_fu", "mix_pre_fu")]:
        def make_x_view(d):
            mixed = d["mixed"]
            if d["sliding"]:
                xq = mixed[:, :, 0]
                return mx.broadcast_to(mixed[:, :, :1].transpose(2, 0, 1, 3), (3, *xq.shape))
            return mixed[:, :, :3].transpose(2, 0, 1, 3)

        def ref_stack_head(d, dep=None):
            mixed = d["mixed"]
            if d["sliding"]:
                xq = xk = xv = mixed[:, :, 0]
            else:
                xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
            x_in = mx.stack([xq, xk, xv])
            eps = 1e-6 if dep is None else (mx.array([1e-6], dtype=mx.float32) + dep)
            return kernels.prefill_mix_head(x_in, d["msg"], eps=1e-6) if dep is None else kernels._prefill_mix_kernel("head")(
                inputs=[x_in, d["msg"], eps],
                template=[("D", int(x_in.shape[-1])), ("TB", mx.bfloat16)],
                grid=(2 * x_in.shape[0] * x_in.shape[1] * x_in.shape[2] * 576, 1, 1),
                threadgroup=(576, 1, 1),
                output_shapes=[(2 * x_in.shape[0], x_in.shape[1] * x_in.shape[2], x_in.shape[-1])],
                output_dtypes=[mx.float32],
            )[0]

        def cand_view_head_base(d, dep=None):
            x_in = make_x_view(d)
            eps = mx.array([1e-6], dtype=mx.float32) if dep is None else (mx.array([1e-6], dtype=mx.float32) + dep)
            return kernels._prefill_mix_kernel("head")(
                inputs=[x_in, d["msg"], eps],
                template=[("D", int(x_in.shape[-1])), ("TB", mx.bfloat16)],
                grid=(2 * x_in.shape[0] * x_in.shape[1] * x_in.shape[2] * 576, 1, 1),
                threadgroup=(576, 1, 1),
                output_shapes=[(2 * x_in.shape[0], x_in.shape[1] * x_in.shape[2], x_in.shape[-1])],
                output_dtypes=[mx.float32],
            )[0]

        def cand_view_head_opt(d, dep=None):
            x_in = make_x_view(d)
            eps = mx.array([1e-6], dtype=mx.float32) if dep is None else (mx.array([1e-6], dtype=mx.float32) + dep)
            return cand_prefill_mix_head_opt(x_in, d["msg"], eps=eps, dedup_x=d["sliding"])

        eq_v = all(bool(mx.array_equal(ref_stack_head(captured[t][sub]), cand_view_head_base(captured[t][sub])).item()) for t in all_tags)
        eq_o = all(bool(mx.array_equal(ref_stack_head(captured[t][sub]), cand_view_head_opt(captured[t][sub])).item()) for t in all_tags)
        td = captured[t_tag][sub]
        tm_v = time_pair_interleaved(lambda dep: ref_stack_head(td, dep), lambda dep: cand_view_head_base(td, dep), n_iters=8)
        tm_o = time_pair_interleaved(lambda dep: ref_stack_head(td, dep), lambda dep: cand_view_head_opt(td, dep), n_iters=8)
        record(f"C2a_xview_{sub}", f"x_in view + existing mix_head ({sub})", e100k_counts[cnt_key], eq_v, tm_v)
        record(f"C2c_headopt_{sub}", f"x_in view + vectorized/dedup mix_head ({sub})", e100k_counts[cnt_key], eq_o, tm_o)

    # Also test C2c on mix_post (N=1)
    def ref_head_post(d, dep=None):
        eps = mx.array([1e-6], dtype=mx.float32) if dep is None else (mx.array([1e-6], dtype=mx.float32) + dep)
        x_in = d["x_in"]
        return kernels._prefill_mix_kernel("head")(
            inputs=[x_in, d["msg"], eps],
            template=[("D", int(x_in.shape[-1])), ("TB", mx.bfloat16)],
            grid=(2 * x_in.shape[0] * x_in.shape[1] * x_in.shape[2] * 576, 1, 1),
            threadgroup=(576, 1, 1),
            output_shapes=[(2 * x_in.shape[0], x_in.shape[1] * x_in.shape[2], x_in.shape[-1])],
            output_dtypes=[mx.float32],
        )[0]

    def cand_head_post_opt(d, dep=None):
        eps = mx.array([1e-6], dtype=mx.float32) if dep is None else (mx.array([1e-6], dtype=mx.float32) + dep)
        return cand_prefill_mix_head_opt(d["x_in"], d["msg"], eps=eps, dedup_x=False)

    eq_hp = all(bool(mx.array_equal(ref_head_post(captured[t]["mix_post"]), cand_head_post_opt(captured[t]["mix_post"])).item()) for t in all_tags)
    td = captured[t_tag]["mix_post"]
    tm_hp = time_pair_interleaved(lambda dep: ref_head_post(td, dep), lambda dep: cand_head_post_opt(td, dep), n_iters=8)
    record("C2c_headopt_post", "vectorized mix_head (mix_post N=1)", e100k_counts["mix_post"], eq_hp, tm_hp)

    # --- C2b: Fused prefill_mix_tail + rms_norm_fused (pre sliding, pre full, post N=1) ---
    for sub, cnt_key in [("mix_pre_sw", "mix_pre_sw"), ("mix_pre_fu", "mix_pre_fu")]:
        def make_x_view2(d):
            mixed = d["mixed"]
            if d["sliding"]:
                xq = mixed[:, :, 0]
                return mx.broadcast_to(mixed[:, :, :1].transpose(2, 0, 1, 3), (3, *xq.shape))
            return mixed[:, :, :3].transpose(2, 0, 1, 3)

        def ref_tail_rms_pre(d, dep=None):
            m3 = kernels.prefill_mix_tail(d["gates"], d["x_in"], d["msg"])
            eps_a = mx.array([d["eps"]], dtype=mx.float32) if dep is None else (mx.array([d["eps"]], dtype=mx.float32) + dep)
            if d["sliding"]:
                w0 = d["ws"][0]
                rows = m3.size // m3.shape[-1]
                out = kernels._rms_kernel(
                    inputs=[m3.reshape(3, *m3.shape[2:]), w0, eps_a],
                    template=[("TX", m3.dtype), ("TC", mx.float32), ("TO", d["dtype"]), ("D", int(m3.shape[-1])), ("HAS_W", True)],
                    grid=(rows * 576, 1, 1), threadgroup=(576, 1, 1),
                    output_shapes=[(3, *m3.shape[2:])], output_dtypes=[d["dtype"]],
                )[0]
                return out.reshape(m3.shape)
            else:
                outs = []
                for i in range(3):
                    xi = m3[i]
                    wi = d["ws"][i]
                    rows = xi.size // xi.shape[-1]
                    oi = kernels._rms_kernel(
                        inputs=[xi, wi, eps_a],
                        template=[("TX", xi.dtype), ("TC", mx.float32), ("TO", d["dtype"]), ("D", int(xi.shape[-1])), ("HAS_W", True)],
                        grid=(rows * 576, 1, 1), threadgroup=(576, 1, 1),
                        output_shapes=[xi.shape], output_dtypes=[d["dtype"]],
                    )[0]
                    outs.append(oi)
                return mx.stack(outs)

        def cand_tail_rms_pre(d, dep=None):
            eps_a = mx.array([d["eps"]], dtype=mx.float32) if dep is None else (mx.array([d["eps"]], dtype=mx.float32) + dep)
            x_v = make_x_view2(d)
            w0, w1, w2 = d["ws"]
            return cand_prefill_mix_tail_rms(d["gates"], x_v, d["msg"], w0, eps_a, d["dtype"], w1=w1, w2=w2)

        # Ensure _rms_kernel is initialized
        _ = kernels.rms_norm_fused(mx.zeros((1, 1, 2304), mx.float32), mx.ones((2304,), mx.bfloat16), 1e-6, mx.bfloat16)
        eq_tr = all(bool(mx.array_equal(ref_tail_rms_pre(captured[t][sub]), cand_tail_rms_pre(captured[t][sub])).item()) for t in all_tags)
        td = captured[t_tag][sub]
        # Note: ref_tail_rms_pre on full does an extra mx.stack(outs) ONLY for comparison; for timing, evaluate tuple without stack!
        if sub == "mix_pre_fu":
            def ref_tail_rms_fu_time(dep):
                m3 = kernels.prefill_mix_tail(td["gates"], td["x_in"], td["msg"])
                eps_a = mx.array([td["eps"]], dtype=mx.float32) + dep
                last = None
                for i in range(3):
                    xi = m3[i]
                    wi = td["ws"][i]
                    rows = xi.size // xi.shape[-1]
                    last = kernels._rms_kernel(
                        inputs=[xi, wi, eps_a],
                        template=[("TX", xi.dtype), ("TC", mx.float32), ("TO", td["dtype"]), ("D", int(xi.shape[-1])), ("HAS_W", True)],
                        grid=(rows * 576, 1, 1), threadgroup=(576, 1, 1),
                        output_shapes=[xi.shape], output_dtypes=[td["dtype"]],
                    )[0]
                return last
            tm_tr = time_pair_interleaved(ref_tail_rms_fu_time, lambda dep: cand_tail_rms_pre(td, dep), n_iters=8)
        else:
            tm_tr = time_pair_interleaved(lambda dep: ref_tail_rms_pre(td, dep), lambda dep: cand_tail_rms_pre(td, dep), n_iters=8)
        record(f"C2b_tail_rms_{sub}", f"Fused mix_tail + rms_norm ({sub}, with x_in view)", e100k_counts[cnt_key], eq_tr, tm_tr)

    # C2b for mix_post (N=1)
    def ref_tail_rms_post(d, dep=None):
        y = kernels.prefill_mix_tail(d["gates"], d["x_in"], d["msg"])[0]
        eps_a = mx.array([d["eps"]], dtype=mx.float32) if dep is None else (mx.array([d["eps"]], dtype=mx.float32) + dep)
        rows = y.size // y.shape[-1]
        return kernels._rms_kernel(
            inputs=[y, d["w0"], eps_a],
            template=[("TX", y.dtype), ("TC", mx.float32), ("TO", d["dtype"]), ("D", int(y.shape[-1])), ("HAS_W", True)],
            grid=(rows * 576, 1, 1), threadgroup=(576, 1, 1),
            output_shapes=[y.shape], output_dtypes=[d["dtype"]],
        )[0]

    def cand_tail_rms_post(d, dep=None):
        eps_a = mx.array([d["eps"]], dtype=mx.float32) if dep is None else (mx.array([d["eps"]], dtype=mx.float32) + dep)
        return cand_prefill_mix_tail_rms(d["gates"], d["x_in"], d["msg"], d["w0"], eps_a, d["dtype"])[0]

    eq_trp = all(bool(mx.array_equal(ref_tail_rms_post(captured[t]["mix_post"]), cand_tail_rms_post(captured[t]["mix_post"])).item()) for t in all_tags)
    td = captured[t_tag]["mix_post"]
    tm_trp = time_pair_interleaved(lambda dep: ref_tail_rms_post(td, dep), lambda dep: cand_tail_rms_post(td, dep), n_iters=8)
    record("C2b_tail_rms_post", "Fused mix_tail + rms_norm (mix_post N=1)", e100k_counts["mix_post"], eq_trp, tm_trp)

    # --- C3a & C3b: attn_res register reuse across all (B, Q) shapes ---
    for ar_key in sorted(k for k in e100k_counts if k.startswith("attn_res_")):
        if not all(ar_key in captured[t] for t in all_tags):
            continue
        def ref_ar(d, dep=None):
            sc = mx.array([d["scale"]], dtype=mx.float32) if dep is None else (mx.array([d["scale"]], dtype=mx.float32) + dep)
            b, length, hidden = d["partial_n"].shape
            kern = kernels._attn_res_kernel(len(d["blocks"]), d["query"].shape[0], False)
            return kern(
                inputs=[*d["blocks"], d["partial_n"], d["query"], sc],
                template=[("H", hidden), ("Q", d["query"].shape[0]), ("TG", 256)],
                grid=(b * length * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(b, length, d["query"].shape[0], hidden)], output_dtypes=[mx.float32],
            )[0]

        def cand_ar_regs(d, dep=None):
            sc = mx.array([d["scale"]], dtype=mx.float32) if dep is None else (mx.array([d["scale"]], dtype=mx.float32) + dep)
            return cand_attn_res_regs_existing(d["blocks"], d["partial_n"], d["query"], sc)

        def cand_ar_sv(d, dep=None):
            sc = mx.array([d["scale"]], dtype=mx.float32) if dep is None else (mx.array([d["scale"]], dtype=mx.float32) + dep)
            return cand_attn_res_sv(d["blocks"], d["partial_n"], d["query"], sc)

        eq_r = all(bool(mx.array_equal(ref_ar(captured[t][ar_key]), cand_ar_regs(captured[t][ar_key])).item()) for t in all_tags)
        eq_s = all(bool(mx.array_equal(ref_ar(captured[t][ar_key]), cand_ar_sv(captured[t][ar_key])).item()) for t in all_tags)
        td = captured[t_tag][ar_key]
        tm_r = time_pair_interleaved(lambda dep: ref_ar(td, dep), lambda dep: cand_ar_regs(td, dep), n_iters=8)
        tm_s = time_pair_interleaved(lambda dep: ref_ar(td, dep), lambda dep: cand_ar_sv(td, dep), n_iters=8)
        record(f"C3a_{ar_key}_regs", f"{ar_key}: existing regs=True (sv+qq)", e100k_counts[ar_key], eq_r, tm_r)
        record(f"C3b_{ar_key}_sv", f"{ar_key}: sv-only regs (query from L1)", e100k_counts[ar_key], eq_s, tm_s)

    # --- C4a: prefill_static_conv + prefill_residual_out ---
    def ref_c4a(d, dep=None):
        sc = mx.array([d["scale"]], dtype=mx.float32) if dep is None else (mx.array([d["scale"]], dtype=mx.float32) + dep)
        _, length, c = d["m"].shape
        k = d["w"].shape[-1]
        m_c, ns = kernels._prefill_conv_kernel("static")(
            inputs=[d["m"], d["w"], d["s3"], sc],
            template=[("C", int(c)), ("K", int(k)), ("TW", d["w"].dtype), ("TO", d["m"].dtype)],
            grid=(c, length, 1), threadgroup=(min(256, c), 1, 1),
            output_shapes=[d["m"].shape, (1, k - 1, c)], output_dtypes=[d["m"].dtype, mx.float32],
        )
        out = kernels.prefill_residual_out(d["res"], m_c, d["dtype"])
        return out, ns

    def cand_c4a(d, dep=None):
        sc = mx.array([d["scale"]], dtype=mx.float32) if dep is None else (mx.array([d["scale"]], dtype=mx.float32) + dep)
        return cand_conv_res_out(d["m"], d["w"], d["s3"], sc, d["res"])

    eq_c4a = all(
        bool(mx.array_equal(ref_c4a(captured[t]["conv_res_out"])[0], cand_c4a(captured[t]["conv_res_out"])[0]).item())
        and bool(mx.array_equal(ref_c4a(captured[t]["conv_res_out"])[1], cand_c4a(captured[t]["conv_res_out"])[1]).item())
        for t in all_tags
    )
    td = captured[t_tag]["conv_res_out"]
    tm_c4a = time_pair_interleaved(lambda dep: ref_c4a(td, dep)[0], lambda dep: cand_c4a(td, dep)[0], n_iters=10)
    record("C4a_conv_res_out", "Fused prefill_static_conv + prefill_residual_out", e100k_counts["post_visit"], eq_c4a, tm_c4a)

    # --- C4b: prefill_static_conv + prefill_residual_rms (non-boundary & boundary) ---
    for bflag in (0, 1):
        key = f"conv_res_rms_b{bflag}"
        if not all(key in captured[t] for t in all_tags):
            continue
        def ref_c4b(d, dep=None):
            sc = mx.array([d["scale"]], dtype=mx.float32) if dep is None else (mx.array([d["scale"]], dtype=mx.float32) + dep)
            _, length, c = d["a"].shape
            k = d["w"].shape[-1]
            a_c, ns = kernels._prefill_conv_kernel("static")(
                inputs=[d["a"], d["w"], d["s2"], sc],
                template=[("C", int(c)), ("K", int(k)), ("TW", d["w"].dtype), ("TO", d["a"].dtype)],
                grid=(c, length, 1), threadgroup=(min(256, c), 1, 1),
                output_shapes=[d["a"].shape, (1, k - 1, c)], output_dtypes=[d["a"].dtype, mx.float32],
            )
            res, nrm = kernels.prefill_residual_rms(d["h"], a_c, d["boundary"])
            return res, nrm, ns

        def cand_c4b(d, dep=None):
            sc = mx.array([d["scale"]], dtype=mx.float32) if dep is None else (mx.array([d["scale"]], dtype=mx.float32) + dep)
            return cand_conv_res_rms(d["a"], d["w"], d["s2"], sc, d["h"], d["boundary"])

        eq_c4b = all(
            all(bool(mx.array_equal(r, c).item()) for r, c in zip(ref_c4b(captured[t][key]), cand_c4b(captured[t][key])))
            for t in all_tags
        )
        td = captured[t_tag][key]
        tm_c4b = time_pair_interleaved(lambda dep: ref_c4b(td, dep)[1], lambda dep: cand_c4b(td, dep)[1], n_iters=10)
        record(f"C4b_conv_res_rms_b{bflag}", f"Fused prefill_static_conv + prefill_residual_rms (boundary={bflag})",
               e100k_counts[f"post_boundary_{bflag}"], eq_c4b, tm_c4b)

    # --- C5a: Vectorized uint4 gather_sort_x ---
    def ref_c5a(d, dep=None):
        x_flat = mx.expand_dims(d["x"], (-2, -3)).flatten(0, -3)
        order = d["order"] if dep is None else (d["order"] + dep.astype(mx.uint32))
        return x_flat[order // d["inds"].shape[-1]]

    def cand_c5a(d, dep=None):
        x_flat = d["x"]
        order = d["order"] if dep is None else (d["order"] + dep.astype(mx.uint32))
        return cand_gather_sort_x(x_flat, order, d["inds"].shape[-1])

    eq_c5a = all(bool(mx.array_equal(ref_c5a(captured[t]["moe_nvfp4"]), cand_c5a(captured[t]["moe_nvfp4"])).item()) for t in all_tags)
    td = captured[t_tag]["moe_nvfp4"]
    tm_c5a = time_pair_interleaved(lambda dep: ref_c5a(td, dep), lambda dep: cand_c5a(td, dep), n_iters=8)
    record("C5a_gather_sort_x", "Vectorized uint4 gather_sort_x", e100k_counts["moe_nvfp4"] + e100k_counts["moe_mxfp8"], eq_c5a, tm_c5a)

    # --- C5b: Vectorized prefill_gate_out_v4 ---
    # Note: chain via a 0-offset dependency on gate is tricky without copying; measure single-CB 10x directly!
    def ref_c5b(d, dep=None):
        return kernels.prefill_gate_out(d["attn"], d["gate"])

    def cand_c5b(d, dep=None):
        return cand_gate_out_v4(d["attn"], d["gate"])

    eq_c5b = all(bool(mx.array_equal(ref_c5b(captured[t]["gate_out"]), cand_c5b(captured[t]["gate_out"])).item()) for t in all_tags)
    td = captured[t_tag]["gate_out"]
    # Time C5b with single-CB 10-call batch (serial Metal compute encoder, interleaved)
    s_t, c_t = [], []
    for _ in range(2):
        mx.eval([ref_c5b(td) for _ in range(2)])
        mx.eval([cand_c5b(td) for _ in range(2)])
    for tr in range(7):
        for tag, fn in ((("S", ref_c5b), ("C", cand_c5b)) if tr % 2 == 0 else (("C", cand_c5b), ("S", ref_c5b))):
            t0 = time.perf_counter()
            mx.eval([fn(td) for _ in range(10)])
            du = (time.perf_counter() - t0) * 1e6 / 10
            (s_t if tag == "S" else c_t).append(du)
    tm_c5b = {
        "stock_best_us": round(min(s_t), 2), "cand_best_us": round(min(c_t), 2),
        "delta_us": round(min(s_t) - min(c_t), 2),
        "speedup_pct": round(100.0 * (min(s_t) - min(c_t)) / min(s_t), 2),
        "stock_med_us": round(sorted(s_t)[3], 2), "cand_med_us": round(sorted(c_t)[3], 2),
        "note": "single-CB 10-call serial batch",
    }
    record("C5b_gate_out_v4", "Vectorized prefill_gate_out_v4 (4 ch/thread)", e100k_counts["post_visit"], eq_c5b, tm_c5b)

    # --- C5c: moe_combine_sorted vec=8 + fused w2.post_scale ---
    def ref_c5c(d, dep=None):
        s2 = d["gs2"][d["inds"]] * (1.0 / model_impl._NVFP4_DENOMINATOR)
        if dep is not None:
            s2 = s2 + dep
        return kernels.moe_combine_sorted(d["z"], d["inv"], d["weights"], s2)

    def cand_c5c(d, dep=None):
        c_in = nvfp4_inv if dep is None else (nvfp4_inv + dep)
        return cand_moe_combine_v8(d["z"], d["inv"], d["weights"], d["inds"], d["gs2"], c_in)

    eq_c5c = all(bool(mx.array_equal(ref_c5c(captured[t]["moe_nvfp4"]), cand_c5c(captured[t]["moe_nvfp4"])).item()) for t in all_tags)
    td = captured[t_tag]["moe_nvfp4"]
    tm_c5c = time_pair_interleaved(lambda dep: ref_c5c(td, dep), lambda dep: cand_c5c(td, dep), n_iters=8)
    record("C5c_moe_combine_v8", "moe_combine_sorted vec=8 + fused w2.post_scale", e100k_counts["moe_nvfp4"], eq_c5c, tm_c5c)

    # Summarize best non-overlapping priced total
    best_per_group = {}
    # Group 1: MoE swiglu (best of a vs b for nvfp4 + best of c vs d for mxfp8)
    g1_nv = max(("C1a_swiglu_nvfp4_base", "C1b_swiglu_nvfp4_v4"), key=lambda k: results[k]["e100k_saved_s"])
    g1_mx = max(("C1c_swiglu_mxfp8_base", "C1d_swiglu_mxfp8_v4"), key=lambda k: results[k]["e100k_saved_s"])
    best_per_group["G1_moe_swiglu_nvfp4"] = (g1_nv, max(0.0, results[g1_nv]["e100k_saved_s"]))
    best_per_group["G1_moe_swiglu_mxfp8"] = (g1_mx, max(0.0, results[g1_mx]["e100k_saved_s"]))
    # Group 2: mix_head (best of xview vs headopt per sw/fu + headopt_post)
    for sub in ("mix_pre_sw", "mix_pre_fu"):
        pick = max((f"C2a_xview_{sub}", f"C2c_headopt_{sub}"), key=lambda k: results[k]["e100k_saved_s"])
        best_per_group[f"G2_head_{sub}"] = (pick, max(0.0, results[pick]["e100k_saved_s"]))
    best_per_group["G2_head_post"] = ("C2c_headopt_post", max(0.0, results["C2c_headopt_post"]["e100k_saved_s"]))
    # Group 3: mix_tail_rms
    for k in ("C2b_tail_rms_mix_pre_sw", "C2b_tail_rms_mix_pre_fu", "C2b_tail_rms_post"):
        best_per_group[f"G3_{k}"] = (k, max(0.0, results[k]["e100k_saved_s"]))
    # Group 4: attn_res (best of regs vs sv per shape)
    for ar_key in sorted(k for k in e100k_counts if k.startswith("attn_res_")):
        ka, kb = f"C3a_{ar_key}_regs", f"C3b_{ar_key}_sv"
        if ka in results and kb in results:
            pick = max((ka, kb), key=lambda k: results[k]["e100k_saved_s"])
            best_per_group[f"G4_{ar_key}"] = (pick, max(0.0, results[pick]["e100k_saved_s"]))
    # Group 5: conv+res fusions & vectorizations
    for k in ("C4a_conv_res_out", "C4b_conv_res_rms_b0", "C4b_conv_res_rms_b1",
              "C5a_gather_sort_x", "C5b_gate_out_v4", "C5c_moe_combine_v8"):
        if k in results:
            best_per_group[f"G5_{k}"] = (k, max(0.0, results[k]["e100k_saved_s"]))

    total_saved_s = sum(v for _, v in best_per_group.values())
    stop_triggered = total_saved_s < 0.4

    payload = {
        "schema": "enginetailor.r0-price.v1",
        "slug": "native-prefill-glue-r2-c",
        "base_commit": "6ae0af7aa5b272b2ca75f5f40be99db060fac8fe",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "thermal_start": therm_start,
        "thermal_end": thermal_level(),
        "peak_memory_capture_gb": round(peak_capture_gb, 3),
        "captured_chunks": all_tags,
        "timing_chunk": t_tag,
        "e100k_counts": dict(e100k_counts),
        "vs_multiply_f32_diagnosis": {
            "trace_source": "native-s4-floor-reanchor-a-e100k-1/capture/export/metal-shader-profiler-intervals.xml",
            "total_calls": 3378,
            "total_wall_s": 0.402,
            "small_calls_lt_5us": 3170,
            "large_calls_ge_20us": 68,
            "large_wall_s": 0.397,
            "root_cause": (
                "All 55 calls >= 500 us (0.396 s) are conv[0]=ks[:,-3:]*1.0 and conv[1]=vs[:,-3:]*1.0 "
                "(3072 floats = 12 KB, 1.2 us standalone) whose shader-profiler intervals are 100% "
                "contained inside concurrent enginetailor_inkling2_full_nax dispatches (e.g. row 43707 "
                "full_nax 6685.872..6690.238ms, row 43708 vs_Multiplyfloat32 6685.940..6689.094ms). "
                "True exclusive GPU time of vs_Multiplyfloat32 is ~0.005 s across e100k, not 0.402 s."
            ),
            "action": "Skip redundant * 1.0 when window.shape[1] == keep (clean dispatch cut, ~0.005 s); do not count 0.40 s phantom headroom.",
        },
        "candidates": results,
        "best_non_overlapping": {g: {"pick": p, "e100k_saved_s": round(s, 4)} for g, (p, s) in best_per_group.items()},
        "total_priced_e100k_saved_s": round(total_saved_s, 4),
        "r0_stop_threshold_s": 0.4,
        "r0_stop_triggered": stop_triggered,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n=== R0 SUMMARY: total_priced_e100k_saved_s = {total_saved_s:.4f} s (STOP threshold 0.40 s -> {'STOP' if stop_triggered else 'PROCEED'}) ===")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

"""A007: A006's compiled ANE feed and scales with A005's order: ANE job first, then the GPU MLP."""
import mlx.core as mx
import ane
from ane import mb

COMPILE = False
_INNER, _ANE_COLS, _TILE = 12288, 6656, 1152
# Out weights over the first _OUT_INT8 ANE columns are int8, the rest FP16 (100 MB weight budget).
_OUT_INT8 = 2560

_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""

_SOURCE = """
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const int M = int(a_shape[1]);
    const int m_base = int(threadgroup_position_in_grid.y) * BM;
    const int n_base = int(threadgroup_position_in_grid.x) * BN;
    const uint tid = thread_position_in_threadgroup.x;
    alignas(16) threadgroup float ctile[BM * BN];

    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        ta((device bfloat*)a, metal::dextents<int32_t, 2>(K, M));
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tw((device bfloat*)w, metal::dextents<int32_t, 2>(K, N));
    auto ma = ta.slice(0, m_base);
    auto mb = tw.slice(0, n_base);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto accum = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ma)>,
        metal::remove_addrspace_t<decltype(mb)>, float>();
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        accum[i] = 0.0f;
    }

    for (int kk = 0; kk < K; kk += BK) {
        auto left = ta.slice(kk, m_base);
        auto right = tw.slice(kk, n_base);
        op.run(left, right, accum);
    }
    metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tcf(ctile, metal::dextents<int32_t, 2>(BN, BM));
    accum.store(tcf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < BM * BN; i += 128) {
        out[(m_base + i / BN) * N + n_base + i % BN] = bfloat(ctile[i]);
    }
"""

# After its output tile, group g of the to_out GEMM decodes packed gate/proj rows g, g + G, ...
# (G groups) into wgp, so the decode shares the GEMM's dispatch instead of a memory-bound slot.
# Thread tid owns words tid + 128 * j of a 512-word row. Each value is MLX affine_dequantize's
# native-bfloat `scale * d + bias`, with d the uint8_t nibble.
_OUTPUT_DECODE_SOURCE = _SOURCE + """
    const int groups = (N / BN) * (M / BM);
    const int group = int(threadgroup_position_in_grid.y) * (N / BN)
        + int(threadgroup_position_in_grid.x);
    device uint4* wout = (device uint4*)wgp;
    for (int r = group; r < GR; r += groups) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int word = int(tid) + 128 * j;
            const uint val = gq[r * 512 + word];
            const bfloat16_t scale = gs[r * 64 + word / 8];
            const bfloat16_t bias = gb[r * 64 + word / 8];
            uint packed[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint8_t d0 = (val >> (8 * e)) & 0x0f;
                const uint8_t d1 = (val >> (8 * e + 4)) & 0x0f;
                const bfloat16_t v0 = scale * d0 + bias;
                const bfloat16_t v1 = scale * d1 + bias;
                packed[e] = uint(as_type<ushort>(v0)) | (uint(as_type<ushort>(v1)) << 16);
            }
            wout[r * 512 + word] = uint4(packed[0], packed[1], packed[2], packed[3]);
        }
    }
"""

# Same core over packed rows (N = 2 * NO); ctile columns 0..31 are gate, 32..63 the same proj.
_SWIGLU_SOURCE = """
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BO = BN / 2;
    const int M = int(a_shape[1]);
    const int m_base = int(threadgroup_position_in_grid.y) * BM;
    const int n_base = int(threadgroup_position_in_grid.x) * BN;
    const int o_base = int(threadgroup_position_in_grid.x) * BO;
    const uint tid = thread_position_in_threadgroup.x;
    alignas(16) threadgroup float ctile[BM * BN];

    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        ta((device bfloat*)a, metal::dextents<int32_t, 2>(K, M));
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tw((device bfloat*)w, metal::dextents<int32_t, 2>(K, N));
    auto ma = ta.slice(0, m_base);
    auto mb = tw.slice(0, n_base);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto accum = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ma)>,
        metal::remove_addrspace_t<decltype(mb)>, float>();
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        accum[i] = 0.0f;
    }

    for (int kk = 0; kk < K; kk += BK) {
        auto left = ta.slice(kk, m_base);
        auto right = tw.slice(kk, n_base);
        op.run(left, right, accum);
    }
    metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tcf(ctile, metal::dextents<int32_t, 2>(BN, BM));
    accum.store(tcf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < BM * BO; i += 128) {
        const int row = i / BO;
        const int col = i % BO;
        const float g = ctile[row * BN + col];
        const float p = ctile[row * BN + BO + col];
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        out[(m_base + row) * NO + o_base + col] = bfloat(g * (g < 0.0f ? y : 1.0f - y) * p);
    }
"""

# Same core; out is [1, heads, text + T, 128]. Tile x covers half of head n_base / 128, and
# the M-row-0 tiles also copy that half of the text rows vt [1, heads, text, 128].
_VALUE_SOURCE = """
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int HD = 128;
    const int M = int(a_shape[1]);
    const int text = int(vt_shape[2]);
    const int keys = text + M;
    const int m_base = int(threadgroup_position_in_grid.y) * BM;
    const int n_base = int(threadgroup_position_in_grid.x) * BN;
    const int head = n_base / HD;
    const int d_base = n_base % HD;
    const uint tid = thread_position_in_threadgroup.x;
    alignas(16) threadgroup float ctile[BM * BN];

    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        ta((device bfloat*)a, metal::dextents<int32_t, 2>(K, M));
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tw((device bfloat*)w, metal::dextents<int32_t, 2>(K, N));
    auto ma = ta.slice(0, m_base);
    auto mb = tw.slice(0, n_base);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto accum = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ma)>,
        metal::remove_addrspace_t<decltype(mb)>, float>();
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        accum[i] = 0.0f;
    }

    for (int kk = 0; kk < K; kk += BK) {
        auto left = ta.slice(kk, m_base);
        auto right = tw.slice(kk, n_base);
        op.run(left, right, accum);
    }
    metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tcf(ctile, metal::dextents<int32_t, 2>(BN, BM));
    accum.store(tcf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < BM * BN; i += 128) {
        out[(head * keys + text + m_base + i / BN) * HD + d_base + i % BN] = bfloat(ctile[i]);
    }
    if (m_base == 0) {
        for (int i = int(tid); i < text * BN; i += 128) {
            const int row = i / BN;
            const int d = d_base + i % BN;
            out[(head * keys + row) * HD + d] = vt[(head * text + row) * HD + d];
        }
    }
"""

# A complete head in one tile permits RMSNorm without an intermediate device array.
# Round the staged FP32 projection to BF16 before computing the norm.
_QK_PROJECTION_SOURCE = """
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int HD = 128;
    const int M = int(a_shape[1]);
    const int text = WITH_TEXT ? int(kt_shape[2]) : 0;
    const int keys = text + M;
    const int m_base = int(threadgroup_position_in_grid.y) * BM;
    const int head = int(threadgroup_position_in_grid.x);
    const int n_base = head * HD;
    const uint tid = thread_position_in_threadgroup.x;
    const int lane = int(tid % 32);
    const int sg = int(tid / 32);
    alignas(16) threadgroup float ctile[BM * BN];

    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        ta((device bfloat*)a, metal::dextents<int32_t, 2>(K, M));
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tw((device bfloat*)w, metal::dextents<int32_t, 2>(K, N));
    auto ma = ta.slice(0, m_base);
    auto mb = tw.slice(0, n_base);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> op;
    auto accum = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ma)>,
        metal::remove_addrspace_t<decltype(mb)>, float>();
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        accum[i] = 0.0f;
    }
    for (int kk = 0; kk < K; kk += BK) {
        auto left = ta.slice(kk, m_base);
        auto right = tw.slice(kk, n_base);
        op.run(left, right, accum);
    }
    metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>
        tcf(ctile, metal::dextents<int32_t, 2>(BN, BM));
    accum.store(tcf);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int d = lane * 4;
    for (int row = sg; row < BM; row += 8) {
        const int t = m_base + row;
        float values[4];
        float square = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] = float(bfloat(ctile[row * HD + d + j]));
            square += values[j] * values[j];
        }
        const float inv = metal::precise::rsqrt(simd_sum(square) / 128.0f + 1.0e-6f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] = values[j] * inv * float(nw[d + j]);
        }
        const int f = t * 64 + d / 2;
        const float c0 = rc[f];
        const float s0 = rs[f];
        const float c1 = rc[f + 1];
        const float s1 = rs[f + 1];
        const int dst = (head * keys + text + t) * HD + d;
        out[dst] = bfloat(values[0] * c0 - values[1] * s0);
        out[dst + 1] = bfloat(values[0] * s0 + values[1] * c0);
        out[dst + 2] = bfloat(values[2] * c1 - values[3] * s1);
        out[dst + 3] = bfloat(values[2] * s1 + values[3] * c1);
    }
    if (WITH_TEXT && m_base == 0) {
        for (int i = int(tid); i < text * HD; i += 256) {
            out[head * keys * HD + i] = kt[head * text * HD + i];
        }
    }
"""

# One threadgroup of 256 threads per 4096-wide row. Thread tid owns the four BF16 columns of
# the uint2 words tid + 256 * c, c < 4, held in v as FP32. Mean and variance are two-pass FP32
# sums. mod is read through its strides, so a row-broadcast view is never copied. The norm
# output, 1 + scale and their product are each rounded to BF16, as native layer_norm followed
# by the compiled modulation multiply does.
_NORM_MODULATE_TAIL = """
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = simd_sum(lane < 8 ? partial[lane] : 0.0f) / 4096.0f;
    float square = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        square += (v[i] - mean) * (v[i] - mean);
    }
    square = simd_sum(square);
    if (lane == 0) {
        partial[8 + sg] = square;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(
        simd_sum(lane < 8 ? partial[8 + lane] : 0.0f) / 4096.0f + 1.0e-6f);
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        const uint col = 4 * (tid + 256 * c);
        uint h[4];
        #pragma unroll
        for (uint e = 0; e < 4; ++e) {
            const float s = float(mod[row * mod_strides[1] + (col + e) * mod_strides[2]]);
            const float n = float(bfloat((v[4 * c + e] - mean) * inv));
            h[e] = as_type<uint>(float(bfloat(n * float(bfloat(1.0f + s))))) >> 16;
        }
        outr[tid + 256 * c] = uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
    }
"""

# out = LayerNorm(x) * (1 + mod[:, :, :4096]).
_NORM_MODULATE_SOURCE = """
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid % 32;
    const uint sg = tid / 32;
    threadgroup float partial[16];
    const device uint2* xr = (const device uint2*)x + row * 1024;
    device uint2* outr = (device uint2*)out + row * 1024;
    float v[16];
    float sum = 0.0f;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        const uint2 xp = xr[tid + 256 * c];
        v[4 * c] = as_type<float>(xp.x << 16);
        v[4 * c + 1] = as_type<float>(xp.x & 0xffff0000u);
        v[4 * c + 2] = as_type<float>(xp.y << 16);
        v[4 * c + 3] = as_type<float>(xp.y & 0xffff0000u);
        sum += v[4 * c] + v[4 * c + 1] + v[4 * c + 2] + v[4 * c + 3];
    }
""" + _NORM_MODULATE_TAIL

# x1 = x + tanh(gate_mod[:, :, 4096:]) * a; out = LayerNorm(x1) * (1 + mod[:, :, :4096]).
# tanh, the gated product and x1 are rounded to BF16 as in the native compiled residual, and
# the norm reads the rounded x1.
_RESIDUAL_NORM_MODULATE_SOURCE = """
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid % 32;
    const uint sg = tid / 32;
    threadgroup float partial[16];
    const device uint2* xr = (const device uint2*)x + row * 1024;
    const device uint2* ar = (const device uint2*)a + row * 1024;
    device uint2* x1r = (device uint2*)x1 + row * 1024;
    device uint2* outr = (device uint2*)out + row * 1024;
    float v[16];
    float sum = 0.0f;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        const uint col = 4 * (tid + 256 * c);
        const uint2 xp = xr[tid + 256 * c];
        const uint2 ap = ar[tid + 256 * c];
        const uint xw[4] = {xp.x << 16, xp.x & 0xffff0000u, xp.y << 16, xp.y & 0xffff0000u};
        const uint aw[4] = {ap.x << 16, ap.x & 0xffff0000u, ap.y << 16, ap.y & 0xffff0000u};
        uint h[4];
        #pragma unroll
        for (uint e = 0; e < 4; ++e) {
            const float g = float(gate_mod[row * gate_mod_strides[1]
                                           + (4096 + col + e) * gate_mod_strides[2]]);
            const float p = float(bfloat(float(bfloat(metal::precise::tanh(g)))
                                         * as_type<float>(aw[e])));
            const float r = float(bfloat(as_type<float>(xw[e]) + p));
            v[4 * c + e] = r;
            sum += r;
            h[e] = as_type<uint>(r) >> 16;
        }
        x1r[tid + 256 * c] = uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
    }
""" + _NORM_MODULATE_TAIL


def _pack_gate_proj(gate, proj, columns):
    def pair(name):
        g, p = gate[name][:columns], proj[name][:columns]
        cols = g.shape[1]
        return mx.reshape(
            mx.stack([mx.reshape(g, (-1, 32, cols)), mx.reshape(p, (-1, 32, cols))], axis=1),
            (-1, cols),
        )

    weight, scales, biases = pair("weight"), pair("scales"), pair("biases")
    mx.eval(weight, scales, biases)
    if weight.shape != (2 * columns, 512) or scales.shape != (2 * columns, 64) or biases.shape != (2 * columns, 64):
        raise ValueError("unsupported gate/proj shape")
    return weight, scales, biases


# w is the packed gate/proj weight decoded by the to_out GEMM.
def _swiglu(packed):
    n, packed_k = packed[0].shape
    k = packed_k * 8
    kernel = mx.fast.metal_kernel(
        name="qwen21_gate_proj_swiglu_device_b_mpp_64x64x64",
        input_names=["a", "w"],
        output_names=["out"],
        source=_SWIGLU_SOURCE,
        header=_HEADER,
        ensure_row_contiguous=True,
    )

    def run(x, w):
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != k or x.dtype != mx.bfloat16:
            raise ValueError("expected BF16 [1,T,K]")
        if w.shape != (n, k) or w.dtype != mx.bfloat16:
            raise ValueError("expected decoded BF16 gate/proj weight")
        t = x.shape[1]
        if t < 64 or t > 4096 or t % 64:
            raise ValueError("T must be a multiple of 64 in 64..4096")
        return kernel(
            inputs=[x, w],
            template=[("K", k), ("N", n), ("NO", n // 2)],
            grid=(128 * (n // 64), t // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, t, n // 2)],
            output_dtypes=[mx.bfloat16],
        )[0]

    return run


def _output_projection(proj, packed):
    n, packed_k = proj.weight.shape
    k = packed_k * 8
    if (k, n) != (4096, 4096):
        raise ValueError("unsupported output projection shape")
    weight, scales, biases = packed
    rows, decoded_k = weight.shape[0], weight.shape[1] * 8
    kernel = mx.fast.metal_kernel(
        name="qwen21_out_gate_proj_decode_device_b_mpp_64x64x64",
        input_names=["a", "w", "gq", "gs", "gb"],
        output_names=["out", "wgp"],
        source=_OUTPUT_DECODE_SOURCE,
        header=_HEADER,
        ensure_row_contiguous=True,
    )

    # Returns the projection and the decoded packed gate/proj weight.
    def run(x):
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != k or x.dtype != mx.bfloat16:
            raise ValueError("expected BF16 [1,T,K]")
        t = x.shape[1]
        if t < 64 or t > 4096 or t % 64:
            raise ValueError("T must be a multiple of 64 in 64..4096")
        w = mx.dequantize(proj.weight, proj.scales, proj.biases,
                          group_size=64, bits=4, mode="affine")
        out, decoded = kernel(
            inputs=[x, w, weight, scales, biases],
            template=[("K", k), ("N", n), ("GR", rows)],
            grid=(128 * (n // 64), t // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, t, n), (rows, decoded_k)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        return out, decoded

    return run


def _partial_output(packed):
    weight, scales, biases = packed
    n, packed_k = weight.shape
    k = packed_k * 8
    kernel = mx.fast.metal_kernel(
        name="qwen21_mlp_partial_device_b_mpp_64x64x64",
        input_names=["a", "w"],
        output_names=["out"],
        source=_SOURCE,
        header=_HEADER,
        ensure_row_contiguous=True,
    )

    def run(x):
        t = x.shape[1]
        w = mx.dequantize(weight, scales, biases, group_size=64, bits=4, mode="affine")
        return kernel(
            inputs=[x, w],
            template=[("K", k), ("N", n)],
            grid=(128 * (n // 64), t // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, t, n)],
            output_dtypes=[mx.bfloat16],
        )[0]

    return run

# Match compile_program_int8's FP16 quantizer rounding before fusing its program boundary.
def _int8_rows(w):
    np = ane.np
    w = w.astype(np.float16)
    maximum = np.max(np.abs(w), axis=1, keepdims=True)
    scale = (maximum - (-maximum)) / 254
    q = w / scale
    np.rint(q, out=q)
    np.clip(q, -127, 127, out=q)
    return q.astype(np.int8).reshape(w.shape[0], w.shape[1], 1, 1), scale.reshape(w.shape[0], 1, 1, 1)


# One program per tile: the SwiGLU activation stays on the ANE between gate/proj and out.
# The out K = 6656 runs as a 2560-wide int8 conv and a 4096-wide FP16 conv (apple-ane L2: at
# most 4096 per conv); the int8 rows are per output channel, quantized like gate/proj.
def _ane_program(gate_q, proj_q, wo):
    out_q, out_high = _int8_rows(wo[:, :_OUT_INT8]), ane.conv_weight(wo[:, _OUT_INT8:])
    widths = [_OUT_INT8, wo.shape[1] - _OUT_INT8]

    def build(x, r, s):
        gate = mb.constexpr_blockwise_shift_scale(data=gate_q[0], scale=gate_q[1])
        proj = mb.constexpr_blockwise_shift_scale(data=proj_q[0], scale=proj_q[1])
        out_low = mb.constexpr_blockwise_shift_scale(data=out_q[0], scale=out_q[1])
        g = mb.mul(x=mb.conv(x=x, weight=gate), y=r)
        u = mb.mul(x=mb.conv(x=x, weight=proj), y=r)
        half = mb.mul(x=g, y=ane.fp16(0.5))
        silu = mb.mul(x=half, y=mb.add(x=mb.tanh(x=half), y=ane.fp16(1.0)))
        low, high = mb.split(x=mb.mul(x=mb.mul(x=silu, y=u), y=s), split_sizes=widths, axis=1)
        return mb.add(x=mb.conv(x=low, weight=out_low), y=mb.conv(x=high, weight=out_high), name="y")

    return build


# A005's per-call power-of-two scales, chosen on the GPU instead of after a CPU read of top:
# 2^a is the largest of 2^-8..2^8 with top * 2^a <= 8 (2^-8 if none), and 2^b the largest of
# 2^-14..2^8 with 26.4 * top^2 * 2^b <= 1024 (2^-14 if none). Scaling by 2^e is exact, so a and
# b equal A005's clamped floor(log2(...)) for every BF16 top. Returns 2^a, 2^-a, 2^b, 2^-b.
def _scales():
    def steps(low):
        return (mx.array([2.0 ** e for e in range(low, 9)], dtype=mx.float32),
                mx.array([2.0 ** -e for e in range(low, 9)], dtype=mx.float32))

    up, down = steps(-8)
    act, act_down = steps(-14)

    def run(m):
        top = mx.max(mx.abs(m)).astype(mx.float32)
        fits = top * up <= 8.0
        a = mx.max(mx.where(fits, up, 2.0 ** -8))
        r = mx.min(mx.where(fits, down, 2.0 ** 8))
        fits = 26.4 * top * top * act <= 1024.0
        b = mx.max(mx.where(fits, act, 2.0 ** -14))
        inverse = mx.min(mx.where(fits, act_down, 2.0 ** 14))
        return a, r, b, inverse

    return run


def _value(proj):
    n, packed_k = proj.weight.shape
    k = packed_k * 8
    if (k, n) != (4096, 4096):
        raise ValueError("unsupported value projection shape")
    kernel = mx.fast.metal_kernel(
        name="qwen21_value_text_concat_device_b_mpp_64x64x64",
        input_names=["a", "w", "vt"],
        output_names=["out"],
        source=_VALUE_SOURCE,
        header=_HEADER,
        ensure_row_contiguous=True,
    )

    def run(x, value_text):
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != k or x.dtype != mx.bfloat16:
            raise ValueError("expected BF16 [1,T,K]")
        t = x.shape[1]
        if t < 64 or t > 4096 or t % 64:
            raise ValueError("T must be a multiple of 64 in 64..4096")
        w = mx.dequantize(proj.weight, proj.scales, proj.biases,
                          group_size=64, bits=4, mode="affine")
        return kernel(
            inputs=[x, w, value_text],
            template=[("K", k), ("N", n)],
            grid=(128 * (n // 64), t // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 32, value_text.shape[2] + t, 128)],
            output_dtypes=[mx.bfloat16],
        )[0]

    return run


def _qk_projections(attn):
    kernel = mx.fast.metal_kernel(
        name="qwen21_qk_norm_rope_device_b_mpp_64x128x64",
        input_names=["a", "w", "nw", "rc", "rs", "kt"],
        output_names=["out"],
        source=_QK_PROJECTION_SOURCE,
        header=_HEADER,
        ensure_row_contiguous=True,
    )
    projections = (
        (attn.to_q, attn.norm_q.weight, False),
        (attn.to_k, attn.norm_k.weight, True),
    )

    def run(x, key_text, cos, sin):
        t = x.shape[1]
        if t < 64 or t > 4096 or t % 64:
            raise ValueError("T must be a multiple of 64 in 64..4096")
        outputs = []
        for proj, norm_weight, with_text in projections:
            w = mx.dequantize(proj.weight, proj.scales, proj.biases,
                              group_size=64, bits=4, mode="affine")
            length = t + key_text.shape[2] if with_text else t
            outputs.append(kernel(
                inputs=[x, w, norm_weight, cos, sin, key_text],
                template=[("K", 4096), ("N", 4096), ("WITH_TEXT", with_text)],
                grid=(256 * 32, t // 64, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 32, length, 128)],
                output_dtypes=[mx.bfloat16],
            )[0])
        return outputs[0], outputs[1]

    return run


def _boundaries(block):
    for norm in (block.img_norm1, block.img_norm2):
        if norm.dims != 4096 or norm.eps != 1e-6 or "weight" in norm or "bias" in norm:
            raise ValueError("expected non-affine LayerNorm4096/eps1e-6")
    norm_modulate = mx.fast.metal_kernel(
        name="qwen21_layer_norm_modulate_4096_native_rounding",
        input_names=["x", "mod"],
        output_names=["out"],
        source=_NORM_MODULATE_SOURCE,
        ensure_row_contiguous=False,
    )
    residual_norm_modulate = mx.fast.metal_kernel(
        name="qwen21_gated_residual_layer_norm_modulate_4096_native_rounding",
        input_names=["x", "a", "gate_mod", "mod"],
        output_names=["x1", "out"],
        source=_RESIDUAL_NORM_MODULATE_SOURCE,
        ensure_row_contiguous=False,
    )

    # x and attention must be row-contiguous [1, T, 4096]; mod1 and mod2 may be any view.
    def first(x, mod1):
        t = x.shape[1]
        return norm_modulate(
            inputs=[x, mod1],
            grid=(256, t, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, t, 4096)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def second(x, attention, mod1, mod2):
        t = x.shape[1]
        return residual_norm_modulate(
            inputs=[x, attention, mod1, mod2],
            grid=(256, t, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, t, 4096), (1, t, 4096)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )

    return first, second


def create(block):
    import mlx.core as mx
    from mlx import nn

    mlp = block.img_mlp
    attn = block.attn
    if attn.num_heads != 32 or attn.head_dim != 128:
        raise ValueError("expected 32 heads of width 128")
    if mlp.compute_precision.dtype is not None or attn.compute_precision.dtype is not None:
        raise ValueError("expected stream compute precision")
    if not attn.use_fused_prologue or attn.norm_q.eps != 1e-6 or attn.norm_k.eps != 1e-6:
        raise ValueError("expected native fused Q/K normalization and RoPE")
    if attn.norm_q.weight.shape != (128,) or attn.norm_k.weight.shape != (128,):
        raise ValueError("expected per-head Q/K norm weights")
    for layer, inputs, outputs in (
        (attn.to_q, 4096, 4096),
        (attn.to_k, 4096, 4096),
        (attn.to_v, 4096, 4096),
        (attn.to_out[0], 4096, 4096),
        (mlp.gate_layer, 4096, 12288),
        (mlp.proj, 4096, 12288),
        (mlp.out, 12288, 4096),
    ):
        if (
            not isinstance(layer, nn.QuantizedLinear)
            or layer.mode != "affine"
            or layer.bits != 4
            or layer.group_size != 64
            or "bias" in layer
            or layer.weight.shape != (outputs, inputs // 8)
            or layer.weight.dtype != mx.uint32
            or layer.scales.shape != (outputs, inputs // 64)
            or layer.get("biases") is None
            or layer.biases.shape != layer.scales.shape
            or layer.scales.dtype != mx.bfloat16
            or layer.biases.dtype != mx.bfloat16
        ):
            raise ValueError("expected bias-free affine Q4/group64 weights")

    columns = _INNER - _ANE_COLS
    gate_proj = _pack_gate_proj(mlp.gate_layer, mlp.proj, columns)
    out_q4 = (
        mx.contiguous(mlp.out.weight[:, :columns // 8]),
        mx.contiguous(mlp.out.scales[:, :columns // 64]),
        mx.contiguous(mlp.out.biases[:, :columns // 64]),
    )
    mx.eval(*out_q4)
    # Each FP32 copy is freed as soon as its compressed form exists (create RSS guard).
    gate = _int8_rows(ane.dense(mlp.gate_layer, rows=(columns, _INNER)))
    proj = _int8_rows(ane.dense(mlp.proj, rows=(columns, _INNER)))
    wo = ane.dense(mlp.out, cols=(columns, _INNER))
    key = f"a007-mixed-int8out{_OUT_INT8}-{ane.weights_key(*gate, *proj, wo)}-T{_TILE}"
    build = _ane_program(gate, proj, wo)
    del gate, proj, wo
    program = ane.compile_program(
        build,
        [("x", (1, 4096, 1, _TILE)), ("r", (1, 1, 1, 1)), ("s", (1, 1, 1, 1))],
        key=key,
    )
    del build
    output_projection = _output_projection(attn.to_out[0], gate_proj)
    qk_projections = _qk_projections(attn)
    partial_output = _partial_output(out_q4)
    value_projection = _value(attn.to_v)
    swiglu = _swiglu(gate_proj)
    norm_modulate, residual_norm_modulate = _boundaries(block)
    scales = _scales()

    def image_attention(hidden_states, key_text, value_text, cos, sin):
        query, key = qk_projections(hidden_states, key_text, cos, sin)
        value = value_projection(hidden_states, value_text)
        output = mx.fast.scaled_dot_product_attention(
            query, key, value, scale=attn.head_dim**-0.5
        )
        output = mx.transpose(output, (0, 2, 1, 3))
        output = mx.reshape(output, (*output.shape[:-2], attn.num_heads * attn.head_dim))
        return output_projection(output)

    # Also returns the ANE feed: one contiguous FP16 [4096, _TILE] slab per tile (tokens padded
    # to whole tiles), the program's scale inputs r = 2^-a and s = 2^b, and 2^-b for finish.
    @mx.compile
    def prefix(x, k, v, mod1, mod2, cos, sin):
        x = mx.contiguous(x)
        attn_input = norm_modulate(x, mod1)
        attention, weights = image_attention(attn_input, k, v, cos, sin)
        residual, mlp_input = residual_norm_modulate(x, attention, mod1, mod2)
        up, r, s, inverse = scales(mlp_input)
        t = mlp_input.shape[1]
        tiles = -(-t // _TILE)
        scaled = mlp_input * up.astype(mx.bfloat16)
        if t < tiles * _TILE:
            scaled = mx.pad(scaled, ((0, 0), (0, tiles * _TILE - t), (0, 0)))
        feed = mx.contiguous(
            mx.transpose(mx.reshape(scaled, (tiles, _TILE, 4096)), (0, 2, 1)).astype(mx.float16)
        )
        r = mx.reshape(r.astype(mx.float16), (1, 1, 1, 1))
        s = mx.reshape(s.astype(mx.float16), (1, 1, 1, 1))
        return residual, mlp_input, weights, feed, r, s, inverse.astype(mx.bfloat16)

    @mx.compile
    def gpu_mlp(h, weights):
        return partial_output(swiglu(h, weights))

    @mx.compile
    def finish(residual, gpu, offload, mod2, inverse_scale):
        y = gpu + offload * inverse_scale
        return residual + mx.tanh(mod2[:, :, 4096:]) * y

    def run(x, k, v, mod1, mod2, cos, sin):
        if x.ndim != 3 or k.ndim != 4:
            raise ValueError("input ABI mismatch")
        t, length = x.shape[1], k.shape[2]
        if (
            x.shape != (1, t, 4096)
            or k.shape != (1, 32, length, 128)
            or v.shape != k.shape
            or mod1.shape != (1, t, 8192)
            or mod2.shape != mod1.shape
            or cos.shape != (t, 64)
            or sin.shape != cos.shape
            or t not in (1024, 2304)
            or length == 0
        ):
            raise ValueError("input ABI mismatch")
        if (
            any(a.dtype != mx.bfloat16 for a in (x, k, v, mod1, mod2))
            or cos.dtype != mx.float32
            or sin.dtype != mx.float32
        ):
            raise ValueError("input dtype mismatch")

        # As in A005, the first ANE job starts before the GPU MLP is queued, so the MLP is
        # encoded only after the prefix has run.
        prefixed = prefix(x, k, v, mod1, mod2, cos, sin)
        mx.async_eval(*prefixed)
        residual, m, weights, feed, r, s, inverse = prefixed
        mx.eval(feed, r, s)
        tiles, r, s = (ane.np.asarray(a) for a in (feed, r, s))
        job = ane.Async(program, {"x": tiles[0].reshape(1, 4096, 1, _TILE), "r": r, "s": s})
        gpu = gpu_mlp(m, weights)
        mx.async_eval(gpu)
        outputs = []
        for i in range(tiles.shape[0]):
            if i:
                job = ane.Async(program, {"x": tiles[i].reshape(1, 4096, 1, _TILE), "r": r, "s": s})
            outputs.append(ane.from_channels_first(job.result()["y"], min(_TILE, t - i * _TILE)))
        offload = mx.concatenate(outputs, axis=1) if len(outputs) > 1 else outputs[0]
        return finish(residual, gpu, offload, mod2, inverse)

    return run

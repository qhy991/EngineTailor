/* attn_nax.metal — NAX (M5 tensor-unit) flash-attention kernels for the DiT
 * attention of vendored h3.c, in the style of h3_shaders.metal: metal_tensor +
 * MetalPerformancePrimitives, MPP `matmul2d` tensor ops, MTLMathModeSafe,
 * H3_METAL_HAS_TENSOR=1.
 *
 * Attention site: batch 1, head-major [heads, N, head_dim], no mask,
 * scale = 1/sqrt(128), head-major output (mirrors
 * h3_gpu_sdpa_bf16_head_major_output).
 *
 * K1  attn_nax_bf16      online-softmax BF16 flash attention; FP32 row max/sum
 *                        and FP32 O accumulator; P kept in FP32 (no bf16 round).
 * K2  attn_nax_int8qk    int8 QK^T (int32 accum) with per-(head,64-row) Q scale
 *                        and per-(head,64-key) K scale after K smoothing; FP32
 *                        logits, FP32 softmax, BF16 P.V on NAX.
 * K3  attn_nax_int8qk_pv K2 plus int8 P.V (P per row-block, V per channel).
 * N1  attn_nax_int8_perscale  per-tensor int8 QK, no smoothing (control).
 * N2  attn_nax_qkbits    K2's blocking with QK clamped to 6-bit / 4-bit (control).
 * N3  attn_ref_bf16      scalar BF16 attention (no tensor units), harness check.
 *
 * VERDICT K1: prototype in a measurement task (archive_only); not a candidate.
 */
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#define LOG2E 1.4426950408889634f

struct attn_args {
    uint  n;      /* sequence length (Q rows == K/V cols) */
    uint  heads;
    float scale;  /* 1/sqrt(head_dim) */
};

/* ------------------------------------------------------------------ K1 --- */
/* VERDICT K1: BF16 flash attention on NAX tensor units, FP32 softmax state. */
kernel void attn_nax_bf16(device bfloat *q [[buffer(0)]],
                          device bfloat *k [[buffer(1)]],
                          device bfloat *v [[buffer(2)]],
                          device bfloat *o [[buffer(3)]],
                          constant attn_args &args [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint3 tid3 [[thread_position_in_threadgroup]]) {
    constexpr uint BQ = 64, BK = 64, D = 128;
    uint q0   = tg.x * BQ;
    uint head = tg.y;
    uint tid  = tid3.x;
    uint n    = args.n;

    device bfloat *qb = q + (size_t)head * n * D;
    device bfloat *kb = k + (size_t)head * n * D;
    device bfloat *vb = v + (size_t)head * n * D;
    device bfloat *ob = o + (size_t)head * n * D;

    threadgroup float Ss[BQ * BK];   /* scaled logits, then P (FP32) */
    threadgroup float m_run[BQ];
    threadgroup float l_run[BQ];
    threadgroup float fac[BQ];

    if (tid < BQ) { m_run[tid] = -INFINITY; l_run[tid] = 0.0f; fac[tid] = 1.0f; }

    /* Memory views: element (i0,i1) at base + i0 + i1*ld.  All three inputs
     * are [token][dim] row-major with row stride D, so extents put the
     * contiguous dim (the reduction dim for the matmul) first. */
    auto Qt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        qb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Kt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        kb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Vt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        vb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Pt = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        Ss, dextents<int32_t, 2>((int)BK, (int)BQ), array<int32_t, 2>{1, (int)BK});

    constexpr auto d_qk = matmul2d_descriptor(
        BQ, BK, D, false, true,  true,  matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(
        BQ, D,  BK, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<8>> mm_qk;
    matmul2d<d_pv, execution_simdgroups<8>> mm_pv;

    auto a_q  = Qt.slice<D, BQ>(0, (int)q0);
    auto a_p  = Pt.slice<BK, BQ>(0, 0);
    auto b_v0 = Vt.slice<D, BK>(0, 0);
    auto o_acc = mm_pv.template get_destination_cooperative_tensor<
        decltype(a_p), decltype(b_v0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++)
        if (o_acc.is_valid_element(e)) o_acc[e] = 0.0f;

    for (uint j0 = 0; j0 < n; j0 += BK) {
        auto b_k = Kt.slice<D, BK>(0, (int)j0);
        auto s_acc = mm_qk.template get_destination_cooperative_tensor<
            decltype(a_q), decltype(b_k), float>();
        mm_qk.run(a_q, b_k, s_acc);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < s_acc.get_capacity(); e++) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            uint row = (uint)idx[1];
            uint col = (uint)idx[0];
            float lg = (j0 + col < n) ? s_acc[e] * args.scale : -INFINITY;
            Ss[row * BK + col] = lg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BQ) {
            float mx = -INFINITY;
            for (uint c = 0; c < BK; c++) mx = max(mx, Ss[tid * BK + c]);
            float m_new = max(m_run[tid], mx);
            float f = exp2((m_run[tid] - m_new) * LOG2E);
            float sum = 0.0f;
            for (uint c = 0; c < BK; c++) {
                float p = exp2((Ss[tid * BK + c] - m_new) * LOG2E);
                Ss[tid * BK + c] = p;
                sum += p;
            }
            l_run[tid] = l_run[tid] * f + sum;
            m_run[tid] = m_new;
            fac[tid] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < o_acc.get_capacity(); e++) {
            if (!o_acc.is_valid_element(e)) continue;
            auto idx = o_acc.get_multidimensional_index(e);
            o_acc[e] *= fac[(uint)idx[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto b_v = Vt.slice<D, BK>(0, (int)j0);
        mm_pv.run(a_p, b_v, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++) {
        if (!o_acc.is_valid_element(e)) continue;
        auto idx = o_acc.get_multidimensional_index(e);
        uint row = (uint)idx[1];
        uint col = (uint)idx[0];
        if (q0 + row >= n) continue;
        float inv = (l_run[row] > 0.0f) ? 1.0f / l_run[row] : 0.0f;
        ob[(q0 + row) * D + col] = (bfloat)(o_acc[e] * inv);
    }
}

/* ------------------------------------------------------------------ N3 --- */
/* VERDICT N3: scalar reference (no tensor units); correctness cross-check. */
kernel void attn_ref_bf16(device bfloat *q [[buffer(0)]],
                          device bfloat *k [[buffer(1)]],
                          device bfloat *v [[buffer(2)]],
                          device bfloat *o [[buffer(3)]],
                          constant attn_args &args [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    constexpr uint D = 128;
    uint head = gid.y;
    uint row  = gid.x;
    uint n = args.n;
    if (row >= n) return;
    device bfloat *qb = q + (size_t)head * n * D;
    device bfloat *kb = k + (size_t)head * n * D;
    device bfloat *vb = v + (size_t)head * n * D;
    device bfloat *ob = o + (size_t)head * n * D;
    float mx = -INFINITY;
    for (uint j = 0; j < n; j++) {
        float s = 0.0f;
        for (uint d = 0; d < D; d++) s += (float)qb[row * D + d] * (float)kb[j * D + d];
        s *= args.scale;
        if (s > mx) mx = s;
    }
    float sum = 0.0f;
    for (uint j = 0; j < n; j++) {
        float s = 0.0f;
        for (uint d = 0; d < D; d++) s += (float)qb[row * D + d] * (float)kb[j * D + d];
        sum += exp((s * args.scale) - mx);
    }
    for (uint d = 0; d < D; d++) {
        float acc = 0.0f;
        for (uint j = 0; j < n; j++) {
            float s = 0.0f;
            for (uint dd = 0; dd < D; dd++) s += (float)qb[row * D + dd] * (float)kb[j * D + dd];
            acc += exp((s * args.scale) - mx) * (float)vb[j * D + d];
        }
        ob[row * D + d] = (bfloat)(acc / sum);
    }
}

/* ------------------------------------------------------- K2 / N1 / N2 --- */
/* int8-QK family.  Q quantized per (head, BQ-row block) into a device scratch
 * slot; K quantized per (head, BK-key block) in threadgroup memory.  SMOOTH
 * subtracts the host-supplied per-head per-channel mean K first (exact for
 * softmax: it shifts every logit row by a row constant).  SMOOTH == false is
 * the N1 negative control: one global per-tensor scale for Q and for K, passed
 * through the qk_ten buffer, no smoothing.  BITS clamps the quantized values
 * (8 -> +-127, 6 -> +-31, 4 -> +-7) which is the N2 negative-control family.
 *
 * VERDICT K2: prototype, measurement task (archive_only); not a candidate.
 * VERDICT N1: negative control (per-tensor int8, no smoothing).
 * VERDICT N2: negative control (6-bit / 4-bit QK). */
struct int8_args {
    uint  n;
    uint  heads;
    float scale;
};

template <int BITS, bool SMOOTH>
kernel void attn_int8qk_impl(device bfloat *q [[buffer(0)]],
                             device bfloat *k [[buffer(1)]],
                             device bfloat *v [[buffer(2)]],
                             device bfloat *o [[buffer(3)]],
                             constant int8_args &args [[buffer(4)]],
                             device float *kmean [[buffer(5)]],
                             device int8_t *qscratch [[buffer(6)]],
                             device float *qk_ten [[buffer(7)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint3 tid3 [[thread_position_in_threadgroup]]) {
    constexpr uint BQ = 64, BK = 64, D = 128;
    constexpr float QMAX = (float)((1u << (BITS - 1)) - 1u);
    uint q0   = tg.x * BQ;
    uint head = tg.y;
    uint tid  = tid3.x;
    uint n    = args.n;
    uint nq   = (n + BQ - 1) / BQ;

    device bfloat *qb = q + (size_t)head * n * D;
    device bfloat *kb = k + (size_t)head * n * D;
    device bfloat *vb = v + (size_t)head * n * D;
    device bfloat *ob = o + (size_t)head * n * D;
    device int8_t *qs = qscratch + ((size_t)head * nq + tg.x) * BQ * D;
    device float  *km = kmean ? (kmean + (size_t)head * D) : nullptr;

    threadgroup int8_t Ks[BK * D];     /* 8 KB */
    threadgroup float  Ss[BQ * BK];    /* 16 KB: logits, then P */
    threadgroup float  m_run[BQ];
    threadgroup float  l_run[BQ];
    threadgroup float  fac[BQ];
    threadgroup float  gscale[2];      /* [0]=qscale [1]=kscale */
    threadgroup float  red[8];

    uint sgid = tid >> 5;
    uint lane = tid & 31u;
    if (tid < BQ) { m_run[tid] = -INFINITY; l_run[tid] = 0.0f; fac[tid] = 1.0f; }

    /* ---- quantize the Q tile into the device scratch slot (once) ---- */
    {
        float amax;
        if (SMOOTH) {
            float p = 0.0f;
            for (uint e = tid; e < BQ * D; e += 256) {
                uint r = e / D, c = e % D;
                if (q0 + r < n) p = max(p, fabs((float)qb[(q0 + r) * D + c]));
            }
            p = simd_max(p);
            if (lane == 0) red[sgid] = p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            amax = red[0];
            for (uint s = 1; s < 8; s++) amax = max(amax, red[s]);
        } else {
            amax = qk_ten[0];
        }
        float sc = max(amax, 1e-8f);
        if (tid == 0) gscale[0] = sc / QMAX;
        float inv = QMAX / sc;
        for (uint e = tid; e < BQ * D; e += 256) {
            uint r = e / D, c = e % D;
            float x = (q0 + r < n) ? (float)qb[(q0 + r) * D + c] : 0.0f;
            int vv = clamp((int)round(x * inv), -(int)QMAX, (int)QMAX);
            qs[r * D + c] = (int8_t)vv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Qt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        qs, dextents<int32_t, 2>((int)D, (int)BQ), array<int32_t, 2>{1, (int)D});
    auto Kt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        Ks, dextents<int32_t, 2>((int)D, (int)BK), array<int32_t, 2>{1, (int)D});
    auto Vt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        vb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Pt = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        Ss, dextents<int32_t, 2>((int)BK, (int)BQ), array<int32_t, 2>{1, (int)BK});

    constexpr auto d_qk = matmul2d_descriptor(
        BQ, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(
        BQ, D, BK, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<8>> mm_qk;
    matmul2d<d_pv, execution_simdgroups<8>> mm_pv;

    auto a_q  = Qt.slice<D, BQ>(0, 0);
    auto a_p  = Pt.slice<BK, BQ>(0, 0);
    auto b_v0 = Vt.slice<D, BK>(0, 0);
    auto o_acc = mm_pv.template get_destination_cooperative_tensor<
        decltype(a_p), decltype(b_v0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++)
        if (o_acc.is_valid_element(e)) o_acc[e] = 0.0f;

    for (uint j0 = 0; j0 < n; j0 += BK) {
        /* ---- quantize the K block ---- */
        float amax;
        if (SMOOTH) {
            float p = 0.0f;
            for (uint e = tid; e < BK * D; e += 256) {
                uint r = e / D, c = e % D;
                if (j0 + r < n) p = max(p, fabs((float)kb[(j0 + r) * D + c] - km[c]));
            }
            p = simd_max(p);
            if (lane == 0) red[sgid] = p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            amax = red[0];
            for (uint s = 1; s < 8; s++) amax = max(amax, red[s]);
        } else {
            amax = qk_ten[1];
        }
        float sc = max(amax, 1e-8f);
        if (tid == 0) gscale[1] = sc / QMAX;
        float inv = QMAX / sc;
        for (uint e = tid; e < BK * D; e += 256) {
            uint r = e / D, c = e % D;
            float x = 0.0f;
            if (j0 + r < n) x = (float)kb[(j0 + r) * D + c] - (SMOOTH ? km[c] : 0.0f);
            Ks[r * D + c] = (int8_t)clamp((int)round(x * inv), -(int)QMAX, (int)QMAX);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ---- S = Q_int . K_int^T  (int32) ---- */
        auto b_k = Kt.slice<D, BK>(0, 0);
        auto s_acc = mm_qk.template get_destination_cooperative_tensor<
            decltype(a_q), decltype(b_k), int32_t>();
        mm_qk.run(a_q, b_k, s_acc);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < s_acc.get_capacity(); e++) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            uint row = (uint)idx[1], col = (uint)idx[0];
            float lg = -INFINITY;
            if (j0 + col < n)
                lg = (float)s_acc[e] * gscale[0] * gscale[1] * args.scale;
            Ss[row * BK + col] = lg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BQ) {
            float mx = -INFINITY;
            for (uint c = 0; c < BK; c++) mx = max(mx, Ss[tid * BK + c]);
            float m_new = max(m_run[tid], mx);
            float f = exp2((m_run[tid] - m_new) * LOG2E);
            float sum = 0.0f;
            for (uint c = 0; c < BK; c++) {
                float p = exp2((Ss[tid * BK + c] - m_new) * LOG2E);
                Ss[tid * BK + c] = p;
                sum += p;
            }
            l_run[tid] = l_run[tid] * f + sum;
            m_run[tid] = m_new;
            fac[tid] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < o_acc.get_capacity(); e++) {
            if (!o_acc.is_valid_element(e)) continue;
            auto idx = o_acc.get_multidimensional_index(e);
            o_acc[e] *= fac[(uint)idx[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto b_v = Vt.slice<D, BK>(0, (int)j0);
        mm_pv.run(a_p, b_v, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++) {
        if (!o_acc.is_valid_element(e)) continue;
        auto idx = o_acc.get_multidimensional_index(e);
        uint row = (uint)idx[1], col = (uint)idx[0];
        if (q0 + row >= n) continue;
        float iv = (l_run[row] > 0.0f) ? 1.0f / l_run[row] : 0.0f;
        ob[(q0 + row) * D + col] = (bfloat)(o_acc[e] * iv);
    }
}

typedef decltype(attn_int8qk_impl<8, true>) attn_int8qk_t;
template [[host_name("attn_nax_int8qk")]]
kernel attn_int8qk_t attn_int8qk_impl<8, true>;
template [[host_name("attn_nax_int8_perscale")]]
kernel attn_int8qk_t attn_int8qk_impl<8, false>;
typedef decltype(attn_int8qk_impl<6, true>) attn_int8qk6_t;
template [[host_name("attn_nax_qkbits6")]]
kernel attn_int8qk6_t attn_int8qk_impl<6, true>;
typedef decltype(attn_int8qk_impl<4, true>) attn_int8qk4_t;
template [[host_name("attn_nax_qkbits4")]]
kernel attn_int8qk4_t attn_int8qk_impl<4, true>;

/* ------------------------------------------------ attribution variants --- */
/* VERDICT DIAGNOSTIC: K1 with the softmax phase removed.  P = the raw scaled
 * logits (no row max/sum, no online rescale, no final normalisation), so the
 * measured time isolates QK + the score round trip + PV.  Numerically
 * meaningless; used only to attribute K1's cost. */
kernel void attn_nax_bf16_nosoftmax(device bfloat *q [[buffer(0)]],
                                    device bfloat *k [[buffer(1)]],
                                    device bfloat *v [[buffer(2)]],
                                    device bfloat *o [[buffer(3)]],
                                    constant attn_args &args [[buffer(4)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    uint3 tid3 [[thread_position_in_threadgroup]]) {
    constexpr uint BQ = 64, BK = 64, D = 128;
    uint q0 = tg.x * BQ, head = tg.y, tid = tid3.x, n = args.n;
    device bfloat *qb = q + (size_t)head * n * D;
    device bfloat *kb = k + (size_t)head * n * D;
    device bfloat *vb = v + (size_t)head * n * D;
    device bfloat *ob = o + (size_t)head * n * D;
    threadgroup float Ss[BQ * BK];
    auto Qt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        qb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Kt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        kb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Vt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        vb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Pt = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        Ss, dextents<int32_t, 2>((int)BK, (int)BQ), array<int32_t, 2>{1, (int)BK});
    constexpr auto d_qk = matmul2d_descriptor(
        BQ, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(
        BQ, D, BK, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<8>> mm_qk;
    matmul2d<d_pv, execution_simdgroups<8>> mm_pv;
    auto a_q = Qt.slice<D, BQ>(0, (int)q0);
    auto a_p = Pt.slice<BK, BQ>(0, 0);
    auto b_v0 = Vt.slice<D, BK>(0, 0);
    auto o_acc = mm_pv.template get_destination_cooperative_tensor<
        decltype(a_p), decltype(b_v0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++)
        if (o_acc.is_valid_element(e)) o_acc[e] = 0.0f;
    for (uint j0 = 0; j0 < n; j0 += BK) {
        auto b_k = Kt.slice<D, BK>(0, (int)j0);
        auto s_acc = mm_qk.template get_destination_cooperative_tensor<
            decltype(a_q), decltype(b_k), float>();
        mm_qk.run(a_q, b_k, s_acc);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < s_acc.get_capacity(); e++) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            Ss[(uint)idx[1] * BK + (uint)idx[0]] = s_acc[e] * args.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto b_v = Vt.slice<D, BK>(0, (int)j0);
        mm_pv.run(a_p, b_v, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++) {
        if (!o_acc.is_valid_element(e)) continue;
        auto idx = o_acc.get_multidimensional_index(e);
        uint row = (uint)idx[1], col = (uint)idx[0];
        if (q0 + row >= n) continue;
        ob[(q0 + row) * D + col] = (bfloat)o_acc[e];
    }
}

/* VERDICT PARALLEL-SOFTMAX: same maths and precision as K1, but the row
 * max/sum is spread over all 256 threads (4 threads per row, 16 columns each)
 * with a small threadgroup exchange, instead of 64 threads walking 64 columns
 * serially twice. */
kernel void attn_nax_bf16_par(device bfloat *q [[buffer(0)]],
                              device bfloat *k [[buffer(1)]],
                              device bfloat *v [[buffer(2)]],
                              device bfloat *o [[buffer(3)]],
                              constant attn_args &args [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint3 tid3 [[thread_position_in_threadgroup]]) {
    constexpr uint BQ = 64, BK = 64, D = 128;
    uint q0 = tg.x * BQ, head = tg.y, tid = tid3.x, n = args.n;
    device bfloat *qb = q + (size_t)head * n * D;
    device bfloat *kb = k + (size_t)head * n * D;
    device bfloat *vb = v + (size_t)head * n * D;
    device bfloat *ob = o + (size_t)head * n * D;
    threadgroup float Ss[BQ * BK];
    threadgroup float m_run[BQ];
    threadgroup float l_run[BQ];
    threadgroup float fac[BQ];
    threadgroup float pex[256];        /* 4 partials per row */
    if (tid < BQ) { m_run[tid] = -INFINITY; l_run[tid] = 0.0f; fac[tid] = 1.0f; }
    auto Qt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        qb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Kt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        kb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Vt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        vb, dextents<int32_t, 2>((int)D, (int)n), array<int32_t, 2>{1, (int)D});
    auto Pt = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        Ss, dextents<int32_t, 2>((int)BK, (int)BQ), array<int32_t, 2>{1, (int)BK});
    constexpr auto d_qk = matmul2d_descriptor(
        BQ, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(
        BQ, D, BK, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<8>> mm_qk;
    matmul2d<d_pv, execution_simdgroups<8>> mm_pv;
    auto a_q = Qt.slice<D, BQ>(0, (int)q0);
    auto a_p = Pt.slice<BK, BQ>(0, 0);
    auto b_v0 = Vt.slice<D, BK>(0, 0);
    auto o_acc = mm_pv.template get_destination_cooperative_tensor<
        decltype(a_p), decltype(b_v0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++)
        if (o_acc.is_valid_element(e)) o_acc[e] = 0.0f;
    uint row = tid >> 2, quart = tid & 3u, c0 = quart * 16u;
    for (uint j0 = 0; j0 < n; j0 += BK) {
        auto b_k = Kt.slice<D, BK>(0, (int)j0);
        auto s_acc = mm_qk.template get_destination_cooperative_tensor<
            decltype(a_q), decltype(b_k), float>();
        mm_qk.run(a_q, b_k, s_acc);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < s_acc.get_capacity(); e++) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            uint rr = (uint)idx[1], cc = (uint)idx[0];
            float lg = (j0 + cc < n) ? s_acc[e] * args.scale : -INFINITY;
            Ss[rr * BK + cc] = lg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float mx = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; i++) mx = max(mx, Ss[row * BK + c0 + i]);
            pex[tid] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rmax = max(max(pex[row*4+0], pex[row*4+1]), max(pex[row*4+2], pex[row*4+3]));
            float m_new = max(m_run[row], rmax);
            float f = exp2((m_run[row] - m_new) * LOG2E);
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; i++) {
                float p = exp2((Ss[row * BK + c0 + i] - m_new) * LOG2E);
                Ss[row * BK + c0 + i] = p;
                s += p;
            }
            pex[tid] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rsum = pex[row*4+0] + pex[row*4+1] + pex[row*4+2] + pex[row*4+3];
            l_run[row] = l_run[row] * f + rsum;
            m_run[row] = m_new;
            fac[row] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < o_acc.get_capacity(); e++) {
            if (!o_acc.is_valid_element(e)) continue;
            auto idx = o_acc.get_multidimensional_index(e);
            o_acc[e] *= fac[(uint)idx[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto b_v = Vt.slice<D, BK>(0, (int)j0);
        mm_pv.run(a_p, b_v, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); e++) {
        if (!o_acc.is_valid_element(e)) continue;
        auto idx = o_acc.get_multidimensional_index(e);
        uint rr = (uint)idx[1], cc = (uint)idx[0];
        if (q0 + rr >= n) continue;
        float iv = (l_run[rr] > 0.0f) ? 1.0f / l_run[rr] : 0.0f;
        ob[(q0 + rr) * D + cc] = (bfloat)(o_acc[e] * iv);
    }
}

/* ------------------------------------------------------------------ K3 --- */
/* VERDICT K3: int8 QK (as K2: per-block Q scale, per-block K scale after K
 * smoothing) plus an int8 P.V: P quantised per row-block after the max
 * subtraction (P in [0,1], scale 1/127), V quantised per 64-key block (the
 * task admits "per (head, channel) or per block").  Both products run on the
 * tensor units with int32 accumulation; the O accumulator stays FP32 and is
 * rescaled by the online-softmax factor before each block's P.V is added.
 * The K tile's threadgroup buffer is reused for the quantised V tile after the
 * QK matmul has consumed it. */
kernel void attn_nax_int8qk_pv(device bfloat *q [[buffer(0)]],
                               device bfloat *k [[buffer(1)]],
                               device bfloat *v [[buffer(2)]],
                               device bfloat *o [[buffer(3)]],
                               constant int8_args &args [[buffer(4)]],
                               device float *kmean [[buffer(5)]],
                               device int8_t *qscratch [[buffer(6)]],
                               device float *qk_ten [[buffer(7)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint3 tid3 [[thread_position_in_threadgroup]]) {
    constexpr uint BQ = 64, BK = 64, D = 128;
    constexpr float QMAX = 127.0f;
    uint q0 = tg.x * BQ, head = tg.y, tid = tid3.x, n = args.n;
    uint nq = (n + BQ - 1) / BQ;
    device bfloat *qb = q + (size_t)head * n * D;
    device bfloat *kb = k + (size_t)head * n * D;
    device bfloat *vb = v + (size_t)head * n * D;
    device bfloat *ob = o + (size_t)head * n * D;
    device int8_t *qs = qscratch + ((size_t)head * nq + tg.x) * BQ * D;
    device float  *km = kmean + (size_t)head * D;

    threadgroup int8_t Ks[BK * D];      /* 8 KB: quantised K, then quantised V */
    threadgroup float  Ss[BQ * BK];     /* 16 KB: logits, then P */
    threadgroup int8_t Ps8[BQ * BK];    /* 4 KB: quantised P */
    threadgroup float  m_run[BQ], l_run[BQ], fac[BQ];
    threadgroup float  gscale[2];
    threadgroup float  red[8];
    uint sgid = tid >> 5, lane = tid & 31u;
    if (tid < BQ) { m_run[tid] = -INFINITY; l_run[tid] = 0.0f; fac[tid] = 1.0f; }

    /* quantise the Q tile once into the device scratch slot */
    {
        float p = 0.0f;
        for (uint e = tid; e < BQ * D; e += 256) {
            uint r = e / D, c = e % D;
            if (q0 + r < n) p = max(p, fabs((float)qb[(q0 + r) * D + c]));
        }
        p = simd_max(p);
        if (lane == 0) red[sgid] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float amax = red[0];
        for (uint s = 1; s < 8; s++) amax = max(amax, red[s]);
        float sc = max(amax, 1e-8f);
        if (tid == 0) gscale[0] = sc / QMAX;
        float inv = QMAX / sc;
        for (uint e = tid; e < BQ * D; e += 256) {
            uint r = e / D, c = e % D;
            float x = (q0 + r < n) ? (float)qb[(q0 + r) * D + c] : 0.0f;
            qs[r * D + c] = (int8_t)clamp((int)round(x * inv), -127, 127);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Qt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        qs, dextents<int32_t, 2>((int)D, (int)BQ), array<int32_t, 2>{1, (int)D});
    auto Kt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        Ks, dextents<int32_t, 2>((int)D, (int)BK), array<int32_t, 2>{1, (int)D});
    auto Vt8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        Ks, dextents<int32_t, 2>((int)D, (int)BK), array<int32_t, 2>{1, (int)D});
    auto Pt8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        Ps8, dextents<int32_t, 2>((int)BK, (int)BQ), array<int32_t, 2>{1, (int)BK});

    constexpr auto d_qk = matmul2d_descriptor(
        BQ, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(
        BQ, D, BK, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<d_qk, execution_simdgroups<8>> mm_qk;
    matmul2d<d_pv, execution_simdgroups<8>> mm_pv;

    auto a_q = Qt.slice<D, BQ>(0, 0);
    auto a_p = Pt8.slice<BK, BQ>(0, 0);
    auto b_v0 = Vt8.slice<D, BK>(0, 0);
    /* FP32 online accumulator: an O tile shaped [BQ, D], built from an int32
     * cooperative tensor so it reuses mm_pv's destination mapping. */
    auto o_acc = mm_pv.template get_destination_cooperative_tensor<
        decltype(a_p), decltype(b_v0), int32_t>();
    auto o_f = mm_pv.template get_destination_cooperative_tensor<
        decltype(a_p), decltype(b_v0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_f.get_capacity(); e++) {
        if (!o_acc.is_valid_element(e)) continue;
        o_acc[e] = 0;
        o_f[e] = 0.0f;
    }

    for (uint j0 = 0; j0 < n; j0 += BK) {
        /* ---- quantise K ---- */
        float p = 0.0f;
        for (uint e = tid; e < BK * D; e += 256) {
            uint r = e / D, c = e % D;
            if (j0 + r < n) p = max(p, fabs((float)kb[(j0 + r) * D + c] - km[c]));
        }
        p = simd_max(p);
        if (lane == 0) red[sgid] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kamax = red[0];
        for (uint s = 1; s < 8; s++) kamax = max(kamax, red[s]);
        float ksc = max(kamax, 1e-8f);
        if (tid == 0) gscale[1] = ksc / QMAX;
        float kinv = QMAX / ksc;
        for (uint e = tid; e < BK * D; e += 256) {
            uint r = e / D, c = e % D;
            float x = (j0 + r < n) ? ((float)kb[(j0 + r) * D + c] - km[c]) : 0.0f;
            Ks[r * D + c] = (int8_t)clamp((int)round(x * kinv), -127, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ---- S = Q_int . K_int^T ---- */
        auto b_k = Kt.slice<D, BK>(0, 0);
        auto s_acc = mm_qk.template get_destination_cooperative_tensor<
            decltype(a_q), decltype(b_k), int32_t>();
        mm_qk.run(a_q, b_k, s_acc);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < s_acc.get_capacity(); e++) {
            if (!s_acc.is_valid_element(e)) continue;
            auto idx = s_acc.get_multidimensional_index(e);
            uint row = (uint)idx[1], col = (uint)idx[0];
            Ss[row * BK + col] = (j0 + col < n)
                ? (float)s_acc[e] * gscale[0] * gscale[1] * args.scale
                : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BQ) {
            float mx = -INFINITY;
            for (uint c = 0; c < BK; c++) mx = max(mx, Ss[tid * BK + c]);
            float m_new = max(m_run[tid], mx);
            float f = exp2((m_run[tid] - m_new) * LOG2E);
            float sum = 0.0f;
            for (uint c = 0; c < BK; c++) {
                float pp = exp2((Ss[tid * BK + c] - m_new) * LOG2E);
                Ss[tid * BK + c] = pp;
                sum += pp;
            }
            l_run[tid] = l_run[tid] * f + sum;
            m_run[tid] = m_new;
            fac[tid] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ---- quantise P (rows) and V (this key block) ---- */
        float vamax = 0.0f;
        for (uint e = tid; e < BK * D; e += 256) {
            uint r = e / D, c = e % D;
            if (j0 + r < n) vamax = max(vamax, fabs((float)vb[(j0 + r) * D + c]));
        }
        vamax = simd_max(vamax);
        if (lane == 0) red[sgid] = vamax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = red[0];
        for (uint s = 1; s < 8; s++) sc = max(sc, red[s]);
        float vinc = 127.0f / max(sc, 1e-8f);
        for (uint e = tid; e < BK * D; e += 256) {
            uint r = e / D, c = e % D;
            float x = (j0 + r < n) ? (float)vb[(j0 + r) * D + c] : 0.0f;
            Ks[r * D + c] = (int8_t)clamp((int)round(x * vinc), -127, 127);
        }
        for (uint e = tid; e < BQ * BK; e += 256) {
            Ps8[e] = (int8_t)clamp((int)round(Ss[e] * 127.0f), 0, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ---- O = O * fac + (P_int . V_int) * pscale * vscale ---- */
        float deq = (1.0f / 127.0f) * (max(sc, 1e-8f) / 127.0f);
        auto b_v = Vt8.slice<D, BK>(0, 0);
        auto pv = mm_pv.template get_destination_cooperative_tensor<
            decltype(a_p), decltype(b_v), int32_t>();
        mm_pv.run(a_p, b_v, pv);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < pv.get_capacity(); e++) {
            if (!pv.is_valid_element(e)) continue;
            auto idx = pv.get_multidimensional_index(e);
            o_f[e] = o_f[e] * fac[(uint)idx[1]] + (float)pv[e] * deq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_f.get_capacity(); e++) {
        if (!o_f.is_valid_element(e)) continue;
        auto idx = o_f.get_multidimensional_index(e);
        uint row = (uint)idx[1], col = (uint)idx[0];
        if (q0 + row >= n) continue;
        float iv = (l_run[row] > 0.0f) ? 1.0f / l_run[row] : 0.0f;
        ob[(q0 + row) * D + col] = (bfloat)(o_f[e] * iv);
    }
}

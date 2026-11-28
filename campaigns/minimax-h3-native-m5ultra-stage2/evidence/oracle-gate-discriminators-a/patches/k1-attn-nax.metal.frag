
/* ---------------------------------------------------------------------------
 * oracle-gate-discriminators-a diagnostic: K1 attn_nax_bf16, copied verbatim
 * from evidence/attn-kernel-substrate-a/kernels/attn_nax.metal (K1, lines
 * 31-149) so that H3_DIAG_ATTN_MODE=k1 runs the substrate's faithful BF16
 * flash attention inside the engine at the DiT SDPA call site.  Archive-only
 * diagnostic; restored with the rest of vendor/h3c before handoff.
 * ------------------------------------------------------------------------- */
#ifndef H3_DIAG_LOG2E
#define H3_DIAG_LOG2E 1.4426950408889634f
#endif

struct h3_diag_attn_args {
    uint  n;
    uint  heads;
    float scale;
};

kernel void attn_nax_bf16(device bfloat *q [[buffer(0)]],
                          device bfloat *k [[buffer(1)]],
                          device bfloat *v [[buffer(2)]],
                          device bfloat *o [[buffer(3)]],
                          constant h3_diag_attn_args &args [[buffer(4)]],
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

    threadgroup float Ss[BQ * BK];
    threadgroup float m_run[BQ];
    threadgroup float l_run[BQ];
    threadgroup float fac[BQ];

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
            float f = exp2((m_run[tid] - m_new) * H3_DIAG_LOG2E);
            float sum = 0.0f;
            for (uint c = 0; c < BK; c++) {
                float p = exp2((Ss[tid * BK + c] - m_new) * H3_DIAG_LOG2E);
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

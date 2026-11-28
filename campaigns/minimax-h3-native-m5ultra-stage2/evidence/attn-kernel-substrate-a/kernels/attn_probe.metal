/* attn_probe.metal — device probes for the M4 harness.
 *
 *   bw_read_bf16 : streaming read bandwidth (this box's DRAM ceiling).
 *   mm2d_probe   : pure matmul2d GEMM from DEVICE operands at a chosen tile
 *                  aspect, to establish the tensor-unit throughput at a given
 *                  arithmetic intensity when operands come straight from
 *                  memory (the same operand path K1/K2 use).
 */
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

kernel void bw_read_bf16(device const bfloat *src [[buffer(0)]],
                         device float *dst [[buffer(1)]],
                         constant uint &count [[buffer(2)]],
                         uint3 gid3 [[thread_position_in_grid]],
                         uint3 lid3 [[thread_position_in_threadgroup]]) {
    uint gid = gid3.x;
    uint i = gid * 8u;
    if (i >= count) return;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 8u; k++) acc += (float)src[i + k];
    if (acc == 12345.678f) dst[lid3.x] = acc;   /* never true: prevents DCE */
}

/* C[M,N] += A^T B over a K loop; A is [K,M] (reduction-first), B is [N,K]
 * (transpose_right=true), same convention as attention's QK^T.  TILE 64. */
kernel void mm2d_probe(device bfloat *A [[buffer(0)]],
                       device bfloat *B [[buffer(1)]],
                       device float *C [[buffer(2)]],
                       constant uint4 &dims [[buffer(3)]],   /* M, N, K, unused */
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 tid3 [[thread_position_in_threadgroup]]) {
    constexpr uint TILE = 64;
    uint M = dims.x, N = dims.y, K = dims.z;
    uint m0 = tg.x * TILE, n0 = tg.y * TILE;
    auto At = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>((int)K, (int)M), array<int32_t, 2>{1, (int)K});
    auto Bt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        B, dextents<int32_t, 2>((int)K, (int)N), array<int32_t, 2>{1, (int)K});
    constexpr auto desc = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto a = At.slice<TILE, TILE>(0, (int)m0);
    auto b = Bt.slice<TILE, TILE>(0, (int)n0);
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    for (uint k = 0; k < K; k += TILE) {
        auto ak = At.slice<TILE, TILE>((int)k, (int)m0);
        auto bk = Bt.slice<TILE, TILE>((int)k, (int)n0);
        mm.run(ak, bk, acc);
    }
    if (tid3.x == 0 && tg.x == 0 && tg.y == 0) {
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < acc.get_capacity(); e++)
            if (acc.is_valid_element(e)) {
                auto idx = acc.get_multidimensional_index(e);
                C[(uint)idx[1] * N + (uint)idx[0]] = acc[e];
            }
    }
}

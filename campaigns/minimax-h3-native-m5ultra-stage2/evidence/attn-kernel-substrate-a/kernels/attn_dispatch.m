/* attn_dispatch.m — host side of the NAX attention kernels, with the exact
 * signature and tensor conventions of h3_gpu_sdpa_bf16_head_major_output
 * (h3_gpu.h:510 / h3_gpu.m:1673), ready to paste into h3_gpu.m.
 *
 * It uses only Metal/MPP APIs that h3_gpu.m already uses: one compute pipeline
 * built from the engine's existing library, a 2-D threadgroup dispatch, and
 * buffer bindings.  No dlopen, no ObjC reflection, no token pasting; no
 * process is created and nothing is loaded dynamically.
 *
 * Contract (identical to h3_gpu_sdpa_bf16_head_major_output):
 *   - inputs and output are BF16, batch 1, head-major [1, heads, rows, 128];
 *   - scale = 1/sqrt(head_dim); no mask;
 *   - the output dtype and layout are the incumbent's (head-major BF16).
 *
 * The `attn_nax_bf16` entry point (K1) and the int8-QK family are declared in
 * attn_nax.metal.  K2 additionally needs two host-side buffers, `kmean`
 * (per-head per-channel mean K, for the K-smoothing) and `qscratch` (the
 * per-(head, query-block) int8 Q tile), which the paste-in caller owns.
 *
 * NOTE (measurement task): no kernel from this task ships.  K1 measured 0.30x
 * the incumbent's throughput and the int8 family 0.10-0.19x, so this file is
 * an integration-ready artifact for a future task, not a candidate.
 */
#include "h3_gpu.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Arguments must match `struct attn_args` in kernels/attn_nax.metal. */
typedef struct {
    uint32_t n;
    uint32_t heads;
    float    scale;
} attn_nax_args;

typedef struct {
    uint32_t n;
    uint32_t heads;
    float    scale;
} attn_nax_int8_args;

enum { ATTN_NAX_BQ = 64, ATTN_NAX_BK = 64, ATTN_NAX_D = 128 };

/* Value returned by the kernel name lookup; `h3_gpu.m` already owns the
 * library, so the paste-in caller passes it in rather than compiling here. */
extern void *h3_gpu_attn_nax_pipeline(h3_gpu *gpu, const char *name);

/* K1 — BF16 NAX flash attention, head-major in and out. */
static int attn_nax_bf16_dispatch(h3_gpu *gpu, h3_gpu_tensor *output,
                                  const h3_gpu_tensor *query,
                                  const h3_gpu_tensor *key,
                                  const h3_gpu_tensor *value,
                                  uint32_t sequence, uint32_t heads,
                                  uint32_t head_dim, float scale) {
    if (head_dim != ATTN_NAX_D) return 0;   /* kernel is specialised to D=128 */
    size_t count = (size_t)sequence * heads * head_dim;
    if (!h3_gpu_require_command(gpu) ||
        !h3_gpu_require_elements(gpu, query, count, @"NAX SDPA query") ||
        !h3_gpu_require_elements(gpu, key, count, @"NAX SDPA key") ||
        !h3_gpu_require_elements(gpu, value, count, @"NAX SDPA value") ||
        !h3_gpu_require_elements(gpu, output, count, @"NAX SDPA output")) return 0;
    attn_nax_args args;
    args.n = sequence;
    args.heads = heads;
    args.scale = scale;
    /* grid = (ceil(rows / BQ), heads); one threadgroup of 256 threads, which
     * is the execution_simdgroups<8> scope the kernel's matmul2d ops declare. */
    return h3_gpu_dispatch_2d(gpu, @"attn_nax_bf16",
        (sequence + ATTN_NAX_BQ - 1) / ATTN_NAX_BQ, heads,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(query).buffer  offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(key).buffer    offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(value).buffer  offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

/* K2 — the same attention with an int8 QK^T.  `kmean` is [heads, head_dim]
 * BF16-equivalent FP32 per-head channel means of K; `qscratch` is
 * [heads * ceil(rows/BQ), BQ, head_dim] int8.  Both are caller-owned. */
static int attn_nax_int8qk_dispatch(h3_gpu *gpu, h3_gpu_tensor *output,
                                    const h3_gpu_tensor *query,
                                    const h3_gpu_tensor *key,
                                    const h3_gpu_tensor *value,
                                    const h3_gpu_tensor *kmean,
                                    h3_gpu_tensor *qscratch,
                                    const h3_gpu_tensor *qk_tensor_scales,
                                    uint32_t sequence, uint32_t heads,
                                    uint32_t head_dim, float scale) {
    if (head_dim != ATTN_NAX_D) return 0;
    size_t count = (size_t)sequence * heads * head_dim;
    if (!h3_gpu_require_command(gpu) ||
        !h3_gpu_require_elements(gpu, query, count, @"NAX int8 SDPA query") ||
        !h3_gpu_require_elements(gpu, key, count, @"NAX int8 SDPA key") ||
        !h3_gpu_require_elements(gpu, value, count, @"NAX int8 SDPA value") ||
        !h3_gpu_require_elements(gpu, output, count, @"NAX int8 SDPA output")) return 0;
    attn_nax_int8_args args;
    args.n = sequence;
    args.heads = heads;
    args.scale = scale;
    return h3_gpu_dispatch_2d(gpu, @"attn_nax_int8qk",
        (sequence + ATTN_NAX_BQ - 1) / ATTN_NAX_BQ, heads,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(query).buffer    offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(key).buffer      offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(value).buffer    offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer   offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
            [encoder setBuffer:TENSOR(kmean).buffer    offset:0 atIndex:5];
            [encoder setBuffer:TENSOR(qscratch).buffer offset:0 atIndex:6];
            [encoder setBuffer:TENSOR(qk_tensor_scales).buffer offset:0 atIndex:7];
        });
}

---
id: metal-mpp-cooperative-operand-contract
op: gemm.projection
technique: kernel-substitution
bottleneck: API-and-lifetime-compatibility
hardware: Apple M4, installed Metal SDK, MLX 0.32.3
regime: Qwen Image projection and staged cooperative operands
verdict: CONDITIONAL
effect: fc20 and fc21 implementation faults preceded fc22 complete exact-RGB wide image at450.927859s; unpaired observation, no accepted gain
evidence: campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/fc22/ROOT-REVIEW.json
source: campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/fc20, fc21, fc22; s03/hmz/r28-input-response
date: 2026-10-12
preconditions: Exact installed SDK pinned, operand types and execution scope checked, collective completion and scratch lifetime established before reuse
failure-modes: Unsupported const operand, guessed get_mask API, transferring GEMM scope to cooperative input reductions, treating declarations as a scratch-reuse contract
code: enginetailor/models/clef_flash/m4a012.py:_g20_linear,_single_linear,create_linear,_MPP_HEADER,_MPP_BODY,_MPP_SOURCE,_MPP_HI_SOURCE; enginetailor/models/qwen_image21/engine.py:create,create_model,_swiglu,_boundaries
---

MPP portability depends on the installed API's operand types, execution scope
and lifetime contract. The fc20 const-bfloat implementation failed compilation;
fc21 repaired that fault but failed on the unavailable `get_mask` API. fc22 used
`is_valid_element` and completed with exact decoded RGB. These were implementation
faults, not evidence that MPP cannot help. Their abort durations are not image
latencies. The successful image alone does not establish a speed benefit.

For staged operands, inspect the actual overload validators and selected
implementation route. The s03 R28 SDK audit found device-bfloat/threadgroup-bfloat
routes with FP32 cooperative destinations, but their implementation bodies were
external declarations. Builtin tensor constructor/stride representation and
collective operand-consumption/completion guarantees remained unavailable.
Comments allowing independent thread entry and exit do not prove that shared
scratch can be overwritten after a caller returns. That exact staged design was
parked without a compiler or model trial.

Bind SDK hashes and geometry, verify supported APIs, and establish completion
before scratch reuse. If a deciding contract is missing, request that precise
input or park the design. A successful multi-SIMD GEMM does not establish the
execution scope allowed by cooperative input or reduction APIs in attention.

[Bounded installed-SDK audit and unresolved contracts](../campaigns/qwen-image21-m4-ralph-15h-20261012-s03/hmz/r28-input-response/ROOT-RESPONSE.md).

**catalog: clef-m4-mpp-projection-gemm.** The MPP projection GEMM is bound by the installed Metal 4 operand contract: metal_tensor descriptors, 64x64x64 tiles with 4 SIMD groups, and a cooperative accumulator store into correctly aligned threadgroup FP32 scratch; FP16 inputs/weights with BF16 outputs, and the installed SDK's operand APIs and barriers are part of the ABI. It is M4-only in the current frontier: do not compile it merely because the source is visible, and require an explicitly qualified alternative on M1 Pro or another SDK.

**catalog: image-c011-complete-image-block.** The complete image path is a Python composition of custom MSL kernels and native MLX SDPA over 32 QwenImage2.1 blocks (affine Q4/group64 seven projections, BF16 activations, 32x128 heads), accepting text K/V, mod1/mod2 and FP32 RoPE arrays -- explicitly not one whole-step mx.compile function. Research C011, one 512x512 observation; gate.py not qualified, no standalone gain inferred.

**catalog: image-c011-mpp-swiglu.** The C011 SwiGLU is a Metal4 MPP 64x64x64 kernel over BF16 [1,T,K] and decoded packed gate/proj weights, T in 64..4096 and a multiple of 64, with the SwiGLU arithmetic and rounding part of the epilogue contract. Research C011 on 32 image blocks with one 512x512 observation; gate.py did not qualify it, so it is an implementation pointer, not a measured gain.

**catalog: image-fc25-wide-mpp-projection.** fc25 supplies a working shape-gated MPP GEMM selection: only BF16 `x` of shape (1, 2304, K) with `(N,K)` in {(4096,4096), (12288,4096), (4096,12288)} selects a `metal::tensor_ops::matmul2d` 128x64 tile with 8 SIMD groups, FP32 accumulator and BF16 store; every other shape, including the 512x512 path, uses native `x @ weight.T`. The kernel uses only unqualified element types, `is_valid_element` for cooperative-tensor bounds, and `run()` with read-only device sources. Do not transfer this selection to the later fc27 small-image extension. The archived wide measurement was a 6.339% paired reduction (two pairs, p >= 0.25, exact RGB) and is composition-level, not an isolated MPP gain.

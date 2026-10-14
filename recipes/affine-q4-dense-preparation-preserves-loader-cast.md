---
id: affine-q4-dense-preparation-preserves-loader-cast
op: gemm.projection
technique: precision-alignment
bottleneck: numerics-acceptance
hardware: Apple M4 16GiB, MLX 0.32.3, mflux f0bf9cf
regime: resident Qwen Image block0, BF16 activations, T1024/2304 and text128/512
verdict: CONDITIONAL
effect: fc03 old-protocol layer reductions 7.11%-8.84%, eight output/live-input checks zero error; no isolated preparation effect
evidence: docs/research/qwen-image-bf16-layer-m4-20261013/SUMMARY.md; original reports and receipts in the Mini's local run archive; operator observations only, no E2E admission
source: Mini local task commit 5c6e76ab9d5463162c51ab8262c5e895e2527417
date: 2026-10-13
preconditions: contract permits resident dense BF16 weights rather than compressed Q4 execution, preparation reproduces the tile loader's FP32 affine decode before BF16 narrowing, BF16 split/cast/consumer boundaries unchanged, weights prepared once outside the timed call
failure-modes: decoding directly in BF16 changes rounding against the loader, calling resident dense weights Q4 execution, attributing the fc03 gain to preparation without an ablation, per-call decode workloads such as Clef's dense MLP where setup is inside the timed call
---

When replacing affine Q4 matmul with privately prepared BF16 weights, reproduce the tile loader's affine arithmetic and narrowing. The observed candidate widened scales and affine biases to FP32, decoded there, and then cast the resulting weight to BF16. A Q4 checkpoint alone does not mean Q4 execution: this candidate retains complete dense projection weights.

fc03 combines that preparation with compiled modulation, gated residual and SwiGLU glue, retaining native QK/RoPE and SDPA. Its full block passed the historical four-cell protocol with zero observed output error, but no ablation identifies preparation alone as the speed mechanism. fc05 adds gate/up packing; fc06 adds QKV packing. Preserve the BF16 split/cast/consumer boundaries before changing the selected GEMM.

This does not transfer to a contract requiring compressed Q4 execution. For Clef's per-call dense MLP, setup exclusion also differs: its decode is inside the call. Evaluate its actual complete layer and account for transformed-weight lifetime. See archived fc03/fc05/fc06 sources, results and root reviews.

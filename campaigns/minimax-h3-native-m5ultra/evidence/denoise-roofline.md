# Denoise against the M5 Ultra Neural Accelerator roofline (manager, 2026-11-27; from the weight census, sequence lengths and judge wall times)

**DiT per block** (from the safetensors shapes, `evidence/dit-weight-census.md`):

| dimension | value |
|---|---:|
| HIDDEN | 5376 |
| INNER | 7168 |
| FFN | 14336 |
| GEMM parameters per block (qkv 115.6 M, out 38.5 M, fc1 154.1 M, fc2 77.1 M) | 385.3 M |
| FLOPs per token per block (2 × 385.3 M) | 0.771 GFLOP |

All four GEMMs run W8A8 int8 on the default M5 path:
- weights are int8-prepared;
- activations are quantized per row (`h3_gpu_quantize_bf16_int8_rows`) when the sequence is ≥ 128.

Attention runs in BF16 (NAX `qkv-attn` mode). It costs 4 × seq² × INNER FLOPs per block.

Peaks (OBJECTIVE): 236 TOPS int8, 125 TF BF16.

| cell | sequence | GEMM PFLOP (20 steps × 50 blocks) | attention PFLOP | floor s | measured denoise s (baseline arm, trial 14) | share of mixed roofline |
|---|---:|---:|---:|---:|---:|---:|
| s1-establish | 3382 | 2.607 | 0.328 | 11.05 + 2.62 = 13.67 | 15.95 | 86% |
| s2-conflict | 4358 | 3.360 | 0.545 | 14.24 + 4.36 = 18.60 | 21.51 | 86% |

**Reading.**
- Denoise runs at about **86% of the mixed int8/BF16 Neural Accelerator roofline**.
- The remaining ≤ 14% of denoise (≤ about 9% of the suite) is kernel efficiency: tiling, K-chunking and glue.
- Under Layer E only, a GEMM or attention kernel may change only if every output keeps its accumulation order. For
  NAX tensor-op matmuls that order is fixed by the hardware op and by the K-chunking, so re-tiling changes bytes.
- The scheduling levers are already at their floor: one command buffer per step, and host encode ≤ 0.05 s per run.
- The admissible remainder is exact glue fusion: norm, AdaLN, gating, RoPE, activation quantization. Upstream already
  ships exact fused variants of most of these (`h3_gate_adaln_bf16_exact_simd`, `h3_qkv_rope_bf16_coop`, fused int8
  MLP input).
- Unknown: the glue share. A kernel census would price it.
- Reopen trigger for non-exact kernels: a calibrated Layer T (`layer-t-gate`).

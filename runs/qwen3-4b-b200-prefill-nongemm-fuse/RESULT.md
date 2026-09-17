# RESULT: qwen3-4b-b200-prefill-nongemm-fuse

## Verdict

**STOP / no accepted WIN.** The best candidate is correct and improves the fp8
B16x512 target, but the final current-tree median is **41.44 ms**, above the
TASK.md best-of acceptance threshold of **<=41.0 ms**. The fair bf16 target also
misses: **55.27 ms** vs required **<=51.0 ms**.

The useful fp8 candidates are kept opt-in for future re-score:

- `ANE_BP_FUSED_SWIGLU_QUANT=1`: fused Triton SwiGLU + rowwise fp8 activation
  quant before the MLP down projection.
- `ANE_BP_FP8_KV=1`: run k/v projections in fp8 using the already-quantized
  attention input shared by q/k/v.

They are not default-on because they did not clear the formal latency bar.

## Environment

- Env: `conda activate sglang`
- Model: `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- GPU: NVIDIA B200, `sm_100`, 178 GiB
- Torch: `2.11.0+cu130`
- Lock discipline: benchmark/gate commands run under `flock /tmp/ane-b200-gpu-0.lock`

## Recipes consulted

- `projection-weight-fusion`: HELD. Split-QKV remains best for batched prefill
  because q/k norms need contiguous inputs; fused-qkv fp8 regressed to 44.17 ms.
- `qk-norm-rope-fusion-under-graph`: HELD as a reject for prefill; prior SGL
  fused qk-norm+RoPE precision issue still applies, so not retried blindly.
- `kv-write-fusion-combined-buffer`: DID NOT TRANSFER. Prefill KV copy is not the
  primary residual; the prior overlap probe and this profile showed copy/elementwise
  is small relative to GEMM/activation/norm/attention.
- `sdpa-layout-dispatch`: HELD. Current path already uses cudnn flash SDPA via
  `is_causal=True, enable_gqa=True`; FlashInfer ragged was a known loser.

## Baseline and profile

Fresh bf16 current-tree baseline:

| config | B | T | median ms | guardrail |
|---|---:|---:|---:|---|
| bf16 default | 1 | 128 | 3.461 | B=1 short OK |
| bf16 default | 1 | 512 | 4.891 | B=1 short OK |
| bf16 default | 16 | 128 | 13.657 | no >3% regression observed |
| bf16 default | 16 | 512 | 55.273 | FAIL vs <=51.0 |

Initial fp8 profile at B16x512 showed the non-GEMM residual after fp8 GEMMs:

- `flashinfer::activation::act_and_mul_kernel`: about 4.1 ms
- fp8 activation quant kernels: about 4.0 ms total before fusion
- RoPE: about 2.7-2.9 ms
- SDPA: about 2.7-2.9 ms
- RMSNorm/add-RMSNorm: about 4.0 ms total

## Candidates

### 1. Fused SwiGLU + rowwise fp8 quant

Mechanism: replace `flashinfer.silu_and_mul(gate_up)` followed by
`sgl_per_token_quant_fp8(h)` with one Triton kernel that computes
`silu(gate) * up`, row amax, e4m3 cast, and row scale. The down projection then
uses `mm_prequant` directly.

Microprobe at the exact B16x512 layer activation shape `(8192, 19456)`:

| path | median ms |
|---|---:|
| FlashInfer SwiGLU + SGL fp8 quant | 0.177 |
| Triton fused SwiGLU+quant, 4 warps | 0.097 |

E2E fp8 B16x512 improved from **45.93 ms** to about **42.61 ms** with this
candidate alone, but still missed <=41.0.

### 2. fp8 k/v projection using shared q/k/v activation quant

Mechanism: q already quantizes the attention input `x` once. Under
`ANE_BP_FP8_KV=1`, k and v reuse the same `(xq, xs)` and run fp8 projections too,
instead of bf16 k/v GEMMs. This adds no extra activation quant kernel.

Combined with candidate 1:

| config | B | T | median ms |
|---|---:|---:|---:|
| fp8 baseline | 16 | 128 | 12.261 |
| fp8 baseline | 16 | 512 | 45.930 |
| fp8 + fused SwiGLU quant + fp8 k/v | 16 | 128 | 11.340 |
| fp8 + fused SwiGLU quant + fp8 k/v | 16 | 512 | 41.441 |

This is a real improvement, but the task threshold is <=41.0, so it is **not
accepted**.

### 3. fp8 fused-qkv projection

Mechanism: quantize and run one fp8 qkv projection instead of split q/k/v fp8
projection. Result: **REJECTED**. B16x512 regressed to **44.17 ms** because the
strided q/k slices reintroduced the q/k norm layout penalty that the prior
split-QKV recipe removed.

### 4. KV side-stream overlap / activation backend swaps

Rejected again:

- `ANE_BP_KV_OVERLAP=1`: B16x512 measured **55.84 ms** bf16, no reliable gain.
- SGL `silu_and_mul`: about 0.213 ms per layer activation vs FlashInfer 0.114 ms
  in the isolated shape probe, so not wired.

## Gates

Default bf16 gate:

```text
python -m omoe.gate 128
GATE PASS
top-1 agreement 127/128 = 99.2% (bar 98%)
Paris PASS, batched decode PASS, prefix cache PASS
graph decode 2.73 ms/tok median of 5
```

Best fp8 opt-in candidate gate:

```text
ANE_PREFILL_GEMM=fp8 ANE_BP_FUSED_SWIGLU_QUANT=1 ANE_BP_FP8_KV=1 python -m omoe.gate 128
GATE PASS
top-1 agreement 126/128 = 98.4% (bar 98%)
Paris PASS, batched decode PASS, prefix cache PASS
graph decode 2.72 ms/tok median of 5
```

Smoke before and after edits:

```text
python -m omoe.smoke
SMOKE PASS
```

## Final status vs TASK.md

| Requirement | Result |
|---|---|
| A. bf16 B16x512 <=51.0 ms | FAIL: 55.273 ms |
| A guardrails B16x128/B=1 short | PASS/no regression observed |
| B. fp8 B16x512 <=41.0 ms | FAIL: best 41.441 ms |
| B guardrail B16x128 fp8 >3% regression | PASS: 12.261 -> 11.340 ms |
| `python -m omoe.gate 128` | PASS |
| fp8 gate if shipping fp8 interaction | PASS |

## Cost

- Wall time: one extended worker session.
- Candidates tried: 5 families (fused SwiGLU+quant, fp8 k/v, fp8 fused-qkv,
  KV overlap, activation backend swap).
- Gate runs: 2 final gates (bf16 default, fp8 opt-in), plus smoke runs.

## Files changed

- `omoe/backends/fp8_gemm.py`: added opt-in Triton fused SwiGLU+fp8 quant helper.
- `omoe/model.py`: added env-gated fp8 batched-prefill candidates:
  `ANE_BP_FUSED_SWIGLU_QUANT`, `ANE_BP_FP8_KV`, and rejected
  `ANE_BP_FP8_QKV_FUSED`.
- `scratch/fused_swiglu_quant_probe.py`: isolated microprobe for the fused
  activation+quant kernel.

## Completion note

This branch should not be merged as an accepted optimization for the TASK.md
target. It is a useful opt-in partial that narrows fp8 B16x512 from about
45.9 ms to 41.4 ms, but the strict success criterion remains unmet.

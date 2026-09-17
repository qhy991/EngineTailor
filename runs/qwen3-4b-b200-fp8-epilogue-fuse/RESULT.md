# RESULT: qwen3-4b-b200-fp8-epilogue-fuse

## Verdict

**STOP / not accepted.** The fused SwiGLU+fp8 activation-quant candidate wins the
requested fp8 latency cells, but `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128`
fails stage 1 at **125/128 = 97.7%** top-1 agreement (bar 98%). Stages 2-8 all
passed. Per repo rules, latency without `GATE PASS` is not a win.

The variant is kept opt-in behind `ANE_BP_FUSED_SWIGLU_QUANT=1` and default-off.
Reopen condition: stage-1 top-1 must reach **>=98%** without losing the latency
gain below.

## Environment

- Model: Qwen3-4B from `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- GPU: NVIDIA B200, `sm_100`, 178 GiB
- Env: `conda activate sglang`, torch `2.11.0+cu130`
- Lock: `flock /tmp/ane-b200-gpu-0.lock`

## Recipes Consulted

- `projection-weight-fusion`: HELD. Split-QKV remains load-bearing for batched
  prefill because q/k norms need contiguous inputs.
- `qk-norm-rope-fusion-under-graph`: HELD as a prefill reject; not retried.
- `kv-write-fusion-combined-buffer`: DID NOT TRANSFER. This task targets MLP
  epilogue traffic, not KV write traffic.
- `sdpa-layout-dispatch`: HELD. Current path already uses the optimized prefill
  attention dispatch; FlashInfer ragged prefill remains a known loser here.

## Candidate

`ANE_BP_FUSED_SWIGLU_QUANT=1` adds a Triton helper in `omoe/backends/fp8_gemm.py`
that fuses:

```text
FlashInfer/Torch SwiGLU bf16 activation + sgl_per_token_quant_fp8(h)
```

into one pass:

```text
silu(gate) * up -> bf16 round -> row amax -> e4m3 cast + row scale
```

The bf16 round was added after an initial fp32-product version failed the gate by
one extra top-1 flip. The corrected version preserves the prior two-kernel
materialization semantics more closely, but still fails stage 1.

## Same-Session Latency A/B

Command shape:

```bash
ANE_PREFILL_GEMM=fp8 ANE_BP_FUSED_SWIGLU_QUANT=0 \
  python scratch/bench_batched_prefill.py --batch 16,64 --prefill-len 128,512 --repeats 7 --warmup 3 --json

ANE_PREFILL_GEMM=fp8 ANE_BP_FUSED_SWIGLU_QUANT=1 \
  python scratch/bench_batched_prefill.py --batch 16,64 --prefill-len 128,512 --repeats 7 --warmup 3 --json
```

| Config | B | T | median ms | Delta |
|---|---:|---:|---:|---:|
| baseline fp8 | 16 | 128 | 12.294 | - |
| fused SwiGLU+quant | 16 | 128 | 11.588 | -5.7% |
| baseline fp8 | 16 | 512 | 44.336 | - |
| fused SwiGLU+quant | 16 | 512 | 42.253 | -4.7% |
| baseline fp8 | 64 | 128 | 45.557 | - |
| fused SwiGLU+quant | 64 | 128 | 42.917 | -5.8% |
| baseline fp8 | 64 | 512 | 179.124 | - |
| fused SwiGLU+quant | 64 | 512 | 168.546 | -5.9% |

Primary target note: B16x512 improves by more than 3%, but remains above the
hard <=41.0 ms target and is not accepted because the gate failed.

## Gate

```text
ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128

[1] FAIL  top-1 agreement 125/128 = 97.7% (bar 98%)
[2] PASS  distinct-B16: 503/512 = 98.2%
[3] PASS  distinct-B64: 2025/2048 = 98.9%
[4] PASS  batched-prefill-B16-T128: 503/512 = 98.2%
[5] PASS  qk-backend toggle: sgl-fused 98.9%, separate 98.9%
[6] PASS  Paris probe
[7] PASS  batched decode
[8] PASS  prefix cache
graph decode 2.74 ms/tok median of 5
GATE FAIL
```

Smoke before and after edits:

```text
python -m omoe.smoke
SMOKE PASS
```

## Files Changed

- `omoe/backends/fp8_gemm.py`: added kept opt-in Triton fused SwiGLU+fp8 quant
  helper with CPU/torch fallback.
- `omoe/model.py`: wired `ANE_BP_FUSED_SWIGLU_QUANT=1` into B=1 and batched fp8
  prefill MLP down paths; default remains off because gate failed.

## Cost

- Candidates tried: 1 family, with fp32-product and corrected bf16-rounding
  variants.
- Gate runs: 2 fp8 gates, both failed stage 1 at 125/128.
- Final accepted wins: none.

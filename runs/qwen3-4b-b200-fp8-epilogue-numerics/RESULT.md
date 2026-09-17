# RESULT: qwen3-4b-b200-fp8-epilogue-numerics

## Verdict

**ACCEPTED.** The fp8 SwiGLU+activation-quant epilogue is gate-green and keeps
the batched prefill latency win by limiting the fused Triton path to
`forward_prefill_batched`. B=1 `forward_prefill` stays on the already accepted
two-kernel FlashInfer SwiGLU + SGL fp8 quant path, which removes the stage-1
argmax tie failures from the stopped branch.

The fused batched path is now default-on when `ANE_PREFILL_GEMM=fp8`; disable
with `ANE_BP_FUSED_SWIGLU_QUANT=0` for A/B. The default bf16 path also passes the
gate.

## Environment

- Model: Qwen3-4B from `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- GPU: NVIDIA B200, `sm_100`, 178 GiB
- Env: `conda activate sglang`, torch `2.11.0+cu130`, CUDA `13.0`
- Lock: `flock /tmp/ane-b200-gpu-0.lock`

## Five-Step Protocol

- Memory: prior `fp8-epilogue-fuse` showed B16x512 44.34 -> 42.25 ms but failed
  `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` at 125/128.
- Evidence: profile showed standalone `per_token_quant_fp8` near 4 ms on the
  fp8 batched prefill board; reproduced the stopped candidate failure exactly.
- Hypothesis: the fused kernel was numerically close enough for batched prefill,
  but perturbing B=1 prefill state introduced stage-1 decode ties. Keep the
  fusion where the latency target lives and preserve the B=1 accepted path.
- Try: ported the prior Triton `swiglu_quant_act`, removed its B=1
  `forward_prefill` call site, retained it only in `forward_prefill_batched`, and
  made it default-on under fp8.
- Judge: smoke PASS, fp8 gate PASS, bf16 gate PASS, same-session B16x512 fp8
  improves 44.709 -> 41.913 ms (-6.3%).

## Recipes Consulted

- `projection-weight-fusion`: HELD. Split-QKV remains load-bearing for batched
  prefill because q/k norms need contiguous inputs; not changed here.
- `qk-norm-rope-fusion-under-graph`: HELD as a decode/qk path guardrail; gate
  qk-toggle remained green.
- `kv-write-fusion-combined-buffer`: DID NOT TRANSFER. This task targets MLP
  epilogue traffic, not KV write traffic.
- `sdpa-layout-dispatch`: HELD. Current prefill attention dispatch remains in
  place; this task only touches MLP down activation quantization.
- `selective-lm-head-fp8-decode`: RELATED numerics lesson. Close fp8 argmax
  flips are real; acceptance is the teacher-forced gate, not bit-exact logits.

## Diagnostics

Stopped candidate reproduction:

```text
ANE_PREFILL_GEMM=fp8 ANE_BP_FUSED_SWIGLU_QUANT=1 python -m omoe.gate 128
[1] FAIL top-1 agreement 125/128 = 97.7% (bar 98%)
[2-8] PASS
GATE FAIL
```

Scratch teacher-forced logit probe on the gate prompt:

```text
fused off: first_ok=True, agree 127/128, mismatch_steps=[67]
  step 67 was a 0.125-margin accepted fp8 flip.

fused on in B=1 prefill: first_ok=True, agree 125/128,
  mismatch_steps=[101, 106, 107]
  all three graph rows were exact top-logit ties after bf16 rounding.
```

Repair decision: leave B=1 prefill on the two-kernel path and keep the fused
epilogue only in batched fp8 prefill.

## Gate Evidence

Default fp8 gate, with fused batched epilogue default-on:

```text
ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128
[1] PASS  top-1 agreement 127/128 = 99.2% (bar 98%)
[2] PASS  distinct-B16: 503/512 = 98.2%
[3] PASS  distinct-B64: 2025/2048 = 98.9%
[4] PASS  batched-prefill-B16-T128: 503/512 = 98.2%
[5] PASS  qk-backend toggle: B=64 distinct both paths [sgl-fused 98.9%, separate 98.9%]
[6] PASS  Paris probe
[7] PASS  batched decode
[8] PASS  prefix cache
graph decode 2.73 ms/tok median of 5
GATE PASS
```

Default bf16 gate:

```text
python -m omoe.gate 128
[1] PASS  top-1 agreement 127/128 = 99.2% (bar 98%)
[2] PASS  distinct-B16: 508/512 = 99.2%
[3] PASS  distinct-B64: 2035/2048 = 99.4%
[4] PASS  batched-prefill-B16-T128: 507/512 = 99.0%
[5] PASS  qk-backend toggle: B=64 distinct both paths [sgl-fused 99.4%, separate 99.4%]
[6] PASS  Paris probe
[7] PASS  batched decode
[8] PASS  prefix cache
graph decode 2.72 ms/tok median of 5
GATE PASS
```

Smoke after final edits:

```text
python -m omoe.smoke
SMOKE PASS
```

## Same-Session Latency A/B

Commands:

```bash
ANE_PREFILL_GEMM=fp8 ANE_BP_FUSED_SWIGLU_QUANT=0 \
  python scratch/bench_batched_prefill.py --batch 16,64 --prefill-len 128,512 --repeats 7 --warmup 3 --json

ANE_PREFILL_GEMM=fp8 ANE_BP_FUSED_SWIGLU_QUANT=1 \
  python scratch/bench_batched_prefill.py --batch 16,64 --prefill-len 128,512 --repeats 7 --warmup 3 --json
```

| Config | B | T | median ms | Delta |
|---|---:|---:|---:|---:|
| fused off | 16 | 128 | 11.895 | - |
| fused on | 16 | 128 | 11.703 | -1.6% |
| fused off | 16 | 512 | 44.709 | - |
| fused on | 16 | 512 | 41.913 | -6.3% |
| fused off | 64 | 128 | 45.111 | - |
| fused on | 64 | 128 | 42.411 | -6.0% |
| fused off | 64 | 512 | 177.502 | - |
| fused on | 64 | 512 | 169.146 | -4.7% |

Primary target: B16x512 is >=3% faster vs fused-off in the same session. The
hard <=41.0 ms stretch was not reached, but the task allowed either >=3% faster
or <=41.0 ms.

## Files Changed

- `omoe/backends/fp8_gemm.py`: added Triton fused SwiGLU + rowwise fp8 quant
  helper with CPU/torch fallback.
- `omoe/model.py`: uses the fused helper only in batched fp8 prefill MLP down;
  B=1 fp8 prefill stays on the accepted two-kernel path. The batched fused path
  defaults on under fp8 and is disabled with `ANE_BP_FUSED_SWIGLU_QUANT=0`.

## Cost

- Candidates tried: one repaired variant after reproducing the stopped branch.
- Gate runs: reproduced stopped fp8 FAIL; explicit repaired fp8 PASS; default
  fp8 PASS; default bf16 PASS.
- Final accepted win: yes, batched fp8 prefill epilogue fusion.

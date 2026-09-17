# RESULT: qwen3-4b-b200-fair-bf16-prefill

## Verdict

**STOP / no accepted optimization.** The current bf16 batched-prefill path is
correct and close to SGLang, but the fair-board B16x512 target still misses the
task bar:

- Primary threshold: B16x512 bf16 prefill <= **51.0 ms** OR >=4% faster than
  same-day omoe bf16 baseline.
- Same-day omoe bf16 baseline/current: **54.107 ms** at B16x512.
- Same-day SGLang bf16 anchor: **49.762 ms** at B16x512.
- Result: no code change, no speedup; not eligible as a win.

I did not change the reference oracle (`forward` / `_attn`) or any code path.

## Environment

- Env: `conda activate sglang`
- Model: `/mnt/OS-oKqEXySb/models/Qwen3-4B`
- GPU: NVIDIA B200, `sm_100`, 178 GiB
- Torch: `2.11.0+cu130`
- Lock discipline: GPU commands run under `flock /tmp/ane-b200-gpu-0.lock`
- Precision: explicit `ANE_PREFILL_GEMM=bf16`; fp8 was not used for the fair-board decision.

## Recipes and Prior Results Consulted

- `rmsnorm-fused-kernel-substitution`: already applied; FlashInfer fused norms
  are active by default.
- `residual-add-norm-fusion`: already applied; graph capture hides most launch
  savings, so no new lever here.
- `prefill-bucket-graph-capture`: already applied for fixed-length prefill replay.
- `sdpa-layout-dispatch`: current batched prefill already uses cudnn flash SDPA
  through 4D `(B, heads, T, d)` layout with `is_causal=True` and `enable_gqa=True`.
- `qk-norm-rope-fusion-under-graph`: decode transfer holds, but the task notes
  and prior runs show SGL fused qk-norm+RoPE is precision-dead for prefill k.
- `kv-write-fusion-combined-buffer`: does not transfer cleanly to batched prefill;
  prior KV side-stream/overlap probes were unreliable and current copy/elementwise
  is small relative to GEMM + fused activation/norm/attention.

Relevant EXPERIENCE lines also already cover this exact residual: the prior
`batched-prefill-residual` run stopped after split-QKV improved B16x512 but left
the remaining bf16 gap to SGLang megakernel-style non-GEMM fusion; the archived
`prefill-nongemm-fuse` run retried the natural non-GEMM candidates and still left
bf16 around 55 ms.

## Same-Day Baselines

### omoe bf16

Command:

```text
ANE_PREFILL_GEMM=bf16 python scratch/bench_batched_prefill.py \
  --model "$ANE_MODEL_DIR" --batch 1,16,64 --prefill-len 64,128,256,512 \
  --repeats 5 --warmup 3 --prefill-gemm bf16 --json
```

| B | T | median ms | notes |
|---:|---:|---:|---|
| 1 | 64 | 3.105 | short guardrail |
| 1 | 128 | 3.453 | short guardrail |
| 1 | 256 | 3.836 | short guardrail |
| 1 | 512 | 4.886 | short guardrail |
| 16 | 64 | 7.699 |  |
| 16 | 128 | 14.839 | primary guardrail |
| 16 | 256 | 27.037 |  |
| 16 | 512 | **54.107** | primary target, misses <=51.0 |
| 64 | 64 | 28.582 |  |
| 64 | 128 | **55.475** | stretch/guardrail |
| 64 | 256 | 105.095 |  |
| 64 | 512 | 208.066 | scaling check |

### SGLang bf16 anchors

Commands used `measure_sglang.py --dtype bfloat16 --mem-fraction-static 0.5`.

| B | T | median prefill ms | notes |
|---:|---:|---:|---|
| 16 | 128 | 14.57 | anchor captured during same run |
| 16 | 512 | **49.762** | primary anchor |
| 64 | 128 | **49.903** | stretch anchor |
| 64 | 512 | 196.041 | scaling check |

## Profile

Command:

```text
ANE_PREFILL_GEMM=bf16 python scratch/profile_batched_prefill.py \
  --model "$ANE_MODEL_DIR" --batch 16 --input-len 512 --iters 10
```

Replay profile for B16x512 bf16:

| bucket | ms/prefill | share |
|---|---:|---:|
| GEMM | 46.359 | 83.4% |
| attention | 7.425 | 13.4% |
| copy/elementwise | 1.771 | 3.2% |
| other | 0.030 | 0.1% |

Top non-GEMM kernels:

| kernel class | ms/prefill | decision |
|---|---:|---|
| FlashInfer `act_and_mul` SwiGLU | 4.600 | already the fastest reused activation primitive |
| FlashInfer q+k RoPE | 2.825 | SGL qk-norm+RoPE prefill path known precision-dead |
| cudnn flash SDPA | 2.801 | FlashInfer ragged prefill known slower here |
| FlashInfer fused add RMSNorm | 2.477 | already active |
| FlashInfer RMSNorm | 2.115 | already active |

The wall is dominated by bf16 tensor-core GEMMs already near peak. The remaining
non-GEMM slice is real, but the available reuse-first substitutions are already
enabled or previously rejected for this target.

## Candidate Checks

### 1. Activation backend opt-out

Command:

```text
ANE_PREFILL_GEMM=bf16 ANE_BATCHED_SWIGLU=0 python scratch/bench_batched_prefill.py \
  --model "$ANE_MODEL_DIR" --batch 16,64 --prefill-len 128,512 \
  --repeats 5 --warmup 3 --prefill-gemm bf16 --json
```

Result: **REJECTED**. Disabling FlashInfer fused SwiGLU regressed every target
cell.

| B | T | default ms | opt-out ms | verdict |
|---:|---:|---:|---:|---|
| 16 | 128 | 14.839 | 16.596 | reject |
| 16 | 512 | 54.107 | 64.038 | reject |
| 64 | 128 | 55.475 | 65.042 | reject |
| 64 | 512 | 208.066 | 266.766 | reject |

### 2. SGL activation swap

Not re-wired. The archived `prefill-nongemm-fuse` run measured SGL
`silu_and_mul` slower than FlashInfer at the exact activation shape, so the
default FlashInfer activation remains the best reuse path.

### 3. Attention / qk-norm+RoPE / KV overlap

Not retried blindly. These are explicit task known-losers and are backed by the
prior batched-prefill and nongemm-fuse results: FlashInfer ragged prefill is
slower than cudnn SDPA here, SGL fused qk-norm+RoPE is outside the faithful class
for prefill k, and KV side-stream overlap is within noise or worse.

## Gate and Guardrails

Final default bf16 gate:

```text
ANE_PREFILL_GEMM=bf16 python -m omoe.gate 128
GATE PASS
top-1 agreement 127/128 = 99.2% (bar 98%)
distinct-B16 508/512 = 99.2%
distinct-B64 2035/2048 = 99.4%
batched-prefill-B16-T128 507/512 = 99.0%
qk-backend toggle PASS
Paris PASS, batched decode PASS, prefix cache PASS
graph decode 2.73 ms/tok median of 5
```

Decode guardrail matrix, `ANE_PREFILL_GEMM=bf16 python -m omoe.bench_matrix --batch 1,16,64 --shape 64:256,2048:64 --decode-only --repeats 3 --json`:

| B | in | out | median ms/step |
|---:|---:|---:|---:|
| 1 | 64 | 256 | 2.532 |
| 16 | 64 | 256 | 2.619 |
| 64 | 64 | 256 | 2.861 |
| 1 | 2048 | 64 | 2.649 |
| 16 | 2048 | 64 | 3.426 |
| 64 | 2048 | 64 | 3.174 |

Smoke:

```text
python -m omoe.smoke
SMOKE PASS
```

## Final Status vs TASK.md

| Requirement | Result |
|---|---|
| B16x512 bf16 <=51.0 ms | FAIL: 54.107 ms |
| >=4% vs same-day omoe bf16 baseline | FAIL: no accepted code change |
| `python -m omoe.gate 128` PASS | PASS |
| B16x128 / B=1 short no >3% regression | PASS/no code change; measured guardrails above |
| decode ms/tok no >2% regression | PASS/no code change; gate decode 2.73 ms/tok |
| B64x128 stretch improves | FAIL: no accepted code change |

## Cost

- Wall time: one autonomous worker session.
- Candidates re-scored: activation backend opt-out; prior SGL activation,
  ragged attention, qk-norm+RoPE, and KV-overlap rejects consulted and not
  blindly repeated.
- Gate runs: 1 final bf16 gate.
- Smoke runs: before and after RESULT edit.

## Recipe Decision

No new recipe drafted. The outcome reinforces existing recipes and prior
EXPERIENCE entries rather than teaching a new transferable mechanism: with bf16
GEMMs already near peak and current reuse fusions active, closing this last fair
bf16 gap appears to require new cross-op megakernels rather than another available
library substitution.

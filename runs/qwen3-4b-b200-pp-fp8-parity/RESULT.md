# RESULT: qwen3-4b-b200-pp-fp8-parity

## Verdict

STOP / NO MERGEABLE WIN. Same-day fp8 parity remains behind SGLang fp8 after the
only measured candidate. The opt-in `ANE_PREFILL_FP8_KV=1` variant reuses the
existing rowwise fp8 backend for k/v projections and passes the gate, but it does
not meet the primary PP latency targets or beat SGLang fp8.

Default behavior is unchanged: B=1 long prefill still uses the existing fp8
q/o/gate_up/down path when `ANE_PREFILL_GEMM=fp8|auto`; short `auto` keeps bf16.

## Recipes Consulted

| recipe | held? | note |
|---|---:|---|
| `projection-weight-fusion` | HELD | Prefill-M is not launch-bound; split-QKV is already present so q/k norms receive contiguous inputs. The only remaining projection reuse candidate was widening fp8 coverage. |
| `prefill-bucket-graph-capture` | HELD | B=1 prefill is already replayed as a CUDA graph; profiling shows wall is real GPU work, not launch overhead. |
| `sdpa-layout-dispatch` | HELD | Current prefill attention is cuDNN flash SDPA via 4D causal/GQA dispatch. No layout fallback was observed in the replay profile. |

## Same-Day Baselines

Environment:

```text
ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
conda env: sglang
GPU: NVIDIA B200, torch 2.11.0+cu130, SGLang 0.5.15
```

SGLang fp8, serial runs, median of 5 launches:

| stack | config | B | input | median ms | min/max ms |
|---|---|---:|---:|---:|---:|
| SGLang | `--quantization fp8` | 1 | 4096 | 24.455 | 24.274 / 24.534 |
| SGLang | `--quantization fp8` | 1 | 8192 | 54.489 | 53.548 / 55.620 |

omoe current default fp8 path, median of 5:

| stack | config | B | input | median ms | min/max ms | vs SGLang fp8 |
|---|---|---:|---:|---:|---:|---:|
| omoe | `ANE_PREFILL_GEMM=fp8` | 1 | 4096 | 26.009 | 25.018 / 26.098 | 1.06x behind |
| omoe | `ANE_PREFILL_GEMM=fp8` | 1 | 8192 | 58.359 | 57.824 / 59.862 | 1.07x behind |

Short-auto guardrail:

| config | B | input | median ms | note |
|---|---:|---:|---:|---|
| `ANE_PREFILL_GEMM=bf16` | 1 | 64 | 3.104 | short baseline |
| `ANE_PREFILL_GEMM=fp8` | 1 | 64 | 3.536 | fp8 regresses short prefill |
| `ANE_PREFILL_GEMM=auto` | 1 | 64 | 3.103 | auto stays on bf16 below threshold |

## Candidate: fp8 k/v prefill projections

Change: add an opt-in `ANE_PREFILL_FP8_KV=1` candidate that quantizes k/v weights
once at load and reuses the already-computed rowwise activation quantization for
q/k/v in B=1 `forward_prefill`. This keeps the candidate behind an env switch;
default remains k/v bf16.

Result, median of 5:

| stack | config | B | input | median ms | min/max ms | verdict |
|---|---|---:|---:|---:|---:|---|
| omoe | `ANE_PREFILL_GEMM=fp8 ANE_PREFILL_FP8_KV=1` | 1 | 4096 | 25.848 | 25.466 / 25.863 | REJECTED: misses <=24.8 and SGLang 24.455 |
| omoe | `ANE_PREFILL_GEMM=fp8 ANE_PREFILL_FP8_KV=1` | 1 | 8192 | 56.857 | 56.002 / 57.389 | REJECTED: misses <=54.0 and SGLang 54.489 |

Gate for candidate:

```text
ANE_PREFILL_GEMM=fp8 ANE_PREFILL_FP8_KV=1 python -m omoe.gate 128
GATE PASS
top-1 agreement 127/128 = 99.2% (bar 98%)
graph decode 2.74 ms/tok median of 5 (min 2.74 / max 2.76)
```

The candidate is therefore faithful enough, but not fast enough.

## Acceptance Gate

Required default fp8 gate:

```text
ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128
GATE PASS
top-1 agreement 126/128 = 98.4% (bar 98%)
Paris probe PASS
batched decode PASS
prefix cache PASS
graph decode 2.77 ms/tok median of 5 (min 2.75 / max 2.81)
```

## Profile / Stop Reason

Task-local replay profile of the opt-in candidate (`GraphDecoder.prefill` CUDA
graph replay, 5 iterations):

| B | T | total GPU self ms | GEMM | attention | fp8 quant | other/copy |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 25.006 | 19.150 ms (76.6%) | 3.428 ms (13.7%) | 2.089 ms (8.4%) | 0.339 ms (1.4%) |
| 1 | 8192 | 56.639 | 44.906 ms (79.3%) | 7.033 ms (12.4%) | 4.180 ms (7.4%) | 0.520 ms (0.9%) |

The graph replay wall is almost entirely GPU kernel time. The remaining gap is
not launch overhead or an obvious non-GEMM copy: it is dominated by CUTLASS fp8
GEMMs plus cuDNN flash attention and the fp8 activation quant kernel. Widening
fp8 to k/v recovers only 0.16 ms at 4k and 1.50 ms at 8k, still short of the
target. Further progress likely needs a different GEMM/quant fusion strategy or
SGLang-style fused tail kernels, not a surgical Python-side wiring change.

## Verification

```text
python -m omoe.smoke
SMOKE PASS
```

Smoke was run before edits and after the final edit. The reference oracle was not
modified.

## Files Changed

- `omoe/model.py`: kept a rejected opt-in `ANE_PREFILL_FP8_KV=1` variant with a
  VERDICT comment; default path is unchanged.
- `RESULT.md`: this report.

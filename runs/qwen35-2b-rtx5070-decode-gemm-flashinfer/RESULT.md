# RESULT - qwen35-2b-rtx5070-decode-gemm-flashinfer

## Summary

Accepted a default-off FlashInfer cuDNN tail GEMM backend for Qwen3.5 graph
decode:

```bash
ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail
```

It routes only the exact bf16 tail roles that won the sm_120 M=1 filter:
`attn.v`, `gdn.a`, `gdn.b`, and `gdn.out`. Same-code e2e A/B:

| depth | default gen_tps | cudnn-tail gen_tps | speedup |
|---:|---:|---:|---:|
| 4096 | 86.4 | 88.4 | 1.023x |
| 8192 | 83.3 | 87.0 | 1.044x |

Default remains torch because the 4k lift is below 1.03x. The 8k result clears
the task's ">=1.03x at 4k or 8k" acceptance bar as an opt-in backend.

## Environment

- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, WSL2, `sm_120`
- Env: conda `ane`, `CUDA_HOME=/usr/local/cuda`
- Pin verified: `nvidia-cutlass-dsl==4.5.3`
- `flashinfer==0.6.14`; `flashinfer.gemm` importable with `mm_bf16`, `mm_fp8`,
  `tinygemm_bf16`, and router `mm_M1_16_*` names.
- Ollama was not serving (`ollama ps` could not connect) before omoe GPU work.
- All omoe GPU commands ran under `flock /tmp/ane-rtx5070-gpu.lock`.

## Recipes Consulted

- `projection-weight-fusion`: held as decode-M projection context, but this task
  used backend substitution rather than structural weight fusion. The large
  `mlp.down` isolated win still needed e2e gate validation.
- `selective-lm-head-fp8-decode`: held. The existing repaired fp8 `lm_head`
  remains the active decode lm_head path; FlashInfer bf16 lm_head was flat and
  FlashInfer low-latency fp8 was unsafe here.
- Prior archive `runs/qwen35-2b-rtx5070-decode-body-fp8`: held as a correctness
  boundary. Fast body projection changes can fail top-1 after entering the
  residual stream, so microbench wins are only filters.

No new recipe: this was a narrow target-specific backend map, not a general
mechanism beyond the existing "verify decode-M projection wins e2e" lesson.

## Baseline

Pre-edit smoke:

```bash
python -m omoe.smoke
```

PASS.

Pre-edit current-tip gate:

```bash
python -m omoe.gate_qwen35 128
```

PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `11.69 ms/tok`.

Post-edit default gate, with `ANE_QWEN35_DECODE_GEMM_BACKEND` unset:

```bash
python -m omoe.gate_qwen35 128
```

PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `11.28 ms/tok`.

## FlashInfer GEMM Inventory

`flashinfer.gemm` exposed:

- `mm_bf16`
- `tinygemm_bf16`
- `mm_fp8`
- `mm_M1_16_K6144_N256`
- `mm_M1_16_K7168_N128`
- `mm_M1_16_K7168_N256`

The router `mm_M1_16_*` kernels were not applicable to Qwen3.5: they require
K/N shapes `6144/7168 x 128/256` and the wrapper is SM100/103-gated.

FlashInfer `mm_fp8(low_latency)` for the current fp8 lm_head candidate crashed
during the full probe after downloading a `sm100f` cubin:

```text
Segfault in cuModuleGetFunction -> flashinfer::TrtllmLowLatencyGemmRunner::run
```

It was not wired.

## M=1 Scoreboard

Command:

```bash
python scratch/bench_qwen35_decode_gemm_flashinfer.py --skip-fi-fp8 --reps 80 --rounds 5
```

Median CUDA graph replay times:

| role | shape | best non-baseline | speedup | verdict |
|---|---|---:|---:|---|
| `mlp.gate_up` | M=1 K=2048 N=12288, current 2x6144 | `fi.mm_bf16(cudnn)` 0.1426 ms | 1.018x | reject |
| `mlp.down` | M=1 K=6144 N=2048 | `fi.mm_bf16(tinygemm)` 0.0334 ms | 2.286x | local WIN, gate reject |
| `attn.q` | M=1 K=2048 N=4096 | `fi.mm_bf16(cudnn)` 0.0205 ms | 1.134x | close |
| `attn.k` | M=1 K=2048 N=512 | `fi.tinygemm_bf16` 0.0113 ms | 0.728x | reject |
| `attn.v` | M=1 K=2048 N=512 | `fi.mm_bf16(cudnn)` 0.0071 ms | 1.570x | local WIN |
| `attn.o` | M=1 K=2048 N=2048 | `fi.mm_bf16(cudnn)` 0.0128 ms | 0.999x | reject |
| `gdn.qkv` | M=1 K=2048 N=6144 | `fi.mm_bf16(cudnn)` 0.0314 ms | 0.973x | reject |
| `gdn.z` | M=1 K=2048 N=2048 | `fi.mm_bf16(cudnn)` 0.0185 ms | 1.053x | close |
| `gdn.b` | M=1 K=2048 N=16 | `fi.mm_bf16(tinygemm)` 0.0058 ms | 1.816x | local WIN |
| `gdn.a` | M=1 K=2048 N=16 | `fi.mm_bf16(cudnn)` 0.0065 ms | 1.350x | local WIN |
| `gdn.out` | M=1 K=2048 N=2048 | `fi.mm_bf16(cudnn)` 0.0136 ms | 1.340x | local WIN |
| `lm_head.bf16` | M=1 K=2048 N=248320 | `torch.mm_out` 2.8102 ms | 1.062x | reject |
| `lm_head.fp8` | M=1 K=2048 N=248320 | current `torch._scaled_mm` 1.9470 ms | baseline | keep current |

## Candidates

### `flashinfer-down`

Routes only `mlp.down` through `fi.mm_bf16(..., backend="tinygemm")`.

```bash
ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-down python -m omoe.gate_qwen35 128
```

FAIL, top-1 `125/128 = 97.7%`, Paris PASS, graph decode `11.22 ms/tok`.
Rejected and kept default-off for future re-score.

### `flashinfer-cudnn-tail`

Routes `attn.v`, `gdn.a`, `gdn.b`, and `gdn.out` through
`fi.mm_bf16(..., backend="cudnn")`.

```bash
ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail python -m omoe.gate_qwen35 128
```

PASS, top-1 `127/128 = 99.2%`, Paris PASS, graph decode `11.17 ms/tok`.

Negative control:

```bash
ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail python -m omoe.gate_qwen35 128 --negative-control
```

CONTROL PASS, broken graph rejected at `111/128 = 86.7%`.

E2E A/B command:

```bash
python -m omoe.bench_ollama_std --engine omoe --omoe-engine graph \
  --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 1 --no-record
```

| config | depth | prompt_tps | gen_tps | ms/tok |
|---|---:|---:|---:|---:|
| default | 4096 | 10184.0 | 86.4 | 11.57 |
| default | 8192 | 9410.5 | 83.3 | 12.01 |
| `flashinfer-cudnn-tail` | 4096 | 10091.2 | 88.4 | 11.31 |
| `flashinfer-cudnn-tail` | 8192 | 9556.1 | 87.0 | 11.50 |

## Verification

| command | result |
|---|---|
| `python -m omoe.smoke` before edits | PASS |
| `python -m omoe.smoke` after benchmark edit | PASS |
| `python -m omoe.smoke` after engine edit | PASS |
| default `python -m omoe.gate_qwen35 128` after edit | GATE PASS, `127/128 = 99.2%` |
| `flashinfer-cudnn-tail python -m omoe.gate_qwen35 128` | GATE PASS, `127/128 = 99.2%` |
| `flashinfer-cudnn-tail python -m omoe.gate_qwen35 128 --negative-control` | CONTROL PASS, `111/128 = 86.7%` |

No `gate_qwen35 256` was run for the accepted path because it is bf16 and
exact at the probed roles; the only lossy/small-error body candidate
(`flashinfer-down`) failed gate128 and was rejected.

`scripts/bench_progress.sh --omoe-only` was not run because this repo version is
hardwired to Qwen3-4B (`omoe.gate` and `load_qwen3` in `bench_matrix`). The
Qwen3.5-specific `bench_ollama_std --omoe-engine graph` rows above are the
target-depth performance evidence.

## Files

- `omoe/backends/gemm.py`: row-major HF wrapper around FlashInfer `mm_bf16`.
- `omoe/model_qwen35.py`: default-off graph-decode selector
  `ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-down|flashinfer-cudnn-tail`.
- `scratch/bench_qwen35_decode_gemm_flashinfer.py`: task-local M=1 backend
  scoreboard.
- `RESULT.md`: this report.

Oracle `forward`, `_full_attn`, and `_gdn` were not edited.

## Cost

- `.task-started`: `2026-07-18T08:38:52Z`
- Report written: `2026-07-18T09:17Z`
- Wall-clock to report: about 38 minutes, including time queued behind sibling
  RTX 5070 tasks on the shared flock.
- Candidates: 3 backend families (`flashinfer-down`, `flashinfer-cudnn-tail`,
  FlashInfer low-latency fp8 lm_head probe).
- Gate runs: baseline/default 2, candidate 2, negative-control 1.

## Verdict

`flashinfer-cudnn-tail` is accepted as an opt-in backend for this target. It
passes the Qwen3.5 acceptance gate and clears the 8k e2e speed bar. Default stays
torch because the 4k gain is only 1.02x and the existing current-main fp8
`lm_head` path remains the correct choice for the large vocabulary projection.

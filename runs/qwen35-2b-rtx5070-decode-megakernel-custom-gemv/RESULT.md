# RESULT - qwen35-2b-rtx5070-decode-megakernel-custom-gemv

## Summary

**STOP.** Custom Triton split-N M=1 GEMV wins locally on `mlp.gate` /
`mlp.up` / `mlp.down`, but packed `mlp.gate_up` stays ≤1.07× and e2e wall
clears only **1.012×** (`triton-mlp` 84.5 vs default 83.5 gen t/s @4k) —
below the 1.03× bar. `triton-down` alone **regresses** (81.7). Same composition
failure mode as the library FlashInfer persistent-GEMV STOP.

Codex worker was blocked mid-task by `INSUFFICIENT_BALANCE`; orchestrator
finished the scoreboard + opt-in wire + gate/e2e in this worktree.

## Environment

- Hardware: RTX 5070 Laptop 8GB WSL2, `sm_120`, 36 SMs
- Env: `conda activate ane`, `nvidia-cutlass-dsl==4.5.3`
- Every GPU command under `flock /tmp/ane-rtx5070-gpu.lock`

## M=1 CUDA-graph scoreboard

`python scratch/bench_qwen35_custom_gemv.py` (real layer-0 weights):

| role | best backend | speedup | note |
|---|---|---:|---|
| `mlp.gate_up` (packed) | Triton BN128/BK64 | **1.070×** | miss ≥1.15× target |
| `mlp.down` | Triton BN32/BK128 | **2.180×** | WIN local |
| `mlp.gate` | Triton BN64/BK256 | **3.471×** | WIN local |
| `mlp.up` | Triton BN64/BK256 | **3.284×** | WIN local |
| `mlp.gate_up` | `fi.mm_bf16(cudnn)` | 0.998× | library miss (reconfirmed) |

## Smoke / Gate

| command | result |
|---|---|
| `python -m omoe.smoke` | PASS |
| default `gate_qwen35 128` | PASS 127/128, 99.2% |
| `ANE_QWEN35_DECODE_CUSTOM_GEMV=triton-mlp gate_qwen35 128` | PASS 126/128, 98.4% |
| same + `--negative-control` | CONTROL PASS 108/128 = 84.4% |

## Wall bench @4k (same flock session)

| config | gen_t/s | vs default |
|---|---:|---:|
| default | 83.5 | 1.000× |
| `triton-mlp` | 84.5 | **1.012×** |
| `triton-down` | 81.7 | 0.978× REGRESS |

## Files

- `omoe/ops/gemv_decode.py` — Triton split-N GEMV
- `omoe/model_qwen35.py` — opt-in `ANE_QWEN35_DECODE_CUSTOM_GEMV=triton-mlp|triton-down`
- `scratch/bench_qwen35_custom_gemv.py` — scoreboard

Default path unchanged (`CUSTOM_GEMV=off`).

## Verdict

Measured STOP. Custom megakernel GEMV does not clear e2e on this box; do not
merge as a performance win. Keep on branch for re-score only.

## Recommendation for `weight-stream` sibling

NO-GO / defer: separate gate+up+down Triton already is the packed-stream
proxy and still misses 1.03×. A heavier multi-GEMV persistent grid is unlikely
to beat this without bitwidth change.

TASK-DONE qwen35-2b-rtx5070-decode-megakernel-custom-gemv

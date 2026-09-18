# RESULT: qwen3-4b-b200-long-prefill-ttft

## Verdict

WIN. Long-context graph prefill improves by **1.25x at 2048** and **1.41x at 4096** by routing the optimized `forward_prefill` path through a causal SDPA/GQA fast path. The frozen oracle `_attn` remains unchanged.

## Environment

- Worktree: `$HOME/ane-qwen3-4b-b200-long-prefill-ttft`
- Base SHA: `0239239e1087b5f7bf239d60a74a28d0757d2845`
- Branch: `task/qwen3-4b-b200-long-prefill-ttft`
- Model: `$DATA/models/Qwen3-4B`
- GPU: NVIDIA B200, `sm_100`, 178 GiB
- Python/Torch: Python 3.12.13, torch `2.11.0+cu130`

## Recipes Consulted

- `recipes/prefill-bucket-graph-capture.md`: partial transfer. It explains why short prefill won from graph capture, but long prefill remained GPU-busy, not launch-bound.
- `recipes/sdpa-layout-dispatch.md`: transferred directly. Explicit float masks can force SDPA away from the fast causal backend; this was the actionable bottleneck at 2k/4k.
- `EXPERIENCE.md` B200 gemm-headroom STOP: respected. No B=1 decode GEMM work was attempted.

## Baseline Evidence

Worker baseline measurements before the edit:

| path | prefill 2048 | prefill 4096 |
|---|---:|---:|
| graph prefill baseline | 23.73 ms | 54.75 ms |

Seed dry-run from TASK for context, not used as final baseline:

| shape | value |
|---|---:|
| prefill_len=2048 | 22.46 ms |
| prefill_len=4096 | 52.39 ms |

Profile evidence at 2048 (`runs/profile/qwen3-4b-b200/long-prefill-baseline-2048/REPORT.md`):

| role | share | signal |
|---|---:|---|
| `attn.core` | 12% | 294 TF/s, 18% of measured B200 bf16 peak, 5.5x headroom |
| `attn.qkv_proj` | 4% | 1558 TF/s, 96% peak |
| `attn.o_proj` | 3% | 1553 TF/s, 96% peak |
| `mlp.down` | 6% | 1780 TF/s, 110% nominal peak |
| `mlp.gate_up` | 11% | 1812 TF/s, 112% nominal peak |

Microbench signal from the worker: explicit float mask + repeated KV was much slower than causal SDPA with GQA:

| T | explicit float mask | `is_causal=True`, `enable_gqa=True` |
|---:|---:|---:|
| 2048 | 0.182 ms/layer | 0.033 ms/layer |
| 4096 | 0.577 ms/layer | 0.106 ms/layer |

## Change

Added `Qwen3._attn_prefill()` and routed only `forward_prefill()` through it.

- If `L == T`, use `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`.
- If `L != T`, fall back to frozen `_attn()` so cached-prefix/chunked-prefill causal alignment stays oracle-identical.
- `forward()` and `_attn()` are not modified.

This removes both explicit additive mask materialization and KV `repeat_interleave` materialization for the common single-stream prefill case.

## Final Matrix

Command shape: omoe-only matrix dry-run, `ANE_PROGRESS_BATCHES=1`, `ANE_PROGRESS_SHAPES=2048:64,4096:64`, `ANE_PREFILL_LENS=2048,4096`, repeats=3, warmup=3.

Source: `$HOME/ane-data/tmp/ane-progress/20260714T180246Z/rows.json`.

| metric | shape | median | min | max | tok/s |
|---|---|---:|---:|---:|---:|
| decode_ms_step | B=1 in=2048 out=64 | 3.013 ms/step | 3.013 | 3.015 | 331.8 |
| decode_ms_step | B=1 in=4096 out=64 | 3.081 ms/step | 3.079 | 3.083 | 324.6 |
| prefill_ms | B=1 in=2048 | 18.995 ms | 18.880 | 19.020 | 107819.8 |
| prefill_ms | B=1 in=4096 | 38.738 ms | 38.678 | 38.853 | 105736.6 |

## Speedup

| shape | baseline | final | speedup |
|---|---:|---:|---:|
| prefill_len=2048 | 23.73 ms | 18.995 ms | 1.25x |
| prefill_len=4096 | 54.75 ms | 38.738 ms | 1.41x |

This meets the fallback SLA of >=1.20x vs current `main` at `prefill_len=2048`. It does not yet beat the seed SGLang 2k anchor (15.46 ms), so the next target remains closing the remaining ~23% TTFT gap against SGLang.

## Acceptance

Worker post-edit gate log:

```text
python -m omoe.gate 128
top-1 agreement 128/128 = 100.0%
graph decode 2.79 ms/tok median of 5 (358.8 tok/s)
GATE PASS
```

Independent orchestrator verification passed after the worker commit:

```text
orchestrate/verify.sh qwen3-4b-b200-long-prefill-ttft
guard: PASS
smoke: PASS
gate 128: top-1 agreement 128/128 = 100.0%, graph decode 2.79 ms/tok, GATE PASS
negative control: 18/128 = 14.1%, CONTROL PASS
```

The worker also attempted an optional `python -m omoe.gate 2048`; it was stopped by the orchestrator because it was extra coverage and too slow for task completion. The required `gate 128` had already passed.

## Rejects / Non-Changes

- Did not alter `_attn`, `forward`, `harness.py`, or gate semantics.
- Did not pursue B=1 decode GEMM work.
- Did not add a dispatch threshold for 4096 graph capture; the measured issue was SDPA backend selection, not graph capture overhead.

## Cost

- Wall time: worker ran through baseline, profile, edit, gate, and matrix; API failures prevented it from writing the final report, so the orchestrator completed this RESULT.
- Candidates: 1 implemented candidate after SDPA microbench and profile.
- Gate runs: baseline gate + negative control, post-edit `gate 128`, optional `gate 2048` stopped.

TASK-DONE qwen3-4b-b200-long-prefill-ttft

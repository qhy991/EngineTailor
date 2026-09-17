# OBJECTIVE — Qwen3-0.6B / Apple M1 Pro / MLX residual-latency reopen

## Owner-authorized campaign cell

- **Cell:** `14`
- **Status:** **OPEN**, explicitly reopened by the owner on 2026-07-28.
- **Backlog:** `M4R`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-opus5`, Cell 12 `CLOSED-SLA`.
- **Reopen premise:** repair the measured product-A/B schedule systematic, then
  re-score the retained residual elementwise lane or a newly profiled ≥5%
  lever. Do not replay exhausted W4, QKV-fusion, RoPE-preallocation, or
  host-memoization directions without a new measured precondition.

## Fixed target

| Field | Value |
|---|---|
| Model | Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal |
| Engine | omoe native MLX default `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | batch 1, 512 prompt tokens, 128 decode tokens, max context 2048, greedy no-think |
| Current anchor | synchronized 11.934547 ms/token; default-path gate session 11.117 ms/token |
| External reference | Ollama Q8_0: 14.030 ms/eval-token, 15.317 ms/wall-token |

## Goal

Reduce the current native-default decode latency by at least **5%** under a
direct, same-host, locked product A/B, while preserving the current correctness
floor. The campaign begins with measurement infrastructure because the retained
residual candidate is smaller than the old instrument's systematic.

1. Owner-reviewed infrastructure task: balance the product-A/B block schedule
   from `3×ABBA + 2×BAAB` to `3×ABBA + 3×BAAB`, with no oracle, workload,
   warmup, metric, or acceptance-semantics change.
2. Require two independent native-default null runs centred within ±1%, with
   their medians agreeing within 2 percentage points.
3. Re-score the retained bit-identical residual elementwise candidate
   (`runs/mlx-w8-elementwise/RESULT.md`), or profile the current tip and pursue
   another direction only when it has measured ≥5% recoverable headroom.

The gate is the acceptance authority. Faster-but-wrong is a failure.

## Correctness and benchmark contract

- Primary metric: direct same-process product A/B median post-first
  milliseconds per token, lower is better.
- Accelerator serialization:
  `flock /tmp/ane-m1pro-metal.lock`.
- Gate: `python -m omoe.gate_mlx 128`.
- Candidate must preserve at least main 127/128, sequential B4 64/64,
  split-prefill 2/2, Paris, and negative-control conviction.
- No sidecar or admission wait. Record host state and both absolute arms.
- Memory is disclosure-only unless the process becomes unsafe on 16 GiB.

## Measured headroom

- `runs/mlx-w8-elementwise/RESULT.md`: 225/959 kernels removed; paired medians
  0.940548 and 0.982210; drift-robust estimate approximately 3.7% e2e.
- `campaigns/qwen3-06b-m1pro-mlx-opus5/PLAN.md`: old null schedule systematic
  approximately ±2.6%; balanced six blocks are the recorded reopen trigger.
- No other current-workload lever is pre-authorized. A new direction needs a
  fresh `omoe.profile` / MLX roofline citation clearing 5%.

## Budget and stop

| Knob | Value |
|---|---|
| max_parallel_workers | 2 |
| max_tasks | 6 |
| max_wall_hours | 24 |
| auto_merge | true |
| min_e2e_gain | 0.05 |
| max_consecutive_stops | 2 |

Stop when the balanced instrument confirms the retained residual below 5% and
profiling finds no different ≥5% lever. Do not convert noise, memory savings,
or an op-only improvement into an e2e WIN.

## Agent configuration

Manager and Workers must use Codex `gpt-5.6-sol`, reasoning effort `xhigh`,
with the Codex `standard` service tier.

## Explicit constraints

- Never edit the reference oracle or weaken any judge.
- Protected measurement-infrastructure edits require `owner_review`.
- Workers stay in task worktrees; the Manager only plans and dispatches.
- Reuse existing variants and recipes before writing new kernels.
- Preserve unrelated paper and figure work currently present in the main
  worktree.

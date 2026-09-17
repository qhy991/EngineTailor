# OBJECTIVE — Qwen3-0.6B / Apple M1 Pro / MLX direct optimization

## Target

| Field | Value |
|---|---|
| Model | Qwen/Qwen3-0.6B at pinned revision c1899de289a04d12100db370d81485cdf75e47ca |
| Hardware | Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal |
| Engine | omoe MLX public `mlx_lm.generate` product path |
| Workload | batch 1, 512 prompt tokens, 128 decode tokens, max context 2048, greedy no-think |
| External anchor | Ollama 0.32.3 BF16 GGUF, exploratory only |

## Goal

Continue direct MLX/Metal optimization beyond the staged `gemv-projection` candidate. All performance experiments must use direct locked A/B measurements; do not invoke `quiescent_metal_measure.py` or any sidecar. A candidate must pass `omoe.gate_mlx` and its negative control before being considered for merge.

## Success metrics

1. Primary: direct same-process product A/B median post-first ms/token; target ≥5% reduction or clear the 20.08 ms/token anchor.
2. Correctness: teacher-forced gate ≥98%, Paris, batch/prefix regression, negative control convicted.
3. Do not claim a strict product WIN from exploratory measurements alone; record host contention and protocol limits.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 4 |
| max_wall_hours | 8 |
| auto_merge | false |
| min_e2e_gain | 0.05 |
| max_consecutive_stops | 3 |

## Starting phase

Phase 2 TPOT / B=1 decode ceiling. Reuse the accepted public path, the cached-norm-rope seams, and the staged gemv-projection branch; do not re-run rejected universal QKV fusion or the failed full-context RoPE preallocation without a new measured premise.

## Explicit constraints

- Never edit the oracle, gate, harness, or acceptance semantics.
- Direct measurements must be serialized with `flock /tmp/ane-m1pro-metal.lock`.
- No sidecar, no quiescent admission wait, and no background host monitor.
- Keep all candidate artifacts in the worker worktree `evidence/`, never `runs/<slug>/`.

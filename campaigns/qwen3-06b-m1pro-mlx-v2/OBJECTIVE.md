# Objective — Qwen3-0.6B MLX/Metal v2

Target: Qwen/Qwen3-0.6B, Apple M1 Pro 14-core GPU, 16 GiB unified memory,
Metal/MLX BF16, B=1 decode and the frozen teacher-forced correctness suite.

The accepted public MLX path now includes independently verified RoPE-table
memoization. Continue optimization from that tip. The next campaign must use
the product A/B boundary or an explicitly synchronized runner benchmark, keep
the oracle/gate/workload immutable, and distinguish exploratory relaxed-host
measurements from strict product evidence. Prefer reuse of existing MLX/Metal
paths and measured host-dispatch headroom. Do not claim a speed win without an
unchanged candidate-specific gate and a paired A/B result.

The Mac is a single accelerator: workers may implement in parallel, but all
Metal measurements and gates must serialize through `/tmp/ane-m1pro-metal.lock`.
Use the SoundMind venv; do not install or upgrade packages.

Budget: at most 3 workers in the first fan-out, 6 total tasks, 8 wall hours,
and a 5% end-to-end win bar. Archive rejects and preserve variants.

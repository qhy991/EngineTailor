# Objective — Qwen3-0.6B M1 Pro exact-v2 recovery

Recover one authoritative stock `mlx_lm.generate_step` denominator for the
fixed Qwen3-0.6B Apple M1 Pro deployment target. This is a measurement-only
continuation of the exhausted `qwen3-0.6b-m1pro-mlx` campaign, not a speed
campaign.

## Fixed target

- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`, official BF16 weights.
- Hardware: Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal 4.
- Runtime: immutable SoundMind venv, MLX 0.31.2 and mlx-lm 0.31.3.
- Workload: B=1 greedy `/no_think`, prompt 512, output 128,
  max-context 2048.
- Primary metric: exact-generation-stream-drained post-first milliseconds per
  token, two warmups plus five raw repeats.
- Accelerator lock: `/tmp/ane-m1pro-metal.lock`.

## Required outcome

Dispatch only M2V:
`qwen3-06b-m1pro-mlx-exact-v2-quiescent`. It must use the owner-landed stock
benchmark and protected quiescence sidecar unchanged, retain every raw host and
benchmark sample, and finish with exactly one of:

- `BASELINE_TRUSTED exact_v2_ms_per_token=<value>` after sidecar
  `MEASURED_EXACT_BASELINE`, child `MEASURED_STOCK_EXACT`, stable raw samples,
  complete provenance, and unchanged positive gate plus convicted negative
  control; or
- `BASELINE_UNTRUSTED reason=<reason>` with verdict STOP.

No source edit, speed candidate, custom Metal kernel, role-headroom claim, or
performance WIN is legal in this recovery campaign. A trusted denominator is
necessary but not sufficient to initialize the prepared saturation campaign:
that later campaign also requires independently measured, non-overlapping
product-role headroom of at least 5%.

## Budget and concurrency

- One worker task, at most three hours wall time.
- Manager and worker backend: Claude Code
  `claude-opus-4-8[1m]`, effort `xhigh`.
- One physical Metal accelerator; no concurrent benchmark or gate.
- Integration policy is archive-only. The supervisor independently runs
  contract guard, smoke, and the unchanged gate.

# Objective — Qwen3-0.6B on Apple M1 Pro with MLX

## Fixed target

- Model: `Qwen/Qwen3-0.6B`, official BF16 weights first.
- Hardware: one Apple M1 Pro, 14-core GPU, 16 GiB unified memory.
- Runtime: MLX / Metal candidate; existing PyTorch `omoe.model.Qwen3` remains
  the sacred reference oracle.
- Workload: batch 1 local chat/decode, greedy and deterministic,
  `/no_think`, prompt 512 tokens, output 128 tokens, maximum context 2048.
- Primary product metric: stock `mlx_lm.generate_step` post-first
  milliseconds per token, lower is better, median of 5 after two warm-ups.
- Acceptance: teacher-forced top-1 agreement >=98% against the PyTorch
  reference trajectory, plus Paris, split-prefill, batched regression, and a
  convicted negative control. A performance claim additionally needs a
  same-session paired product-path A/B; custom correctness-runner timing is
  diagnostic only.

## Campaign goal

First establish a trusted and repeatable MLX baseline. Then ship a default-on
optimization only when the full gate passes and the paired median improves by
at least 5%. Stop when the measured candidate budget is exhausted, the SLA is
met, or profiling shows no remaining >=5% recoverable share.

This is an ASSISTED deployment cell, not an H1/CUDA claim. Quantized 8-bit or
4-bit weights are a later semantic-class phase: they require the BF16 safety
oracle and a quality-evaluation artifact in addition to the latency gate.

## Budget

- `max_parallel_workers`: 3 Codex workers.
- `max_tasks`: 8.
- `max_wall_hours`: 24.
- `min_e2e_gain`: 0.05.
- `max_consecutive_stops`: 3.
- Per optimization task: <=4 hours and <=3 candidates.

The Mac has one physical Metal GPU. Workers may inspect and implement in
parallel, but every benchmark and gate command must acquire
`/tmp/ane-m1pro-metal.lock`. The manager/supervisor receives the same path via
`ANE_ACCELERATOR_LOCK`; parallel Metal timings without this lock are invalid.

## Phases

1. `correctness_baseline`: M0 trusted MLX runner/gate/negative-control
   bring-up and repeat-5 baseline.
2. `path_bringup`: synchronize MLX lazy execution, cache/tokenizer/revision
   manifests, and identify avoidable conversions or graph breaks.
3. `tpot`: profile B=1 decode and fan out only independent candidates whose
   measured zero-cost ceiling is >=5%.
4. `ttft`: prefill/first-token work only after decode is characterized.
5. `batched`: optional; not part of the primary deployment SLA.
6. `quant`: 8-bit/4-bit only with quality evaluation and BF16 safety floor.
7. `saturation`: roofline/closure argument.

## Metal versus CUDA evidence boundary

Transfer only mechanisms, never measured conclusions:

- Portable hypotheses: teacher-forced validation, revision pinning,
  warm-up/repeat discipline, QKV or gate-up fusion, prefix reuse, shape
  specialization, and selective quantization.
- Must be re-measured on Metal: fusion benefit, launch reduction, graph
  capture/compile effects, precision choice, batch scaling, and memory
  bandwidth ceilings.
- CUDA-only implementation evidence does not transfer: CUDA Graphs, PTX/SASS,
  warp occupancy, Triton/FlashInfer/DeepGEMM kernels, HBM rooflines, Nsight
  kernel metrics, and CUDA launch counts.
- Metal-specific evidence must account for MLX lazy evaluation (`mx.eval` or
  synchronization), `mx.compile`, unified-memory pressure, command-buffer
  behavior, and any custom Metal kernel.

CUDA recipes may nominate a candidate when their preconditions are stated,
but cell 11 records its own baseline, profile artifacts, variants, gate
results, and EXPERIENCE/recipe transfer notes.

## Environment

Use:

`$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`

It contains Python 3.11 arm64, PyTorch 2.12.1 with MPS, MLX,
`mlx-lm 0.31.3`, safetensors, tokenizers, and huggingface-hub. Do not replace
PyTorch or MLX during a worker run. The shared venv is immutable while workers
are active: any missing dependency is a STOP/escalation to one Phase-0 owner,
who repairs, re-runs smoke, and freezes the environment before the next
parallel fan-out.

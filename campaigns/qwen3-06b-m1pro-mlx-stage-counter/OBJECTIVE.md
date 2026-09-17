# OBJECTIVE — Qwen3-0.6B / M1 Pro / MLX stage-counter attribution

## Owner goal and legal cell

- **Cell:** `14`
- **Status:** **OPEN**; the standing owner goal is optimization to the M1 Pro
  hardware limit.
- **Backlog:** `M4SC`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-w6-gptq`, terminal and archived.
- **Changed precondition:** the previous device-timestamp campaign measured an
  owned synthetic command buffer and could not attribute the shipping MLX
  graph. A fresh capability probe now proves that this Apple M1 Pro exposes
  the independent timestamp counter set at compute **stage boundaries**. A
  real compute pass produced a 10,375 ns counter interval that exactly matched
  its completed command buffer's 10.375 us GPU interval. MLX 0.31.2 also
  exposes `MLX_MAX_OPS_PER_BUFFER`; setting it to zero commits after each
  primitive evaluation, permitting a deliberately perturbative primitive-level
  diagnostic in an isolated subprocess. That split is not the shipping
  schedule and cannot by itself authorize headroom or a product claim.

This campaign is a measurement discriminator first. It may dispatch a product
candidate only if the counter surface independently calibrates and admits a
coherent, implementation-addressable bucket worth at least 5% of the same
target's locked product wall.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | one Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind venv: Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Engine | `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Locked product anchor | 11.117 ms/token; gate 127/128, sequential B4 64/64, split 2/2, Paris |
| External anchor | Ollama Q8_0 14.030 ms/eval-token and 15.317 ms/wall-token |

## Mandatory first task — actual-MLX primitive attribution

Build a task-local Objective-C++ interposer and Python driver; do not rebuild
or modify the shared MLX wheel.

1. Load before MLX and interpose only the concrete Metal device, command
   buffer, and compute-encoder methods needed to:
   - preserve the kernel function name when MLX creates a compute pipeline;
   - replace MLX's compute-pass construction with a descriptor carrying one
     shared timestamp counter buffer;
   - resolve start/end stage samples only after the command buffer completes;
   - record kernel names, counter timestamps, command-buffer
     `GPUStartTime/GPUEndTime`, status, and exact process/environment
     provenance to JSONL.
2. Run only in an instrumented subprocess with
   two explicitly separated modes:
   - **natural encoder mode:** retain MLX's default command-buffer policy and
     attach stage samples to the unmodified concurrent compute passes;
   - **split diagnostic mode:** set `MLX_MAX_OPS_PER_BUFFER=0` to associate
     one completed buffer with one primitive evaluation.
   The shipping process, default variant, model weights, MLX wheel, gate,
   oracle, and product benchmark remain unchanged.
3. Prove the hardware boundary in the tool output:
   `stage_boundary=true`, `dispatch_boundary=false`, timestamp set present,
   all resolved samples finite/monotonic/non-error, and counter duration
   consistent with completed command-buffer GPU duration.
4. Calibrate **natural encoder mode** with five balanced identical-default A/B
   rounds. Each round must trace the same warmed decode region and preserve
   every sample. Require aggregate counter-duration B/A median in
   `[0.98, 1.02]` and population ratio CV at most 5%. No retry, sample deletion,
   or post-hoc regrouping.
5. Run split diagnostic mode only after natural mode calibrates. Attribute the
   exact shipping W8 graph by stable kernel-name/shape category and repeated
   layer sequence. Report raw command buffers, category totals, dispatch
   counts, per-token counter duration, shares of the same-session
   uninstrumented product wall, and the instrumentation slowdown separately.
   Every split-derived category is labeled **diagnostic-only** because ending
   the encoder after each primitive changes batching, fences, hazards, cache
   behavior, and concurrency. Capture-layer or split-mode wall time is never a
   product metric.
6. A category may cross the admission boundary only through a second,
   pre-registered measurement under MLX's **natural encoder policy**: either an
   actual correct candidate or a shape/dependency-preserving diagnostic
   counterfactual must reduce the complete natural stage-counter interval by at
   least 0.55585 ms/token in the same five-round balanced protocol. A split
   category total, kernel count, or inferred sum is insufficient.

The measurement ENABLE bar is a calibrated natural-mode true-null plus at
least one coherent bucket confirmed under the natural encoder policy at
`0.55585 ms/token` (5% of 11.117 ms/token), with a specific Metal/MLX mechanism
capable of removing it. Split-mode time, kernel presence, and dispatch count
alone are not headroom.

## Conditional successor

Only after the first task is independently verified may the manager register
and dispatch one successor. It must attack exactly the admitted bucket and
pre-register a stable direct-product WIN of at least 5%. The unchanged
teacher-forced gate/control and balanced six-block product A/B remain the sole
acceptance authority. No measured bucket means no successor and a
`CLOSED-SATURATION` proposal.

CUDA persistent-grid, device-wide atomic barriers, W4/W6 quality retries,
role/layer-mask search, tied-table calibration redraws, host-wall role timing,
and generic ICB experiments remain excluded unless the new counter evidence
itself satisfies the 5% admission bar.

## Correctness, noise, and safety

- Every Metal/model command holds `/tmp/ane-m1pro-metal.lock`.
- Smoke before and after every edit. Independent verification runs guard,
  smoke, and the unchanged default `python -m omoe.gate_mlx` plus the exact
  negative control.
- The interposer must fail closed when stage counters are unsupported, a
  sample is `MTLCounterErrorValue`, timestamps regress, the command buffer
  errors, or output provenance is incomplete.
- The report must explicitly state that M1 Pro does not support
  dispatch-boundary counter sampling. It may not emulate per-dispatch authority
  by splitting encoders.
- It may compile only into a worktree/task-local temporary directory using the
  installed Command Line Tools. No Xcode install, pip mutation, shared-wheel
  edit, site-packages write, private trace-format parser, or committed
  `.gputrace`/weight artifact.
- The 2 GiB diagnostic `.gputrace` created during capability discovery is
  temporary and is not campaign evidence; the counter JSONL must be compact
  and reproducible.

## Scope and budget

- Preferred exact source paths:
  `vendor/mlx_stage_counter/metal_stage_counter.mm`,
  `scripts/mlx_stage_counter_profile.py`, and
  `tests/test_mlx_stage_counter_profile.py`.
- At most 2 tasks, 12 wall-hours, 1 active worker, and 1 STOP. The first task
  is measurement-only; the second is conditional and dependent.
- Manager and workers: Codex `gpt-5.6-sol`, reasoning effort `xhigh`, standard
  service tier, Fast mode disabled.

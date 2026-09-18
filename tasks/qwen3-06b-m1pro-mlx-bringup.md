---
task_slug: qwen3-06b-m1pro-mlx-bringup
model: Qwen/Qwen3-0.6B
hardware: Apple M1 Pro 14-core GPU, 16 GiB unified memory, Metal 4
workload: B=1 greedy /no_think, prompt=512, output=128, max-context=2048
primary_metric: synchronized_decode_ms_per_token
metric_direction: lower
benchmark_command: "flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048 --warmup 2 --repeats 5"
benchmark_repeats: 5
guardrail_command: "flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048"
noise_budget: calibration only; report all samples
metric_level: L1
cell: 11
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: M0
backlog_status: ELIGIBLE
win_bar: infrastructure SLA; no performance WIN
headroom_citation: target-path coverage is 0%; BACKLOG M0
budget_limit: <=4h wall; zero performance candidates
gate_module: omoe.gate_mlx
gate_command: "flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048"
precision: bf16
fp8_baseline_attr:
---

# TASK: Bring up the trusted Qwen3-0.6B MLX/Metal path

This is an owner-authorized **infrastructure/calibration bootstrap**, not a
performance optimization task. It intentionally uses the legacy dispatch
contract because `omoe.gate_mlx` does not yet exist on trusted `main`; after
this work is owner-reviewed and landed, all optimization tasks must use strict
task-contract v1.

## 1. Fixed target

- Model: `Qwen/Qwen3-0.6B`, official BF16 weights. Pin and report the exact HF
  revision/snapshot used by both implementations.
- Hardware: Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal 4.
- Candidate runtime: MLX / `mlx-lm 0.31.3`.
- Sacred oracle: the unchanged PyTorch reference path in
  `omoe/model.py`; do not change its semantics, the tokenizer contract, or an
  existing judge.
- Workload: B=1, greedy `/no_think`, prompt=512, output=128,
  max-context=2048.
- Primary metric: synchronized decode ms/token, lower is better, median of 5
  after warm-up.
- Worker budget: <=4 hours, no performance candidates. Finish once trusted
  infrastructure, baseline, and profile evidence are complete.
- Out of scope: CUDA, training, Qwen3-4B, quantization, custom Metal kernels,
  or claiming a speedup.

Environment:

```bash
source $HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/bin/activate
export ANE_MODEL_DIR=Qwen/Qwen3-0.6B
export ANE_ACCELERATOR_LOCK=/tmp/ane-m1pro-metal.lock
export TMPDIR=/tmp/ane-mlx
```

Do not upgrade or replace PyTorch, MLX, or mlx-lm. The current shared
environment has PyTorch 2.12.1/MPS and MLX/`mlx-lm 0.31.3`. If the unchanged
`python -m omoe.smoke` needs a small missing service dependency such as
`uvicorn`, you may install only that missing dependency into this supplied
environment, and must record the exact change.

## 2. Deliverables

Build the smallest reviewable trusted substrate:

1. An MLX runner/backend that loads the pinned Qwen3-0.6B model, performs
   deterministic prefill/decode, exposes logits for teacher forcing, and
   synchronizes lazy work before timing.
2. `omoe.gate_mlx`:
   - drives PyTorch and MLX with the same reference token trajectory;
   - reports per-step top-1 agreement and requires >=98%;
   - includes the Paris probe, prefix regression, and a small batched
     regression (sequential evaluation is acceptable if the MLX baseline API
     is B=1-only, but the semantic comparison must remain);
   - records one synchronized median-of-5 baseline metric;
   - supports `--negative-control`, deliberately corrupts the candidate, and
     exits successfully only when the gate convicts it;
   - prints an unambiguous `GATE PASS` only when all positive stages pass.
3. `omoe.bench_mlx`, sharing the gate's exact workload and reporting warm-up,
   five raw samples, median, tokens/s, peak memory if available, model
   revision, package versions, and hardware.
4. A Metal/MLX profile path or report artifact that names the top 1–3 wall/op
   roles and a recoverable share. Do not use Nsight, NCU, CUDA events, CUDA
   Graphs, or CUDA rooflines. Account explicitly for `mx.eval`/synchronization,
   graph compilation/warm-up, unified-memory allocation, and command-buffer
   submission.
5. Focused tests for CLI/config/trajectory helpers that do not require model
   weights. Update smoke only by adding imports/harness coverage without
   weakening any existing check.
6. `docs/MLX-METAL.md` documenting setup, exact commands, artifact format, and
   why Metal evidence is a distinct campaign from CUDA.

New gate/bench/profile files are trusted infrastructure and therefore expected
to trigger the protected-path guard on this bootstrap branch. Do not weaken or
edit `orchestrate/guard.py` to hide that. The owner will review and land the
infrastructure before strict optimization dispatch.

## 3. Commands and acceptance SLA

Every model-bearing command must serialize on the one physical Metal GPU:

```bash
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx \
  --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048

flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx \
  --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 --max-context 2048 \
  --negative-control

flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx \
  --model Qwen/Qwen3-0.6B --prompt-tokens 512 --steps 128 \
  --max-context 2048 --warmup 2 --repeats 5
```

The infrastructure SLA is:

- unchanged repository smoke PASS;
- positive MLX gate PASS with >=98% teacher-forced top-1;
- Paris, prefix, and batched guards PASS;
- negative control convicted;
- five synchronized timing samples with a reported median;
- profile artifact names measured roles and headroom;
- no performance WIN claim.

If full 512/128 is blocked by download, memory, or a genuine framework
incompatibility, minimize it with 64/32 for diagnosis but do not call the SLA
complete. Record the blocker and finish `STOP`, preserving useful substrate.

## 4. Evidence and implementation rules

- Read `PHILOSOPHY.md`, `AGENTS.md`, `recipes/INDEX.md`, `EXPERIENCE.md`, and
  `.agents/skills/omoe-profiling/SKILL.md` first. The profiling skill's
  evidence-before-speedup principle transfers; its CUDA commands do not.
- Run `python -m omoe.smoke` before edits and after every edit.
- Reuse `mlx-lm` public APIs and official Qwen3 model support before writing
  any local model implementation.
- Never time unevaluated lazy graphs. Warm compilation/caches separately and
  synchronize the measured interval.
- Do not compare free-running token strings as the correctness authority.
- Keep downloads/cache bounded and report disk use; do not duplicate weights
  without a demonstrated need.
- Make code and tests surgical. Do not touch the user's `paper/` files.

## 5. RESULT and finish

Write `RESULT.md` with:

- target, revision, environment, and exact commands;
- smoke before/after;
- positive gate stages and top-1 numerator/denominator;
- negative-control conviction;
- all five timing samples and median;
- profile roles/recoverable shares;
- files added, known limitations, and the first measured >=5% candidate
  families (or explicitly none);
- recipes consulted and whether their preconditions transferred;
- verdict `ENABLE` only if the entire infrastructure SLA is met, otherwise
  `STOP` or `FAIL`; never `WIN`.

Commit all task changes and `RESULT.md`, then print exactly:

`TASK-DONE qwen3-06b-m1pro-mlx-bringup`

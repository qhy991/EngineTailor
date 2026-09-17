# OBJECTIVE — Qwen3-0.6B / M1 Pro / MLX Metal hardware-limit continuation

## Owner-authorized campaign cell

- **Cell:** `14`
- **Status:** **OPEN** (owner continuation on 2026-07-28).
- **Backlog:** `M4R`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-codex56-ultra`, terminal and archived.
- **Premise:** continue toward the hardware limit through a **distinct measured
  mechanism**. Do not rerun the archived MegaKernel candidate merely to obtain a
  favourable sample, and do not replay a previously rejected implementation
  without a changed, measured precondition.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | one Apple M1 Pro, 14-core GPU, 16 GiB unified memory, Metal |
| Engine | current omoe native MLX default, initially `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Current locked evidence | default gate 127/128, sequential B4 64/64, split 2/2, Paris; 11.117 ms/token in the latest default-path gate |
| External reference | Ollama Q8_0: 14.030 ms/eval-token and 15.317 ms/wall-token |

## Goal

Ship another **stable ≥5% direct product-path decode-latency improvement** over
the current native default, with `python -m omoe.gate_mlx` passing and the
negative control convicted. If no such lever remains within budget, close with
a measured hardware-floor argument rather than a speculative speed claim.

The Manager owns direction choice after reading the current tip and archived
evidence. Two mechanisms are presently eligible for discrimination:

1. **Custom Metal quantized MLP MegaKernel.** The exact-shape interleaved
   roofline in `runs/mlx-decode-roofline-attribution/RESULT.md` measured the
   current W8-to-W4 incremental savings for fused `gate_up` plus `down` as
   approximately `0.400 + 0.224 = 0.624 ms/token`, or **5.61%** of the latest
   11.117 ms/token anchor. MLX W4 reaches only 64–73% of its byte ratio because
   it is dequant-limited; that rejects assuming byte-linear scaling, but does
   not rule out a custom fused W4 GEMV/dequant/SwiGLU Metal implementation.
   Re-census W8 versus native W4 on the current tip first. A custom kernel is
   legal only if the measured current-tip gap still clears 5%, and it must beat
   the native MLX W4 microbaseline before model integration.
2. **Residual-add/RMSNorm MegaKernel variance mechanism.** The archived
   width-specialized candidate is gate-green and reported a `0.867428` headline
   ratio, but failed its frozen product stability bar. Its product block-ratio
   CV was 11.120%; the two accepted true-null runs already have block-ratio CVs
   about 4.78% and 6.92%. First determine from existing raw samples whether the
   excess is candidate-specific or an instrument/host floor. This is
   read-only/measurement work, not permission to rerun the same candidate. It
   may reopen implementation only if it produces a distinct measured mechanism
   that explains or bounds the variance under unchanged workload and judge
   semantics.

The Manager may choose a different direction only after a fresh current-tip
profile identifies a coherent recoverable share of at least 5%.

## Correctness and benchmark contract

- The reference oracle, gate, harness, workload, and teacher-forced acceptance
  semantics are immutable.
- Primary acceptance metric: direct same-process product A/B median post-first
  milliseconds per token, lower is better.
- Every Metal/model timing and gate command is serialized with
  `flock /tmp/ane-m1pro-metal.lock`.
- Gate floor: at least 98% teacher-forced top-1, sequential B4 at least 63/64,
  split-prefill 2/2, Paris, and negative-control conviction. Record the exact
  current baseline before judging the candidate; no correctness count may
  regress below the task's pre-registered floor.
- No sidecar, admission wait, sample deletion, retry for a favourable draw, or
  post-hoc relaxation of a task bar.
- Memory is disclosure-only unless execution becomes unsafe on 16 GiB.
- Keep every attempted implementation as a named default-OFF variant with its
  e2e VERDICT. Only a supervisor-verified stable WIN may become default-ON.

## Phase and budget constraints

- Reuse archived Phase-0/Phase-1 evidence where it is still bit-for-bit
  applicable; refresh only changed or missing facts.
- Run independent code/research work in parallel when useful, but this machine
  has one physical Metal accelerator: competing timings are forbidden and all
  measurements serialize on the shared lock.
- At most 4 dispatched tasks, 24 wall-hours, 2 parallel workers, and 2
  consecutive sub-bar STOPs.
- Auto-merge is allowed only for supervisor-verified `WIN + default_on=true` or
  a gate-green strategic substrate `ENABLE` with a concrete consumer.
- Stop when the budget fires or all freshly measured coherent buckets fall
  below 5%.

## Agent configuration

Manager and Workers use Codex `gpt-5.6-sol`, reasoning effort `xhigh`, standard
service tier. Codex Fast mode is disabled.

## Explicit exclusions

- No edits to the reference oracle, gate, harness, `bench_*`, or `profile*`
  acceptance semantics in an ordinary candidate task.
- No package installation or mutation of the shared SoundMind environment while
  workers are active.
- No CUDA performance numbers transferred to Metal; CUDA sources may supply
  mechanisms only.
- Preserve all unrelated dirty paper, figure, and run files in the main
  worktree.

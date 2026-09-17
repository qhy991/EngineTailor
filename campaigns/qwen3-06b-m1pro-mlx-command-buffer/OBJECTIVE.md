# OBJECTIVE — Qwen3-0.6B / M1 Pro / MLX command-buffer aggregation

## Owner goal and legal cell

- **Cell:** `14`.
- **Status:** **OPEN**; the owner has continued the standing goal of reaching
  the M1 Pro hardware limit.
- **Backlog:** `M4CB`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-stage-counter`, terminal, independently
  verified, and archived with no default change.
- **Changed scheduling premise:** the predecessor's valid natural-policy trace
  now exposes the complete shipping schedule, even though its identical-default
  timing null was too noisy for category attribution. All 40 traced decode
  tokens contain 1,046 dispatches and 21 command buffers. Twenty buffers end at
  approximately 51 dispatches and one carries the tail. MLX 0.31.2 chooses
  `max_ops_per_buffer=50` for `applegpu_g13s` and commits only after
  `buffer_ops > max_ops`. This exact structural match identifies an untested,
  public, process-start scheduling control. Repository history contains no
  complete-product A/B of a coarser shipping command-buffer policy.

This campaign tests one fixed single-variable policy. It is not a retry of the
failed stage-counter null, a generic ICB/MegaKernel experiment, or permission
to change the model graph.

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

Peak memory, load time, and TTFT must be reported. Per owner policy, increased
memory is disclosure-only; steady-state decode latency is the primary metric.

## Measured headroom and mechanism

The archived actual-MLX trace provides a structural and numerical bound:

- all 40 shipping decode-token arms have 21 command buffers and 1,046
  dispatches;
- the device counter-duration median is 9.5315205 ms/token and the matching
  instrumented wall median is 12.9571 ms/token;
- the measured wall-minus-device envelope is 3.4201 ms/token;
- removing ten of the twenty intermediate submit boundaries needs a net
  recovery of only 0.55585 ms/token, or 55.585 microseconds per removed
  boundary, to clear the locked 5% bar.

The 3.4201 ms envelope is an upper bound, not promised recoverable work.
`async_eval` and streaming command-buffer submission may already overlap CPU
encoding with GPU execution. Only the direct product A/B below can establish a
win.

## One fixed candidate

Arm A leaves both MLX scheduling variables unset. Arm B sets exactly:

```text
MLX_MAX_OPS_PER_BUFFER=100
MLX_MAX_MB_PER_BUFFER=<unset>
```

The value 100 is frozen before dispatch. It should reduce the op-threshold
schedule from 21 command buffers toward approximately 11 while retaining
streaming submission. Do not sweep 51–99, 101+, change the MB threshold, or
try a second setting after seeing timing. If the candidate remains near 21
buffers because the default 50 MiB threshold takes control, report that
mechanism and STOP; it is evidence for a separately owner-authorized future
premise, not permission to mutate this task.

## Required process-isolated product A/B

MLX reads and caches these environment controls when its device is created, so
the existing same-process product A/B cannot switch the policy honestly.

1. Reuse the public generation entrypoint, generation stream, accepted native
   variant, workload construction, and metric definitions. Add a surgical
   process-isolated product runner; do not edit the existing product benchmark,
   gate, oracle, or harness semantics.
2. Arm A and B must be clean long-lived child processes. Install each arm's
   frozen environment before the first `mlx` import/device construction, load
   the model once, and execute serially under one parent-held accelerator lock.
   No simultaneous Metal work is legal.
3. Use two warmups per arm and exactly six balanced blocks, alternating
   `ABBA` and `BAAB` three times each. Preserve every request, child stdout/
   stderr, exit status, schedule position, raw timing, provenance, and policy
   value. No retry, sample deletion, reordering, or post-hoc regrouping.
4. The product WIN bar is candidate/accepted post-first decode
   ms/token `<=0.950`, all six paired block effects negative, population ratio
   CV `<=3%`, and TTFT/request-e2e regression `<=3%`. A cross-process startup
   or model-load interval is reported separately and never enters decode
   timing.
5. Reuse the archived stage-counter interposer only as a mechanism check in
   separate diagnostic child runs. It must show the actual full-product
   command-buffer count for both policies and preserve 1,046 dispatches/token.
   Counter time and instrumented wall are not acceptance metrics, and the
   predecessor's failed natural-null timing is not rerun.

## Correctness and graduation

- Before product timing, run the unchanged candidate policy through
  `python -m omoe.gate_mlx` and its exact negative control. Minimum quality is
  main `>=126/128`, sequential B4 `>=63/64`, split-prefill `2/2`, Paris, and
  control `0/128 + 0/64`.
- Scheduling must not alter weights, arithmetic, token selection, model
  variants, cache semantics, prompt construction, or public generation
  symbols. Any mismatch is FAIL.
- Only after the fixed candidate passes both gate/control and the formal
  process product A/B may it become default-on. Graduation must apply the
  policy before any MLX device construction, retain a documented environment
  kill switch that restores MLX defaults, and fail closed if MLX was already
  initialized with a different policy.
- After graduation, independently re-run guard, smoke, unchanged gate/control,
  the direct process product A/B, and
  `scripts/bench_progress.sh --omoe-only --note <slug>`. A product winner that
  is not reproducibly default-on is not a WIN.
- Keep a named scheduling-variant registry and one-block VERDICT for the tested
  policy whether it wins or stops.

## Safety, scope, and stop rules

- Every model or Metal command holds `/tmp/ane-m1pro-metal.lock`.
- Smoke before and after every edit. The SoundMind venv, MLX wheel,
  `site-packages`, model snapshot, oracle, gate, harness, and existing benchmark
  remain immutable.
- Preferred source scope is one new process product runner, one scheduling
  policy/bootstrap module, focused tests, and the existing variant registry.
  A task-local copy of the archived interposer may be reused without changing
  its semantics.
- A gate/control miss, unchanged or invalid command-buffer mechanism,
  product B/A above 0.950, any non-negative block, CV above 3%, protected
  regression, shared-environment mutation, or scope drift is terminal STOP.
- No favorable retry, larger op threshold, MB-threshold change, W4/W6 redraw,
  residual/RMSNorm remeasure, generic ICB, custom Metal MegaKernel, or
  CUDA-derived synchronization scheme is authorized.

## Campaign budget and agents

- One task, one fixed candidate, at most 8 wall-hours, one formal product draw,
  one STOP budget, one active worker, and auto-merge only for an independently
  verified `WIN + default_on=true`.
- Phase 0 is recorded as a measured compatibility skip from the archived
  predecessor; the task attacks floor item `1.2`, MLX command-buffer execution
  path maturity, as the portable scheduling analogue.
- Manager and worker: Codex `gpt-5.6-sol`, reasoning effort `xhigh`, standard
  service tier, Fast mode disabled.
- Preserve all unrelated dirty paper, exporter, quantization-substrate, test,
  and run files in the main worktree.

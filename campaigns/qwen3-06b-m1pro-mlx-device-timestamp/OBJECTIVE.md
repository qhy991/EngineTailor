# OBJECTIVE — Qwen3-0.6B / M1 Pro / MLX device-timestamp successor

## Owner-authorized campaign cell

- **Cell:** `14`
- **Status:** **OPEN** (owner continuation on 2026-07-29).
- **Backlog:** `M4T`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-metal-limit`, terminal and archived.
- **Premise:** continue toward the hardware limit through the predecessor's
  repository-recorded changed-precondition trigger: device-side per-role
  timing. Do not rerun the archived noisy W4/W6 host-wall profiles, the
  residual/RMSNorm MegaKernel, or any other parked candidate without first
  satisfying its exact reopen trigger.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | one Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind venv: Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Engine | current native default `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Locked evidence | gate 127/128, sequential B4 64/64, split 2/2, Paris, control convicted; latest default-path gate 11.117 ms/token |
| External reference | Ollama Q8_0: 14.030 ms/eval-token and 15.317 ms/wall-token |

## Goal and mandatory order

Develop a trustworthy device-time attribution surface, then ship another
**stable >=5% direct product-path decode-latency improvement** only if that
surface admits a coherent W4 or W6 consumer. If no scope passes, close with a
stronger device-timed hardware-floor result.

1. **Measurement substrate first.** Build a measurement-only native extension
   against the exact installed MLX 0.31.2 backend headers and
   `libmlx.dylib`. It may read command-buffer
   `GPUStartTime/GPUEndTime`; it must not modify the shared venv or become a
   product/default execution path. Pin Python/MLX versions, device architecture,
   dylib hash, and relevant header hashes.
2. **Calibrate before interpreting.** Require positive monotonic device
   durations no larger than synchronized wall, five-round timer CV <=5%, and a
   balanced W8-vs-W8 true-null ratio in `[0.98, 1.02]` with ratio CV <=5%.
   Failure is `STOP DEVICE_TIMER_UNSTABLE`; do not fall back to host wall and
   claim a quantization result.
3. **Attribute real roles.** Time real packed Qwen weights for q/k/v/o,
   `gate_up`, `down`, and lm-head, with each arm isolated to one owned command
   buffer and enough repeated complete role passes for stable device duration.
   Use the same immutable BF16 sources and accepted affine W8 packing to derive
   W4/W6 group-size 64/128 arms.
4. **Consumer is conditional and separate.**
   - W4: both `gate_up` and `down` must be faster than W8 in all five rounds,
     each ratio CV <=5%, and summed device saving / same-session native-default
     wall >=5%.
   - W6: a non-empty coherent role scope must have every role faster than W8
     in all five rounds, each ratio CV <=5%, and summed device saving /
     same-session native-default wall >=5%.
   Only the best admitted scope may become a later model candidate. It still
   must pass the unchanged gate/control and balanced direct product A/B.

## MegaKernel findings that constrain the search

- CUDA cooperative-grid persistent kernels are mechanism references only.
  Metal on this target has no documented device-wide cooperative barrier or
  forward-progress contract; atomic spin grid barriers and whole-model
  multi-threadgroup persistence are excluded.
- A direct two-stream packed-W8 prefetch capacity probe was negative:
  the realistic 28-layer baseline measured about 4.0--4.8 ms, an empty
  per-layer cross-stream dependency about 13.2 ms, and stride-32 weight
  prefetch about 15.3 ms. Cross-queue synchronization alone exceeds the entire
  recoverable window, so no prefetch model candidate is authorized.
- Compute ICB support is disclosure-only. It becomes a direction only if the
  timestamp substrate independently proves a static decode role has >=5% e2e
  encode/submit headroom and an ICB microprototype removes enough of it.
- Device-resident multi-token buffering changes the public streaming-latency
  boundary; mlx-lm already uses one-token asynchronous lookahead. It is outside
  this fixed SLA.

## Correctness and benchmark contract

- The reference oracle, gate, harness, workload, and teacher-forced acceptance
  semantics are immutable.
- Every Metal/model command is serialized with
  `flock /tmp/ane-m1pro-metal.lock`.
- Smoke before and after every edit. The measurement ENABLE also runs
  `python -m omoe.gate_mlx` to prove the default path remains green.
- Product acceptance, if a consumer exists, is direct same-process balanced
  schema-v2 A/B: two warmups/arm, six ABBA/BAAB blocks, lower
  post-first-token ms/token is better, stable >=5% required.
- Gate floor: main >=126/128, sequential B4 >=63/64, split-prefill 2/2, Paris,
  and negative-control conviction; no accepted count may regress below the
  current task's freshly measured baseline.
- No sidecar, admission wait, sample deletion, favourable retry, or post-hoc
  relaxation. Memory is disclosure-only unless unsafe on 16 GiB.

## Scope and budget

- Preferred substrate paths:
  `vendor/mlx_timestamp_probe/**`,
  `scripts/mlx_device_qmm_timestamps.py`, and focused tests. The Manager must
  enumerate exact paths in each task contract; no glob is valid there.
- Do not edit protected oracle/gate/harness/bench/profile semantics, installed
  packages, or unrelated dirty paper/figure/run files.
- At most 3 dispatched tasks, 24 wall-hours, 2 parallel workers, and 2
  consecutive sub-bar STOPs. Only one Metal measurement may run at a time.
- Strategic auto-merge of the measurement substrate requires supervisor guard,
  smoke, gate, stable timer calibration, an explicit consumer or a durable
  device-floor result, and no default-path regression. Product auto-merge
  requires `WIN + default_on=true`.

## Agent configuration

Manager and Workers use Codex `gpt-5.6-sol`, reasoning effort `xhigh`, standard
service tier. Codex Fast mode is disabled.

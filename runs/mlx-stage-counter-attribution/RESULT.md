---
slug: mlx-stage-counter-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: natural_stage_counter_confirmed_bucket_saving_ms_per_token
metric_before: 0.0
metric_after: 0.0
metric_direction: higher
sla_target: 0.55585
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: Natural stage-counter null was centered but its 9.134% ratio CV exceeded the 5% limit, so split attribution and admission were illegal.
---

# MLX stage-counter attribution

## Verdict

**STOP — `NATURAL_NULL_UNSTABLE`.** The preregistered five-round true-null
median B/A ratio was `1.0059975495`, inside `[0.98, 1.02]`, but the population
CV of the five round ratios was `0.0913444709` (9.134447%), above the 5% limit.
Per the frozen decision tree, the split diagnostic was not run, no category was
nominated, and no natural-policy admission draw was legal. The primary metric
therefore remains `0.0 ms/token`, below the `0.55585 ms/token` ENABLE SLA.

This task made no product/default/model-weight change. It added a task-local,
subprocess-only measurement substrate, but the task's explicit measurement SLA
did not pass, so `strategic_merge` is false. There were no legacy-contract
warnings or unresolved contract fields.

## Memory, evidence, and hypothesis

The consulted recipes changed the candidate menu as follows:

- `weight-only-w8-scoped-by-m-metal=HELD`: the shipping
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` W8 scope and default
  were preserved; no broad quantization retry was attempted.
- `decode-m1-gemv-vs-e2e-hbm=HELD`: the prior M1 decode evidence says isolated
  BF16 GEMV work is not a sufficient e2e lever, so this run measured the actual
  natural MLX schedule rather than substituting an op microbenchmark.

The inherited calibrated headroom was host graph build/submit
`10.407 ms/token` (67.5% of wall) and projection GEMVs `7.314 ms/token`
(47.4%). A prior W8-to-W4 MLP estimate reached `0.624 ms/token` (5.61%) and
8.980% apparent savings, but its 24.06–48.41% CV was non-authoritative.

Falsifiable hypothesis: public Metal stage-boundary timestamp counters,
collected on the actual shipping graph without changing MLX's natural encoder
policy, would produce an identical-default five-round B/A median in
`[0.98,1.02]` with population ratio CV at most 5%; only then could a coherent
bucket be tested against the independent `0.55585 ms/token` admission bar.
The centering clause held, but the stability clause falsified the hypothesis.

`omoe.profile`/`profile_ops` evidence above named the available headroom before
implementation. This Apple/Metal target required device-counter timing at the
actual graph altitude; CUDA `nsys`/`ncu` were not applicable.

## Fixed target and provenance

- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`; seven-file model manifest
  `052d8c0b8c31f61d79bcbbcca49c85414118746986773d57fb6a56f58e5a0c09`.
  The trusted runner's model identity manifest was
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`;
  weights were 311 BF16 tensors / 751,632,384 elements.
- Workload: B=1 greedy/no-think, prompt 512, output 128, max context 2048,
  default variant `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`.
- Hardware: Apple M1 Pro, 14-core `applegpu_g13s`, 16 GiB unified memory,
  Metal 4; macOS 26.0 build 25A354, arm64.
- Python: 3.11.2 from the immutable
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv`.
  Packages: MLX 0.31.2, mlx-lm 0.31.3, huggingface-hub 1.20.1,
  safetensors 0.8.0, tokenizers 0.22.2, torch 2.12.1, transformers 5.12.1.
- Environment: `CUDA_VISIBLE_DEVICES=0`,
  `TMPDIR=/tmp/ane-stage-counter-runtime`, the exact pinned
  `ANE_MODEL_DIR`; both `MLX_MAX_OPS_PER_BUFFER` and
  `MLX_MAX_MB_PER_BUFFER` were unset in natural mode. Every model/Metal
  command held `/tmp/ane-m1pro-metal.lock`.
- Loaded images:
  `mlx/core.cpython-311-darwin.so` SHA-256
  `40c0025e2d1029636d137ef2c8ef332ec6e20cfd2db4ed68b921f4f46c44e434`
  and `mlx/lib/libmlx.dylib` SHA-256
  `2ee6fbd32ff22e22e1301ebe3c3bece95584104ff9cbc900513d41a095211bbd`.
  The 375-file MLX header tree hash was
  `d57051550374573bcfe540f1deaae66265cfe267804dc1a3ff48e9b3472a5e3d`.
- Compiler/SDK: Apple clang 16.0.0 (`clang-1600.0.26.6`), macOS SDK 15.2.
  The full environment, `otool -L` records, header sentinels, model-file
  hashes, source hashes, build command, and system display report are frozen
  in the target manifest.

The CUDA-oriented generic vendor probe was deliberately not run: the portable
venv policy explicitly forbids that probe unless TASK targets CUDA. Its
manifest record is `ran=false` with reason
`portable-venv policy forbids the CUDA-oriented vendor probe on this explicitly
MLX/Metal target`. No package or stock site-package was changed.

## Measurement implementation and capability

Worker commit: `c3636c1` (`Add MLX Metal stage-counter attribution substrate`).
Authorized source files and SHA-256:

- `vendor/mlx_stage_counter/metal_stage_counter.mm`:
  `b94f04f7fb011541e77d33943e2a1c56a33b82405a6911c548b6e001498df081`
- `scripts/mlx_stage_counter_profile.py`:
  `29cc358846caca8a0eac4fbc7ece9ca6e8eb9ec03a769f5f93f84bf5b83a3f25`
- `tests/test_mlx_stage_counter_profile.py`:
  `a381881099c9efc465294738a93dc9a7be4ae2f8904ff772fb2ed417ec3b0c0f`

The task-local build command was:

```text
/Library/Developer/CommandLineTools/usr/bin/clang++ -std=c++20 -O2 -g0 -dynamiclib -fobjc-arc -fblocks -Wall -Wextra -Werror -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX15.2.sdk -framework Foundation -framework Metal vendor/mlx_stage_counter/metal_stage_counter.mm -o /private/tmp/ane-stage-counter-runtime/omoe-mlx-stage-counter/596b367e610f668845ff/libmlx_stage_counter.dylib
```

Build stdout/stderr were empty. The 123,656-byte dylib SHA-256 was
`8ef3c783bfee862decf45b54509fc83f78177312ee6f59e940514e728f069cb6`.
It was injected only into clean measurement subprocesses.

| Capability | Result |
|---|---:|
| Timestamp counter set | true |
| Stage-boundary sampling | true |
| Dispatch-boundary sampling | false |
| Device / queue | `AGXG13XDevice` / `AGXG13XFamilyCommandQueue` |
| Command buffer / encoder | `AGXG13XFamilyCommandBuffer` / `AGXG13XFamilyComputeContext` |
| Shared counter capacity | 4,096 samples |
| Per formal arm | 21 command buffers, 21 encoders |
| Per formal round | 168 command buffers/encoders, 8,368 dispatches, 66 pipelines |

The interposer preserves pipeline function names and records kernel sequence,
grid/threadgroup metadata, encoder and command-buffer identity, status/error,
stage timestamps, independent `GPUStartTime/GPUEndTime`, and frozen
round/arm/order provenance. It resolves counters only from command-buffer
completion callbacks and fails closed on unsupported counters/stages, error
sentinels, nonmonotonic/nonfinite intervals, command-buffer errors, missing
correlation, or sample exhaustion.

## Baseline and correctness authorities

No default-path source changed.

| Check | Before implementation | Final |
|---|---:|---:|
| Uninstrumented product baseline median | 12.442748 ms/token | formal unchanged baseline 12.623977 ms/token |
| Positive gate main | 127/128 | 127/128 |
| Positive gate sequential B4 | 64/64 | 64/64 |
| Positive gate split-prefill | 2/2 | 2/2 |
| Paris probe | PASS | PASS |
| Gate timing median | 12.505318 ms/token | 12.502542 ms/token |
| Negative control main / B4 | 0/128, 0/64 | 0/128, 0/64; CONTROL PASS |

Formal baseline samples were
`[12.437001, 12.623977, 12.831651, 12.754481, 12.612015] ms/token`
(median `12.623977`, 79.214 tokens/s, 2,457,325,268-byte peak).
Final gate samples were
`[12.736920, 12.392842, 12.502542, 12.627587, 12.436617] ms/token`
(median `12.502542`, 79.984 tokens/s, 2,457,325,436-byte peak).
The exact negative-control command deliberately rolled logits and was
convicted by both teacher-forced stages.

## Formal natural true-null

The exact contract command was invoked once. Each of five clean round
subprocesses performed two full warmups and then froze the same final decode
position (position 126, context 639). A and B were the identical shipping
default, with alternating position-balanced orders `ABBABAAB`, `BAABABBA`,
`ABBABAAB`, `BAABABBA`, `ABBABAAB`.

The independent consistency rule was frozen before the formal run:

```text
one encoder/command buffer:
abs(counter_ms - (GPUEndTime - GPUStartTime) * 1000)
  <= max(0.005 ms, 0.02 * gpu_ms)

multiple encoders:
sum(counter_ms) <= gpu_ms + the same tolerance
```

All 840 resolved encoder intervals were finite, positive, monotonic,
non-error, and within tolerance. Across the 40 arm aggregates, the largest
absolute difference between summed counter duration and summed independent
command-buffer GPU duration was only `0.000331 ms`.

Every natural arm is preserved below. `counter`, `GPU`, and instrumented wall
are milliseconds for the one frozen token; every row aggregates exactly 21
raw encoder/command-buffer records. Those per-encoder raw records remain in
the JSONL artifact.

| Round-position-arm | Counter ms | Independent GPU ms | Abs diff ms | Instrumented wall ms |
|---|---:|---:|---:|---:|
| r0-0-A | 7.159957 | 7.159958 | 0.000001 | 10.721000 |
| r0-1-B | 7.895500 | 7.895417 | 0.000083 | 11.291708 |
| r0-2-B | 9.248167 | 9.248250 | 0.000083 | 13.245416 |
| r0-3-A | 8.010293 | 8.010417 | 0.000124 | 11.561125 |
| r0-4-B | 7.102541 | 7.102500 | 0.000041 | 10.519875 |
| r0-5-A | 9.338501 | 9.338667 | 0.000166 | 12.865541 |
| r0-6-A | 9.031167 | 9.031208 | 0.000041 | 12.010125 |
| r0-7-B | 10.715209 | 10.715208 | 0.000001 | 13.818083 |
| r1-0-B | 8.057125 | 8.057042 | 0.000083 | 11.649542 |
| r1-1-A | 10.125294 | 10.125542 | 0.000248 | 13.285666 |
| r1-2-A | 9.590585 | 9.590708 | 0.000123 | 12.968167 |
| r1-3-B | 7.960832 | 7.960750 | 0.000082 | 11.393000 |
| r1-4-A | 7.955919 | 7.956083 | 0.000164 | 11.425958 |
| r1-5-B | 7.973166 | 7.973125 | 0.000041 | 11.098250 |
| r1-6-B | 7.965126 | 7.965167 | 0.000041 | 11.071334 |
| r1-7-A | 9.570247 | 9.570000 | 0.000247 | 13.108375 |
| r2-0-A | 7.991293 | 7.991458 | 0.000165 | 11.717958 |
| r2-1-B | 7.873789 | 7.873542 | 0.000247 | 11.480709 |
| r2-2-B | 10.073125 | 10.073083 | 0.000042 | 13.409166 |
| r2-3-A | 9.492794 | 9.492917 | 0.000123 | 12.766500 |
| r2-4-B | 9.338083 | 9.338042 | 0.000041 | 12.623416 |
| r2-5-A | 11.101500 | 11.101500 | 0.000000 | 14.031500 |
| r2-6-A | 9.692376 | 9.692458 | 0.000082 | 12.946042 |
| r2-7-B | 11.822544 | 11.822708 | 0.000164 | 14.690291 |
| r3-0-B | 11.905917 | 11.905958 | 0.000041 | 15.533875 |
| r3-1-A | 10.086332 | 10.086250 | 0.000082 | 13.675000 |
| r3-2-A | 11.321876 | 11.321958 | 0.000082 | 14.744791 |
| r3-3-B | 8.315459 | 8.315583 | 0.000124 | 10.996083 |
| r3-4-A | 10.215707 | 10.215708 | 0.000001 | 13.186167 |
| r3-5-B | 10.092837 | 10.093083 | 0.000246 | 13.531958 |
| r3-6-B | 7.929039 | 7.928708 | 0.000331 | 11.133333 |
| r3-7-A | 10.384419 | 10.384583 | 0.000164 | 13.341791 |
| r4-0-A | 9.997710 | 9.997917 | 0.000207 | 13.184833 |
| r4-1-B | 7.328127 | 7.328333 | 0.000206 | 10.766167 |
| r4-2-B | 10.079919 | 10.080083 | 0.000164 | 13.520916 |
| r4-3-A | 10.623003 | 10.623292 | 0.000289 | 14.088375 |
| r4-4-B | 11.461418 | 11.461458 | 0.000040 | 15.088083 |
| r4-5-A | 9.174374 | 9.174375 | 0.000001 | 12.588708 |
| r4-6-A | 9.865586 | 9.865833 | 0.000247 | 13.485834 |
| r4-7-B | 11.267790 | 11.267667 | 0.000123 | 14.705875 |

Round aggregates:

| Round/order | A values ms | A median | B values ms | B median | B/A |
|---|---|---:|---|---:|---:|
| 0 / ABBABAAB | 7.159957, 8.010293, 9.338501, 9.031167 | 8.520730 | 7.895500, 9.248167, 7.102541, 10.715209 | 8.571834 | 1.005998 |
| 1 / BAABABBA | 10.125294, 9.590585, 7.955919, 9.570247 | 9.580416 | 8.057125, 7.960832, 7.973166, 7.965126 | 7.969146 | 0.831816 |
| 2 / ABBABAAB | 7.991293, 9.492794, 11.101500, 9.692376 | 9.592585 | 7.873789, 10.073125, 9.338083, 11.822544 | 9.705604 | 1.011782 |
| 3 / BAABABBA | 10.086332, 11.321876, 10.215707, 10.384419 | 10.300063 | 11.905917, 8.315459, 10.092837, 7.929039 | 9.204148 | 0.893601 |
| 4 / ABBABAAB | 9.997710, 10.623003, 9.174374, 9.865586 | 9.931648 | 7.328127, 10.079919, 11.461418, 11.267790 | 10.673855 | 1.074731 |

Round ratios were
`[1.0059975495, 0.8318162802, 1.0117819128, 0.8936011362, 1.0747314544]`.
Their median was `1.0059975495`; population CV was `0.0913444709`.

## Split, admission, and product interpretation

The natural null failed first, so split mode was **not run** and its summary is
`null`. Consequently there are no split raw/category totals to report; any
such labels would in all cases have been diagnostic-only, never headroom.
No actual candidate or shape/dependency-preserving natural-policy
counterfactual could be legally preregistered, so `admission.legal=false`,
`draw_run=false`, and no favorable redraw or retry occurred.

The instrumented natural wall median was `12.957104 ms/token` versus the
unchanged uninstrumented product median `12.623977 ms/token`, a separate
slowdown ratio of `1.0263885` (+2.63885%). Instrumented wall was not used as a
product metric or as a substitute for counter duration.

## Evidence artifacts, validation, and budget

- Formal raw JSONL:
  `evidence/mlx-stage-counter-attribution.jsonl`, 10,368,085 bytes,
  SHA-256 `9ea60328bbc90045d4881f385bfbcd5256e8ee35bc97c3a6340a9dc1500102d9`.
- Summary:
  `evidence/mlx-stage-counter-attribution-summary.json`, 77,623 bytes,
  SHA-256 `58843aef16ece414b8717208f6ed59e43a2820b3a0e25b0ad5d1637915eb2d3e`.
- Target manifest:
  `evidence/mlx-stage-counter-attribution-summary-target-manifest.json`,
  file SHA-256
  `bdf3e9e17994436ec7da8ee34f455f23302e2e95f94f53b8c0bcc94febfe7d7d`;
  canonical internal manifest SHA-256
  `0fb3fc29e02c4ef9607454805b895c48d2608a7149cbda7b7b8a7c0bf4fde93f`.

Validation:

- `python -m omoe.smoke`: PASS before editing, after every edit, and final.
- `python -m pytest -q tests/test_mlx_stage_counter_profile.py`: 25 passed.
- `python -m py_compile scripts/mlx_stage_counter_profile.py`: PASS.
- `git diff --check` / staged boundary and protected-path checks: PASS.
- `python -m orchestrate.task_contract TASK.md --strict`: PASS.
- `python -m omoe.gate_mlx`: GATE PASS with all required stages.
- Exact front-matter negative control: CONTROL PASS.

Formal cost was one benchmark invocation, five natural rounds, zero split
runs, zero admission draws, and `137.324374 seconds` inside the <=7-hour
budget. The acceptance cost was one final positive gate and one exact negative
control. No product candidate was attempted after the stop condition.

This measurement substrate is not an `Op` implementation, and the TASK did not
authorize an independently swappable product candidate; the variants
dict/VERDICT-docstring requirement is therefore not applicable.

No new recipe is warranted. This is an outcome—the preregistered natural-null
stability bar failed—not a new mechanism that predicts transfer beyond the
already-consulted timer/noise evidence.

Reopen only with a concrete independent stage-counter or scheduling
precondition that makes the same frozen natural-policy true-null protocol
achieve ratio CV <=5% while retaining complete stage coverage and independent
GPU-duration consistency. More retries, more repetitions, host-wall
substitution, post-hoc regrouping, or split-mode counts do not reopen it.

TASK-DONE mlx-stage-counter-attribution

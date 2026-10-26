---
slug: m4ctx-final-tip
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 66.60215664958841
metric_after: 66.5270910472813
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: metal-shader-registration-history=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: m4ctx-final-tip
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Final-tip A/A measurement complete with ten valid blocks and usable twins; gate and control pass; semantic outputs match; API timing does not establish recoverable scheduling headroom.
direction_evidence: RESULT.md,runs/m4ctx-final-tip/bench-context/bench-context.json,runs/m4ctx-final-tip/gate.log,runs/m4ctx-final-tip/control.log,runs/m4ctx-final-tip/semantic/receipt.json,runs/m4ctx-final-tip/profile-summary.json,runs/m4ctx-final-tip/host-device.json
direction_reopen_trigger: A separately authorized source-bound diagnostic that distinguishes CPU service and GPU progress could resolve the remaining causal uncertainty; no redraw is authorized by this report.
summary: STOP measurement complete at unchanged verified integration tip; no source admission or speedup claim.
---

# Final integrated-tip measurement

The archive-only measurement is complete. Verdict STOP is the TASK-mandated
outcome for this final A/A anchor. No tracked source changed and no source commit
was made. HEAD remains the immutable dispatch base
f6691d814fb26a98e79973d0bcaf942a907c7853. Independent supervisor verification and
archival remain separate from this worker report. No campaign saturation or
hardware-qualified delivery is claimed.

## Fixed target and preparation

Qwen/Qwen3-0.6B BF16 uses snapshot c1899de289a04d12100db370d81485cdf75e47ca on
Apple M4, applegpu_g16g, 16 GiB. The immutable environment is MLX 0.31.2,
mlx-lm 0.31.3 and torch 2.12.1. No package or checkpoint changed. The workload
is the pinned real-document 1024/4096/16384-token suite, greedy 128-token output,
batch one and fresh KV per request. Both engine arms select fusion.

.task-contract.json has no legacy warnings or unresolved benchmark arguments.
The current campaign and task were running with no closure marker at this turn's
start. The trusted preflight returned not_configured. There is no external best
endpoint in this package. The prior independently green receipt for
79d425e636e1ba171f192226d7618b393daf90d9 and its trusted merge bind the selected
integration tip. See semantic-preparation.json and probe-preparation.json.

This turn performed exactly one bounded measurement, the production host/device
probe. Earlier turns' benchmark, gate/control, semantic collection and profiles
are retained unchanged. Their dated reports remain historical partial reports.
This report supersedes their pending-work descriptions, not their raw evidence.

## Registered benchmark

The one permitted run used the TASK-authorized sandbox launcher. It ran in the
foreground in one native turn, holding both Metal locks itself, from
19:24:54Z to 20:14:31Z on 2026-10-25. Its exit code was zero.

```sh
python -u runs/m4ctx-final-tip/bench_launcher.py run --out runs/m4ctx-final-tip/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

The launcher only supplies the TASK-approved ancestor-query substitution.
Its SHA256 is 99118536e21f969ddf55b2a73572a67cec1ca5f54d4558830719c484c1e781e5.

BENCH REJECT for no admitted TPOT gain is the expected A/A outcome. There are
10 valid blocks and 3 void blocks from 13 attempts, with 20 valid timed visits
per arm per tier. Both TPOT and TTFT twins are usable. The paired TPOT gain is
0.169369%, p=0.0966796875, below the registered statistical admission condition.
The TPOT twin gain is 0.020131%, p=0.5. The TTFT twin gain is 0.030522%,
p=0.2158203125. Both metrics report no_cell_regression=true.

| Context | Metric | Baseline | Candidate | Twin | Stock MLX |
|---|---|---:|---:|---:|---:|
| 1024 | tpot_ms | 14.611394 | 14.613517 | 14.595647 | 14.737057 |
| 1024 | ttft_ms | 318.351167 | 318.492750 | 318.304083 | 329.059125 |
| 4096 | tpot_ms | 18.545660 | 18.551089 | 18.543388 | 18.676932 |
| 4096 | ttft_ms | 1683.676625 | 1686.851667 | 1686.394188 | 1710.783230 |
| 16384 | tpot_ms | 33.445102 | 33.362485 | 33.379871 | 33.608566 |
| 16384 | ttft_ms | 14487.562375 | 14464.299937 | 14469.841126 | 14904.416938 |

All values are milliseconds and medians of valid visits. The front-matter
suite metric is the sum of the three tier medians, following the campaign's
reporting convention. Baseline 66.602157 becomes candidate 66.527091 ms. It is
not the paired admission statistic and is not a same-source speedup.
Visit-sum ranges are 66.405622 to 67.314344 ms for baseline and 66.363365 to
67.239292 ms for candidate. Raw paired samples are in bench-context/bench-context.json.

| Metric | Arm / MLX | 1K | 4K | 16K |
|---|---|---:|---:|---:|
| tpot | baseline | 0.990007573 | 0.993926203 | 0.998785340 |
| tpot | candidate | 0.990315763 | 0.994766423 | 0.992761374 |
| ttft | baseline | 0.967870861 | 0.982976927 | 0.971027406 |
| ttft | candidate | 0.968750399 | 0.986092721 | 0.969650050 |

These are registered medians of per-block geometric ratios, not ratios of the
preceding displayed medians. tokens_ok=true. Engine tokens matched the trusted
session loop, while stock MLX free-running tokens differed at all three tiers.
No stock-token parity claim is made.

The harness recorded contended=false, one-minute load 2.1704 to 3.8574 and zero
thermal pressure. Its arm-blind rule voided blocks 2, 4 and 11 for swap-out/used
swap increases. Net swap growth was 186.69 MiB, below 4 GiB. Minimum free disk
was 94.228 GiB. The 12 GiB process guard stayed active and no resource stop
occurred. bench-round.md retains all twin statistics and contamination details.

## Numerical and semantic correctness

Both exact gate commands ran once under both Metal locks and exited zero.

```sh
python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion
python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion --negative-control
```

GATE PASS reports 108/109 Chinese and 112/113 English teacher-forced agreements,
220/222 overall, or 99.099%, above 98%. CONTROL PASS convicted all corrupted
predictions, 0/109 Chinese and 0/113 English. The gate's separate synchronized
adapter median was 16.091524 ms/token over five samples. It is not suite_tpot_ms.
Full evidence is in gate.log, control.log, their exit files and gate-round.json.

The trusted mlx-m4ctx semantic collector compared this exact tip against frozen
public baseline bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada. The original corpus
was reused, not regenerated. Reviewer Codex /root, m4ctx-final-semantic-03 read
all 16 complete pairs and recorded case-by-case reasoning in semantic/review.json.
All token IDs, text and stopping behavior are identical. All answers stop at EOS,
none reaches the cap and none has replacement or unexpected control characters.
The validator printed SEMANTIC REVIEW ACCEPTED and exited zero. This turn
rechecked all receipt artifact digests and reused that unchanged review.

The original and candidate share factual errors, including the Hogwarts house,
Voldemort and breakfast examples documented in semantic-round.md. Exact parity
establishes no new regression in this suite, not factual correctness. pairs.json
SHA256 is 948c9db664e5ba562f9edddfbf89bf1f03518d0104b1051e0d83f44382eb6c7a.
Frozen original.json SHA256 is
f6ac662ace80412bce28e927b87f6c3186cbafe56365b6975fe081d6284c85b8.

## Registered profiles

Both commands completed once under both Metal locks.

```sh
python -m enginetailor.models.mlx.profile --candidate-variant fusion --prompt-tokens 1024 --max-context 1152 --steps 128 --output runs/m4ctx-final-tip/profile-1k.json
python -m enginetailor.models.mlx.profile --candidate-variant fusion --prompt-tokens 16384 --max-context 16512 --steps 128 --output runs/m4ctx-final-tip/profile-16k.json
```

| Tier | Cold prefill ms | Warm prefill ms | Steady median ms/token | Five-sample range |
|---|---:|---:|---:|---:|
| 1K | 807.261 | 324.612 | 16.577328 | 16.334164 to 16.973532 |
| 16K | 15627.858 | 14797.792 | 35.620013 | 35.490736 to 36.201254 |

The separate barriered phase diagnostic gives these largest wall roles.

| Tier | Role | Mean ms/token | Diagnostic wall share |
|---|---|---:|---:|
| 1K | sync_wait_ms | 11.453674 | 70.42% |
| 1K | async_schedule_ms | 3.736961 | 22.97% |
| 1K | lazy_graph_build_ms | 1.072221 | 6.59% |
| 16K | async_schedule_ms | 27.724562 | 71.02% |
| 16K | sync_wait_ms | 9.849190 | 25.23% |
| 16K | lazy_graph_build_ms | 1.457276 | 3.73% |

These registered tools use synthetic engineering prompts, 512-token prefill and
MlxSession, not the production generator. The raw hardware text incorrectly
says M1 Pro, while environment.mlx_device correctly identifies Apple M4.
Raw files are preserved. No GPU kernel attribution was collected. The emitted
hypothetical host/control ceilings are not measured removable savings and are
not used to close directions. profile-round.md explains the timing boundaries.

## Production host/device probe

The unchanged production generate_tokens ran in one process on the pinned 1K
and 16K real-document prompts. Each tier used one full warmup and one measured
128-token request. The run took 43.043 seconds, below the 15-minute limit.
Both Metal locks protected it. All output tokens match the registered benchmark.
The observer records graph construction through async_eval return and consecutive
yield timestamps. There are 125 steady one-submission pairs per tier. Startup,
double-submit and drain samples remain in the raw data.

| Tier | Median graph build ms | Median async call ms | Median build + submit ms | Median wall ms | Median paired margin ms |
|---|---:|---:|---:|---:|---:|
| 1K | 1.170458 | 13.375500 | 14.521000 | 14.535208 | 0.011417 |
| 16K | 1.246667 | 32.056250 | 33.318167 | 33.342791 | 0.021167 |

Host build-plus-submit is below wall for 125/125 pairs at each tier. Mean margins
are 0.016563 and 0.020326 ms, just 0.1130% and 0.0605% of mean wall. The paired
margin median differs from subtracting the displayed medians.

The literal below-wall hypothesis holds, but the interval is nested inside the
yield interval. This tiny remainder does not establish that the engine is
physically device-bound. async_eval elapsed time can include runtime scheduling,
submission and device-progress waits. No CPU service-time or GPU-busy evidence
separates those components. Recoverable scheduling headroom remains unresolved;
no speedup, hardware ceiling or frontier closure follows from this probe.

Evidence is host-device.json, host-device-validation.json, host-device.log and
host_device_probe.py. probe-round.md gives ranges and exact boundaries. Peak RSS
was 1,794,719,744 bytes and peak MLX allocation was 3,836,608,628 bytes. Swap
stayed at 2808.31 MiB and disk stayed above 94 GiB. These counters do not show a
resource failure. The model process closed normally.

## Judgment, memory and handoff

Measured facts are the complete A/A draw, usable twins, numerical/control passes,
16 identical semantic pairs, both profiles and the production API intervals.
Same-source A/A variation is not an optimization. Runtime waiting is one possible
cause of long async_eval intervals; its share is unknown. GPU-busy time, physical
memory traffic and removable scheduling cost remain unknown. A separately
authorized diagnostic could resolve these unknowns. This report authorizes no
rerun and recommends or ranks no next optimization.

metal-shader-registration-history is NOT_APPLICABLE because no shader capture
ran. Its API-duration caution limits interpretation. ceiling-estimates-expire-
when-the-tip-moves is HELD as source-bound accounting discipline; final-tip
measurements replaced reliance on historical ceilings without claiming a new
physical ceiling. The read-only transfer note at
runs/m4ctx-final-probe-05/recipes/production-api-intervals.md records the local
measurement lesson and explicitly distinguishes it from independent acceptance.
No runtime variant was added. Existing VERDICT docstrings remain unchanged.

CPU smoke and the source guard pass. All worker-owned source remains at the
immutable dispatch commit, so there is nothing to commit. RESULT.md and runs/**
remain ignored or untracked. The native contract forbids background agents, so
no pstack cross-model trail reviewer ran. The deterministic supervisor retains
independent verification authority.

The GitHub Project README request again failed with HTTP 403/API rate limit;
project-readme-probe.err preserves the failure. Tracking metadata could not be
updated and no issue or PR was created. No credentials or environment-file
contents were printed. This failure does not change the frozen task scope.

Dispatch was 2026-10-25T19:19:25Z. The stricter contract deadline remains
21:19:25Z, with hard executor deadline 21:49:25Z. The caller-owned closure marker
was neither created nor modified. The only next action is the supervisor's
verification and archival of this terminal measurement.

TASK-DONE m4ctx-final-tip

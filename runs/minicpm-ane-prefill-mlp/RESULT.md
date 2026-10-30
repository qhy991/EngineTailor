---
slug: minicpm-ane-prefill-mlp
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in the shipped path; the unmerged candidate variant measured 2.25-3.78x longer long-prompt TTFT under swap pressure
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1517.62
metric_after: 2130.49
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ane-prefill-offload
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: A 39-program lifetime-resident ANE MLP set (2.94 GB own FP16 bytes) induced swapouts during both measured B passes and made both long-prompt TTFTs 2.25-3.78x the kill-switch mean instead of the predicted <=0.85x.
direction_evidence: RESULT.md,runs/minicpm-ane-prefill-mlp/stage-a.json,runs/minicpm-ane-prefill-mlp/stage-c.log,runs/minicpm-ane-prefill-mlp/stage-d.json,runs/minicpm-ane-prefill-mlp/screen/0-A.json,runs/minicpm-ane-prefill-mlp/screen/1-B.json,runs/minicpm-ane-prefill-mlp/screen/2-B.json,runs/minicpm-ane-prefill-mlp/screen/3-A.json
direction_reopen_trigger: a lifetime-bounded design (streamed layer programs, or a resident set small enough that swapouts stay flat through the measured pass) that then passes a fresh pre-registered arm screen with both long-case TTFT <=0.85x the kill-switch mean
summary: Stage A-C pass (L*=39, gate v2 GATE PASS), but the stage-D arm screen stops the task - both B arms swap-contaminated and long-prompt TTFT 2.25-3.78x the A mean.
---

# minicpm-ane-prefill-mlp - fused FP16 ANE prefill MLP, L*=39

Target authority: `.task-contract.json` (openbmb/MiniCPM5-2B BF16, revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 16 GiB, workload
agent-v1-b1-ctx4096-o256, batch 1, ctx<=4096, output<=256, fresh KV, native greedy).
Metric: `equal_category_geomean_request_latency_ms`, lower is better, one repeat.
Registered gate: `python -m enginetailor.models.minicpm.gate_v2_final --mode=gain`
plus `--negative-control`. Worker source commit: `b8993d94b7fcf17f88680b0fd564b79dddca21e5`
on `task/minicpm-ane-prefill-mlp` (2 files, +436). Base for the stage-D A role: the
candidate source with `ENGINETAILOR_MINICPM_ANE=0` (the same commit, kill switch on).

The pre-registered stage-D arm screen failed on its first condition (both B arms
swap-contaminated) and on its timing conditions (long-case TTFT 2.25-3.78x the A
mean; worst case-latency ratio 3.60 against a 1.03 guard). Stages E and F were not
run because stage D is the pre-registered predecessor of the semantic review and
of the one registered gain gate; the screen is explicitly never redrawn. No
admission is claimed and the tip path is unchanged.

## Implementation (committed)

`enginetailor/models/minicpm/ane_prefill.py` (new, 428 lines) + an 8-line hook in
`enginetailor/models/minicpm/candidate.py`. `LocalSeams.__init__` calls
`maybe_bind(seams, engine.model)` after the accepted seams synchronize; `close()`
releases the ANE models and restores the MLP classes before the seam restores.

- One fused FP16 Core ML program per layer: input scale 2^s_in, gate/up 1x1 convs
  (2048->6144), SiLU as `x * inverse(1+exp(-x))`, multiply, up->down power-of-two
  scale, down as two 3072-column K-split convs, inverse scale, FP16 output, tile 2048.
  Weights are read BF16 from the snapshot and cast exactly to FP16; host FP16 copies
  are dropped after load.
- Scales are the probe's fixed per-layer constants (`SCALES`); L* = all 42 layers
  minus {2, 3, 39}, fixed from the stage-A screens and hard-coded (`LAYERS`, 39 layers).
- Routing: only fresh-prefill MLP calls with rows >= 1024 on bound layers take the ANE
  path; decode, sub-1024-row prompts, layers outside L* and layers without an accepted
  program stay on the incumbent MLX path. Kill switch `ENGINETAILOR_MINICPM_ANE=0`
  builds no programs and binds nothing (default ON inside the candidate variant).
- Guard: scaled `max|x|` > 16384 or a non-finite FP16 output recomputes that whole
  layer call on the incumbent and increments a counter. The max is folded into the
  existing GPU handoff so it adds no host pass.
- Programs cached in `$TMPDIR/enginetailor-minicpm-ane-v1/`, keyed on SHA-256 of
  structure, kind, tile, scales, coremltools version, salt and the raw BF16 weight
  bytes. Load check: every non-const op on `MLNeuralEngineComputeDevice` and a warm
  Core ML median < 30 ms; up to 2 no-op-salt re-rolls, else the layer is left incumbent.

Construction summary on the committed source (stage C, cache warm):

```
[ane-prefill] layers_on_ane=39 loads=39 rerolls=0 fallbacks=0 own_fp16_bytes=2944401408 cache_hit=39 cache_miss=0 seconds=34.3
```

Own FP16 bytes = 2,944,401,408 (2.944 GB, <= the 3.2 GB limit). All 42 built programs
passed the placement check (all non-const ops on ANE), 0 re-rolls, 0 fallbacks; warm
Core ML median 16.06-17.40 ms per tile-2048 predict; on-disk package total 3.17 GB
outside the repo. BF16->FP16 cast: 0 non-finite values; 416,486 of 37.75M elements per
layer are inexact (subnormal underflow in `down_proj`; FP16 mantissa is wider than
BF16, so this is the only loss channel).

## Stage A - localization and group screens (measured)

One process, 192 s, 42 programs built under the lock; peak RSS 3.63 GB, swap growth
1200.6 MB; per-layer build/load windows appended to `runs/minicpm-ane-prefill-mlp/build-windows.json`.
On the exact in-engine MLP input of retrieve-en-exception (2029 rows) and
retrieve-zh-exception (2032 rows), fused ANE relative RMSE vs float64 is ~1.8e-3,
MLX FP16 GPU ~1.75e-3, incumbent MLX BF16 ~4.2e-3. Rank by d_k summed over the two
prompts (ties: larger bias):

| k | d_k(en) | d_k(zh) | d_sum | ANE RMSE | FP16 RMSE | BF16 RMSE | ANE bias | L* |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.410e-07 | 2.367e-07 | 4.777e-07 | 0.00179 | 0.00172 | 0.00317 | 0.0197 | yes |
| 1 | 3.595e-08 | 3.680e-08 | 7.275e-08 | 0.00121 | 0.00120 | 0.00214 | 0.0062 | yes |
| 2 | 3.624e-07 | 3.638e-07 | 7.262e-07 | 0.00182 | 0.00171 | 0.00382 | 0.0059 | no |
| 3 | 2.801e-07 | 2.905e-07 | 5.707e-07 | 0.00180 | 0.00172 | 0.00369 | 0.0154 | no |
| 4 | 2.606e-07 | 2.479e-07 | 5.085e-07 | 0.00182 | 0.00175 | 0.00396 | 0.0104 | yes |
| 5 | 2.069e-07 | 2.013e-07 | 4.082e-07 | 0.00180 | 0.00174 | 0.00381 | 0.0095 | yes |
| 6 | 1.851e-07 | 1.861e-07 | 3.712e-07 | 0.00198 | 0.00193 | 0.00391 | 0.0122 | yes |
| 7 | 5.370e-08 | 5.369e-08 | 1.074e-07 | 0.00053 | 0.00048 | 0.00098 | 0.0015 | yes |
| 8 | 1.284e-07 | 1.288e-07 | 2.572e-07 | 0.00142 | 0.00137 | 0.00469 | 0.0094 | yes |
| 9 | 2.053e-07 | 2.082e-07 | 4.135e-07 | 0.00179 | 0.00173 | 0.00392 | 0.0161 | yes |
| 10 | 1.658e-07 | 1.594e-07 | 3.251e-07 | 0.00177 | 0.00172 | 0.00363 | 0.0154 | yes |
| 11 | 1.747e-07 | 1.710e-07 | 3.457e-07 | 0.00178 | 0.00173 | 0.00371 | 0.0154 | yes |
| 12 | 2.013e-07 | 2.041e-07 | 4.054e-07 | 0.00181 | 0.00175 | 0.00398 | 0.0178 | yes |
| 13 | 2.383e-07 | 2.434e-07 | 4.817e-07 | 0.00182 | 0.00175 | 0.00427 | 0.0169 | yes |
| 14 | 1.924e-07 | 1.910e-07 | 3.833e-07 | 0.00180 | 0.00174 | 0.00400 | 0.0117 | yes |
| 15 | 2.182e-07 | 2.198e-07 | 4.380e-07 | 0.00183 | 0.00177 | 0.00430 | 0.0137 | yes |
| 16 | 2.213e-07 | 2.236e-07 | 4.450e-07 | 0.00182 | 0.00176 | 0.00422 | 0.0149 | yes |
| 17 | 2.108e-07 | 2.095e-07 | 4.203e-07 | 0.00181 | 0.00176 | 0.00409 | 0.0135 | yes |
| 18 | 2.212e-07 | 2.250e-07 | 4.462e-07 | 0.00182 | 0.00176 | 0.00413 | 0.0143 | yes |
| 19 | 2.432e-07 | 2.213e-07 | 4.646e-07 | 0.00183 | 0.00177 | 0.00438 | 0.0175 | yes |
| 20 | 2.435e-07 | 2.376e-07 | 4.812e-07 | 0.00183 | 0.00176 | 0.00424 | 0.0184 | yes |
| 21 | 2.123e-07 | 2.089e-07 | 4.212e-07 | 0.00182 | 0.00177 | 0.00415 | 0.0093 | yes |
| 22 | 2.362e-07 | 2.293e-07 | 4.654e-07 | 0.00179 | 0.00173 | 0.00409 | 0.0086 | yes |
| 23 | 2.240e-07 | 2.255e-07 | 4.495e-07 | 0.00183 | 0.00177 | 0.00427 | 0.0121 | yes |
| 24 | 1.964e-07 | 2.000e-07 | 3.964e-07 | 0.00182 | 0.00177 | 0.00413 | 0.0088 | yes |
| 25 | 2.158e-07 | 2.103e-07 | 4.261e-07 | 0.00182 | 0.00176 | 0.00424 | 0.0104 | yes |
| 26 | 1.877e-07 | 1.835e-07 | 3.712e-07 | 0.00181 | 0.00176 | 0.00408 | 0.0099 | yes |
| 27 | 2.247e-07 | 2.087e-07 | 4.334e-07 | 0.00183 | 0.00177 | 0.00418 | 0.0116 | yes |
| 28 | 1.742e-07 | 1.643e-07 | 3.385e-07 | 0.00180 | 0.00175 | 0.00391 | 0.0111 | yes |
| 29 | 2.114e-07 | 2.094e-07 | 4.208e-07 | 0.00182 | 0.00176 | 0.00425 | 0.0120 | yes |
| 30 | 2.061e-07 | 2.132e-07 | 4.194e-07 | 0.00182 | 0.00177 | 0.00431 | 0.0112 | yes |
| 31 | 2.224e-07 | 2.351e-07 | 4.576e-07 | 0.00182 | 0.00176 | 0.00427 | 0.0119 | yes |
| 32 | 2.385e-07 | 2.310e-07 | 4.695e-07 | 0.00184 | 0.00177 | 0.00439 | 0.0115 | yes |
| 33 | 2.352e-07 | 2.257e-07 | 4.609e-07 | 0.00183 | 0.00177 | 0.00434 | 0.0119 | yes |
| 34 | 2.412e-07 | 2.306e-07 | 4.719e-07 | 0.00183 | 0.00176 | 0.00428 | 0.0127 | yes |
| 35 | 2.336e-07 | 2.314e-07 | 4.650e-07 | 0.00184 | 0.00177 | 0.00438 | 0.0118 | yes |
| 36 | 2.341e-07 | 2.321e-07 | 4.662e-07 | 0.00183 | 0.00177 | 0.00431 | 0.0116 | yes |
| 37 | 2.675e-07 | 2.620e-07 | 5.295e-07 | 0.00184 | 0.00177 | 0.00431 | 0.0180 | yes |
| 38 | 2.675e-07 | 2.722e-07 | 5.397e-07 | 0.00184 | 0.00176 | 0.00421 | 0.0213 | yes |
| 39 | 2.719e-07 | 2.784e-07 | 5.503e-07 | 0.00184 | 0.00177 | 0.00424 | 0.0217 | no |
| 40 | 9.308e-08 | 9.403e-08 | 1.871e-07 | 0.00130 | 0.00127 | 0.00388 | 0.0130 | yes |
| 41 | 1.196e-07 | 1.190e-07 | 2.387e-07 | 0.00173 | 0.00169 | 0.00308 | 0.0167 | yes |

Group screens (numerics only, fixed order C1, C2, C3, C4; stop at the first strict pass):

| set | dropped | layers | gate_v2 | strict screen | max rms/budget | max worst/budget | long ANE calls |
|---|---|---|---|---|---|---|---|
| C1 | {2,3,39} | 39 | pass | pass | 0.9634 | 0.5253 | 78 (=39x2 prompts) |
| C2 | C1 + {38,37,4} | 36 | not run | not run | - | - | - |
| C3 | C1 + 9 more | 30 | not run | not run | - | - | - |
| C4 | C1 + 18 more | 21 | not run | not run | - | - | - |

C1 is L*. Counters in the same process prove the route: the 14 short cases made 0 ANE
calls (546 incumbent calls, 82,368 rows, every call < 1024 rows), while the two long
cases made 78 ANE calls / 78 tiles / 158,379 rows and 78 incumbent calls for layers
outside L*. No guard event fired. Decode never reaches the MLP wrapper (the accepted
compiled decode block bypasses it).

## Stage B - implementation and CPU checks

`python -m enginetailor.smoke` -> SMOKE PASS; `python -m enginetailor.models.minicpm.smoke`
-> "MiniCPM trusted scorer CPU smoke PASS (not target qualification)";
`runs/minicpm-ane-prefill-mlp/scripts/check_routing.py` -> ROUTING CHECKS PASS.
The check script covers: cache-key stability and changes with weights/scales/tile/
coremltools version/salt; 1023 rows, decode rows, unbound layers and layers without a
program stay incumbent; 2048 rows -> 1 tile, 2049 -> 2 tiles with zero padding beyond
T; a non-finite ANE output and a scaled max|x| above 16384 each return the incumbent
recomputation and increment the right counter; the kill switch binds nothing; the
fixed constants are T_MIN=1024, TILE=2048, |L*|=39. Log: `runs/minicpm-ane-prefill-mlp/stage-b-checks.log`.

Guard cost is not separately metered; the input max is folded into the existing
GPU handoff and the output exponent-bit test runs over the 8.4 MB FP16 tile on the
host. Zero guard events fired in stages A and C, and the cost is included in the
stage-D arm timings. Exact guard overhead: unknown.

## Stage C - full numerics screen (measured)

`gate_v2 run` on the committed source (log `runs/minicpm-ane-prefill-mlp/stage-c.log`):
**GATE PASS**, all 16 cases passed, `public_passes_anchors=true`,
`realistic_negatives_rejected=true`, `corrupt_rejected=true`, source commit
`b8993d94b7fcf17f88680b0fd564b79dddca21e5`, mlx 0.31.2 / mlx-lm 0.31.3.

| case | rms | budget | rms/budget | worst | worst/budget | conf flips | nonconf flips | v1 |
|---|---|---|---|---|---|---|---|---|
| tool-zh-search | 0.02790 | 0.02930 | 0.9524 | 0.03963 | 0.4935 | - | - | 25/25 |
| tool-en-read | 0.02960 | 0.03108 | 0.9524 | 0.05064 | 0.5000 | - | - | 21/21 |
| tool-zh-json | 0.02180 | 0.02289 | 0.9524 | 0.03290 | 0.5000 | - | - | 19/19 |
| tool-en-route | 0.02383 | 0.02578 | 0.9245 | 0.03813 | 0.4458 | - | - | 26/26 |
| code-zh-fix | 0.02061 | 0.02164 | 0.9524 | 0.03377 | 0.5000 | - | - | 25/26 |
| code-en-fix | 0.02137 | 0.02244 | 0.9524 | 0.04050 | 0.4300 | - | - | 44/44 |
| code-zh-review | 0.01796 | 0.01995 | 0.9001 | 0.02486 | 0.4237 | - | - | 20/20 |
| code-en-test | 0.01756 | 0.02089 | 0.8402 | 0.04756 | 0.5000 | - | - | 45/45 |
| retrieve-en-exception | 0.03117 | 0.03235 | 0.9634 | 0.07798 | 0.5253 | - | - | 42/42 |
| retrieve-zh-exception | 0.01917 | 0.02445 | 0.7844 | 0.02690 | 0.3369 | - | [19] | 33/33 |
| retrieve-en-summary | 0.03230 | 0.03416 | 0.9456 | 0.16192 | 0.4727 | - | [3, 34] | 41/41 |
| retrieve-zh-table | 0.03030 | 0.03478 | 0.8711 | 0.05068 | 0.4804 | - | - | 7/7 |
| history-zh-plan | 0.01770 | 0.01859 | 0.9524 | 0.02782 | 0.4710 | - | - | 35/36 |
| history-zh-correction | 0.01965 | 0.02064 | 0.9524 | 0.02626 | 0.5000 | - | - | 5/5 |
| history-en-plan | 0.01711 | 0.01919 | 0.8914 | 0.03023 | 0.3665 | - | [7] | 38/38 |
| history-en-correction | 0.01687 | 0.01817 | 0.9284 | 0.02089 | 0.4906 | - | - | 5/5 |

No confident flip; four non-confident flips in positions the incumbent's accepted FP16
screen already flips. v1 continuity en 262/262, zh 169/171 (reported, not gated here).
This screen is a pre-screen; it is not an admission and was not repeated.

## Stage D - arm screen (measured; decisive)

Four fresh processes in order A B B A under the common Metal lock, each run with the
trusted collector's own arm entry (`paired.py arm --source <worktree> --variant
candidate`), A arms with `ENGINETAILOR_MINICPM_ANE=0` and B arms with the default ON.
Screen directory `runs/minicpm-ane-prefill-mlp/screen/`, summary
`runs/minicpm-ane-prefill-mlp/stage-d.json`.

| arm | role | wall | construction | metric (ms) | peak MLX | swap used before->after | swapouts before->after | contaminated |
|---|---|---|---|---|---|---|---|---|
| 0-A | kill switch | 68 s | none | 1525.963 | 5.838 GB | 1469.7 -> 1469.7 MB | 8,841,413 -> 8,841,413 | no |
| 1-B | ANE ON | 134 s | 39 on ANE, 34.7 s | 2118.350 | 5.611 GB | 2950.9 -> 2613.8 MB | 9,028,889 -> 9,530,604 | **yes** |
| 2-B | ANE ON | 140 s | 39 on ANE, 33.2 s | 2142.628 | 5.611 GB | 2650.6 -> 2565.9 MB | 9,773,211 -> 10,175,807 | **yes** |
| 3-A | kill switch | 67 s | none | 1509.284 | 5.838 GB | 1453.6 -> 1421.6 MB | 10,178,822 -> 10,178,822 | no |

A mean metric 1517.62 ms (before), B mean 2130.49 ms (after), 1.40x worse in the
contaminated arms. Thermal pressure stayed 0 in every arm, and the two A arms bracket
the B arms without swapouts (A3 ran after both B arms with swapouts flat), so the
swapouts are caused by the B configuration, not by drift. The B process carries the
39 accepted Core ML programs (2.94 GB own FP16 weights plus their package pages) beside
the 5.6 GB MLX engine on a 16 GiB host; the measured passes page, and even the 14
short-prompt cases that provably make zero ANE calls are 1.00-1.86x slower.

Pre-registered rule (TASK section 1d):

| condition | measurement | result |
|---|---|---|
| (1) no contaminated B arm | both B arms grew swapouts during the measured pass | **fail** |
| (2) both long-case TTFT <= 0.85x the A mean, in both B arms | en: 10841/9048 ms vs 2630 ms (4.12x / 3.44x); zh: 5656/6266 ms vs 2650 ms (2.13x / 2.36x) | **fail** |
| (3) no case mean latency B/A > 1.03 | worst 3.597 (retrieve-en-exception); 15 of 16 cases > 1.03; best 1.0034 | **fail** |

Per-case mean latencies B/A (two arms each): tool-zh-search 1.198, tool-en-read 1.109,
tool-zh-json 1.406, tool-en-route 1.003, code-zh-fix 1.242, code-en-fix 1.068,
code-zh-review 1.224, code-en-test 1.004, retrieve-en-exception 3.597,
retrieve-zh-exception 3.118, retrieve-en-summary 1.223, retrieve-zh-table 1.857,
history-zh-plan 1.236, history-zh-correction 1.448, history-en-plan 1.149,
history-en-correction 1.457. Long-case TTFT B/A ratios by arm are in
`stage-d.json` (`retrieve-en-exception` 4.122 / 3.440; `retrieve-zh-exception` 2.135 / 2.365).

The design predicted ~21 ms per ANE layer from the probe's isolated layer timing; the
measured long case instead costs ~7.3 s more than the A mean over 39 layers (~187 ms
per layer), consistent with cold/paged program pages rather than the isolated timing.
This screen is not redrawn per the pre-registration.

## Stages E and F - not run

The semantic review (stage E) and the one registered gain gate plus negative control
(stage F) are gated on a passing stage D ("proceed to stage E only if..."). Stage D
failed conditions (1)-(3), so neither was run; running the registered gate would spend
the one allowed draw on a screen that is already stopped. No `GATE PASS` is claimed for
admission, no `CONTROL PASS` is claimed, and the negative control was not run.

## Measured facts, inferences, unknowns

Measured facts:
- All 42 fused programs build, place every non-const op on the ANE, warm at 16.06-17.40 ms
  per tile-2048 predict, and need 0 re-rolls / 0 fallbacks; 39 accepted for L*.
- The candidate variant is numerically admissible by gate v2 on all 16 cases
  (rms/budget <= 0.9634, worst/budget <= 0.5253, no confident flip).
- 39 resident programs cost 2,944,401,408 own FP16 bytes (<= 3.2 GB) and 3.17 GB of
  package files outside the repo.
- In the stage-D screen both B arms grew swapouts (about 2.0 and 1.6 GB of pages)
  during the measured pass, while both A arms and the post-B A arm did not.
- The B arms' long-case TTFT is 2.25-3.78x the A mean and no case improved; the whole
  measured pass took roughly twice as long.
- The route counters from stage A/C prove the wrapper is taken only for the two long
  prompts and only on bound layers.

Inferences:
- The dominant regression is host capacity/paging from the lifetime-resident program
  set, not the per-tile ANE arithmetic (isolated Core ML time is 16-17 ms/tile).
- A lifetime-bounded program representation (stream a layer's program in and out, or a
  much smaller resident L*) is the precondition the recipe names; this design does not
  meet it.

Unknowns:
- Whether a smaller resident set that avoids swapouts would deliver the predicted
  ~21 ms/layer saving in-engine; the stage-A numerics show C4 (21 layers) is the next
  set that would need a fresh strict screen, and no timing was collected for it.
- The isolated guard overhead and the exact per-layer in-engine ANE time under no
  memory pressure.
- Whether the observed paging is caused by the Core ML weight pages themselves or by
  the additional unified-memory pressure around them (both are the B configuration).

## Recipe outcome

`resident-dense-layer-gain-needs-model-lifetime-bound=HELD`. The recipe warns that a
resident-layer timer excludes one-time preparation, that multiplying a warm
resident-layer percentage across all layers is invalid, and that a 13 GiB private
payload on a 16 GiB M4 fails on capacity. This trial reproduced that failure mode in a
different shape: 2.94 GB of lifetime-resident ANE programs beside a 5.6 GB MLX engine
paged the host, and the layer-local 21 ms saving did not compose into an end-to-end
gain. The recipe's guidance to bound the representation's lifetime and total payload
therefore held; the implementation did not follow it.

## Verdict

STOP - the bounded task did not meet its acceptance rule. Stages A-C passed (L*=39,
gate v2 GATE PASS) but the pre-registered stage-D arm screen failed on all three
conditions, so stages E/F were not run and nothing is admitted. Direction outcome
BLOCKED / IMPLEMENTATION_BLOCKED on host capacity with a measured timing regression,
not a correctness failure. Reopen trigger: a lifetime-bounded or much smaller resident
program design that keeps swapouts flat through a fresh arm screen and shows both
long-case TTFT <= 0.85x the kill-switch mean. The exact diff is preserved at
`b8993d94b7fcf17f88680b0fd564b79dddca21e5` on `task/minicpm-ane-prefill-mlp`; the tip
path is unchanged and the kill switch remains the rollback for any future candidate
variant. Smoke PASS, no oracle/gate/harness edits, no pip changes.

## Commands

- Stage A: `lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock -- python runs/minicpm-ane-prefill-mlp/scripts/localize.py` (192 s).
- Stage B: `lock_run.py --lock ... -- bash -c 'python -m enginetailor.smoke; python -m enginetailor.models.minicpm.smoke; python runs/minicpm-ane-prefill-mlp/scripts/check_routing.py'` (1 s of checks, PASS).
- Stage C: `lock_run.py --lock ... -- python -m enginetailor.models.minicpm.gate_v2 run --snapshot $ENGINETAILOR_MODEL_DIR --oracle-tensors ~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors` (124 s, GATE PASS).
- Stage D: `lock_run.py --lock ... -- bash -c '<4x paired.py arm>'` (410 s; arms 68/134/140/67 s).
- Not run: `gate_v2_final --mode=gain` and `--negative-control` (stage D stop).
- Host after stage D: 79 GiB free on /System/Volumes/Data, swap used 1341.56 MB of
  3072 MB, swapouts 10,178,822, load1 2.42 (`runs/minicpm-ane-prefill-mlp/host-after-stage-d.json`).

TASK-DONE minicpm-ane-prefill-mlp

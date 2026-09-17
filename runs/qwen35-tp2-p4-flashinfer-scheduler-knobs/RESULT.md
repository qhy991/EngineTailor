---
slug: qwen35-tp2-p4-flashinfer-scheduler-knobs
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pdl_off_real_weight_moe_cold_us
metric_before: 610.5920076370239
metric_after: 615.2640283107758
metric_direction: lower
metric_level: L1
cell: qwen35-122b-sglang-tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p4-flashinfer-scheduler-knobs
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The production schedS tactic does not consume a reduced SM budget, and disabling PDL was noise-equivalent when checked against the semantically identical auto/on control.
direction_evidence: RESULT.md,runs/qwen35-tp2-p4-flashinfer-scheduler-knobs/evidence/sm-budget-summary.json,runs/qwen35-tp2-p4-flashinfer-scheduler-knobs/evidence/pdl-summary.json,runs/qwen35-tp2-p4-flashinfer-scheduler-knobs/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only if editable generated-kernel source becomes available or a new provider artifact changes the production scheduler family.
summary: Real-weight tests closed the remaining FlashInfer host scheduler knobs: SM-budget arms were not positive, and PDL-off measured 0.765 percent slower in the cold median with confidence spanning parity.
---

# Qwen3.5 TP2 P4 FlashInfer scheduler knobs — STOP

## Decision

The two remaining host-side controls for the production FlashInfer MoE path
were completed locally on an exclusive physical B200 GPU 2. Neither is an
optimization, and no runtime default changes:

1. reporting fewer SMs to the TRT-LLM batched-GEMM runner does not improve the
   selected production tactics;
2. disabling Programmatic Dependent Launch (PDL) is tied in the warm regime and
   slower in the forced-cold regime.

All tested outputs were finite and bitwise identical to control. The exact
route, real layer-0 weights, sealed production tactic cache and installed
FlashInfer v0.6.14 DSO were used.

## SM-budget mechanism and result

The exported provider interface makes the boundary explicit. The SM count is
used to size fixed grids only for persistent scheduler families. The measured
production bottleneck is the `schedS` kernel with grid `(24,8,1)`, so its
ordinary grid is derived from output tiles and the eight routed experts rather
than the reported physical-SM count.

The isolated wrapper exposed budgets `{96,112,128,140,148}` with strict range
validation. Five randomized rounds produced:

| Reported SMs | Warm median (us) | Warm change | Cold median (us) | Cold change |
|---:|---:|---:|---:|---:|
| default | 679.552 | control | 642.656 | control |
| 96 | 689.504 | -1.443% | 635.008 | +1.204% |
| 112 | 690.112 | -1.530% | 637.024 | +0.884% |
| 128 | 693.280 | -1.980% | 643.776 | -0.174% |
| 140 | 696.288 | -2.404% | 640.320 | +0.365% |
| 148 | 687.296 | -1.127% | 639.584 | +0.480% |

The explicit 148 arm is semantically identical to the default and nevertheless
shows an apparent cold improvement of 0.480% while losing 1.127% warm. It is an
in-run negative control demonstrating that the small cold movements are order,
clock or cache noise. Every reduced budget loses in the warm regime. The
experimental source commit was therefore reverted, and the final FlashInfer
tree exactly matches the v0.6.14 source tree.

## PDL result

On B200, FlashInfer resolves `enable_pdl=None` to `True`. The `auto` and explicit
`on` arms are therefore semantically identical controls. Seven randomized
rounds measured:

| Arm | Warm median (us) | Change vs auto | Cold median (us) | Change vs auto |
|---|---:|---:|---:|---:|
| auto | 669.632 | control | 610.592 | control |
| on | 667.104 | +0.379% | 605.248 | +0.883% |
| off | 669.344 | +0.043% | 615.264 | -0.759% |

Round-paired geomean ratios for `off/auto` were 1.004010 warm with 95% bootstrap
CI `[0.996525,1.012709]` and 1.001394 cold with CI
`[0.987883,1.019493]`. Both span parity. The identity `on/auto` pair itself
measured 0.995335 warm and 0.991492 cold, confirming that sub-percent point
estimates in this run cannot authorize a change.

## Closure

The 48-tactic portfolio, DeepGEMM SM-count sweep, CUTLASS resource/grid study,
FlashInfer SM-budget study and PDL study now cover the reachable tactic,
resource and host-scheduler controls around the P1 MoE bottlenecks. Further
host-side enumeration is closed. Reopen this owner only when the generated
kernel implementation becomes editable or a provider release changes the
production scheduler family; otherwise move to a different full-path hotspot.

Raw samples and build output remain under the external experiment roots. Git
contains only compact summaries and hashes.

TASK-DONE qwen35-tp2-p4-flashinfer-scheduler-knobs

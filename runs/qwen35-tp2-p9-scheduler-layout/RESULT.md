---
slug: qwen35-tp2-p9-scheduler-layout
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: page-major KV layout regressed every frozen cell, including -10.64% at decode B1 and -40.12% at prefill 1K; scheduler receive interval 8 lost 0.54% at B32 and 0.24% at B108 against pooled bracketed controls
metric_name: decode_b32_generated_tokens_per_second
metric_before: 2024.612208
metric_after: 2013.639616
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
recipe_outcomes: scheduler-poll-skipping-and-page-major-kv=FAILED_TO_HOLD
direction_id: qwen35-tp2-p9-scheduler-layout
direction_outcome: TESTED_STOP
direction_reason_code: PERF_FAIL
direction_reason: Receive polling intervals 2/4/8 did not retain a benefit under bracketed controls, while page-major KV layout was exact but slower everywhere and did not increase KV capacity.
direction_evidence: RESULT.md,runs/qwen35-tp2-p9-scheduler-layout/evidence/scheduler-layout-summary.json,runs/qwen35-tp2-p9-scheduler-layout/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only when scheduler CPU polling is shown to be on the service critical path or a page-major provider demonstrates a capacity or kernel-path change before full service timing.
summary: Both source-neutral scheduler/layout levers are closed for this provider. The apparent monotonic B32 receive-interval trend disappeared in a seven-round bracketed replay, and page-major KV layout produced broad regressions without a capacity gain.
---

# Qwen3.5 TP2 P9 scheduler polling and page-major KV layout — STOP

## Decision

Keep the default scheduler receive interval and token-major KV layout for the
Qwen3.5-122B TP2 B200 service. All tested arms preserved the frozen output
contract, but neither mechanism produced a repeatable throughput benefit.

The initial interval sweep appeared to improve B32 monotonically as the receive
interval increased: `+0.54%`, `+0.66%`, and `+0.83%` for intervals 2, 4, and 8.
That signal did not survive the required bracketed replay. Against the pooled
before/after controls, interval 8 was `-0.54%` at B32 and `-0.24%` at B108.
This is session drift, not an accumulated optimization.

## Initial exact matrix

| Arm | B1 | B8 | B32 | B108 | Prefill 1K | Prefill 8K | Prefill 32K |
|---|---:|---:|---:|---:|---:|---:|---:|
| receive interval 2 | -1.19% | -0.07% | +0.54% | +0.32% | — | — | — |
| receive interval 4 | -1.25% | -0.31% | +0.66% | -0.18% | — | — | — |
| receive interval 8 | -0.80% | -0.31% | +0.83% | +0.20% | — | — | — |
| page-major KV | -10.64% | -2.46% | -1.83% | -1.97% | -40.12% | -3.50% | -1.32% |

The page-major arm reported 28.42 GiB available memory versus 28.40 GiB for
the baseline and the same 3,819,548-token KV capacity. That difference is not a
capacity gain, while every measured service cell regressed.

## Bracketed interval-8 replay

Seven exact rounds per arm gave:

| Cell | Control before | Interval 8 | Control after | Candidate vs pooled controls |
|---|---:|---:|---:|---:|
| Decode B32 | 2021.130 | 2013.640 | 2024.911 | -0.54% |
| Decode B108 | 2705.493 | 2698.602 | 2703.528 | -0.24% |

The controls bracket the candidate in time and expose the false initial trend.
Sub-percent scheduler changes must therefore clear a bracketed confirmation;
same-session baseline subtraction alone is insufficient here.

## Infrastructure disposition

Every arm rechecked the pinned runtime binaries and used physical GPUs 1/2,
source `2a51dee179cb3ebde8cf54185017eba65217203a`, the accepted checkpoint
manifest, and frozen matrix v3. The exact runners, wrappers, service records,
and seven-round confirmation are sealed externally with size and SHA-256
metadata. No runtime source or launch option is admitted.

TASK-DONE qwen35-tp2-p9-scheduler-layout

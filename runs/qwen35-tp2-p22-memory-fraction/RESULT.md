---
slug: qwen35-tp2-p22-memory-fraction
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: unpinned higher-memory arms changed B108 output; the pinned 0.88 screen lost 1.07% at B1; final qualification stopped when its unchanged baseline produced a new B108 hash
metric_name: max_total_num_tokens
metric_before: 3819548
metric_after: 5053775
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p22-memory-fraction
direction_outcome: TESTED_STOP
direction_reason_code: INFRASTRUCTURE_STOP
direction_reason: Pinning Mamba slots and running requests made memory fraction 0.88 exact in a three-cell screen and raised token capacity by 32.31%, but the subsequent seven-cell qualification could not establish a valid control because the unchanged baseline failed B108 output identity first.
direction_evidence: RESULT.md,runs/qwen35-tp2-p22-memory-fraction/evidence/memory-fraction-summary.json,runs/qwen35-tp2-p22-memory-fraction/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after the B108 baseline is deterministic again, then run exact before/candidate/after seven-cell matrices with Mamba slots 548 and running requests 109 pinned in every arm.
summary: The pinned 0.88 configuration is promising capacity evidence, not an admitted optimization; retain memory fraction 0.80 until a stable full matrix qualifies it.
---

# Qwen3.5 TP2 P22 memory fraction and cache capacity — STOP

## Decision

Keep memory fraction 0.80. Raising it to 0.88 while pinning Mamba cache slots
at 548 and running requests at 109 increased reported total-token capacity from
3,819,548 to 5,053,775 (+32.31%). That candidate passed exact B1, B108, and
32K prefill once, but it is not fully qualified.

The required seven-cell follow-up stopped before candidate launch because its
unchanged baseline produced a new B108 output hash. A failed control invalidates
the A/B, so the capacity result remains a reopenable lead rather than a launch
default.

| Three-cell screen | B1 | B108 | Prefill 32K |
|---|---:|---:|---:|
| Pinned 0.88 versus prior exact baseline | -1.07% | -0.11% | -0.01% |

Unpinned memory fractions 0.82, 0.85, and 0.88 all passed B1 but changed B108
output. The common failure disappeared only after both Mamba slots and running
requests were pinned, showing that cache-shape controls are part of this
numerical service contract.

## Evidence boundary

All successful and failed arms used physical GPUs 1/2 and the pinned source,
checkpoint, frozen matrix, and provider binaries. The external archive contains
the exact screen results, capacity logs, mismatch logs, launchers, and failed
full-matrix control. Git contains only the compact summary and byte-verifiable
manifest. No runtime source or default changed.

TASK-DONE qwen35-tp2-p22-memory-fraction

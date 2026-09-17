---
slug: qwen35-tp2-p21-continuous-decode
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: two steps lost 0.45% at B32; four steps lost 0.93% at B32; eight steps lost at B1, B32, and B108
metric_name: decode_four_cell_geomean_tokens_per_second
metric_before: 1034.719036
metric_after: 1036.148371
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p21-continuous-decode
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: All step-count arms preserved the four frozen decode outputs, but the best geometric-mean change was only +0.14% and every arm regressed at least one production batch.
direction_evidence: RESULT.md,runs/qwen35-tp2-p21-continuous-decode/evidence/continuous-decode-summary.json,runs/qwen35-tp2-p21-continuous-decode/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only after host scheduling is measured as decode-critical or an upstream implementation changes the multi-step execution path.
summary: Retain one decode step; values 2, 4, and 8 were exact but produced no broad or material gain across B1/B8/B32/B108.
---

# Qwen3.5 TP2 P21 continuous decode steps — STOP

## Decision

Retain the default one-step decode scheduler. Steps 2, 4, and 8 all preserved
the frozen outputs, yet none improved all four decode batches and none produced
a material geometric-mean gain.

| Steps | B1 | B8 | B32 | B108 | Four-cell geometric mean |
|---:|---:|---:|---:|---:|---:|
| 2 | +0.54% | +0.21% | -0.45% | +0.26% | +0.14% |
| 4 | +0.43% | -0.28% | -0.93% | +0.17% | -0.15% |
| 8 | -0.28% | +0.57% | -0.37% | -0.09% | -0.04% |

These are one-round screening values. The only positive aggregate signal is
smaller than ordinary service drift and includes a B32 loss, so it does not
justify a longer replay during campaign closeout.

## Evidence boundary

The screen used physical GPUs 1/2 and the pinned source, checkpoint, frozen
matrix, and provider binaries. Exact result files, service logs, and the three
launch variants are sealed in external storage. Git contains the compact
summary and byte-verifiable manifest only. No source or launch default changed.

TASK-DONE qwen35-tp2-p21-continuous-decode

---
slug: qwen35-tp2-p20-fusion-overlap
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: the best six-cell geometric mean was only +0.31% in a one-round screen with mixed signs; single-batch overlap lost 0.58% at B8, and two-batch overlap was rejected at startup
metric_name: six_cell_geomean_tokens_per_second
metric_before: 3397.270959
metric_after: 3407.884370
metric_direction: higher
metric_level: L0
cell: qwen35-122b-sglang-tp2
gate_module: omoe.gate_qwen35_sglang_tp2
precision: fp8
fp8_baseline_attr: sglang_checkpoint_native_block_fp8
direction_id: qwen35-tp2-p20-fusion-overlap
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Three runnable source-neutral fusion or overlap arms preserved all screened outputs, but their one-round changes were sub-percent and mixed across cells; the fourth arm was incompatible with the pinned non-DP service.
direction_evidence: RESULT.md,runs/qwen35-tp2-p20-fusion-overlap/evidence/fusion-overlap-summary.json,runs/qwen35-tp2-p20-fusion-overlap/evidence/EXTERNAL-ARTIFACTS.json
direction_reopen_trigger: Reopen only with a before/candidate/after replay of the combined QK-norm/RoPE plus MoE-sum arm, with at least three exact rounds per arm and stable controls.
summary: Keep all fusion and overlap launch defaults unchanged; the exact screen exposed only mixed sub-percent movement and no repeatable service win.
---

# Qwen3.5 TP2 P20 fusion and overlap — STOP

## Decision

Keep the pinned launch defaults. Fused QK-norm/RoPE, fused MoE sum/all-reduce,
and single-batch overlap all passed the six-cell exact-output screen, but the
measured changes are too small and too mixed to admit from a single round.
Two-batch overlap did not start because the pinned service has neither DP
attention nor an expert all-to-all backend.

| Candidate | B1 | B8 | B32 | B108 | Prefill 8K | Prefill 32K | Six-cell geometric mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fused QK-norm/RoPE | +0.73% | -0.13% | +0.30% | +0.09% | +0.04% | +0.12% | +0.19% |
| Fused MoE sum/all-reduce | +1.02% | -0.02% | -0.21% | +0.42% | +0.61% | +0.06% | +0.31% |
| Single-batch overlap | +0.33% | -0.58% | +0.20% | -0.07% | +0.28% | +0.04% | +0.03% |

The planned composition replay was not started once the campaign entered
closeout. That unmeasured composition is a reopen trigger, not a result.

## Evidence boundary

Physical GPUs 1/2, source `2a51dee179cb3ebde8cf54185017eba65217203a`,
the accepted checkpoint, frozen matrix v3, and provider binaries remained
pinned. Git retains this compact decision and a byte-verifiable external
manifest; exact results, service logs, failure logs, and candidate launchers
remain in external experiment storage. No runtime source or default changed.

TASK-DONE qwen35-tp2-p20-fusion-overlap

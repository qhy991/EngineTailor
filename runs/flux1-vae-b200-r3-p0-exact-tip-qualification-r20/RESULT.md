---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r20
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_direction: lower
metric_profile_authority: false
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r20-fresh-noise-window
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The sole zero-retry monitor launch/readiness authority failed before readiness, so no downstream qualification or metric authority exists.
direction_evidence: RESULT.md
summary: Source-neutral R20 failed before monitor readiness; no gate or performance authority was produced.
---

# R20 terminal result

## Verdict

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The gate is `n/a`. The default remained off, no source or test behavior changed,
and no commit was created. This was the task's sole authorized attempt; retry
count is zero.

## Established setup evidence

The immutable file-only setup completed before the failure. It established the
pinned task tip and lease and materialized the complete registered closure:

- all seven ecosystem files were copied, with source and destination hashes
  matching their TASK-pinned values;
- all eight manager controls were copied, with source and destination hashes
  matching their TASK-pinned values;
- the pinned normalized v6-to-v7 and v7-to-v8 helper diffs completed and matched
  their registered SHA-256 values.

All materializations and existing run evidence are preserved.

## Authority failure

The sole authorized monitor launch/readiness path failed before readiness
because its log-redirection target directory was absent. The readiness path
therefore terminated before the watchdog started and before the hash-pinned R20
literal authority could be sourced.

Consequently, no watchdog, CUDA preflight, correctness gate, negative control,
rollback gate, smoke, focused tests, benchmark, selector, compiler, or metric
authority ran. There is no metric before value, no metric after value, and
`metric_profile_authority` is false.

Manager reconciliation later found an unclean orphan monitor bound to the
already-dead task root from sample 1. The manager stopped it through its
registered sentinel. All 1298 of its 1298 samples were invalid, so those
samples confer no correctness, cleanliness, profile, or metric authority.

## Recipe classifications

- `ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE`: no authorized
  metric was produced from which to update a ceiling.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: this source-neutral
  qualification did not inspect or trial an implementation direction.

No recipe was drafted.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r20

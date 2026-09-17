---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r12
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r12-manager-compiler
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The initial worktree-cleanliness assertion rejected required dispatch-owned untracked metadata before any qualification authority ran.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r12/qualification-r12/qualification.json
summary: Phase-0 qualification was verifier-rejected at immutable file-only setup; no authority, metric, source change, or commit is claimed.
---

# Outcome

R12 is `FAIL / TESTED_FAIL / VERIFIER_REJECTED`. The initial cleanliness assertion used an all-untracked inventory and therefore rejected the five dispatch-owned metadata files: `.gpu-lease`, `.task-base`, `.task-started`, `.worker-goal.txt`, and `.worker-prompt.txt`. The zero-retry contract makes that initial red assertion terminal.

No monitor or watchdog was started. No compiled-contract check, package/vendor probe, CUDA preflight, smoke run, focused test, faithful gate, negative control, rollback gate, benchmark, or selector proof was executed. Consequently there is no gate authority, metric, profile authority, performance claim, or default-path claim.

HEAD remains at `1e497ab21b1f64cd4f4112d7708c5540aecccade`. No tracked or staged product source was changed, no worker-owned source exists, and no commit was created. The successor must pre-register tracked/staged cleanliness while allowing the five dispatch-owned untracked metadata files.

No recipe was drafted or consulted; the two contract recipe IDs are outside this pre-authority verifier failure.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r12

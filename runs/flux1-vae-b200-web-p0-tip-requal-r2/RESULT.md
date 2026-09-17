---
slug: flux1-vae-b200-web-p0-tip-requal-r2
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;flux-vae-mid-attention-sm100=NOT_APPLICABLE
direction_id: flux-vae-web-p0-tip-requal
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The r2 dispatch contract references a curated recipe and index entry absent from the immutable integration tip; making them visible would violate the read-only handoff boundary, so the task stopped before GPU work."
direction_evidence: RESULT.md,runs/flux1-vae-b200-web-p0-tip-requal-r2/preflight.md
direction_reopen_trigger: "Redispatch with only recipe ids present at the immutable tip; keep the newer target recipe under manager memory coverage linked to the same direction."
summary: "Stopped before GPU work: intake injection exposed an additional recipe/index closure that cannot be added to this read-only task."
---

# Phase-0 recovery preflight failure

This is a truthful manager cancellation record after the worker session was
stopped. No worker result, performance measurement, gate claim, source change,
or environment mutation is represented here.

The three registered ecosystem files were injected with their exact pinned
hashes. Worktree-root contract verification then proved that the task also
depends on `flux-vae-mid-attention-sm100`, a recipe and index entry curated on
`main` after the historical integration tip. Injecting only the recipe still
failed because the tracked index lacks the entry. Replacing that index or
hiding an untracked recipe from handoff would weaken the immutable source
boundary, so this task cannot legally proceed.

No CUDA process was launched. `HEAD` and `.task-base` remain
`1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e`. The exact preflight receipts are
in `runs/flux1-vae-b200-web-p0-tip-requal-r2/preflight.md`.

The legal recovery is a new immutable task whose machine `recipe_ids` include
only recipes present at the dispatch tip. The manager retains and later
classifies the newer target recipe against the independently verified
direction evidence; it does not become task source.

TASK-DONE flux1-vae-b200-web-p0-tip-requal-r2

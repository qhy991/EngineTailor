---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r21
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "qualification invalidated before the accepted gate"
metric_name: vae_decode_ms
metric_before: null
metric_after: null
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
metric_profile_authority: false
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r21-monitor-log-directory-fix
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "tests-initial-post receipt selected ledger sample 634 and found a foreign non-descendant GPU3 process, invalidating the zero-retry qualification"
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r21/qualification-r21/receipts/tests-initial-post.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r21/qualification-r21/monitor/ledger.jsonl
direction_reopen_trigger:
summary: "Phase-0 qualification failed at tests-initial-post because foreign non-descendant GPU3 activity invalidated the monitored zero-retry run."
---

# Result

## Outcome

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`. This run has no accepted gate,
benchmark, selector, metric, or profile authority. No product source, tests,
recipes, defaults, intake, or environment were changed; no commit was created;
and no authority was retried.

## Decision protocol

1. **Memory** — `ceiling-estimates-expire-when-the-tip-moves` held: older
   measurements cannot substitute for a fresh exact-tip qualification.
   `native-fragment-reachability-gates-fuse` was not applicable because R21 was
   a source-neutral qualification with no fusion or implementation trial.
2. **Evidence** — the direct monitor and independent watchdog both reached
   READY. The immutable compiled-contract check, frozen environment check,
   formal CUDA positive control, canonical smoke, and focused test suite all
   passed. The focused suite reported `101 passed in 10.21s`.
3. **Hypothesis** — the immutable campaign tip could obtain Phase-0 authority
   only if the complete monitored, exclusive-GPU, zero-retry sequence remained
   clean through closure.
4. **Try** — the pinned literal authority was sourced exactly once. There were
   no source changes and no retry.
5. **Judge** — the exclusivity predicate failed at the mandatory
   `tests-initial-post` receipt, so all downstream qualification authority is
   rejected regardless of the green smoke and focused tests.

## Exact red cause

The `tests-initial-post` receipt selected ledger sample 634 at
`2026-08-10T04:17:53.226Z`. It observed foreign, non-descendant physical-GPU3
process PID `3003633`, executable `$HOME/Megakernels`, using
`32669433856` bytes. The receipt recorded `clean=false`; the monitor had already
recorded 51 violation samples.

Consequently, the accepted gate, negative control, rollback gate, literal
median-of-five benchmark, selector audit, and metric/profile authority did not
run. Authoritative `metric_before` and `metric_after` are therefore null, and
`metric_profile_authority` is false.

After the task root exited, the manager stopped only the orphan task-owned
monitor and watchdog through the registered stop sentinel; both processes
observed it. All seven pinned ecosystem files, all eight pinned manager-control
files, and the partial run evidence remain present for orchestration and
independent review.

## Variants and delivery

No implementation variant was created, so no `VERDICT` docstring applies.
There are no worker-owned changes to commit. `RESULT.md` and `runs/**` remain
orchestrator-owned, uncommitted runtime artifacts. Retry count: zero.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r21

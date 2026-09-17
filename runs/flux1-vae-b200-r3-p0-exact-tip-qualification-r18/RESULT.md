---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r18
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "qualification authority terminated before the post-smoke receipt; gate and metric were not run"
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target: 10.000
metric_level: L2
metric_profile_authority: false
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r18-literal-authority-script
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The hash-pinned literal authority rejected the canonical successful smoke output because its exact-line assertion expected bare SMOKE PASS."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r18/qualification-r18/logs/smoke-initial.log,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r18/qualification-r18/receipts/smoke-initial-pre.json
direction_reopen_trigger: "Dispatch a fresh qualification with a newly audited and hash-pinned authority whose smoke assertion matches the canonical smoke output."
summary: "R18 was verifier-rejected by its pinned smoke-output assertion before any gate or metric authority."
---

# R18 exact-tip qualification result

## Verdict

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The one-time hash-pinned authority did not print `R18 LITERAL AUTHORITY PASS`. No source, test, recipe, intake, default, package, or site-packages changes were made, and no commit was created.

## Evidence

- Immutable file-only setup passed at task base `1e497ab21b1f64cd4f4112d7708c5540aecccade`: the manager/control checkout was on `main`, tracked and staged state was clean, the GPU lease was physical GPU 3, the model files existed, all seven ecosystem files and all eight controls matched their pinned SHA-256 values, and both normalized helper diffs matched their pinned hashes.
- The literal monitor and watchdog readiness loops passed. The compiled-contract pre/post receipts, environment pre/post receipts, and CUDA positive-control pre/post receipts passed. The formal CUDA child was observed as a monitored descendant for 14 samples.
- The canonical initial smoke completed successfully. Its log ends with `SMOKE PASS — everything imports and the op harness runs.`
- The pinned authority then executed `grep -Fqx "SMOKE PASS"` against that log. Because `-x` requires the whole line to equal bare `SMOKE PASS`, this assertion returned nonzero even though the canonical smoke passed.
- The persistent authority shell consequently terminated before `smoke-initial-post.json`; no focused-test, gate, negative-control, rollback-gate, median-of-five benchmark, selector, clean monitor closure, final smoke/tests, or `qualification.json` authority exists.
- After the authority shell terminated, the direct monitor correctly marked the vanished task-root PID as non-matching. The leaked monitor and watchdog were stopped without rerunning any authority command. Their post-failure samples are not clean qualification authority.

## Metric and gate

No `vae_decode_ms` sample was authorized, so `metric_before`, `metric_after`, and metric/profile authority are intentionally absent. The configured `omoe.gate_flux_vae` gate was not reached and is `n/a`; no correctness or performance claim is made.

## Recipe classifications

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: this exact-tip qualification was required because prior measurements cannot certify a moved tip, but R18 produced no replacement metric authority.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: this source-neutral qualification tested no native-fragment or fusion implementation.

## Reopen condition

Reopen only through a fresh zero-retry dispatch whose manager-owned, statically audited, hash-pinned literal authority accepts the canonical smoke success line while preserving the rest of the R18 contract. The failed authority must not be retried in this worktree.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r18

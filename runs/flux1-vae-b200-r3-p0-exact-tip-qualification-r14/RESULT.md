---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r14
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: qualification protocol failed before runtime authorities
metric_direction: lower
sla_target: 10.000
metric_level: L2
metric_profile_authority: false
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r14-watchdog-stale-v8
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: readiness matching rejected the pinned prefix-plus-JSON record and the root shell exited before watchdog or runtime authority
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r14/qualification-r14/qualification.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r14/qualification-r14/setup/orphan-cleanup.txt
summary: Phase-0 verifier rejection before watchdog, contract, CUDA, correctness, or metric authority; no retry and no metric claim
---

# R14 exact-tip qualification result

Outcome: `FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The task remained source-neutral at immutable tip
`1e497ab21b1f64cd4f4112d7708c5540aecccade`. No product source, tests,
recipes, intake, defaults, packages, or site-packages were changed, and no
commit was created.

## Setup evidence

- The manager/control checkout was on `main`; the literal initial cleanliness
  block passed exactly once; `.gpu-lease` was `3`; and `.task-base`, `HEAD`, and
  the pinned immutable tip matched.
- All seven ecosystem closure files and all seven manager controls copied and
  matched their pinned source, destination, and evidence hashes.
- The literal normalized v6-to-v7 diff matched
  `48987bee436b76741d24eda43af3fe885f5267a34deaeb937c8044df00d04efe`.
  The literal normalized v7-to-v8 diff matched
  `19bacd912c57e610110510df8afd7c0d21aa9d898ca30d9ff24d8848cf556665`.

## Failure evidence

The v8 monitor launched as PID `1266215` with start ticks `29839579`, rooted at
shell PID `1238472` with start ticks `29821191`. Its pinned log emitted
`MONITOR READY ` followed by a JSON object. The reconstructed wait incorrectly
required the entire line to equal `MONITOR READY`; its assertion failed and
`set -e` ended the persistent root shell before the watchdog could start.

The zero-retry rule was honored. No compiled-contract check, environment/vendor
probe, formal CUDA child, smoke, focused tests, faithful gate, negative control,
rollback gate, benchmark, or selector audit ran. Therefore there is no gate,
metric, selector, source, default, or profile authority.

After the root shell disappeared, the monitor correctly became unclean. Its
terminal summary records 584 samples, 410 root-identity violation samples,
zero foreign compute processes, exact final GPU identity, maximum observation
completion gap `0.283226975 s`, maximum sample-start gap `0.200274796 s`, and
exit code 2. These samples are failure diagnostics only.

The orphan was validated from `/proc` against the exact v8 monitor argv, CWD,
root PID, and root start ticks. PID `1266215` received exactly one `SIGTERM` and
then exited (`/proc/1266215` absent). The seven copied controls were removed
only after their evidence copies had been preserved. The seven ecosystem
closure files remain present for independent contract verification.

## Decision protocol

R14 prohibited recipe exploration, profiling, hypotheses, optimization trials,
and source changes. The only judgment available after the readiness protocol
failure was verifier rejection. A successor can reopen qualification only with
the pinned literal prefix/substring readiness match; this run must not be
reused or retried.

No recipe was drafted.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r14

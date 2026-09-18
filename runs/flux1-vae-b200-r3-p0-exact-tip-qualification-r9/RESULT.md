---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r9
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "verifier rejected during immutable file-only setup; runtime was not entered"
metric_name: vae_decode_ms
metric_before:
metric_after:
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r9-startup-block-fix
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The mandatory pre-monitor v6-to-v7 file comparison could not find the v6 source at the same-campaign manager-evidence path, so the zero-retry authority stopped before monitor startup."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r9/qualification-r9/qualification.json
direction_reopen_trigger:
summary: "Exact-tip qualification was verifier-rejected during immutable setup; no runtime authority was executed."
---

# Result

## Verdict

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The task remained at immutable tip
`1e497ab21b1f64cd4f4112d7708c5540aecccade`, the manager root was on `main`,
the tracked worktree was clean, the lease named physical GPU 3, and the model
config and weights existed. All seven ecosystem closure files and all five
manager controls were initially absent, copied byte-for-byte, and passed their
pinned source, destination, and evidence-copy SHA-256 checks.

The required file-only v6-to-v7 audit-helper comparison then stopped because
the v6 helper was absent at the same-campaign manager-evidence path used for
the comparison:

`$HOME/Agents-Native-Engine/campaigns/flux1-vae-b200-sub10-r3/manager-evidence/gpu-process-audit-runtime-v6.py`

`TASK.md` pins the v7 path and hash but does not name a v6 source path or hash.
Under the zero-retry rule, the shell stopped at that first red precondition.
Neither the monitor nor watchdog was started.

## Authority disposition

The compiled contract, environment/vendor checks, formal CUDA child, smoke,
focused tests, accepted gate, negative control, rollback gate, benchmark,
selector profile, and final checks were not run. There is therefore no gate,
metric, profile, source, or default authority; `metric_before` and
`metric_after` are unset and `metric_profile_authority` is false. No runtime,
package, site-packages, oracle, gate, harness, test, recipe, intake source,
campaign source, or tracked file was changed, and no commit was created.

## Recipe classification

- `ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE`: the run did not
  reach a fresh tip metric/profile, so ceiling expiry could not be evaluated.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: the selector
  reachability authority did not run.

No variant was created, no `VERDICT` docstring was needed, and no recipe was
drafted. This run cannot be retried; only a newly dispatched authority with an
explicit v6 comparison source can produce qualification evidence.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r9

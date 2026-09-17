---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r8
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "verifier rejected before monitor readiness; runtime was not entered"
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
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r8-closure-fix
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The sole pinned v7 monitor invocation was rejected by argparse before readiness because --watchdog-violation was omitted, invalidating the zero-retry authority."
direction_evidence: RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r8/evidence/qualification-r8/qualification.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r8/evidence/qualification-r8/logs/monitor.log
direction_reopen_trigger:
summary: "Exact-tip qualification was verifier-rejected before monitor readiness; no runtime authority was executed."
---

# Result

## Verdict

`FAIL / TESTED_FAIL / VERIFIER_REJECTED`.

The immutable file-only phase passed: the task remained at
`1e497ab21b1f64cd4f4112d7708c5540aecccade`, the lease named physical GPU 3,
the seven-file ecosystem closure and five controls were initially absent, and
all pinned source/destination SHA-256 values matched. Evidence copies are under
`runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r8/evidence/qualification-r8/`.

The single v7 monitor invocation then exited in argparse before `MONITOR READY`:

```text
gpu-process-audit-runtime-v7.py monitor: error: the following arguments are required: --watchdog-violation
```

The monitor log SHA-256 is
`e3943bbd0a2f2477819ceb19c8860248e26fede2528e739c788bff7f565207bd`.
The monitor was not restarted, so retries remain zero.

## Authority disposition

Because the zero-retry monitor authority was red, watchdog startup, compiled
contract, package/vendor checks, formal CUDA child, smoke, focused tests, all
three gate lanes, literal benchmark, selector profile, monitor closure, and
final checks were not run. Accordingly there is no gate, metric, profile,
source, or default authority; `metric_before` and `metric_after` are unset and
`metric_profile_authority` is false.

No source, test, recipe, intake, runtime, package, environment, oracle, gate,
harness, default, or tracked file was changed. No commit was created.

## Recipe classification

- `ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE`: the run never
  reached the fresh tip metric/profile needed to evaluate ceiling expiry.
- `native-fragment-reachability-gates-fuse=NOT_APPLICABLE`: the selector
  reachability authority was not run.

No variant was created, no `VERDICT` docstring was needed, and no recipe was
drafted. This run cannot be reopened or retried; only a newly dispatched fresh
authority could produce qualification evidence.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r8

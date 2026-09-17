---
slug: flux1-vae-b200-r3-p0-exact-tip-qualification-r19
verdict: FAIL
gate: "n/a"
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "benchmark noise span 1.259041 ms exceeded 1.000000 ms"
metric_name: vae_decode_ms
metric_before: ""
metric_after: ""
metric_direction: lower
sla_target: 10.000
metric_level: L2
metric_profile_authority: false
cell: "16"
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr: ""
recipe_outcomes: "ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=NOT_APPLICABLE"
direction_id: flux-vae-sub10-r3-p0-exact-tip-qualification-r19-smoke-assertion-fix
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: "The benchmark span was 1.259041 ms, exceeding the 1.000000 ms noise limit."
direction_evidence: "RESULT.md,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r19/qualification-r19/evidence/benchmark-result.json,runs/flux1-vae-b200-r3-p0-exact-tip-qualification-r19/qualification-r19/logs/benchmark.log"
reopen_trigger: "Dispatch a fresh source-neutral exact-tip qualification after a new GPU3 quiet-window lease."
summary: "R19 passed its preliminary checks but was verifier-rejected because benchmark noise exceeded the contract limit."
---

# R19 exact-tip qualification result

- status: `FAIL`
- outcome: `TESTED_FAIL`
- verifier: `VERIFIER_REJECTED`
- gate authority: `n/a`
- metric authority: `n/a`
- profile authority: `n/a`
- source changes: none
- commit: none
- retries: zero

## Judgment

The sole authorized Phase-0 run was rejected by its benchmark validator. The five literal samples were `16.173471`, `17.347521`, `16.088480`, `16.325344`, and `16.336992` ms. Their diagnostic median was `16.325344` ms, but their `1.259041` ms span exceeded the contract limit of `1.000000` ms. Consequently, neither the median nor the emitted profile is qualification authority, and no before-to-after performance claim is made.

Initial smoke printed the canonical success line, 101 tests passed, and the accepted, negative-control, and rollback correctness invocations reached their expected pass lines before the benchmark. They are retained only as run evidence; this verifier-rejected task has gate authority `n/a` and is not an accepted qualification.

## Registered recipe classifications

- `ceiling-estimates-expire-when-the-tip-moves`: `HELD` — the exact-tip measurement failed its noise predicate, so no fresh authoritative ceiling may replace the prior qualified evidence.
- `native-fragment-reachability-gates-fuse`: `NOT_APPLICABLE` — benchmark rejection stopped the authority sequence before selector proof, so this run supplies no reachability judgment.

## Failure closure

The hash-pinned authority was sourced exactly once and was not retried. Cleanup created only the existing contract stop sentinel, sent no signal, polled monitor PID `2396536` and watchdog PID `2396912`, and verified both `/proc` entries disappeared. Existing logs and evidence were preserved. No source, test, recipe, intake, environment, package, or oracle file was changed.

TASK-DONE flux1-vae-b200-r3-p0-exact-tip-qualification-r19

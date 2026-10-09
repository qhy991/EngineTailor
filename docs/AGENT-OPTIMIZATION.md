# Engine design: decisions, experiments and feedback

EngineTailor separates manager planning, bounded workers and deterministic
acceptance. This layer makes predictions inspectable and connects them to outcomes.
It is neither a scheduler nor an acceptance authority. An `OptimizationPlan` is
a research decision; an `ExecutionPlan` is a qualified runtime selection.

```text
target + production protocol + profile + recipe applicability
                         |
             manager compares hypotheses
                         |
          immutable prospective experiment plan
                         |
      existing TASK -> worker -> independent verification -> integration/archive
                         |                  |
                   worker claim     controller-recorded outcome
                         \                  /
                     attributed feedback
                             |
            manager interpretation + recipe disposition
                             |
             revised hypothesis / bounded next experiment
```

## Why a sidecar

Direction contracts already bind hypothesis, falsifier, headroom and dependencies
to a task. Adding mutable forecasts there could invalidate active task hashes.
`orchestrate/campaign/experiment_planning.py` instead owns three commands:

- `record-experiment-plan`: a prediction before dispatch.
- `record-experiment-review`: an attributed interpretation after task termination.
- `experiment-feedback`: all task outcomes, forecasts, costs and interpretations.

Records live in `campaigns/<name>/planning/{plans,reviews}/<task-slug>.json`.
They are atomically created without replacement and carry a content digest.
Evidence must be repository-relative regular files and is snapshotted by SHA256.
The CLI takes the existing campaign lock but does not save campaign state, change
deadlines/counters, edit direction contracts, or run any model command. Keep these
small decision artifacts with durable campaign evidence on main, out of target
deliveries. The shared substrate contains the method, not experiment records.

A plan requires a running, unexpired campaign, an unused task slug, an active
direction and the current integration commit. Recording advice does not make a
task dispatchable. Existing floor, dependency, lease and task-budget checks apply.
A moved base or direction is reported as stale. Preserve the old plan and use a
new proposed task slug for a revised plan. Never backfill historical forecasts.

## Plan schema

Use actual values below; `base_commit` comes from `status --json`. Register the
direction with the existing `set-direction` command first.

```json
{
  "schema_version": 1,
  "task_slug": "decode-state-layout-a",
  "direction_id": "decode-state-ownership",
  "base_commit": "EXACT_CURRENT_INTEGRATION_COMMIT",
  "purpose": "optimization",
  "hypothesis": "Retaining request-owned state removes the measured per-step copy.",
  "measurement_boundary": "Complete request, including reset and token materialization.",
  "state_protocol": "Request owns buffers; reset before reuse; retain outputs until consumers finish.",
  "metric_name": "complete_request_latency_ms",
  "expected_gain_percent": [0.2, 1.1],
  "cost_minutes": {"worker": 30, "verification": 25},
  "falsifier": "The copy remains on the critical path, or fixed paired timing finds no stable gain.",
  "selection_reason": "Evidence isolates this copy; graph redesign needs another diagnostic.",
  "alternatives": [{"option": "Whole-step compilation", "reason_not_selected": "State aliasing is not yet understood."}],
  "evidence_paths": ["campaigns/example/preparation/state-profile.json"]
}
```

Purposes: `optimization`, `diagnostic`, `calibration`, `qualification`, `recovery`.
These are accounting categories, not budget exemptions. A non-optimization plan
may use `expected_gain_percent: null`. A forecast is signed percent improvement
at the named boundary, not a merge threshold. Its interval may cross zero.
The illustrative values above are not measured claims.

Costs separate worker and independent verification elapsed minutes. Include
expected queue, overhead and review. Actual accelerator occupancy belongs in its
own measurement evidence. Reserve final qualification and recovery time; do not
assume every dispatch becomes a source experiment. Existing caps remain enforced.

```bash
python -m enginetailor campaign record-experiment-plan --name <campaign> --path <plan.json>
# Dispatch the separately compiled TASK using the existing lifecycle.
python -m enginetailor campaign experiment-feedback --name <campaign>
```

## Feedback and review

| Field | Meaning |
|---|---|
| `worker_metric_claim` | Worker `task_done` metric; not an independent draw |
| `verification.controller_recorded_green` | Existing controller verification outcome |
| `verification.receipt_binding` | Historical receipt hash and task/base/candidate binding; not a new test |
| `verification.independent_metric` | Null: generic receipts have no standard independent numeric field |
| `controller_recorded_merge` | Existing integration/archive disposition |
| `manager_interpretation` | Cited mechanism conclusion, optional interpreted gain, next action and recipe disposition |
| `forecast_comparison` | Comparison against that interpretation only, never performance certification |
| `observed_cost` | Available worker/verification elapsed intervals including queue/overhead |
| `cost_comparison` | Observed minus predicted elapsed minutes for the same bound worker/verification phases |

Read the registered protocol's complete evidence for independent numeric claims.
Do not extract arbitrary log numbers into the independent field. Historical
inspection intentionally does not require a cleaned worker worktree or unchanged
current controller tools. Missing/changed records remain visible as errors.
Hashes prove provenance, not the truth of a causal interpretation.

Use the plan's returned `record_sha256` and the terminal task's exact candidate:

```json
{
  "schema_version": 1,
  "task_slug": "decode-state-layout-a",
  "plan_sha256": "DIGEST_RETURNED_BY_RECORD_PLAN",
  "candidate_commit": "EXACT_TERMINAL_CANDIDATE_COMMIT",
  "conclusion": "inconclusive",
  "reason": "Affected-cell timing improved, but the full request guard failed.",
  "next_action": "Measure whether reset work moved outside the affected-cell timing boundary.",
  "recipe_disposition": "Archive the outcome; no transferable mechanism established.",
  "observed_gain_percent": null,
  "evidence_paths": ["runs/decode-state-layout-a/RESULT.md"]
}
```

Conclusions: `supported`, `falsified`, `inconclusive`, `not_tested`. A launch failure
does not falsify a performance hypothesis. Use null gain for untested mechanisms,
and null candidate only when the terminal task has no candidate. The review is
immutable too. A later correction belongs in a dated evidence amendment; never
rewrite the original prediction or pretend the original interpretation changed.

```bash
python -m enginetailor campaign record-experiment-review --name <campaign> --path <review.json>
```

`status --manager-json` adds a bounded advisory summary: counts, stale plans and
terminal tasks awaiting interpretation. It does not rank candidates or change
`required_actions`. Corrupt advice cannot block status or revive a terminal
campaign. Old tasks without forecasts remain `unclassified_legacy`.

## Using the evidence

Use [engine design](../skills/enginetailor-engine-design/SKILL.md) for structural
alternatives and state protocols; use [hillclimb](../skills/enginetailor-hillclimb/SKILL.md)
for sustained iteration. Both use the existing skill distribution mechanism.

Select useful expected gain or discriminating information relative to worker,
accelerator and verification cost. Explain the choice and alternatives; unknown
headroom cannot be turned into an invented ranking score. Assess the optimizer
separately from the engine: accepted outcomes, all failed/invalid attempts,
prediction misses, elapsed costs and recipe transfers. Best-so-far alone hides
failures. Do not compose unpaired speedups, mix workloads or sum concurrent times.
Transfer requires a separately identified workload experiment.

Budget exhaustion remains `stopped_incomplete`; scientific closure still requires
measured coverage/headroom and final delivery. Advice cannot satisfy those gates.
The ended October 9 Metal stage is historical evidence, not authorization to restart.

## Adapted sources

- [pstack hillclimb](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/hillclimb.md): prospective hypotheses, measured keep/revert and plateau handling.
- [pstack architect](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/architect/SKILL.md): compare structurally different designs while keeping small changes lightweight.
- [KDA task design guide](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/kda-task-design-guide.md): production data/protocol ABI, distinct measurement levels and complete outcome history.
- [KDA ownership](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/running-experiments.md): judge/planner separation. Its flows live in Humanize2; this work does not evaluate that planner.

These are original adaptations, not a vendored plugin. No upstream model defaults,
external posting permissions, CUDA thresholds or judge behavior are imported.

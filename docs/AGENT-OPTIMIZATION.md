# Engine design: decisions, experiments and feedback

EngineTailor separates manager planning, bounded workers and deterministic
acceptance. This layer makes predictions inspectable and connects them to outcomes.
It is neither a scheduler nor an acceptance authority. An `OptimizationPlan` is
a research decision. An `ExecutionPlan` is a qualified runtime selection.

```text
target + production protocol + profile + recipe applicability
                         |
             manager compares hypotheses
                         |
          prospective experiment plan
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
The CLI creates each record atomically and refuses replacement. Each record
carries a content digest. This rule prevents CLI overwrite, not deliberate edits
by a file owner. A digest is not a signature or an external history anchor.

Evidence consists of repository-relative regular files. Records store paths and
SHA256 digests, not copies of their bytes. Preserve the referenced files with
durable campaign evidence. Full feedback checks their existence and content.
It reports missing, changed, or symbolic-link evidence as invalid.

The CLI uses the campaign lock. It does not save campaign state, change budgets,
edit direction contracts, or run model commands. Keep decision artifacts on main,
outside target deliveries. The shared substrate contains the method, not experiment records.

A plan requires a running, unexpired campaign, an unused task slug, an active
direction and the current integration commit. Recording advice does not make a
task dispatchable. Existing floor, dependency, lease and task-budget checks apply.
A moved base or direction is reported as stale. Preserve the old plan and use a
new proposed task slug for a revised plan. Never backfill historical forecasts.

## Plan schema

Use actual values below. `base_commit` comes from `status --json`. Register the
direction with the existing `set-direction` command first.

```json
{
  "schema_version": 2,
  "task_path": "campaigns/example/tasks/decode-state-layout-a.md",
  "task_slug": "decode-state-layout-a",
  "direction_id": "decode-state-ownership",
  "base_commit": "EXACT_CURRENT_INTEGRATION_COMMIT",
  "purpose": "optimization",
  "hypothesis": "Retaining request-owned state removes the measured per-step copy.",
  "measurement_boundary": "HTTP client request start through terminal SSE/[DONE]/response closure",
  "state_protocol": "greedy/no_think; fresh KV; checkpoint EOS or160tokens; context2048; BF16/fusion",
  "metric_name": "equal_category_geomean_complete_answer_e2e_ms",
  "expected_gain_percent": [0.2, 1.1],
  "cost_minutes": {"worker": 30, "verification": 25},
  "falsifier": "The copy remains on the critical path, or fixed paired timing finds no stable gain.",
  "selection_reason": "Evidence isolates this copy. Graph redesign needs another diagnostic.",
  "alternatives": [{"option": "Whole-step compilation", "reason_not_selected": "State aliasing is not yet understood."}],
  "evidence_paths": ["campaigns/example/preparation/state-profile.json"]
}
```

Purposes: `optimization`, `diagnostic`, `calibration`, `qualification`, `recovery`.
These are accounting categories, not budget exemptions. A non-optimization plan
may use `expected_gain_percent: null`. A forecast is signed percent improvement
at the named boundary, not a merge threshold. Its interval may cross zero.
The illustrative values above are not measured claims.

Schema 2 adds `task_path`. The command validates and compiles that TASK without
dispatching it. The record retains its content digest and compiled contract.
Feedback compares this contract with the dispatch snapshots. Source paths can
differ, but TASK bytes and executable fields must match.

The compiled TASK supplies the metric, direction, commands, environment, workload,
and gate selection. It does not define structured timing boundaries or state
protocols. The RealQA and text-agent adapters supply those fields from their
registered protocols. For RealQA, use the exact strings shown above. For the
text-agent gate, read `agent_text_protocol.PROTOCOL` and `METRIC`; its native
response timing is different from RealQA HTTP timing.
Other gates report `unsupported` for protocol checks. They can still bind the
TASK and its metric. Schema 1 remains readable and reports `unbound_legacy`.

Costs separate worker time and the interval after worker completion. The
`verification` forecast includes queue time and verification overhead. Actual
accelerator occupancy requires separate evidence. Reserve final qualification
and recovery time. Existing caps remain enforced.

```bash
python -m enginetailor campaign record-experiment-plan --name <campaign> --path <plan.json>
# Dispatch the separately compiled TASK using the existing lifecycle.
python -m enginetailor campaign experiment-feedback --name <campaign>
```

## Phase and fusion decisions

For new experiments, apply the phase-specialization and selective-fusion rules
in [engine design](../skills/enginetailor-engine-design/SKILL.md). Use the existing
plan fields; this adds no JSON schema keys or retrospective contract changes:

| Existing field | Decision evidence to include when applicable |
|---|---|
| `hypothesis` | Affected phase and shape range; exact producer/consumer or scheduling boundary |
| `measurement_boundary` | Phase diagnostics, handoff costs and the registered end-to-end metric; distinguish TTFT/TPOT from device-only time |
| `state_protocol` | KV/layout ownership, readiness, casts and lifetimes preserved across phases or fused operations |
| `expected_gain_percent` | Net gain forecast at the named boundary after added costs, supported by cited evidence; no inference from launch count alone |
| `alternatives`, `selection_reason`, `falsifier` | Why specialization or the chosen fusion scope should beat the selected path; applicable library/graph/smaller-fusion options and evidence that would disprove it |
| `evidence_paths` | Phase profiles, removable-work estimates, resource/synchronization costs and any unknown attribution |

The terminal review compares phase and whole-workload results with that forecast.
Explain whether handoff or fusion costs consumed the expected saving. Distinguish
measurement uncertainty, an invalid implementation and a falsified mechanism;
none permits weakening a guardrail or redrawing until a favorable result appears.
Capture transferable phase/shape/boundary conditions using
[the recipe schema](../recipes/SCHEMA.md), not a new recipe for every outcome.

## Feedback and review

| Field | Meaning |
|---|---|
| `plan_binding` | Base commit and direction binding only, unchanged from schema 1 |
| `evidence_binding` | Separate plan and review file checks: `intact`, `invalid`, `absent`, or `not_checked` |
| `protocol_binding` | TASK and supported protocol checks, separate from `plan_binding` |
| `worker_metric_claim` | Worker `task_done` metric, not an independent draw |
| `verification.controller_recorded_green` | Existing controller verification outcome |
| `verification.receipt_binding` | Historical receipt hash and task/base/candidate binding, not a new test |
| `verification.metric_binding` | Supported adapter status, with a reason when numbers are unavailable |
| `verification.independent_metric` | Controller-bound RealQA or text-agent values, or null without a supported complete draw |
| `controller_recorded_merge` | Existing integration/archive disposition |
| `manager_interpretation` | Cited mechanism conclusion, optional interpreted gain, next action and recipe disposition |
| `forecast_comparison` | Comparison against that interpretation only, never performance certification |
| `independent_forecast_comparison` | Bound schema 2 forecast compared with the independent source-gain draw |
| `observed_cost` | Separate worker, post-worker, and receipt intervals with execution and measurement status |
| `cost_comparison` | Worker overrun and conditional verification overrun, in elapsed minutes |

Feedback schema 2 preserves manager interpretations when evidence becomes invalid.
It suppresses comparisons that require that evidence. `plan_binding: current`
does not imply valid evidence or a matched protocol. Compact status reports
`not_checked` internally and reads no referenced evidence, TASK snapshots, or receipts.

A mismatched schema 2 TASK suppresses forecast and cost comparisons.
An unsupported protocol can compare manager interpretations when the TASK matches.
That comparison states its TASK-only scope. Schema 1 interpretations retain their
explicit `unbound_legacy` status and cannot supply independent forecast comparisons.

Numeric adapters select the registered `enginetailor.models.mlx.gate_realqa`
or `enginetailor.models.mlx.gate_agent_text` authority and its explicit output
schema. They check the receipt, dispatch snapshots, raw stream digests and
historical tool bindings. They select one faithful record from the gate bytes
recorded by the controller and check source pairing, mode, metric and protocol.
RealQA aggregates ten quartet summaries with forty scores. Text-agent aggregates
six pair summaries with twelve scores. These readers recompute aggregates, but
do not repeat the gate's full row, answer, quality or acceptance checks.

The adapter can report a complete draw from a failed verification. A measured
gain does not turn that outcome green. Qualification and calibration use the
same candidate for both sources and have no source-gain percentage. Other gates
remain unsupported, including MiniCPM protocols without an adapter here.
Worker claims and manager numbers never supply independent values.

Historical receipt binding does not require a retained worker worktree or
unchanged current tools. Numeric extraction additionally requires preserved
dispatch snapshots and raw streams. A missing stream invalidates numeric binding,
not the intact historical receipt. Protocol changes invalidate incompatible
numeric reads. No binding proves the truth of a causal interpretation.

`worker_elapsed` ends when the worker stops or collection finishes.
`post_worker_elapsed` ends at the controller verification timestamp.
`verification_elapsed` uses receipt start and end times, including lock waits.
These intervals are not accelerator occupancy. Missing timestamps remain null.

`verification_execution` distinguishes explicit pre-verification exits from a
finished process. Unknown execution remains unknown. `measurement_completion`
separately reports `complete`, `not_reached`, or `unknown`. Receipt completion
alone does not establish measurement completion. Verification cost comparison
requires a complete supported draw. An early exit is not a cheap full experiment.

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
  "recipe_disposition": "Archive the outcome. No transferable mechanism was established.",
  "observed_gain_percent": null,
  "evidence_paths": ["runs/decode-state-layout-a/RESULT.md"]
}
```

Conclusions: `supported`, `falsified`, `inconclusive`, `not_tested`. A launch failure
does not falsify a performance hypothesis. Use null gain for untested mechanisms,
and null candidate only when the terminal task has no candidate. The review is
append-only through the CLI. Record later corrections in dated evidence amendments.
Do not rewrite the original prediction or interpretation.

```bash
python -m enginetailor campaign record-experiment-review --name <campaign> --path <review.json>
```

`status --manager-json` adds a bounded advisory summary: counts, stale plans and
terminal tasks awaiting interpretation. It does not rank candidates or change
`required_actions`. Corrupt advice cannot block status or revive a terminal
campaign. Old tasks without forecasts remain `unclassified_legacy`.

## Using the evidence

Use [engine design](../skills/enginetailor-engine-design/SKILL.md) for structural
alternatives and state protocols. Use [hillclimb](../skills/enginetailor-hillclimb/SKILL.md)
for sustained iteration. Both use the existing skill distribution mechanism.

Select useful expected gain or discriminating information relative to worker,
accelerator and verification cost. Explain the choice and alternatives.
Do not convert unknown headroom into an invented ranking score. Assess the optimizer
separately from the engine: accepted outcomes, all failed/invalid attempts,
prediction misses, elapsed costs and recipe transfers. Best-so-far alone hides
failures. Do not compose unpaired speedups, mix workloads or sum concurrent times.
Transfer requires a separately identified workload experiment.

Budget exhaustion remains `stopped_incomplete`. Scientific closure still requires
measured coverage/headroom and final delivery. Advice cannot satisfy those gates.
The ended October 9 Metal stage is historical evidence, not authorization to restart.

## Adapted sources

- [pstack hillclimb](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/poteto-mode/playbooks/hillclimb.md): prospective hypotheses, measured keep/revert and plateau handling.
- [pstack architect](https://github.com/michael-denyer/pstack-claude/blob/bb5501ba40068aadcf3062b70376d576ef660e3f/plugins/pstack/skills/architect/SKILL.md): compare structurally different designs while keeping small changes lightweight.
- [KDA task design guide](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/kda-task-design-guide.md): production data/protocol ABI, distinct measurement levels and complete outcome history.
- [KDA ownership](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/running-experiments.md): judge/planner separation. Its flows live in Humanize2. This work does not evaluate that planner.

These are original adaptations, not a vendored plugin. No upstream model defaults,
external posting permissions, CUDA thresholds or judge behavior are imported.

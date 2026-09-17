---
slug: qwen3-4b-b200-serve-currenttip-residual-profile-r2
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: measurement and correctness status unassessed because the stalled worker produced no run evidence
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before:
metric_after:
metric_direction: higher
sla_target:
metric_level: L2
cell: 9
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;decode-retirement-overlap-device-feedback=NOT_APPLICABLE;sse-delivery-async-native-gil-decontention=NOT_APPLICABLE
summary: "FAIL: the original worker stalled past the three-hour wall budget without a RESULT, worker commit, or task-local run evidence; recovery performed no new measurement."
---

# RESULT — exhausted current-tip residual-profile worker

## Terminal verdict

**FAIL.** The original worker did not deliver the measurement task before its
fixed three-hour wall budget expired. The operator reported that the Codex
process had stalled for more than four hours. The recovered worktree
corroborates a non-handoff state: it contained no root `RESULT.md`, no
task-local run-evidence directory, no worker commit after `.task-base`, and no
tracked or untracked product/source change.

This recovery does not infer that an absent artifact means a command was never
started. It records the narrower fact the supervisor can verify: the worktree
contains no result or run evidence from which correctness, reproducibility,
throughput, profiling, or a residual ceiling can be read. Per the recovery
directive, no new measurement was run and no missing evidence was
reconstructed.

## Recovery evidence

| Item | Recovered state |
|---|---|
| Task start (`.task-started`) | `2026-07-28T04:27:32Z` |
| Recovery audit | `2026-07-28T08:41:36Z` |
| Elapsed at audit | 4 h 14 m 04 s |
| Contract wall budget | `<=3h wall`, with the final 30 minutes reserved for RESULT/handoff |
| Budget overrun at audit | 1 h 14 m 04 s |
| Task base | `b3a0589bbac08dacb997fc124f0b27fa29ddb0cd` |
| Recovered HEAD | `b3a0589bbac08dacb997fc124f0b27fa29ddb0cd` |
| Commits after task base | 0 |
| Root `RESULT.md` before recovery | absent |
| Task-local `runs/qwen3-4b-b200-serve-currenttip-residual-profile-r2/` | absent |
| Recovered source/index diff | empty |
| Recovered untracked files | dispatch sidecars only: `.gpu-lease`, `.task-base`, `.task-started`, `.worker-goal.txt`, `.worker-prompt.txt` |

The post-base worker handoff commit is intentionally empty. This satisfies the
campaign handoff protocol while preserving the task's
`change_class=measurement`, empty `source_change_paths`, and
`integration_policy=archive_only` boundary. Root `RESULT.md` remains
uncommitted, and no `runs/**` artifact is committed.

## Required deliverables and authorities

No task-produced evidence exists for any measurement or acceptance authority:

- complete actual-current-tip c16 arms: **0 evidenced of 2 required**;
- retained exact client JSONs: **0 evidenced of 10 required**;
- c16 throughput median or reproduction delta: **unavailable**;
- health, accuracy, and serve-path attestations: **unavailable**;
- `omoe.profile` wall/GPU diagnostic: **unavailable**;
- relevant-shape `profile_ops` report: **unavailable**;
- task-local served-wall ledger: **unavailable**;
- smoke, positive gate, negative control, and PP/TG guardrail results:
  **unavailable**;
- optional `nsys`: **not evidenced**; `ncu` is forbidden by the task.

Accordingly `gate: n/a` is the only truthful gate record. There is no basis to
claim `GATE PASS`, `GATE FAIL`, a performance metric, reproducibility, a
regression, or a source-caused failure.

## Ceiling and decision boundary

The required terms in

`recoverable c16 share = measured non-overlapped served-wall share × realistic removable fraction`

are absent. G=1 eager prefill, G>=2 prefill, decode replay, synchronization,
and host/idle gaps therefore remain unsized. No causal residual and no eligible
QS7/QS6/QS4/QS8 consumer is named. This is not evidence that any ceiling is
below 5%; it is a failure to produce the contracted evidence within budget.

## Recipe outcomes

- `prefill-bucket-graph-capture=NOT_APPLICABLE`: this recovery has no G=1
  served-wall or bucket-regime measurement with which to evaluate the recipe.
- `decode-retirement-overlap-device-feedback=NOT_APPLICABLE`: this recovery
  has no served ledger or timeline with which to evaluate an overlap residual.
- `sse-delivery-async-native-gil-decontention=NOT_APPLICABLE`: this recovery
  has no health/path or host-idle evidence with which to evaluate the recipe.

These classifications apply to the evidence-free recovery closure, not to the
recipes' validity on other archived runs. No transferable mechanism was
measured, so no recipe is added or changed.

## Source boundary and cost

- Optimization candidates: **0**.
- Product/default/vendor/dependency changes: **0**.
- Oracle/gate/harness/benchmark/profile changes: **0**.
- New recovery measurements: **0**.
- Worker outcome: stalled beyond the fixed wall budget with no handoff
  evidence.
- Disposition: archive-only **FAIL**; do not merge or claim a residual result.

TASK-DONE qwen3-4b-b200-serve-currenttip-residual-profile-r2

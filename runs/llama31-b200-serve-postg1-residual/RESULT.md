---
slug: llama31-b200-serve-postg1-residual
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: not measured
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before:
metric_after:
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: Budget exhausted before fresh post-G1 qualification; no eligible NEXT is established.
---

# Result

## Verdict

**STOP — budget exhausted.** The task's `<=3h` wall-clock cap has passed.
No interrupted output is accepted as evidence, and no further measurement or
validation command was started after budget enforcement.

The task started at `2026-07-23T17:16:41Z`, as recorded in `.task-started`.
The fixed task budget permits zero optimization candidates and requires STOP
when measurement completes or the wall budget expires.

## Completed evidence retained

- The dispatch contract and `TASK.md` are present and complete.
- No completed task-specific five-repeat omoe/SGLang benchmark artifact is
  retained on disk, so there is no valid fresh median for `metric_before` or
  `metric_after`.
- No completed task-specific smoke, `omoe.gate_llama`, negative-control,
  accuracy, TG guardrail, serialized-ledger, or process-exclusivity result is
  retained on disk. Accordingly, this report does not claim `GATE PASS`.
- Completed steady-state nsys captures retained for this task: **0**.
- Completed targeted NCU sections retained for this task: **0**.
- Optimization candidates attempted: **0**, as required by the measurement-only
  contract.
- Product/default-path changes: **none**.

The committed inputs cite the prior LS1 result of
`1429.140 -> 1504.106 tok/s` (`+5.25%`) and pre-LS1 zero-cost decode ceilings
for gate/up, attention/mask, down GEMM, and RoPE. `TASK.md` explicitly requires
those shares to be remeasured after LS1; they are historical context, not valid
current-tip qualification evidence.

## Acceptance and readiness

The registered `>=5%` current-tip readiness bar was not evaluated with a fresh
serialized ledger or serving capture. Correctness, primary performance,
regressions, current zero-cost ceilings, and graph compatibility therefore
remain unqualified. No recipe precondition or candidate-readiness row can be
claimed from this run.

**NEXT: none.** No seam is already qualified by completed post-G1 evidence on
disk. Reopening requires a newly authorized budget and the task's full
correctness, exact five-repeat serving, ledger, and bounded profiling sequence;
interrupted output from this run must not be reused.

TASK-DONE llama31-b200-serve-postg1-residual

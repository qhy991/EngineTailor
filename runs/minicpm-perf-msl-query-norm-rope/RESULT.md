---
slug: minicpm-perf-msl-query-norm-rope
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: admission incomplete; dispatch-pinned worker timeout retained
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_gain
precision: bf16
fp8_baseline_attr: ''
candidate_commit: 025aa56a345c4211582236448d848a57a711f55a
recipe_outcomes: cross-backend-norm-rope-cast-parity=HELD;qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;mlx-shapeless-draft-geometry-partition=NOT_APPLICABLE
direction_id: minicpm-perf-msl-query-norm-rope
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Actual source-distinct query MSL filter and OFF/ON semantic files exist, but worker exceeded immutable deadline before handoff; no complete numerical/control or full worker/independent40 source admission exists.
direction_evidence: RESULT.md,runs/minicpm-perf-msl-query-norm-rope/primitive-report.json,runs/minicpm-perf-msl-query-norm-rope/manager-timeout-preservation.json
direction_reopen_trigger: A separately owner-authorized budget and legal sequential slot with complete numerical/control, all source-bound meanings and full worker plus independent40 on this immutable pair; never redraw or extend this timed-out task.
report_author: Codex root campaign manager; post-timeout preservation report, not worker handoff
summary: Timed-out MSL trial025aa56a preserved; primitive-only observations and32 semantic files do not admit source or claim model speedup; qualified integration remainsdf22 and defaultOFF.
---

# Manager-authored timeout preservation

The supervisor recorded event128 at2026-10-07T13:55:39Z: the original20min
worker deadline13:55:23Z expired before supervisor-confirmed handoff. It stopped
the worker; task status is failed. RESULT.md did not exist when root resumed
cleanup at14:36:06Z. This report was written afterward solely to retain the
terminal failure and enable deterministic archive/cleanup. It does not assert
that the worker finished on time, that independent verification passed, or that
the source-gain gate was run. Original04:02:09/14:02:09/16:02:09UTC unchanged.

One source candidate exists:025aa56a345c4211582236448d848a57a711f55a, parent
df22b0b8cf10bd820643a0b5325a33b53b99b32b, changing only dspark.py. It adds an
actual mx.fast.metal_kernel query RMSNorm128/native-order RoPE consumer. Kernel
source and generated body, grid(32,112,1), threadgroup(32,1,1), row layout,
numerical checks and every primitive sample are retained. The original primitive
report was emitted before the source commit and labels HEADdf22; its recorded
source SHA binds the edited bytes, which the manager preservation manifest
cross-checks against025aa56a. Do not silently relabel this precommit provenance.
The bounded Git bundle retains the exact candidate commit/object as well as the
canonical archived diff; source is never integrated into main or campaign tip.

Primitive report13:41:04.431711–13:41:04.832264UTC says all candidate arrays
exact for its retained checks. Native median196083.5ns versus candidate176854ns;
compiled median173666.5ns versus candidate161312.5ns. Two separate200/200 sample
comparisons are exploratory complete-consumer filters, not model E2E, TTFT,
TPOT or statistical source admission. Peak6264212bytes, finalactive/cache0/0.
Actual source/API/layout/tail/check coverage remains exactly in the raw report;
this report adds no broader correctness claim.

Both semantic/off and semantic/on contain full16-case candidate/original files,
receipts, pairs and named worker reviews. Both --check-review logs record
SEMANTIC REVIEW ACCEPTED. These are retained worker judgments, not a root
re-review or independent numerical proof. The task's registered numerical/
corrupt control and complete40-arm worker plus separate40-arm independent source
draw are absent. PrimaryE2E before/after is therefore unavailable; gate n/a,
source/default-ON admission false. No primitive-to-model gain inference.

Cast-parity recipe's staged-rounding concern informed the actual primitive
comparison (HELD only at that exploratory scope). The Qwen under-graph fusion
recipe is not this native official-drafter scheduling target. The whole-drafter
shape-partition recipe's existing graph rejection was not retried. Neither is
used as evidence that broader graph/fusion coverage is closed.

New owner instruction prohibits further Mini model/worker/final qualification
jobs and authorizes return to qwen3-m4-astra-10h-20261007 after independent
cleanup audit. Root found no live owned worker/model/service or common lock
holder. It stopped only the idle owned loop/supervisor; unrelated apps and
peer processes remain untouched. Preserve every failure, raw measurement,
semantic artifact and immutable task/contract pin. Paging is telemetry only.
This is FAIL/PARKED by incomplete timeout, not a measured MSL E2E rejection,
saturation, source promotion or hardware-qualified delivery.

TASK-DONE minicpm-perf-msl-query-norm-rope

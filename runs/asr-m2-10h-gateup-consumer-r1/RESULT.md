---
slug: asr-m2-10h-gateup-consumer-r1
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: worker Goal blocked before model activity; source unattempted
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: projection-weight-fusion=NOT_APPLICABLE;vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: asr-m2-10h-native-projections
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: Goal creation was observed but the exact worker Goal became blocked with zero recorded tokens; source and device experiment never started. This is control-plane failure, not numerical or performance evidence.
direction_evidence: RESULT.md,runs/asr-m2-10h-gateup-consumer-r1/evidence/goal-blocked.json
direction_reopen_trigger: A compatible canonical launch with exact Astra/xhigh Goal actively recording work, preserving both unstarted attempts and immutable source hypothesis.
summary: Manager recovered blocked zero-activity worker; unchanged stock, no candidate or measurements, failure archive only.
---

Manager-authored failure report. The canonical launcher observed creation of the exact worker Goal,
but later read-only metadata inspection found status blocked and tokens_used0. A live TUI alone
was insufficient semantic liveness. The source branch remains immutable stockb46ed5c2417d43ca1151633130472dcd703d4765; no source
edit, experiment evidence directory, model measurement or worker RESULT existed before recovery.
The failure evidence records metadata only; no worker pane or transcript was read.

The manager stopped only this owned blocked session and preserved the Goal's existing blocked status,
source, task snapshots, event history and original deadline. No model/effort substitution, package
installation or measurement redraw occurred. The precise client/provider failure is unknown.
Installed CLI0.146.0 could display the requested model/effort but that did not establish model activity.

Recipe outcomes are NOT_APPLICABLE to this unstarted worker, not a rejection of the source mechanisms.
There is no numerical, semantic, performance or independent verification result. Existing canonical
task snapshot validation binds the unchanged base for rejection archive only. No empty source commit
or green receipt is manufactured. Canonical cli merge --assume-red owns archive and cleanup.

TASK-DONE asr-m2-10h-gateup-consumer-r1

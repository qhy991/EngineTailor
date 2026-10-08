---
slug: asr-m2-10h-shared-weights-source-pair
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: fixed set incomplete and report/handoff deadline missed; independent verification absent
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=NOT_APPLICABLE
direction_id: asr-m2-10h-shared-weights-source-pair
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Corrected observation and full source-view precheck artifacts passed,but only29of40arms completed at fixed cutoff;worker then exceeded45minutes without RESULT or handoff. No independent verification or valid comparative statistic.
direction_evidence: RESULT.md,runs/asr-m2-10h-shared-weights-source-pair/evidence/terminal.json,runs/asr-m2-10h-shared-weights-source-pair/evidence/incomplete-audit.json,runs/asr-m2-10h-shared-weights-source-pair/evidence/ownership.json,runs/asr-m2-10h-shared-weights-source-pair/evidence/manager-timeout-recovery.json
direction_reopen_trigger: A separately identified prospective apparatus/budget change with concrete evidence;preserve this partial set permanently and never resume or redraw it unchanged.
summary: Manager-recovered timeout FAIL with29of40arms retained;metadata/precheck evidence improved but no complete comparison,calibration or gain admission.
---

Manager-authored archival recovery after canonical event164 at10:54:57Z. Dispatch10:09:57Z;collection cutoff10:44:57Z;hard taskcap10:54:57Z. No RESULT or handoff was present at timeout. Candidate21982ce5f176f9e026f5ef618a0024a0b1a75d39 restores the exact19b7 source;accepted integration remainsstockb46ed5c2417d43ca1151633130472dcd703d4765. No new source commit or measurement was made during recovery.

The retained terminal.json reports29complete arms and one partial arm,ending10:45:00.798292Z after1768.772428s of collector lifetime. incomplete-audit.json explicitly declares the prescribed n10 statistics permanently invalid/incomplete and calibration unqualified. Preserve every raw arm and partial row without normalization,trimming,resumption or redraw. No effect size or speedup is computed from this incomplete draw.

The worker ownership.json reports707matching parameters,4076104960logical bytes per view,shared storage for every parameter,original mx.load restored and observer exports released. The12complete source-view output prechecks passed against frozen originals,with a recorded worker review. These are useful preparation artifacts,not a completed statistical control. Retain their exact observer code/source/negative controls and all progress files. Gate/control/semantic-check/final-smoke logs contain PASS markers;these are worker quality artifacts,not an independent source verification. The manager has not promoted the source or substituted the worker review for independent verification.

The four recipe outcomes are NOT_APPLICABLE to a new admission/transfer decision in this failed comparison: the task restores prior immutable capability evidence rather than testing a new mechanism,and the new comparison is incomplete. Their original tested outcomes remain unchanged in the cited19b7 archive. This record makes no new scientific recipe verdict or calibration claim.

Manager uses canonical completion_commit_ready to pin exact existing candidate/source/task material and artifact boundary for a red rejection archive only. Canonical merge --assume-red archives and cleans after proof. All original partial evidence is retained. No worker pane or transcript was inspected. The task and scientific comparison remain failed/incomplete despite the quality log markers.

TASK-DONE asr-m2-10h-shared-weights-source-pair

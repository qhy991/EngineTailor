---
slug: asr-m2-10h-gateup-consumer
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: worker did not start; no source or measurements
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
direction_reason: Canonical launcher failed before worker Goal readiness; source mechanism is unattempted and not falsified.
direction_evidence: RESULT.md,runs/asr-m2-10h-gateup-consumer/evidence/launch-failure.json
direction_reopen_trigger: Verified compatible installed CLI launch with unchanged model/effort/Goal requirement, then a new canonical dispatch of the unchanged source hypothesis.
summary: Manager failure report for unstarted worker; no code change or device experiment; preserve launch and task evidence with independent verification absent.
---

Manager-authored failure report for event106. The canonical launcher returnedrc1 after Codex TUI readiness was not observed. No worker Goal or model experiment started. The only remaining processes were the failed allocated lock wrapper and shell; manager stopped that owned session after confirming the failed state. No worker pane or transcript was read.

HEAD remains the immutable dispatch baseb46ed5c2417d43ca1151633130472dcd703d4765; no source commit was manufactured. All task/contract bytes match the trusted task source and the canonical compiler validation. Because launch failed before normal dispatch pinning, recovery captures them now and explicitly records that later timestamp. The candidate pin identifies unchanged stock solely for rejection archive; it is not independent source verification.

Recipe outcomes are NOT_APPLICABLE to this unstarted execution: no worker consulted or tested them. The manager's existing source/recipe assessment remains the rationale for a future bounded task. There is no gate, semantic, performance, MSL execution or source-failure conclusion. No numerical or performance acceptance is implied. No benchmark or model command ran in recovery. Canonical cli merge --assume-red archives this failure only. Task source scope, timestamps and event106 remain immutable.

TASK-DONE asr-m2-10h-gateup-consumer

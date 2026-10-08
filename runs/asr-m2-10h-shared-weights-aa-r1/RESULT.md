---
slug: asr-m2-10h-shared-weights-aa-r1
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: worker launch failed; apparatus unattempted
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_ids: none
direction_id: asr-m2-10h-shared-weights-aa
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: Canonical TUI readiness was not observed before Goal creation; no source-view construction or control set started.
direction_evidence: RESULT.md,runs/asr-m2-10h-shared-weights-aa-r1/evidence/launch-failure.json
direction_reopen_trigger: New canonical launch with active recorded Goal work,keeping the unchanged unattempted control protocol.
summary: Unstarted control worker; zero samples and unchanged stock; manager failure archive only.
---

Manager-authored launch failure report. The canonical dispatcher returnedrc1 before worker Goal readiness. No source edit,model load,control sample or worker RESULT exists. HEAD remainsb46ed5c2417d43ca1151633130472dcd703d4765;no commit was manufactured. Manager stopped only the failed owned shell,validated exact source/task/compiled material,and pinned unchanged stock solely for rejection archive. Snapshot capture happened during recovery and is not represented as a completed initial dispatch. No worker pane or transcript was inspected. This does not falsify the apparatus or provide a model-quality/performance result. Canonical cli merge --assume-red owns archive and cleanup. All original deadlines,source and task bytes remain unchanged.

TASK-DONE asr-m2-10h-shared-weights-aa-r1

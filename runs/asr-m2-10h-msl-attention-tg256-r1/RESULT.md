---
slug: asr-m2-10h-msl-attention-tg256-r1
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: worker launch failed; attention source unattempted
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: attention-decode-kernel-swap=NOT_APPLICABLE;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE;sdpa-layout-dispatch=NOT_APPLICABLE
direction_id: asr-m2-10h-attention-consumer
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: Canonical TUI readiness was not observed before Goal creation; no native consumer measurement, source adaptation or timing started.
direction_evidence: RESULT.md,runs/asr-m2-10h-msl-attention-tg256-r1/evidence/launch-failure.json
direction_reopen_trigger: New canonical launch with active recorded Goal work,keeping the unchanged unattempted attention task.
summary: Unstarted attention worker; zero samples and unchanged stock; manager failure archive only.
---

Manager-authored launch failure report. The canonical dispatcher returnedrc1 before worker Goal readiness. No source edit,model load,control sample or worker RESULT exists. HEAD remainsb46ed5c2417d43ca1151633130472dcd703d4765;no commit was manufactured. Manager stopped only the failed owned shell,validated exact source/task/compiled material,and pinned unchanged stock solely for rejection archive. Snapshot capture happened during recovery and is not represented as a completed initial dispatch. No worker pane or transcript was inspected. This does not test or falsify the attention source mechanism or provide a model-quality/performance result. Canonical cli merge --assume-red owns archive and cleanup. All original deadlines,source and task bytes remain unchanged.

TASK-DONE asr-m2-10h-msl-attention-tg256-r1

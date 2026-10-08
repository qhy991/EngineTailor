---
slug: asr-m2-10h-audio-encoder-compile
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: no worker activity or source experiment; canonical startup failed
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: asr-m2-10h-audio-encoder-compile
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: Canonical launcher failed before Goal readiness; complete audio encoder mechanism remains unattempted.
direction_evidence: RESULT.md,runs/asr-m2-10h-audio-encoder-compile/evidence/launch-failure.json
direction_reopen_trigger: Compatible canonical worker startup with active recorded Goal work, retaining this unstarted attempt.
summary: Unstarted encoder worker; unchanged stock and no experiment data; manager failure archive only.
---

Manager-authored failure report. The canonical launcher did not observe Codex TUI readiness and returnedrc1 before sending the worker Goal. No source edit, model load, measurement or worker result exists. HEAD remains immutable dispatch baseb46ed5c2417d43ca1151633130472dcd703d4765; no source commit was manufactured. Manager stopped only the failed owned shell, validated exact task bytes and compiled contract through canonical machinery, and captured the failure material explicitly at recovery time. Candidate identity is pinned solely for rejection archival, not independent verification.

The campaign-local wrapper that previously enabled gateup-r3 did not make this launch ready. Exact error for this particular failed worker remains unknown; it is not inferred from a different diagnostic. No worker pane or transcript was read. Recipe outcomes are NOT_APPLICABLE to an unstarted execution; this is no rejection of graph compilation. No numerical, semantic or performance claim exists. Canonical cli merge --assume-red owns failure archive and cleanup. Original task and timestamp remain unchanged.

TASK-DONE asr-m2-10h-audio-encoder-compile

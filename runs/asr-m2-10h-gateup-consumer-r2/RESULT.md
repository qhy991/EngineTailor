---
slug: asr-m2-10h-gateup-consumer-r2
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
direction_evidence: RESULT.md,runs/asr-m2-10h-gateup-consumer-r2/evidence/launch-failure.json
direction_reopen_trigger: Verified compatible installed CLI launch with unchanged model/effort/Goal requirement, then a new canonical dispatch of the unchanged source hypothesis.
summary: Manager failure report for unstarted worker; no code change or device experiment; preserve launch and task evidence with independent verification absent.
---

Manager-authored report for a canonical launch that failed before Goal creation. Source remainsb46ed5c2417d43ca1151633130472dcd703d4765, with no edits, experiment outputs or source commits. No model/effort change or performance conclusion exists. All task inputs match the trusted source through canonical compiler validation, captured explicitly at recovery time because normal launch never reached material pinning. The manager stopped only the failed owned shell.

A separate diagnostic terminal, with no worker task or Goal prompt, reproduced an account/read workspace-routing discovery timeout for the bundled0.160.0 CLI under inherited tmux context. Clearing inherited parent Codex context reached the requested Astra/xhigh startup. The smallest applicable environment correction is being checked before another dispatch. This is control-plane evidence, not a test of gate/up or proof of an optimization failure. No worker pane/transcript was opened. Recipe outcomes are NOT_APPLICABLE to this unstarted execution.

No independent verification, numerical gate, semantic review, MSL execution or timing result exists. Pinning unchanged stock is solely for canonical rejection archive; no empty candidate commit or green receipt is manufactured. Original timestamps and failed launch event remain unchanged.

TASK-DONE asr-m2-10h-gateup-consumer-r2

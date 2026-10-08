---
slug: asr-m2-10h-full-step-paired
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: measurement set incomplete; semantic review unreviewed; no independently verified completion
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;cross-backend-norm-rope-cast-parity=HELD
direction_id: asr-m2-10h-full-step-paired
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The registered forty-arm set stopped at its prospective collection deadline after twelve arms; worker timeout prevented complete semantic review and final handoff. This is completion and measurement failure, not an observed numerical failure.
direction_evidence: RESULT.md,runs/asr-m2-10h-full-step-paired/evidence/collection-receipt.json,runs/asr-m2-10h-full-step-paired/evidence/partial-analysis.json,runs/asr-m2-10h-full-step-paired/evidence/quality-commands.json,runs/asr-m2-10h-full-step-paired/evidence/manager-timeout-recovery.json
direction_reopen_trigger: A separately registered task with a prospectively changed measured apparatus or source mechanism and feasible budget, retaining this incomplete set and all eight failed controls; never resume or redraw this draw.
summary: Manager recovered immutable source and partial evidence after worker_timeout;12 of40 arms completed; no full paired statistics, semantic acceptance, independent qualification or gain; failure archive only.
---

# Manager recovery of timed-out task

Author: Codex campaign manager, gpt-6-astra/xhigh. This report is written after canonical event104
(worker_timeout at2026-10-08T02:51:15Z). The worker did not finish its report or handoff. No time,
source, task contract, raw sample or prior event is changed by recovery. The campaign remains running.

Candidate 58175a53853c5f3929ac6ad4fa086b34f546c374 is a child of the immutable stock dispatch base
b46ed5c2417d43ca1151633130472dcd703d4765. Manager Git comparison confirms all three runtime blobs
remain exactly19b7f552c76ea465ba1e08e8a251bbaa76cb487c. No runtime refinement occurred.
Public is stock and candidate selects the archived MSL/full-step prototype; worker source-audit.json
and reused-evidence.json retain its proof references. No source is eligible for integration.

Memory -> evidence: the worker retained actual wiki retrievals, all four recipe assessments, exact
source audit and eight historical failed controls. Reported recipe outcomes above are preserved
from evidence/recipe-outcomes.json, not promoted into new performance lessons. Manager examined
the saved source and terminal measurement/quality receipts, without reading a worker transcript.

Hypothesis -> try: one fixed ten-quartet contemporaneous stock/public versus whole-step/candidate
comparison. A single serial collector called the unchanged benchmark, constructing and closing
one Engine per arm. Collection began02:11:35.273479Z and ended02:41:00.508778Z at the prospectively
fixed35-minute-from-dispatch collection cutoff. Receipt elapsed1765.228364792seconds includes
only the collector lifetime. Twelve complete arms (three quartets),72 measured rows, and their
warmup evidence are retained; arm12 was interrupted during warmup. Preserve all files, including
failed preparation log and partial arm output. Do not resume, redraw, extrapolate or replace n10/df9
with an after-the-fact smaller protocol. Full registered confidence and20-per-label case guardrails
are unavailable. The saved partial analysis explicitly reports null full-set statistics.

Judge: completion FAIL. Evidence/quality-commands.json records separate worker numerical gate
and corrupt control returncode0. The semantic collector completed after the supervisor timeout,
but semantic/review.json has blank reviewer identity and excerpts. Therefore semantic acceptance
is unproven. No independent supervisor verification receipt exists. The top-level gate is n/a for
the unverified overall handoff; this does not erase the saved numerical/control logs or allege a
numerical failure. Model correctness evidence, measurement completeness and performance admission
remain distinct. No benchmark or device command is launched by manager recovery.

The absent worker session and process handles were checked before recovery. The candidate and
all raw task artifacts stay unchanged. The manager validates task snapshots, attached branch,
source scope and fresh report through canonical completion checks, then pins the candidate only
for rejection archival. Canonical cli merge --assume-red must archive without runtime integration,
with independent verification explicitly absent/red. This marker completes the failure report,
not the original experiment's acceptance requirements.

TASK-DONE asr-m2-10h-full-step-paired

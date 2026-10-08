---
slug: asr-m2-10h-msl-attention-tg256-r2
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: completion budget and mandatory report/handoff missed; independent verification absent
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: attention-decode-kernel-swap=NOT_APPLICABLE;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE;sdpa-layout-dispatch=HELD
direction_id: asr-m2-10h-attention-consumer
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Source was committed and local/quality artifacts exist,but the worker exceeded45minutes without RESULT or canonical handoff;no independent source verification or acceptance.
direction_evidence: RESULT.md,runs/asr-m2-10h-msl-attention-tg256-r2/evidence/manager-timeout-recovery.json,runs/asr-m2-10h-msl-attention-tg256-r2/evidence/paired.json,runs/asr-m2-10h-msl-attention-tg256-r2/evidence/quality-status.json
direction_reopen_trigger: A separately bounded completion/qualification task on the exact retained source,with prospective budget and no repeated local timing draw.
summary: Manager-recovered timeout FAIL; preserve committed TG256 source and all artifacts without source adoption or independent quality claim.
---

Manager-authored failure report after canonical event159 at2026-10-08T10:02:32Z. The worker was dispatched09:17:29Z and exceeded its45minute cap without RESULT.md or handoff. This report is archival recovery,not an on-time worker deliverable. No deadline is extended and no measurement is resumed. Exact committed candidate0781f2cfc6e671465816460299ff82e4ac43da9d remains isolated from stock integrationb46ed5c2417d43ca1151633130472dcd703d4765.

Bounded first-party evidence inventory: paired.json reports complete with810rows (planned162warmup+648measured) and all_exact=false; execution.json reports129decode rows,two graphs/traces and retained native prefill/residual paths;quality-status.json reports gate/control/semantic subprocess exits0. Logs contain GATE PASS,CONTROL PASS,SEMANTIC REVIEW ACCEPTED and finalSMOKE PASS. These are worker artifacts,not an independent verifier pass. The manager has not independently reviewed the new semantic judgments or admitted source quality/performance. Preserve benchmark.json,raw comparisons,precheck errors,execution traces,semantic pairs/review and external tensor manifest in full. No comparative effect size or gain is asserted here.

Manager recipe interpretation for this rejection record: attention-decode-kernel-swap's CUDA capture restriction and attention-tile-quantization-not-bandwidth's measured B200 occupancy mechanism are NOT_APPLICABLE as literal M2 mechanisms;their cautions remain recorded. sdpa-layout-dispatch HELD only as the requirement to examine actual supported native shape/layout,as documented in pinned source and prior actual path profile. This is not independently verified performance transfer or a scientific direction closure.

Canonical completion_commit_ready checks the existing candidate/source/task material and artifact boundary solely to pin this failure archive. Canonical merge --assume-red owns rejection archive and safe cleanup. The original source hypothesis remains parked;all timings stay exploratory,defaultOFF and unadopted. No worker transcript or pane was inspected.

TASK-DONE asr-m2-10h-msl-attention-tg256-r2

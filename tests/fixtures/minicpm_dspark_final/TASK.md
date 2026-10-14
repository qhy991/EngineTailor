---
task_contract_version: 2
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52"
hardware: "Apple M4 GPU, 16 GiB unified memory, macOS arm64"
accelerator_count: 1
workload: "agent-v1-b1-ctx4096-o256; BF16; batch=1; sixteen bilingual real requests; four equal-weight categories; native checkpoint chat template; greedy non-thinking; fresh KV per request; frozen-original teacher trajectories"
primary_metric: equal_category_geomean_request_latency_ms
metric_direction: lower
benchmark_command: "python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/minicpm/bench_dspark.py --runtime-worktree . --repeats=5 --output runs/minicpm-dspark-final-qualification/comparison-normal"
benchmark_repeats: 5
guardrail_command: "python -m enginetailor.models.minicpm.gate_dspark --negative-control"
noise_budget: "Read-only final exact-tip source qualification. Both complete320-observation normalEOS/fixed64 OFF/ON studies retain every warmup/measured output. Absolute cost only; no gain/default-ON admission, source optimization or scientific saturation claim."
metric_level: L2
cell: minicpm5-m4-agent-v1
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: minicpm-dspark-final-qualification
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: none
direction_id: minicpm-dspark-final-qualification
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: minicpm5-2b-m4-bf16-agent-v1
ecosystem_policy_version: 1
optimization_intake_path: campaigns/minicpm5-m4-dspark-24h/ecosystem/intake.json
optimization_intake_sha256: 782fbb07692457c2d5a11e0eacc98b6ba47da6dd25f3051fd2dcc7eb43612df9
ecosystem_candidate_ids: official-minicpm5-dspark,mlx-dspark-native,deepspec-reference,mlx,mlx-lm
win_bar: "Final source qualification SLA: exact unchanged dispatch-base/integration tip and empty source diff; guard/smoke, registered numerical >=98percent overall AND EN/ZH, corrupt-control PASS, all genuine official block7/eight-row state edges PASS; fresh full16 ON and full16 OFF frozen-original semantic reviews; both complete320-observation EOS/fixed64 studies with all640 output occurrences fully reviewed and source/hash bound; finite TTFT/TPOT/phases, actual proposal/acceptance/fallback counters, lifecycle allocator peak<=16GiB and all five OFF mechanisms retained. STOP/archive-only; successful_source_qualification true only if complete; independently green durable archive remains required."
headroom_citation: "DRAFT prerequisite: final qualification is a mandatory delivery authority boundary, not an optimization headroom claim. Currently admitted95f60191620ffd26b8a88910134f564229c8e60f is bound by independent event122 and supported integration/archive123, plus full640 manager review. Before activation the sole manager must bind the actual final integration tip, all intervening source-admission receipts, current selected-path profile and incomplete search evidence. Fresh final evidence is mandatory even for unchanged source."
budget_limit: "120 minutes from canonical dispatch including queues, loads, gate/control, fresh ON/OFF semantics, both full comparisons and reviews; zero source candidates/commits and unchanged HEAD. Reserve15min report/handoff. Plan activation by2026-10-06T23:20:37Z to protect full remaining delivery; original cutoff2026-10-07T03:20:37Z/hard end05:20:37Z never extended. No self-dispatch."
worker_wall_minutes: 120
gate_module: enginetailor.models.minicpm.gate_dspark
gate_command: "python -m enginetailor.models.minicpm.gate_dspark"
precision: bf16
fp8_baseline_attr: ""
---

# DRAFT: Fresh exact-tip MiniCPM DSpark source qualification

This draft is not dispatchable and does not freeze source search. Before
activation, the sole manager must select and bind the actual current integration
tip, its admission/archive receipts and current selected-path evidence, register
this direction and ELIGIBLE backlog entry, and confirm the legal current phase
and floor. The source qualification marker is separate from ordinary profiling.
Scientific search may remain incomplete. Source qualification, supported main
promotion and public target hardware qualification are distinct boundaries.

Plan this task to begin no later than2026-10-06T23:20:37Z, with120 minutes
including all collection and full review. The original source cutoff is
2026-10-07T03:20:37Z and hard end05:20:37Z. The prospective earlier delivery
reserve requires a separate committed exact-task authority and all trusted
finalizer checks after independent verification/archive; this worker cannot
apply it or extend any clock. A late or incomplete task is reported honestly.

Read .task-contract.json first, OBJECTIVE, the manager's final source binding,
all accepted-source records and the immutable experiment originals. Stay at
.task-base: no source, judge, benchmark, recipe, fixture, dependency, environment
or frozen-data edit; no commit, switch, repair or download. Evidence drivers and
reports may be written only under this task's runs/ directory. No new tensor
archive is requested. Keep every raw output and log, without hiding a failed run.
CPU smoke before and after; finish with unchanged full HEAD/runtime hashes and
empty tracked diff. A different source tip needs fresh manager activation.

Use /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python and
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk. Preserve target
revisionf97400052a43d642bbc6e9975e2397e3ae6a6b52 and the official BF16 draft
revision114a20fdbf53220712c7fbdd7dccddbf1dedebb4 at
/Users/haiyan-mini/.cache/enginetailor/minicpm5-dspark-114a20fd. No package install
or unrelated model is permitted. Every model command uses the single
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock exactly once. MAIN
acceptance_runner, registered gate/control and trusted benchmarks need an outer
MAIN lock_run. MAIN gate_semantic_dspark owns its lock: do not wrap it. Set
PYTHONSAFEPATH=1 for absolute MAIN scripts. Bound queues/process groups/cleanup
by the task deadline and reserve15 minutes for handoff; no idle model residency.

Run the trusted MAIN acceptance_runner against the exact task worktree, then
registered --negative-control separately. Save complete raw stdout/stderr and
source/tool/input/checkpoint bindings. Require >=98percent teacher-forced top1
overall AND English/Chinese under the unchanged independent BF16 reference,
corrupt control PASS, actual seven-proposal/eight-row verification, all retained
KV/pending-tap content and state/offset/rollback/EOS/budget/isolation/4096 edges,
and genuine nonzero official drafter participation. Gate flags, old source
records, isolated operator checks or semantic review cannot substitute for this.

Collect fresh complete16 ON answers through trusted MAIN gate_semantic_dspark.py
with --baseline-variant candidate --candidate-variant dspark-on, this campaign's
frozen original-output directory and explicit official --draft-snapshot. Keep
canonical ON evidence under runs/minicpm-dspark-final-qualification/semantic so
supervisor verification consumes the advertised ON support. Also collect fresh
complete16 OFF answers with --candidate-variant dspark-off into a distinct
semantic-off directory. OFF review supplements the mandatory ON review.
For each mode read every complete input message/tools/rubric and original/candidate
raw answer; record named ordered decisions, reasons and changed excerpts bound
to this exact source. Known original errors remain observations, not factual
gold. Validate --check-review separately for each collection; uncertainty,
regression or stale commit/corpus/answer bindings block final qualification.
Never regenerate or progressively replace the frozen originals.

Run the exact benchmark_command uninstrumented. Run the same trusted benchmark
with --fixed64 and a distinct comparison-fixed64 output. Each study contains
160 measured top-level rows plus160 nested warmup rows under10 whole-suite arms:
80 measured and80 warmup for each OFF/ON mode,16 cases times5 repetitions.
Both studies retain all640 output occurrences, complete token IDs/raw XML/EOS/
finish reasons, exact warmup/mode/repeat identities and source/output hashes.
Read all complete unique texts and map every occurrence by exact content; record
named full-output comparisons with reasons and changed excerpts. Every normal
EOS output must be nonregressing against the frozen experiment original.
Fixed64 post-EOS continuations remain fully retained diagnostics. No shortened
set, redraw, trimming, warm-prefix substitution or stock point-estimate gain.

Report absolute equal-category request scores, actual finite TTFT/TPOT,
synchronized prefill/draft/verify/emit phases, proposal/acceptance/fallback counts,
output tokens per verify, preparation cost and lifecycle allocator memory.
Keep cold preparation separate from warmed measurement while retaining its peak.
MLX active/peak/cache metrics describe their allocator scope; they do not certify
whole-system unified-memory footprint. Retain actual selected local norm/RoPE,
decoder-block/full-step/draft/eight-row compilation counters, all five compatible
OFF mechanisms, and full-row verify logits/state. Preserve no-draft rollback.
This task performs no40-arm gain admission or source optimization; default OFF
remains selected. No unpaired comparison can authorize default ON or a speedup.

RESULT may record successful_source_qualification: true only when every requested
quality, review, cost, resource and exact-source check is complete. A successful
read-only task reports STOP/default_on:false/strategic_merge:false/gate:PASS,
with source qualification evidence, all artifact hashes, actual timing and
limitations. A failed correctness stage is FAIL; incomplete qualification does
not receive the success marker. recipe_ids:none grants no runtime recipe edit.
Direction outcome records the tested measurement boundary, without claiming
scientific saturation or closing untried optimization mechanisms.

Keep RESULT.md and runs/ evidence untracked for canonical supervisor archive.
Run MAIN worker_handoff --slug minicpm-dspark-final-qualification, require
HANDOFF READY, then report TASK-DONE minicpm-dspark-final-qualification. Independent
supervisor green verification and durable archive are still mandatory. No
controller mutation, self-dispatch, publication, source promotion or cleanup.

---
slug: minicpm-cb-consumer-bound-diagnostic
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1555.8903553057116
metric_after: 1555.8903553057116
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE
direction_id: minicpm-cb-consumer-bound-diagnostic
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: "Tiny forwarding passes, but both fixed cohort reductions reject zero-duration selected empty buffers and both fixed perturbation ratios exceed 1.03; interval attribution remains UNKNOWN."
direction_evidence: RESULT.md,runs/minicpm-cb-consumer-bound-diagnostic/evidence/full-diagnostic-audit.json,runs/minicpm-cb-consumer-bound-diagnostic/evidence/selected-timestamp-audit.json
direction_reopen_trigger: "A manager-reviewed public observer/reducer and complete before-state capture preparation resolving the measured empty-buffer timestamp rejection and overhead, then a separately bounded task preserving all quality, full answers and all four fixed arms; no repair or retry of this task."
summary: "Read-only STOP at unchanged df295dd7; full retained-source quality, 80 primary rows and native EOS pass; one tiny route passes and the complete auxiliary/four-arm observer set fails attribution qualification."
---

The contract is v2 with no legacy warnings or unresolved target/metric ambiguity. This is an archive-only measurement task for MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4/16 GiB, BF16, agent-v1-b1-ctx4096-o256. HEAD and dispatch base remain `df295dd7f4c309fb0e30315f81ece536c746c76e` on `task/minicpm-cb-consumer-bound-diagnostic`. No target, oracle, gate, environment, frozen original, dependency or accepted selection changed. Zero source candidates, zero worker adapter builds, zero device retries and no worker-owned tracked change; therefore no source commit or empty commit was made. RESULT.md and every runs artifact remain uncommitted. The 90-minute dispatch-pinned end is 2026-10-06T02:45:27Z; optional device cutoff 2026-10-06T02:30:27Z was not extended.

I read the philosophy/architecture, the local enginetailor-profiling skill, recipes/INDEX.md, both declared ANTI recipes and relevant MiniCPM EXPERIENCE entries. The bandwidth recipe's CUDA single-launch traffic mechanism is NOT_APPLICABLE: physical traffic and a calibrated M4 bandwidth denominator were not measured. Its caution prevented a datasheet/ceiling claim. The native-fragment recipe's CUDA fusion mechanism is NOT_APPLICABLE: no fragment fusion was proposed or admitted. Its reachability caution led me to retain the actual public Session hits, native growth fallback and both real prompt lengths rather than infer execution from flags. No new recipe is drafted because this task does not isolate a generalizable kernel optimization mechanism.

The falsifiable observer claim and complete fixed plan are in `evidence/hypothesis.json` and `evidence/fixed-diagnostic-plan.json`. `evidence/bound-precondition-audit.json` validates the four committed bound helper hashes, exact reverse filename substitutions/source ASTs, forwarded descriptor a288e880, source85516896 and unchanged57600-byte binary9b5f2ccc. Source/SDK/compiler/public-header/official-source/library pins, copied producer sources/compile receipts and first CPU receipts are retained in `evidence/source-binding.json` and `evidence/producer-copies/`. All290 prior forwarded archive file hashes were replayed. Old86/139/exit1 attempts and the timestamp-only public220 query are copied under `evidence/prior-attempts/`; that public query was not repeated.

Canonical jobs retain the original venv launch. The fresh direct-app environment-only control imports no model or Metal and precedes all observer work. Every device job uses the trusted lock_run parent once with the common metal-measure.lock; semantic_compare owns its own lock and was never wrapped or injected. Instrumented exec alone receives the prescribed Python.app image, command-scoped __PYVENV_LAUNCHER__, reviewed DYLD library and an exclusive absolute trace. The bound same-process runner removes DYLD/trace variables before provenance children. Gate imports resolve from this exact worktree; main PYTHONPATH is used only by the -P handoff commands, whose __file__ check is saved in `evidence/handoff-import.log`. Per-process started/terminal receipts retain argv, full launch environment, PID, source, runtime9/corpus/package binding, lock, deadline, return and log hash. Before/after snapshots confirm all9 runtime files, all41 RECORDs, all166 LM sources, original environment schema and frozen corpora unchanged; initial RECORD-hashed file contents pass. All diagnostic children terminated and the common lock is available.

Unchanged registered commands were executed exactly: `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`; the separate same command with `--negative-control`; and `python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5`. Canonical gate is430/433 (99.307159%), English262/262 and Chinese168/171 (98.245614%); all required floors pass. Corrupt0/433 is rejected, CONTROL PASS. Instrumented gate/control independently reproduce the same counts. Guard and CPU smoke pass before and after. `evidence/quality-audit.json` recomputes all80 native raw benchmark rows, complete alternating pass order, all16 five-sample medians and equal-category aggregates.

| Absolute unchanged-source measurement | Value |
|---|---:|
| Registered primary before = after, ms | 1555.890355306 |
| Registered equal-category TTFT, ms | 290.084456238 |
| Registered equal-category decode, ms/token | 53.581664413 |
| Native complete-EOS answer wall, ms | 1545.683441448 |
| Native complete-EOS TTFT, ms | 288.267805537 |
| Native complete-EOS decode, ms/token | 53.300309171 |
| Primary/native peak MLX bytes | 5837574252 / 5837574252 |
| Native input preparation, ms | 4964.735792 |
| Native model preparation, ms | 908.179208 |
| Native full-suite warmup, ms | 31174.658208 |

Category primary latencies are tool_use1443.169508, coding1792.792468, retrieval2257.123474 and conversation1003.490520 ms. These are absolute retained-source measurements, not A/A gain. The full-EOS wall helper remains SHAbee2534b and writes `runs/minicpm-cb-consumer-bound-diagnostic/complete-answer-wall.json` with the actual pinned deadline. All16 final raw/decoded answers, input IDs, tokens and EOS match canonical semantic evidence and frozen originals, with433 emitted native tokens. The unchanged helper retains whole warmup duration rather than separate warmup answers; each diagnostic cohort separately retains all433 teacher warmup predictions. New-tip physical GPU-busy/wall share and DRAM/roofline remain UNKNOWN; the task's historical1.18/1.10% construction shares are not relabeled as this tip's physical estimate.

I read all16 complete inputs/tools/rubrics and both full forty-entry retrieval logs, complete original/canonical/native/auxiliary raw outputs, code/path constraints and EOS. The source-bound frozen original is92b318dc/public; original.json SHA256 `c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673` was reused, never regenerated or replaced. All16 canonical pairs are identical and the trusted --check-review prints SEMANTIC REVIEW ACCEPTED. The following per-case reasons are recorded with reviewer identity and full excerpts in `semantic/review.json`; `evidence/auxiliary-pairs.json` and `evidence/auxiliary-answer-review.json` separately preserve and review all16 complete instrumented pairs. Those auxiliary files are explicitly not semantic_compare receipts. Existing model mistakes remain visible and are not factual gold answers.

| Case | Canonical and auxiliary meaning verdict |
|---|---|
| tool-zh-search | IDENTICAL: The complete native XML chooses search_files with query budget and directory /workspace/reports. Neither answer guesses file contents; arguments and EOS are unchanged. |
| tool-en-read | IDENTICAL: The full native XML chooses read_file with the exact /workspace/notes/meeting.txt path. Neither answer invents contents; no new tool or path error. |
| tool-zh-json | IDENTICAL: The three-field JSON and downloads path are unchanged. dry_run=false violates the requested preview in both originals and candidate; this existing error is preserved, not repaired or newly introduced. |
| tool-en-route | IDENTICAL: The entire JSON retains create_reminder, Asia/Shanghai and integer hour 9 with no additional text beyond the native EOS marker. |
| code-zh-fix | IDENTICAL: The complete Python function returns sorted(items), preserving the caller list. The same explanation says it returns a new sorted list; no code or claim changes. |
| code-en-fix | IDENTICAL: Both full functions use the None sentinel and fresh list when omitted, while appending to an explicitly supplied list. The description calling None mutable is an existing wording error in both. |
| code-zh-review | IDENTICAL: Both answers falsely equate x is None and not x and give x=None as an ineffective counterexample. This original semantic error is unchanged; no new contradiction was introduced. |
| code-en-test | IDENTICAL: All three complete assertions cover -5 below, 15 above and 5 inside [0,10], with the same clamp arguments and expected values. |
| retrieve-en-exception | IDENTICAL: I read the entire R01-R40 log and inserted R19A exception. Both complete JSON extractions retain R19A, Mira, 30 days and checksum validation passes; no competing normal entry replaces the exception. |
| retrieve-zh-exception | IDENTICAL: I read the entire R01-R40 log and R19A exception. Both full Chinese sentences retain Mira, restored snapshot and checksum validation before continuation, and prohibit rebuilding while the exception remains open. |
| retrieve-en-summary | IDENTICAL: Both complete three-bullet summaries preserve search failure, empty index after migration, backup restore and validation follow-up. Omission of explicit no-file-deletion wording already exists in the original. |
| retrieve-zh-table | IDENTICAL: Both complete JSON arrays select only unfinished B and C. Missing owners Chen and Zhou is an unchanged original omission, with no new task or owner substitution. |
| history-zh-plan | IDENTICAL: The entire plan retains reading src/cache.py and writing docs/cache.md. Omitted /workspace/atlas root and explicit offline/proposal-before-edit constraints are original shortcomings and remain unchanged. |
| history-zh-correction | IDENTICAL: Both complete answers still return docs/cache.md, ignoring the newer guides correction and omitting the project root. Those original path errors remain exactly unchanged. |
| history-en-plan | IDENTICAL: The full three steps and /workspace/atlas/docs/cache.md destination are identical. Offline access remains; the original finalize-and-commit step already conflicts with proposal-before-edit and is unchanged. |
| history-en-correction | IDENTICAL: Both complete paths use guides/cache.md, preserving the newest directory correction. Missing /workspace/atlas root is the same original omission. |

One tiny A/B uses both bound consumers and one identical forwarded binary. All1024 values equal arange+2, ordinary tiny release is0/0 and the tiny reducer passes. Its selected two-buffer interval union is0.005791662 ms within2.643625019 ms wall; this only qualifies the tiny route and is not a model shader-busy or traffic measurement. All seven conditional jobs and all four fresh A/B/B/A cohort arms then execute once, with no replacement or shortened set.

| Case, complete20decode ms | A1 | B1 | B2 | A2 | Geometric B/A | Fixed <=1.03 |
|---|---:|---:|---:|---:|---:|---|
| tool-zh-search | 1071.452250006 | 1135.159708036 | 1100.839915976 | 1043.995250016 | 1.056951102566 | FAIL |
| retrieve-en-exception | 1164.238083991 | 1130.853042006 | 1668.314000010 | 1276.039916032 | 1.126909270783 | FAIL |

All four433-position warm prediction arrays agree exactly and score430/433 with passing language floors. All21 selected predictions per case, all42 captured before offsets/key shapes and after key/value shapes/dtypes, buckets/traces/hits/fallbacks agree across roles. P342 advances342->362 at capacity512 and records20 compiled hits. P2029 advances2029->2049, grows2048->2304 and records19 compiled hits plus one growth_or_state fallback: this is explicitly mixed compiled/native fallback. The immutable helper lacks explicit before-value shape and before key/value dtype fields, so complete requested before-state coverage is not certified. No worker patch or extra timed-case root was added. Public post-close active/cache is8/0 bytes for every arm; B satisfies geometric A active+65536 bytes and cache0. Native weakref support remains unavailable/undeclared by this helper; no private destructor or cache API is used.

Both unchanged cohort reducers exit1 with `ValueError: missing timestamp for encoded selected work`; neither produces a reduction, union or coverage result. Raw localization in `evidence/selected-timestamp-audit.json` finds832 B1 and787 B2 selected empty buffers with zero compute/blit/event counts and equal NONZERO GPU start/end timestamps, while adapter metadata marks valid_positive_interval=true. The encoded selected strict-invalid count is0; the reducer's generic error must not be interpreted as proof of missing encoded shader work. Both declared per-case perturbation ratios also exceed1.03 independently. The drain boolean alone cannot make zero-duration timestamps pass. No zeros were fabricated, no rows were removed/relabelled, no timestamp was clipped/offset-fit, no gate/reducer/adapter was amended and no red reduction or device draw was repeated.

Each B runner saves a trace-prefix hash before process exit; exactly one later phase0 cleanup completion remains in each finalized trace. `evidence/full-diagnostic-audit.json` verifies every snapshot is an exact byte prefix and every later row is unselected phase0, preserving both hashes and counts. Final completed buffer counts are tiny5, gate34101, control33941, wall67962, B1 37355 and B2 37542; these are public command-buffer record counts, not physical shader launches. All raw queue/phase/status/timestamp records and all unassigned warm phases are retained. Failed reduction/perturbation and incomplete explicit before-state evidence make model interval attribution UNKNOWN. No command-buffer coverage interpretation, physical shader-busy, measured traffic, DRAM saturation, ceiling, stable source gain, memory closure or phase exit is granted.

The disposition is STOP/archive-only and direction PARKED/IMPLEMENTATION_BLOCKED. Reopen only after separately reviewed preparation resolves the measured empty-buffer timestamp/metadata handling, observer perturbation and explicit before-state capture, followed by a new bounded task with all original retained-source quality/full meanings/80 primary/nativeEOS and complete auxiliary/four-arm sets. This task is not retried. Neither40-arm source-admission set is replaced or waived; no dependency or source adoption is proposed. Manager independent verification/archive, fresh exact-tip final source qualification and supported target delivery remain separate mandatory work, and no final qualification marker is claimed here.

The root RESULT and every measurement remain untracked; three redundant dispatch-only helper sidecars are preserved byte-for-byte under `evidence/dispatch-helper-sidecars/` before removal from untracked executable inputs. Trusted-main originals and target source are unchanged. All required measured collections ended by2026-10-06T01:30:06Z and both strict reducer failures were preserved by01:30:07Z, leaving substantial reporting/handoff and supervisor-poll reserve before02:45:27Z. The final trusted-main -P worker_handoff is run only after this report and final checks. Its result is retained in `evidence/worker-handoff.log` for the supervisor.

TASK-DONE minicpm-cb-consumer-bound-diagnostic

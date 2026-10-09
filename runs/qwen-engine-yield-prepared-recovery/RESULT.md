---
slug: qwen-engine-yield-prepared-recovery
verdict: STOP
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none in quality or case/TTFT/TPOT guards; confirmation stability requirement failed
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 212.1807774038725
metric_after: 211.55524379551292
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: decode-retirement-overlap-device-feedback=NOT_APPLICABLE;prestage-across-the-guard-drain=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: qwen-engine-device-feedback
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Full canonical40 passes but the fresh registered confirmation40 has ratio0.997051883700 and upper95 1.010439705616, failing the fixed stable-positive-gain rule despite passing all quality and latency guardrails.
direction_evidence: RESULT.md,runs/qwen-engine-yield-prepared-recovery/FINAL-AUDIT.json,runs/qwen-engine-yield-prepared-recovery/registered-gate.log,runs/qwen-engine-yield-prepared-recovery/authorities.json
direction_reopen_trigger: A separately authorized changed mechanism with evidence explaining the remaining host/HTTP exposure and a prospectively fixed complete acceptance protocol; no redraw of this failed source pair.
summary: STOP after complete production correctness and both full worker HTTP draws; confirmation fails stability, so the exact committed candidate is preserved without source admission or redraw.
---

The task ends STOP with registered GATE FAIL. The worker draw passes, but the
fresh confirmation does not establish stable positive gain. Correctness, full
answer reviews, all output joins, the corrupt-output control, resource checks,
and case/TTFT/TPOT guards pass. This is not ENABLE or WIN.

Candidate `60aadb1ef69cdb985bb77c481a45c2d1a1698145` is the sole commit after
dispatch base `d77067686dc74e8a7481c1455f15aabdab9e5021`. It contains exactly the
three prepared source/test files. Their bytes match REVIEW.json and the old
source-stop.json. Per TASK, the committed candidate remains intact after
failure; no amendment, rollback, repair, second candidate, or redraw occurred.
`default_on: true` describes selection within this isolated candidate branch,
not campaign admission. Fusion selects the candidate; the explicit
`ENGINETAILOR_MLX_YIELD_BEFORE_SUBMIT=0` rollback and public selection remain.
The frozen candidate and rollback retain their VERDICT docstrings.

All paths below are relative to `runs/qwen-engine-yield-prepared-recovery/`.
RESULT.md and every run artifact remain uncommitted. The compiled v2 contract
has no legacy ambiguity. Its complete-answer HTTP metric, lower direction,
ten counterbalanced quartets, bilingual suite, precision, and gates were kept.

## Evidence and hypothesis

I read the contract, TASK, philosophy/architecture, relevant EXPERIENCE and
three registered recipes, profiling/acceptance skills, the prepared recovery
replan and review, terminal audit, and archived failed task. This is a prepared
verification recovery, not permission to redesign the schedule or rerun native
nomination. CUDA profiling and vendor probes do not apply to Apple M4.

The measured target is host construction/submission around scalar retirement
on the selected LazyPrefillSession path. Earlier source diagnostics observed
first decode arrival gaps growing from15.18-16.65ms to23.76-24.83ms for the
rejected submit-before-yield schedule, while EOS gaps fell from15.04-15.79ms
to6.66-6.79ms. These are delivery intervals, not physical GPU-busy shares or
additive removable kernel time. No new physical ceiling is claimed.

The sole falsifiable claim was that yielding the retired integer before
submitting its retained successor on resume preserves state and answers and
gives stable positive complete-answer HTTP gain. The reused, complete native40
nomination was214.162856072885 to210.183958971468ms, ratio0.981421161567,
upper95 0.985013750552, worst case0.994218995347, TTFT0.990893704020 and
TPOT0.973466605209. Its1280 outputs and21774 array checks remain in the old
archive. No native redraw occurred. That evidence nominated this exact source;
it cannot override the failed HTTP confirmation.

## Preparation and production verification

Before installation, safe-path CPU smoke and the oracle guard passed. The
three source files and diagnostic/reference helpers were copied byte-for-byte.
The prepared production checker and scoped ownership observer match their
reviewed hashes. Only the archived semantic collector's output slug changed.
The original failed observer and partial data were left untouched.

After installation, smoke and guard passed, as did13 focused decode/prefill
lifecycle tests and five observer CPU tests with three negative subcases.
`freeze.json`, `collection-freeze.json`, and `provenance-before.json` bind
source, helpers, originals, checkpoint, packages, suite and settings.

The prepared production check ran exactly once under the Metal lock and
printed PRODUCTION CHECK PASS. It completed all16 actual reference
trajectories and222 positions plus the160-position auxiliary trajectory.
Every position compares all151936 logits and56 full K/V arrays, including
geometry, dtypes, offsets and actual predictions. All21774 array comparisons
are exact. The selected Session, fresh state, prefill-root release, first-token
boundary, live current-root tuple and unsubmitted successor assertions passed.

All normal EOS, auxiliary firstEOS/max1, one-token prefix, first/later close,
first/later consumer exception and construction-failure probes passed. A second
runner lifetime checked explicit native rollback over all16 questions; public
selection remained MlxSession. The production peak was1,881,036,016bytes;
rollback peak was1,440,470,272bytes, below the actual16GiB cap. Full state,
predictions, answers, probes and summary remain in `production-correctness/`.

I read all complete original/prototype/production answers and both fresh
16-case semantic pair sets. Text, raw IDs and EOS reasons match. Case-specific
judgments and full texts are in `production-answer-review.json`,
`semantic/{pairs,review}.json`, and `realqa/base-semantic/{pairs,review}.json`.
For example, the original wrong Ministry of Magic house answer, London Eye
platform answer, Voldemort names, false-premise compliance and unsupported
English breakfast claim all remain unchanged. No new claim, omission,
contradiction, refusal, unreadability or damaging truncation appeared.

Both fresh collections use the absolute trusted gate_semantic_realqa adapter,
runtime mlx-m4, fusion/fusion, originaldf22b0b8cf10bd820643a0b5325a33b53b99b32b
and the immutable original-output corpus. The accepted-base collection uses
supported baseline_worktree. Both registered checks printed SEMANTIC REVIEW
ACCEPTED. Candidate review binds60aadb1e; base review bindsd7706768. No original
answer was regenerated or replaced.

## Complete registered measurements

Both draws retain40 arms in ten complete alternating ABBA/BAAB quartets. Each
arm has16 warm HTTP,16 measured HTTP and16 native outputs, totaling1920 joined
occurrences per draw. There was no pooling, trimming, source tuning, shortened
acceptance set, or repeat after failure.

| Check | Canonical worker40 | Registered confirmation40 | Fixed rule |
|---|---:|---:|---|
| Base complete-answer E2E ms | 212.785704145026 | 212.180777403873 | Lower is better |
| Candidate complete-answer E2E ms | 209.483834903866 | 211.555243795513 | Lower is better |
| Candidate/base ratio | 0.984482654723 | 0.997051883700 | <1 |
| One-sided95% upper, df9 | 0.988844166163 | 1.010439705616 | <1; confirmation FAIL |
| Worst case median quartet ratio | 0.997930341850 | 1.006874140264 | <=1.03 |
| Aggregate TTFT ratio | 0.995285745585 | 1.000471044698 | <=1.03 |
| Aggregate TPOT ratio | 0.978328779272 | 0.977839010736 | <=1.03 |
| Output joins | 1920/1920 | 1920/1920 | Complete |
| Maximum allocator peak, bytes | 1351636200 | 1351636200 | <=17179869184 |

The exact canonical self-locking command exited0. The exact compiled
benchmark_command exited1 and printed GATE FAIL. Its quality stage passed for
both Session and selected stream:220/222 overall,108/109 Chinese and112/113
English, all above98%. The exact guardrail_command exited0 and printed
CONTROL PASS; corrupt Session and stream both score0/222. Full argv,
environment overrides, times and return codes are in `authorities.json`.

The confirmation's positive0.29481163% point estimate is insufficient under the
prospective stability rule. Its upper bound exceeds1. No fixed positive effect
floor was added, and no rule was weakened. The failed admission record remains
in `realqa/confirm-1791572812249434000-73838/admission.json`.

The supervisor owns the third independent40. It has not been collected by this
worker. The three-draw acceptance requirement remains unsatisfied, and the
failed confirmation already blocks admission. A supervisor refusal to redraw
this failed source pair cannot be relabeled as independent performance PASS.

## Terminal audit and handoff

`terminal_audit.py` recomputed both complete draws from raw arms using the
trusted decision function, validated receipts and all3840 source-bound output
joins, checked all21774 full-array records, and rehashed frozen source/helpers.
`FINAL-AUDIT.json` verifies unchanged original artifacts, checkpoint files,
suite, package versions, selected installed sources and trusted producers.
Terminal smoke and oracle guard pass. The authority process ended, the Metal
lock was available, and no benchmark server remained resident.

The pinned portable venv, MLX0.31.2/MLX-LM0.31.3, SDK15.4,
PYTHONSAFEPATH=1, PYTHONNOUSERSITE=1 and task-local source roots were retained.
No package install, removal, upgrade or site-packages mutation occurred.
CUDA_VISIBLE_DEVICES stayed0; no CUDA job or probe ran. Every model job used
the common Metal lock exactly once. No extra CPU test, hashing or build job
overlapped either timing draw.

Canonical collection started18:54:13Z, before the dispatch-relative minute7
cutoff18:55:38Z. All three worker commands ended by19:20:51Z, before the
19:23:38Z collection cutoff preserving ten minutes for handoff. The final
dispatch-pinned deadline remains2026-10-09T19:33:38Z. Neither it nor the
acceptance sets were extended or shortened. Supported worker_handoff output
and supervisor observation are retained separately after this report.

The two host-overlap recipes are NOT_APPLICABLE as direct transfers: their
CUDA/B16/GIL and occupied-GPU premises were not established here. They informed
the placement hypothesis without lending their numeric claims. The
native-fragment reachability recipe HELD as verification discipline: the actual
selected LazyPrefillSession and measured stream were exercised, including
rollback and public selection. No new generalizable physical mechanism was
established by this recovery, so no new recipe or extra source commit is added.

Reopening requires a separately authorized changed mechanism and evidence that
explains remaining host/HTTP exposure or variance, followed by a new prospective
full protocol. This failed source pair is not redrawn. The broader direction is
not declared impossible or scientifically saturated.

TASK-DONE qwen-engine-yield-prepared-recovery

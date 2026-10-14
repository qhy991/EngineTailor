---
slug: qwen-extreme-constant-preparation
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: rejected native trial ratio1.016308; four case medians exceed1.03; final runtime restored
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_direction: lower
metric_level: L2
benchmark_repeats: 10
cell: qwen3-06b-m4-bf16-realqa-v1
campaign_phase: path_bringup
backlog_id: qwen-extreme-constant-preparation
backlog_status: ELIGIBLE
campaign_cell_status: OPEN
floor_item: 1.1
lifecycle_policy_version: 1
target_id: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: per-call-orchestration-cache-fixed-contract=DID_NOT_HOLD;parity-seam-table-memoization=HELD;cross-backend-norm-rope-cast-parity=HELD
direction_id: qwen-extreme-constant-preparation
direction_policy_version: 1
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The single exact-position preparation cache preserved complete outputs and populated state but failed the fixed native aggregate and four per-case guards; accepted runtime restored.
direction_evidence: RESULT.md,runs/qwen-extreme-constant-preparation/evidence/trial/paired-summary.json,runs/qwen-extreme-constant-preparation/evidence/terminal-source-audit.json
direction_reopen_trigger: A separately registered source-distinct mechanism with fresh attribution of net preparation savings and complete-request costs; no unchanged-source redraw or relabeling of this failed filter.
summary: STOP after the complete one-form native screen; only accepted-runtime regression tests committed, trial and all measurements preserved, no HTTP gain claimed.
---

The bounded task is complete with **STOP**. The sole candidate failed the fixed
complete-request filter, so it was not nominated for canonical acceptance. No
canonical HTTP benchmark or positive-gain gate was started. Their complete
acceptance sets remain unchanged and unfulfilled; no subset is labeled GATE PASS.
Independent supervisor verification and archive remain pending at worker handoff.

Final commit: `c31578e5fa87cdc6c821742e2424a1e5a0f52d1c`. Its only changed path is
`tests/test_m4_decode_preparation.py`. All 281 runtime blobs equal immutable base
`84ab19d76233da2f41e2872c242021b848e657a0`. The accepted M1 body, native KV
allocation256, async N-1/M1 prefill, runner, runtime, reference and rollback are
unchanged. The rejected source remains only in uncommitted run evidence.

All evidence paths below are relative to `runs/qwen-extreme-constant-preparation/`.

## Contract, memory and preflight

Read `.task-contract.json` first, then TASK.md, PHILOSOPHY and ARCHITECTURE.
The v2 contract has no warning or unknown field. Target: Qwen/Qwen3-0.6B,
revision c1899de289a04d12100db370d81485cdf75e47ca, BF16, Apple M4/16GiB,
macOS27.0.1, realqa-v1 B1/concurrency1/ctx2048/o160, all16 bilingual questions
and four equal categories, native no-thinking template, greedy/checkpoint EOS,
fresh KV per request. Lower complete-answer HTTP latency is the registered metric.

Consulted recipes/INDEX and relevant EXPERIENCE, the three named recipes,
DECODE-PREPARATION-SOURCE-REVIEW/PREFLIGHT/FINAL-PREFLIGHT in trusted controller
campaign preparation, and the old full-step RESULT and failed independent
confirmation. The whole-step candidate remains excluded. Its historical gain,
Pi05/CUDA properties and inherited table/weight memoization gains do not transfer.
Applied the repository enginetailor-profiling skill and installed Metal KernelWiki
workflow/measurement guidance. No CUDA vendor probe, new dependency, environment
repair, download, shader, compiler scope or controller edit was attempted.

Used the prescribed immutable venv, SDK15.4, model path/repository, TMPDIR,
PYTHONSAFEPATH=1, PYTHONNOUSERSITE=1 and task-root CPU PYTHONPATH. The dispatch
CUDA_VISIBLE_DEVICES=0 lease remained unchanged. Model/array checks, observation,
native timing, quality and control used the common Metal lock once per job;
semantic collectors used their own supported locking without an outer lock.

`evidence/bindings-audit.json` validates the actual runtime inventory against Git,
all checkpoint/frozen files, all16 retokenized prompts, trusted producers,
41 package versions and647 installed mlx/mlx-lm/mlx-metal files with RECORD
checks. Initial smoke and trusted guard passed before source edits.

## Fresh evidence and falsifiable hypothesis

Before implementation, two warm and two measured plain complete native suites
retained all64 outputs (`evidence/baseline.json`, `baseline.log`). Every complete
answer matched the frozen original. Measured case-observation medians were:

| Native wall boundary | Median ms |
|---|---:|
| Session setup | 0.018938 |
| Inclusive prefill | 40.538438 |
| Decode | 193.401271 |
| Complete answer before cleanup | 231.444958 |
| Ordinary cleanup | 71.493875 |
| Complete request including cleanup | 300.700646 |

These medians are descriptive native phases, not additive GPU shares or HTTP
scores. Model loading is outside each request; setup, normal generation, request
release, GC, synchronization and allocator-cache clearing are included.

The bounded source-derived router observer then ran two complete16-case suites,
retaining32 full outputs and11,816 eligible M1 block events (5,908 per suite,
211 model calls per suite). Its original/instrumented source and reversible
transformation proof are preserved. Removing the explicit instrumentation and
undoing the early index temporary reproduces the selected router bytes exactly.
No primary timing producer or production source was replaced by the observer.

`evidence/preparation-analysis.json` names the measured host cost: median9.000us
preparation per block, including table lookup/growth2.333us, row slices5.334us and
index1.167us, versus compiled-call boundary33.500us. First-use suite preparation
median8.792us and warmed-suite9.167us are retained separately in raw events.
The median clock pair is125ns over10,000 retained samples. Median accumulated
preparation per observed request is3.658007ms.

Observer limitations are material: five timestamps, event storage, metadata and
early index construction perturb execution; observed complete-request medians
were435.052896/440.284938ms, versus the separate plain measured median300.700646ms.
Suite order is confounded. Compiled-call wall includes argument evaluation and
lazy construction, not GPU-busy time. The removable lower bound remains zero;
neither object counts nor component sums establish a request saving. The bounded
observation supports a falsifiable trial, not a latency claim.

`evidence/hypothesis-before-edit.json` records the prospective claim: a bounded,
runner-owned single-position entry may avoid repeated index/row construction
across matching blocks enough to pass the fixed complete-request filter.
The one form reused existing MLX arrays and ordinary table-generation helpers.
It tracked each installed rope's table identity and generation constants;
position/dtype/dims/base/scale/table capacity formed the sharing key. Unknown,
replaced or changed-constant tables used ordinary preparation. Provenance was
bounded by installed ropes; cleanup cleared all references. No activation,
request object, token-dependent value or KV storage entered the cache.

## Fixed filter and disposition

Two complete warm suites per role, then four complete paired rounds
AB/BA/AB/BA, reversing case order on odd rounds, retained all64 warm and128
measured outputs in `evidence/trial/results.json`. Setup, prefill, decode and
ordinary cleanup are included. There was no trimming, second draw, second form,
favorable redraw or shortened answer.

| Native boundary | Base ms | Trial ms | Trial/base |
|---|---:|---:|---:|
| Equal-category complete request | 409.113121182 | 415.784817956 | 1.016307707 |
| Equal-category inclusive prefill | 59.990027295 | 58.068920451 | 0.967976230 |

The complete-request aggregate fails. Median paired case ratios also fail for
house1.154794167, context-reasoning1.064174780,
context-retrieval-en1.041466665 and context-unknown-en1.097351925, versus1.03.
Every per-round/per-case ratio and both role scores are retained in
`evidence/trial/paired-summary.json`. Faster prefill does not override the failed
complete-request result. Routine CPU smoke/tests occurred while the native
filter process was live; this is a measurement limitation, not grounds for
discarding samples or rerunning the prospective filter. No specific physical
cause of the slowdown is established.

Per TASK, the candidate was rejected and accepted source restored. Exact trial
reconstruction is in `evidence/trial-kernels.py`, `trial-tests.py`,
`trial-source.patch`, `trial-tests.patch`, and `dispatch_m4/`.
`terminal-source-audit.json` binds these bytes to both state and timing records.
Only regression tests for the accepted router are committed. No rejected runtime
branch, wrapper or prototype-dependent test remains live.

## Fidelity, lifetime and semantic review

`evidence/state/` retains273 full-vocabulary logit comparisons and15,288 complete
populated K/V array comparisons across all28 layers: all16 original reference
trajectories, a custom-chunk8 trajectory, and actual-model edges at1,
63/64/65,127/128/129,255/256/257,511/512/513. Every logit and populated K/V
difference is zero. Raw difference arrays, hashes, offsets, capacities, dtype
and mask observations are preserved. Native cache arithmetic covers below/at/above
64,128,256,512,2048, including2049 and subsequent appends. This is not a new
full2048-token quality qualification.

Archived focused tests prove shared arrays bit-identical at every real position
and table-growth/context boundaries, exact-position changes, dtype changes,
table replacement and changed constants, bounded ownership and cleanup.
`evidence/lifetime-check.json` additionally proves two live selected runners,
all28 full-capacity arrays and unused sentinel tails, custom-cache and native
nonuniform offsets, injected final-token failure, early/repeated close, original
class restoration and model release. Both base and trial produced one observed
selected block trace in the bounded compiler check. The selected block body and
all original arithmetic/helper ASTs are unchanged in the trial; the audit lists
every unchanged function. No physical shader or launch-count claim follows.

I read all complete prompts, rubrics and original/trial/final/base answer pairs.
`evidence/complete-native-answer-review.json` records identified case-specific
judgments and288 full native/observer joins. All answers, tokens and EOS match.
Original factual errors remain baseline observations: Ministry of Magic as a
house, London station with missing platform, London Eye/platform1, wrong Voldemort
names, false Slytherin claims and unsupported breakfast claims. No changed claim,
omission, contradiction, refusal, unreadability or damaging truncation appeared.

Trusted final semantic collection uses exact commitc31578e5, runtime mlx-m4,
fusion/fusion, explicit originaldf22b0b8cf10bd820643a0b5325a33b53b99b32b and the
unchanged controller original-output directory. `semantic/` retains16 complete
pairs, receipts and review; `evidence/semantic-check.log` prints SEMANTIC REVIEW
ACCEPTED. Separate exact84ab base collection/review used the supported detached
baseline_worktree context and the same original; `realqa/base-semantic/` and
`evidence/base-semantic-lifecycle.json` prove accepted review before normal
temporary-checkout removal. No originals were regenerated or replaced.

## Quality and unchanged admission boundary

The restored final source passed the unchanged controller run_quality function
on both Session and selected_stream:220/222 overall, English112/113,
Chinese108/109, all>=98%. `evidence/quality-diagnostic.json` retains complete
reference trajectories, predictions, resources and all five P512/O128 diagnostic
samples (median20.395686346ms/token). This is DIAGNOSTIC QUALITY PASS, not the
registered gain gate and not an HTTP performance claim.

The exact registered guardrail ran once and printed CONTROL PASS, convicting
both interfaces at0/222 (English0/113, Chinese0/109):

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=gain --negative-control
```

The failed-screen STOP rule prevented nomination to the canonical self-locking
bench_realqa.py --runtime-worktree . --mode=gain and registered locked
gate_realqa.py --runtime-worktree . --mode=gain positive-gain command.
The ten-quartet/full40 worker draw, second full40 gate confirmation, independent
third full40, all1920 occurrence joins per draw, ratio<1 and one-sided95% Student-t
upper<1 atdf9, case/TTFT/TPOT<=1.03 and resource/cleanup/source guards remain
mandatory for any admission. None was waived, shortened or replaced. There are
no registered HTTP before/after values or accepted speedup in this task.

## Final custody and handoff

Smoke and trusted guard passed before edits, on the trial, after restoration
and on frozen final source. Trial focused tests:3 passed. Final accepted-router
tests:2 passed. The untouched legacy suite had38 passes/5 subtests plus the
expected router/install AST conflicts during the trial and historical new_session
conflict. After restoration it has40 passes/5 subtests and only the inherited
new_session AST conflict: accepted LazyPrefillSession differs from the old runner.
No legacy assertion or trusted guard was weakened.

`evidence/final-custody.json` rehashes all281 runtime Git blobs, all647 package
files, checkpoint, frozen originals, producers and exact compiled contract.
`terminal-source-audit.json` confirms runtime equality to84ab and complete sample
counts. Peak bytes: plain1,351,455,976; observer1,349,239,752;
filter2,556,298,572; state3,093,728,880; lifetime3,730,574,236;
final quality1,798,520,964. All are below16GiB. After-close allocator cache is zero;
small active diagnostic references are retained in raw records. Swap counters
are valid and monotonic: plain+4, observer+0, filter+20, state+20 swapins and no
swapouts; these are host counters, not process attribution.

`evidence/cleanup.json` records all task model processes gone, no service started,
the common lock available, SDK15.4 and unchanged dispatch lease0. Every model job
finished; no process was killed to obtain the lock.

Recipe outcomes: per-call-orchestration-cache-fixed-contract DID_NOT_HOLD as a
performance transfer (the sole complete-request trial failed); parity-seam-table-
memoization HELD for inherited exact table lifecycle and values, without claiming
a new memoization gain; cross-backend-norm-rope-cast-parity HELD for preserved
ordered arithmetic and zero state/logit drift. The result does not establish a
new transferable physical mechanism, so no speculative or duplicate recipe is
added. Reopening requires a new manager-registered source-distinct mechanism and
fresh net-cost evidence; this direction is not declared physically impossible.

The earlier task limits bind: implementation expansion07:19:54Z, canonical
start07:29:54Z, collection end08:04:54Z, handoff08:14:54Z, earlier than launcher
08:16:25Z. Implementation and collection ended before those limits. No clock
was extended. RESULT.md and all runs/** remain uncommitted for supervisor custody;
only the test commit is on the task branch. No self-dispatch, integration,
publication, remote message or unrelated source change occurred. The supported
worker_handoff check and a supervisor observation are the remaining handoff steps.

TASK-DONE qwen-extreme-constant-preparation

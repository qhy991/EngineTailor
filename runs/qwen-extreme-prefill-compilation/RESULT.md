---
slug: qwen-extreme-prefill-compilation
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: native complete ratio1.001365; school-en1.055019 and voldemort-en1.045838 exceed the1.03 case cap
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;cross-backend-norm-rope-cast-parity=HELD
direction_id: qwen-extreme-prefill-compilation
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One fresh-prefix block compiler preserved complete answers and populated state but failed aggregate and per-case native nomination; no gain candidate was admitted.
direction_evidence: RESULT.md,runs/qwen-extreme-prefill-compilation/evidence/trial/paired-summary.json,runs/qwen-extreme-prefill-compilation/evidence/terminal-source-audit.json
direction_reopen_trigger: A separately registered task with changed source or workload evidence that identifies a removable compiler cost and addresses the observed case regressions; no unchanged-source redraw.
summary: STOP after the complete one-form native screen; accepted runtime restored, regression tests committed, complete state and answer evidence retained, no HTTP gain claimed.
---

The bounded experiment is complete with **STOP**. The sole form failed the
prospective screen. No canonical HTTP worker benchmark or gain confirmation was
started. The full40/ten-quartet/1920-occurrence acceptance sets remain unchanged
and unfulfilled; no subset is reported as GATE PASS. Independent supervisor
verification and archive remain pending at worker handoff.

Final commit: `f99ac1d3b896bac13f0cd06d64bd738aea1c17f1`. Only
`tests/test_m4_prefill_blocks.py` is committed. All 281 runtime files equal
immutable dispatch base `84ab19d76233da2f41e2872c242021b848e657a0`.
Native step256, accepted M1 compilation, LazyPrefillSession, reference selection,
and their rollback remain unchanged. No oracle, judge, original answer, suite,
checkpoint, installed dependency, precision, stopping rule, contract or deadline
was changed. Rejected source is retained in the evidence, outside the live runtime.

Evidence paths below are relative to `runs/qwen-extreme-prefill-compilation/`.

## Evidence and hypothesis

Read the machine contract first, then TASK rationale, PHILOSOPHY, ARCHITECTURE,
recipes/INDEX, relevant EXPERIENCE records, and the three PREFIX-BLOCK preparation
records. Applied `skills/enginetailor-profiling/SKILL.md` and the installed Metal
KernelWiki `mlx-execution`, `measurement`, and `local-mlx-m4` pages. Inspected
installed MLX0.31.2 compile signature and MLX-LM0.31.3 Qwen3/cache/activation code.
No CUDA probe, custom Metal, new package, package repair, or unreviewed API was used.

Fresh plain measurement preceded source edits: two warm and two measured complete
16-case native suites, all 64 outputs retained and identical to frozen originals
(`evidence/baseline.json`, `baseline-summary.json`, `baseline.log`). Equal-category
geometric scores were setup0.019228ms, inclusive prefill44.907760ms,
answer205.504383ms, cleanup73.081012ms, complete request283.889267ms. Boundaries
include session setup, normal-EOS generation, cache release, GC, synchronization
and allocator-cache clearing; model loading is outside each request.
These separately aggregated wall measures are not additive GPU shares or HTTP
metrics. The prefill envelope names the targeted cost; its physically removable
lower bound remains0. No GPU-busy, traffic or shader-level ceiling is claimed.

Untimed observation after the plain baseline (`evidence/base-reachability.json`)
records448 actual fresh multirow block calls and448 final-M1 calls across16
requests, with14 prefix shapes29..87. Fresh caches allocate native capacity256,
offsets advance by N-1 then1, and all56 submitted roots remain alive until the
ordinary top1 completion. Baseline complete trajectories retain step256 and
record capacities/growth separately from timing.

The falsifiable claim, written before edits in `evidence/HYPOTHESIS.md`, was that
one pure fresh-prefix decoder-block compilation reduces complete native-request
cost while preserving full state. It reused installed mx.compile, native
projections, causal SDPA/GQA and SwiGLU, explicit current weights/table arrays,
ordered Qwen FP32 norm weight multiplication before BF16 narrowing, and BF16 RoPE
rounding. Native KVCache publication/allocation stayed outside the pure block.
Instance-private selection admitted only fresh B1/multirow/causal prefix calls
under the accepted default chunk schedule. M1, custom chunks, populated caches,
unsupported masks/shapes, and long-prompt fallback kept the prior callable.
The inherited async schedule and final head were unchanged.

## Fixed screen and disposition

One form, two complete warm suites per role, then four complete paired rounds
AB/BA/AB/BA, reversing case order on odd rounds: all64 warm and128 measured
outputs are retained in `evidence/trial/results.json`. No samples were trimmed,
no timing draw repeated, and no second compiler scope or layout was attempted.

| Native boundary | Base ms | Trial ms | Trial/base |
|---|---:|---:|---:|
| Complete request | 283.893171768 | 284.280670563 | 1.001364946 |
| Inclusive prefill | 44.811073380 | 44.952634039 | 1.003159055 |

The complete-request aggregate is slower. Per-case median paired ratios also
fail for `school-en`1.055019034 and `voldemort-en`1.045837619, versus cap1.03.
`evidence/trial/paired-summary.json` retains every paired ratio and estimator.
These native metrics are not populated into the registered HTTP headline fields.

The trial remained uncommitted and was restored before the sole worker commit.
Exact reconstruction material includes `evidence/trial-engine.py`,
`trial-prefill-blocks.py`, `trial-tests.py`, `trial-tracked-diff.patch`,
`trial-new-module.patch`, `trial-new-tests.patch`, and the complete dispatch
package in `evidence/dispatch_m4/`. `terminal-source-audit.json` checks their
hashes against the measured source and Git-bound base. Provisional VERDICT
docstrings identify the archived experiment; no rejected runtime wrapper remains.

## State, compilation, lifetime and answers

`evidence/trial-state/` preserves273 full-vocabulary logit observations and
15,288 complete populated K/V array comparisons over all28 layers. The comparison
uses all16 frozen real trajectories, an additional custom-chunk8 trajectory,
and actual-model prefill/decode at1,63/64/65,127/128/129,255/256/257,511/512/513.
There are zero differing logits, zero differing populated K/V elements, and no
top1 differences. Every raw discrepancy array is retained in compressed NPZs;
states.json records offsets, capacities, BF16 dtype, masks and complete array hashes.

Native cache structural checks cover below/at/above64,128,256,512,2048, including
2049, plus two subsequent appends. Context2048 coverage here is cache arithmetic
and unsupported-long-prompt dispatch coverage, not an additional full2048-token
model-quality qualification. Empty input, single token, repeated-prefill rejection,
independent requests, custom chunks, nonfresh append, allocation growth, early
close, injected final-construction failure, all56 async roots and runner class
restoration are covered by the state/observer records and CPU tests.

`evidence/trial-reachability.json` observes32 complete selected_stream outputs
in first-use and warmed suites. It records14 logical traces,28 compiler entries
per request, no additional traces in the warmed suite, native capacity256,
correct prefix-to-M1 offsets, zero unused tails, nonfresh fallback, exception
drain and restoration of original instance classes. Instrumented first/warmed
times are retained separately and are not plain performance measurements.
No physical shader, HTTP reachability or CUDA replay claim follows.

All256 plain baseline/screen output occurrences exactly match original complete
tokens, text and EOS. The32 observer outputs also match full original token
sequences. I read every complete prompt/rubric/original/trial answer pair and
recorded case-specific reasons in `evidence/native-answer-review.json`.
Existing errors remain unchanged: Ministry of Magic as a house, London station
with an omitted platform, London Eye/platform1, Albus Dumbledore or Harry James
Potter as Voldemort, false Slytherin claims, and the unsupported breakfast answer.
Those baseline errors were not relabeled as optimization regressions.

The trusted controller `gate_semantic_realqa.py` collected final commitf99ac1d3
with runtime mlx-m4, fusion/fusion, explicit originaldf22 and the unchanged
original-output directory. `semantic/{receipt.json,pairs.md,review.json}` contains
16 complete identical outputs and my identified review. `semantic-check.log`
prints SEMANTIC REVIEW ACCEPTED.

The separate exact84ab base collection uses the supported detached
`baseline_worktree` context and the same df22 originals. All16 complete pairs
were read and reviewed before --check-review accepted them; the temporary
checkout was then removed normally. Evidence is in `realqa/base-semantic/`,
`base-semantic.log` and `evidence/base-semantic-lifecycle.json`. No original was
regenerated or replaced, and no source commit followed collection.

## Quality, control and unchanged acceptance boundary

The restored final runtime passed the unchanged controller `run_quality` function
on Session and selected_stream:220/222 overall, Chinese108/109, English112/113,
all>=98%. `quality-diagnostic.log` and `evidence/quality-diagnostic.json` preserve
full oracle trajectories, predictions, source bindings, resources and all five
P512/O128 diagnostic samples (median16.489674543ms/token). This is
DIAGNOSTIC QUALITY PASS; it is not the registered gain gate or an HTTP speed claim.
The rejected trial's state parity does not substitute for its unrun admission gate.

The exact registered guardrail ran once:

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=gain --negative-control
```

It printed CONTROL PASS: both interfaces convict corruption at0/222,
Chinese0/109 and English0/113 (`negative-control.log`).

Per TASK's failed-screen STOP rule, neither the self-locking canonical
`bench_realqa.py --runtime-worktree . --mode=gain` nor the registered locked
`gate_realqa.py --runtime-worktree . --mode=gain` positive-gain command was run.
The required ten-quartet full40 worker draw, second full40 confirmation,
independent third full40, all1920 joins per draw, Student-t upper<1 atdf9,
per-case/TTFT/TPOT guards and complete cleanup/source bindings remain mandatory
for admission. None is waived, shortened, inferred or replaced by native evidence.
There are no registered HTTP before/after values or accepted speedup in this task.

## Custody, recipes and handoff

Used the prescribed immutable venv, SDK15.4, PYTHONSAFEPATH=1,
PYTHONNOUSERSITE=1, task-root CPU PYTHONPATH, pinned snapshot and TMPDIR.
All model/semantic/control work held the common Metal lock once per job;
self-locking semantic collectors received no outer lock. All nine jobs exited0,
no service was launched, and the final nonblocking lock probe was available
(`evidence/cleanup.json`). CUDA visibility was not changed.

Before edits, `evidence/bindings-audit.json` revalidated41 package versions,
647 actual package files with RECORD checks, checkpoint files, originals,
retokenized16 prompts, selected runtime/preparation bindings and trusted
producers. Final `evidence/final-custody.json` rehashes all647 package files,
281 runtime Git blobs, checkpoint, originals, producers and exact contract.
`terminal-source-audit.json` additionally proves all281 final runtime files equal
dispatch84ab and binds the archived trial/base hashes. The v2 contract has no
legacy ambiguity or warning.

State diagnostic peak was3,093,728,772bytes; screen peak2,556,298,512bytes;
final numerical peak1,798,520,964bytes; control peak1,351,455,976bytes, all below16GiB.
Plain screen after-close active520/cache0; state after-close active19,448/cache0.
The observer retained local Python references (33,035,112 active bytes) before its
process exit; that diagnostic is not used for normal service cleanup claims.
Swap counters are monotonic. Baseline/state/quality lifetimes were unchanged;
the screen's host swapins increased24 and swapouts stayed unchanged. Host counters
do not attribute swaps to this process. All observations are retained.

Smoke and trusted guard passed before edits, after the trial, after restoration,
and on frozen final source. Trial CPU tests:12 passed plus18 subtests. Final
accepted-runtime tests:11 passed plus15 subtests. The legacy new_session AST
assertion and all trusted tests/judges were left unchanged.

- `prefill-bucket-graph-capture`: NOT_APPLICABLE as CUDA replay. Its repeated-shape
  preparation and lifetime questions informed validation, without transferring
  CUDA semantics or a numerical gain.
- `native-fragment-reachability-gates-fuse`: HELD as a consumer/reachability rule;
  actual prefix calls were observed separately from timing and M1 selection.
- `cross-backend-norm-rope-cast-parity`: HELD for Qwen ordered arithmetic and
  the observed zero state/logit drift. No MiniCPM normalization rule was imported.

`evidence/CONSULTED.md` records this consultation. No new transferable physical
cause of the loss was isolated, so no recipe was drafted. Reopening requires new
registered source/workload evidence addressing the actual regression; this STOP
does not establish a hardware ceiling or close all graph-compilation work.

The earlier TASK limits07:34:57Z collection and07:44:57Z handoff remain binding
inside the dispatch deadline07:46:26Z. Work finished without an extension or
acceptance reduction. RESULT.md and runs/** remain uncommitted. The supported
worker_handoff output is retained in `handoff.log`; supervisor observation is
retained separately when polled. No self-dispatch or source integration is requested.

TASK-DONE qwen-extreme-prefill-compilation

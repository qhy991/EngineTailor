---
slug: qwen-extreme-head-row-mapping
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: no runtime change; rejected consumer fails compiler aggregate and nine state guards against each reference
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_direction: lower
metric_level: L2
benchmark_repeats: 10
cell: qwen3-06b-m4-bf16-realqa-v1
campaign_phase: path_bringup
backlog_id: qwen-extreme-projection-lowering
backlog_status: ELIGIBLE
campaign_cell_status: OPEN
floor_item: 1.8
lifecycle_policy_version: 1
target_id: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
recipe_outcomes: vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE;decode-m1-gemv-vs-e2e-hbm=HELD;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD
direction_id: qwen-extreme-projection-lowering
direction_policy_version: 1
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The single TM8/BM4 complete-consumer screen is bit-exact but fails its compiler aggregate and per-state latency guards; no production installation or canonical gain collection.
direction_evidence: RESULT.md,runs/qwen-extreme-head-row-mapping/evidence/screen.json,runs/qwen-extreme-head-row-mapping/evidence/terminal-audit.json,runs/qwen-extreme-head-row-mapping/evidence/final-custody.json
direction_reopen_trigger: A separately registered source-distinct mapping or changed backend condition with fresh complete-consumer evidence and unchanged full-request admission; no unchanged-source redraw or claim of hardware saturation.
summary: STOP at the prospective fixed consumer filter; exact rejected source and all samples preserved, accepted runtime unchanged, ownership regression tests committed, quality and original-answer review pass without performance admission.
---

The bounded experiment finishes **STOP**. Its one permitted mapping did not pass
the mandatory complete-consumer nomination. Consequently the production install,
complete-request candidate filter, worker40, gate-confirmation40 and independent40
gain draws were not entered. Their acceptance sets remain unchanged and
unfulfilled. No local result or retained-source quality check is labeled GATE PASS
or speed admission. Independent supervisor verification/archive remains pending.

Final commit: `017b1635316d7e522a6a431f54e220aaa72cbb12`. The only committed change
is `tests/test_m4_head_gemv.py` (two CPU ownership regressions). All 281 runtime
blobs equal immutable dispatch base `84ab19d76233da2f41e2872c242021b848e657a0`.
The selected M1 body, ordered norm/RoPE, native allocation256, admitted async
prefill, input embedding, tied head, engine, runtime and oracle are unchanged.
The rejected helper was never installed on a runner and is removed from live
source. No empty wrapper, selector, rejected default or kernel portfolio remains.

Evidence paths below are relative to `runs/qwen-extreme-head-row-mapping/`.

## Contract, custody and reuse

Read `.task-contract.json`, TASK, PHILOSOPHY and ARCHITECTURE before editing.
Read the HEAD-NOMINATION source/final/window records, archived
`runs/m4-bf16-head-gemv/RESULT.md`, archived baseline/profile nomination,
recipes/INDEX, EXPERIENCE, the four named recipes, the repository profiling
skill, and Metal KernelWiki's workflow, measurement, MSL programming and
optimization pages. Reused the installed public `mx.fast.metal_kernel` API and
the pinned upstream MLX GEMV arithmetic; no dependency was added or patched.

Target remains Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca, BF16,
Apple M4/16GiB/macOS27.0.1, MLX0.31.2/MLX-LM0.31.3, all16 bilingual questions,
four categories, batch/concurrency1, context2048, greedy no-thinking template,
normal EOS/max160, fresh KV. The immutable venv, inherited SDK15.4,
PYTHONSAFEPATH=1 and PYTHONNOUSERSITE=1 were used. No installation, download,
oracle edit, original replacement, controller edit or CUDA job occurred.

`evidence/bindings-audit.json` rehashes actual source, checkpoint and frozen
artifacts, validates all16 prompt IDs/EOS, 41 package versions and 647 package
files (51 mlx,193 mlx-lm,403 mlx-metal) against installed RECORDs. Initial smoke
and trusted guard passed. `final-custody.json` repeats custody against the final
commit: 281 runtime Git blobs, all647 package files, frozen data, checkpoint,
controller producers and compiled contract are unchanged. Source guard and smoke
also pass after the trial and restoration. No runtime byte entered the commit.

Recipe dispositions:

- `vendor-gemm-reshape-problem-not-substitute-kernel`: NOT_APPLICABLE. This is
  one tied output table, without sibling projections over a shared input to
  concatenate. Its CUDA gain and historical projection-fusion results do not
  predict this mapping.
- `decode-m1-gemv-vs-e2e-hbm`: HELD as the measurement rule. An isolated consumer
  cannot admit an end-to-end gain; this form stopped before request admission.
- `single-launch-bytes-set-the-bandwidth-roofline`: NOT_APPLICABLE to a numeric
  roofline claim here. No calibrated M4 physical-traffic/memcpy floor was collected,
  and no CUDA bandwidth or datasheet percentage is transferred.
- `cross-backend-norm-rope-cast-parity`: HELD. Ordered norm/casts were untouched;
  every retained full BF16 logit array is bit-identical and argmax unchanged.

No new general mechanism was established: register occupancy/spills and physical
traffic were not measured. No recipe draft is warranted for this scoped outcome.

## Fresh baseline and real-state custody

Before source edits, `baseline.py` ran exactly two warm and two measured plain
complete native suites, all64 outputs. Every row retains setup, prefill, decode,
answer, cleanup and complete costs, full token IDs, decoded text and finish.
All64 outputs match frozen originals. Equal-category geometric mean of per-case
medians of measured complete native costs is **407.796726381 ms**; overall sample
median is423.529062ms. This includes request setup and cleanup and is a native
diagnostic, not the registered HTTP metric. There is no production candidate
after-value or HTTP before→after claim.

`capture.py` then called the original selected final-norm producer through a
transparent instance-local observer, captured the final-prompt and first-decode
pre-norm M1 states for every case, and restored the original class. It kept all16
complete answers, prompt/output IDs, positions and final KV offsets. All answers
match originals. `states.npz` contains all32 actual warmed BF16 states; no random
or historical vectors were used. `capture.json` binds their hash and source.
Capture was excluded from the plain baseline.

## One fixed complete-consumer screen

The known consumer reads a151936×1024 BF16 tied table (311,164,928bytes).
Preparation reported complete ordered norm/native head/argmax3.6070215ms versus
same-expression compiler3.6164585ms on one prompt-final state. This names the
targeted cost, not a GPU-busy share or recoverable physical bound; lower-bound
headroom remains zero. Native TM4/BM8 is pinned-source inference, not an observed
installed dispatch. The old one-row/SIMD reject was not retried.

The sole new form is TM8/BM4/TN4/SN32/SM1/BN1, four SIMD groups/128threads,
32 full output rows per group. It preserves four adjacent K values per128-wide
iteration, ordered FP32 accumulation, shuffle-down16/8/4/2/1, and explicit
BF16 conversion. No transposed or duplicate table, partial vocabulary,
argmax-only output, precision change or alternate tile was introduced.
The adapted source retains Apple copyright and MIT license. The installed API's
generated device input/output signatures were inspected in `signature.log`
before evaluating the custom output. That job generated source only.

The screen compared A=selected native norm/head/full logits/argmax,
B=same-expression mx.compile, C=unchanged selected norm plus the one custom head
and ordinary argmax. All calls construct fresh full outputs and time construction,
eval, synchronization and readback. Two warm triples per state precede six measured
triples in ABC/BCA/CAB/ACB/CBA/BAC order, with state order reversed on odd rounds.
No output reuse or hoisted candidate work is used. First-use costs are separate.

| Complete-consumer result | A native | B compiler | C TM8/BM4 |
|---|---:|---:|---:|
| Median of192 measured samples, ms |3.9264375|3.907688|3.9207710|
| First use including compilation, ms |10.340208|4.070416|257.232041|

The prospective decision uses paired ratios, not the displayed pooled medians:

- Candidate/native geometric ratio: **0.983701627581**.
- Candidate/compiler geometric ratio: **1.005567067774**, failing `<1`.
- **Nine of32 states** fail the `<=1.03` median paired guard against A, and
  **nine of32** fail against B. Worst ratios are1.152554401359 and1.168192562990,
  both on `voldemort-en__1`. Every state and all six paired ratios are retained.
- All96 state/role arrays have shape(1,1,151936), BF16, finite values and matching
  argmax. Every BF16 bit matches A: maximum absolute difference0, RMSE0,
  exact fraction1. Tie counts are retained.

`screen.json` holds all771 samples:3 first-use+192 warm+576 measured.
`full-logits-and-differences.npz` retains every state/role full BF16 array and
full differences; all771 observed hashes match their retained arrays.
`terminal-audit.json` independently recomputes these hashes, paired ratios and
coverage. `rejected-head_gemv.py`, `rejected.diff`, `trial-stop.json` and the
signature/screen scripts preserve the exact single form. No syntax repair,
second tile, shifted subset, trimming or repeated performance screen occurred.

The failed mandatory screen causes STOP. Production ownership/fallback,
trajectory/KV and request-filter candidate qualifications were not reached and
are not claimed. The native implementation remains responsible for those paths.

## Retained-source checks and complete answer review

The committed CPU tests verify tied weight/lookup/as_linear preservation across
two independently installed runners, closing one while the other lives, and
failed decoder installation after private norm patches. Both pass.
The broader36-test run initially found the new fixture missing a decoder stub
(corrected) and the pre-existing
`test_m4_engine.py::test_lifecycle_methods_keep_exact_ast[new_session]` failure:
the accepted M4 engine selects LazyPrefillSession, while the historical runner
used by this extraction test returns MlxSession. The relevant source and test
match dispatch base exactly (`inherited-test-source.diff` is empty); that unrelated
test was not edited. The complete initial log is preserved. Final smoke and
trusted guard pass; no broad-suite PASS is claimed.

The unchanged trusted `gate_realqa.run_quality` ran on the final commit under the
common lock. It is explicitly a retained-source diagnostic, not the registered
gain gate (which requires a nominated worker40 receipt):

| Check | Result |
|---|---|
| Teacher-forced overall |220/222,99.099%, PASS|
| Chinese / English |108/109 and112/113, both>=98%|
| Selected-stream teacher forcing |220/222, same language counts|
| Registered corrupt control |0/222; zh0/109,en0/113; CONTROL PASS|
| Corrupt selected stream |0/222|
| Peak allocator |1,798,520,964bytes, below16GiB|

The quality function's fixed-shape five-sample median is19.504246394ms/token.
It is not a paired before/after result or the HTTP acceptance metric.
`quality-diagnostic.json`, complete logs and `control-measurement.json` retain
all trajectories, source/resource bindings and ordinary cleanup. The exact
registered guardrail was run once:

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=gain --negative-control
```

The canonical positive benchmark and registered gain confirmation were not run,
because the prospective nomination failed. No shortened/reused40-arm draw,
forgiven receipt, favorable redraw, EOS change or semantic substitution exists.
Each prospective draw still requires all1920 warm/measured/native occurrences,
the df9 one-sided95% upper<1, every case guard, and independent confirmation.

After commit, trusted `gate_semantic_realqa.py` collected `semantic/` with
explicit originaldf22b0b8/fusion, final017b1635/fusion, runtime mlx-m4 and the
unchanged frozen reference. I read every complete pair, prompt and rubric,
then recorded identified case-specific judgments and full excerpts.
All16 answers are identical, EOS terminated, with no new omission, contradiction,
refusal, unreadability or truncation. Existing errors remain: 魔法部 for the
Chinese house, London Eye/platform1 in English, wrong Voldemort names, false
Slytherin affirmations, wrong Chinese Ron inference, and the unsupported English
breakfast assertion. These are original errors, not introduced regressions.
Trusted `--check-review` printed SEMANTIC REVIEW ACCEPTED.

Separately, supported `baseline_worktree` collected exact84ab19d7 against the
same originaldf22 in `realqa/base-semantic/`. I read all16 complete pairs and
recorded the identified review before trusted check-review and normal detached
checkout cleanup. That review also passed. `native-answer-review.json` joins
all80 baseline/capture occurrences by complete tokens, text and finish reason
to the reviewed originals. Neither collection replaces frozen answers.

All model/signature jobs held the common Metal lock exactly once; semantic
collectors used their supported internal lock. Every job is terminal exit0 and
no service was started. No CPU smoke/test, large audit or build ran alongside a
timed native screen. Screen allocator peak was1,208,361,140bytes; diagnostic
references remain local until process exit. No model process remains between
jobs. The quality phase's whole-host swap counters were unchanged; telemetry
does not establish process-specific physical traffic.

## Deadline and delivery

Launcher started07:40:55Z and pins09:10:55Z. The earlier TASK limits were honored:
single screen and source restoration/commit finished before07:59:40Z; no
implementation expansion or canonical acceptance followed. No deadline was
extended. Report/cleanup/handoff is completed with ample reserve before the
earlier08:54:40Z limit, leaving the independent/archive reservation intact.

Only the worker-owned test file is committed. RESULT.md and all runs/** remain
uncommitted for supervisor custody. No scientific saturation, hardware ceiling,
strategic ENABLE, independently admitted gain or final target qualification is
claimed. Reopen requires a separately registered source-distinct mechanism or
changed backend condition with fresh full-consumer and complete-request evidence.

TASK-DONE qwen-extreme-head-row-mapping

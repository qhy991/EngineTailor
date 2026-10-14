---
slug: qwen-engine-selected-schedule-diagnostic
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: Both diagnostic forms fail the native TTFT guard; unchanged production source passes canonical guards.
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 212.9365757231909
metric_after: 213.94921795451478
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-retirement-overlap-device-feedback=NOT_APPLICABLE;prestage-across-the-guard-drain=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: qwen-engine-selected-schedule-diagnostic
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Both frozen selected-session scheduling forms preserve complete state and answers but fail the fixed native TTFT guard; neither nominates.
direction_evidence: RESULT.md,runs/qwen-engine-selected-schedule-diagnostic/FINAL-AUDIT.json,runs/qwen-engine-selected-schedule-diagnostic/study-execution/summary.json,runs/qwen-engine-selected-schedule-diagnostic/study-graph_only/summary.json
direction_reopen_trigger: A changed first-token scheduling mechanism must preserve TTFT while retaining a complete-request benefit under a new prospective task; no identical redraw.
summary: Unchanged-source canonical full40 and control pass; both complete native studies reject nomination on TTFT, with execution also losing complete-request latency.
---

# Selected-schedule diagnostic

STOP, archive only. HEAD remains the exact dispatch base
`d77067686dc74e8a7481c1455f15aabdab9e5021`. There are zero worker source
commits, zero runtime/default changes, and no recipe or installed-package edits.
All scripts and evidence remain uncommitted under
`runs/qwen-engine-selected-schedule-diagnostic/`. The compiled contract has no
legacy ambiguities. This task forbids a runtime or no-op commit.

The worker completed the registered canonical quality/control/full40 set,
all 1,920 canonical answer joins, both frozen supplemental full40 studies,
all 2,560 supplemental output joins, complete semantic review and state checks.
The supervisor must still supply its separate canonical full40 verification
and archive receipt. Worker evidence does not replace that independent authority.

## Canonical authority

The exact `.task-contract.json` benchmark and negative-control commands ran
once each, using the trusted absolute `gate_realqa.py`, `--runtime-worktree .`,
`--mode=qualify`, `PYTHONSAFEPATH=1`, and the common Metal lock exactly once.
Both Session and selected-stream teacher forcing passed 220/222 overall,
Chinese108/109 and English112/113. Both corrupt paths convicted0/222.
`canonical.log` ends `GATE PASS`; `control.log` ends `CONTROL PASS`.

The unchanged-source HTTP pair measured **212.936576 to 213.949218 ms**,
ratio1.004755605, upper one-sided95% ratio1.013097551. All case guards passed;
aggregate TTFT ratio1.000676198 and TPOT1.001430825 passed. These are descriptive
qualification numbers for identical source, not an optimization gain.
All40 arms,1920 reviewed joins, raw outputs, timings, host telemetry and resource
records are retained in
`realqa/qualify-1791565139907097000-98412/` beneath the evidence directory.

The trusted gate retains its P512/O128 diagnostic. It is not the real-answer
acceptance metric and is not used as removable headroom. Canonical quality
peak allocator observation was1,798,520,964bytes, below the fixed16GiB bound.

## Evidence, hypotheses and selected path

`DESIGN.md` compared execution lookahead and graph-only lookahead before their
implementation or collection. `freeze.json`, written2026-10-09T17:02:38Z,
binds both forms, collection order and analysis before either ran.
The diagnostic/analysis SHA256 is
`f48a8a7d7980490f91a3b4d981aec2bab832e0f01cd1a6aa5dbeff394aea674b`.
The design SHA256 is
`70382c478785ede2ad4347c2c7cece30bd58d86f15cee6cd426ebadba54fc999`.

The control consumes the trusted `bench_realqa.selected_stream` on the real
fusion runner. `runner.new_session()` is asserted to return `LazyPrefillSession`,
with `MlxSession` beneath it in the recorded MRO. Both diagnostics create that
same selected session, call its original prefill, and preserve the async N-1
prefix plus final M1 arithmetic. Device decode calls the unchanged selected
model with uint32[1,1] input; there is no copied model forward, stored-answer
prediction, logprob work, global class mutation, or alternate KV implementation.
`correctness-preparation.json` binds the actual class, selected API and runtime.

Execution lookahead tested whether advancing successor submission ahead of
scalar retirement pays for its extra terminal execution. Graph-only lookahead
tested whether earlier lazy construction helps without explicitly submitting
the terminal successor. The full vocabulary argmax always comes from actual
selected logits. Teacher mode uses previous reference tokens as inputs and
returns actual predictions, ignoring predicted EOS until the reference ends.

The calibration observer's211 top1 calls and583.549ms construction bypassed
this selected session and are not removable-cost estimates. Its isolated
norm/head/argmax3.651896ms and residual0.211750ms versus compiled0.190146ms
also do not establish selected complete-request headroom. The older schedule
observation was order-biased. This task makes no top-kernel, GPU-busy, physical
copy/bandwidth, or numerical ceiling claim from those observations. Wider
whole-step compilation and previously failed source were not retried.

## Correctness and ownership

Each form passed all16 real cases and222 matched teacher-forced positions.
For each position, the checker compared one full-vocabulary logit array and
all56 full-capacity K/V arrays, including populated content, shape, dtype and
offset. That is **12,654 exact array comparisons per form**. Per-array content
hashes and equality records are retained in each `correctness-*/state.jsonl`.
Both files hash to
`727f6c334538694570fc0a3c9f6f3adbaab69c4963fff367259ebcb428dd19af`.
BF16 values are hashed through exact FP32 representation, with original dtype
and shape recorded separately. No large tensor dumps are required.

Current roots are retained separately from the successor's advanced cache
fields. The natural-EOS probe retired position54 while the successor owned
position55. Execution submitted57 successor roots before terminal retirement;
graph-only recorded successor construction without that terminal submission.
Both drained submitted work, released original prefix roots, and released
request ownership. These are logical API/submission observations, not a
physical timeline or proof of absence of every internal device operation.

Both forms passed empty-state assertions, actual prefix/decode checks, normal
EOS, one-token-prefix,160-step teacher-budget, early close and injected consumer
exception probes. The auxiliary budget probe does not replace or shorten the
registered natural-EOS workload. Post-check active allocation was1,207,353,752
bytes and cached allocation0 after ordinary cache cleanup for both forms.
The reproducible checker and mismatch failure path are in `diagnostic.py`.
No form needed repair or recollection.

## Fixed native outcomes

Each separate study completed exactly ten alternating ABBA/BAAB quartets,
40arms, with16 ordered warm and16 measured cases in every arm. Each retains
1,280 complete raw token/text/finish payloads, arrivals, TTFT/TPOT, close costs,
preparation and peak allocator observations. Fresh session, prefix, every token,
EOS, close and drain are charged. No samples were trimmed, pooled, redrawn or
stopped early. State hashing and event collection were disabled during primary
timing. Correctness events were not used for timed span attribution, so there
is no instrumented/uninstrumented wall subtraction or perturbation claim.

| Frozen form | Native incumbent ms | Diagnostic ms | B/A | One-sided95% upper | Worst case ratio | TTFT ratio | TPOT ratio | Nomination |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Execution |212.882477|221.145280|1.038813918|1.046984963|1.152702477|1.184524229|0.944522728|No|
| Graph-only |212.539195|210.788888|0.991764783|0.995548982|1.008003285|1.194176643|0.981116272|No|

The rule remained unchanged: equal-category geometric ratio<1, upper95%<1
using Student-t df9, every case median quartet ratio<=1.03 and available
aggregate TTFT/TPOT<=1.03. Execution is3.8814% slower overall and fails case
and TTFT guards. Graph-only is0.8235% faster overall with stable direction and
passing case guards, but its19.4177% TTFT increase fails nomination. Neither
form demonstrates an admissible complete-consumer improvement. The TTFT cost
is measured; its physical cause remains unresolved.

Unweighted medians over measured requests of the explicitly timed close tail
were0.063271 to6.940375ms for execution and0.060875 to0.3749165ms for graph-only.
These are descriptive close costs, not additive removable headroom. Model
preparation was1.796941s and2.289664s respectively, outside request timing.
Both native studies observed maximum1,351,455,976 allocator bytes. Host swap
counters remain telemetry without a quiet-window veto. No HTTP/native wall
subtraction or HTTP improvement is claimed.

The frozen forms are rejected; no source is nominated. Reopening requires a
changed first-token scheduling mechanism that preserves TTFT, then a new
prospective task with complete worker/independent HTTP admission. An identical
redraw or weaker guard does not reopen either result. These results do not
close every possible scheduling or graph direction.

## Complete answer review and provenance

Codex GPT-6 worker read all16 complete original/candidate pairs in
`semantic/pairs.md`. Each structured case reason in `semantic/review.json`
distinguishes original defects from new regressions. Original errors include
the Chinese Ministry-of-Magic house answer, wrong station/platform and Voldemort
names, false Slytherin affirmations, wrong Chinese Ron inference, and unsupported
English breakfast statement. Every complete token/text/EOS payload remains
identical. No new claim, contradiction, omission, refusal or truncation appeared.
Every one of the2560 native outputs joins to those same16 reviewed payloads;
there are no additional distinct supplemental answers to adjudicate.

`semantic-check.log` records trusted `SEMANTIC REVIEW ACCEPTED`.
`FINAL-AUDIT.json` and `audit.py` recheck canonical1920 and supplemental2560
output joins, state coverage, all draw receipts, frozen code hashes, unchanged
HEAD, source/producer/package identities, checkpoint files and original corpus.
The final audit passed. The exact suite, no-thinking template/settings, EOS,
context2048,160-token maximum, BF16 environment, SDK15.4 and local revision
c1899de289a04d12100db370d81485cdf75e47ca were preserved.

The first semantic invocation omitted PYTHONSAFEPATH and failed before candidate
generation because the trusted script directory's `profile.py` shadowed the
standard library during a cProfile import. A direct traceback established this
was not a missing package. A fresh trusted collection with the registered
`PYTHONSAFEPATH=1` succeeded in `semantic-safe/`. Every initial failed file is
retained byte-for-byte as `semantic/failed-invocation-*`; both collection logs
remain. `semantic-invocation-recovery.json` records those hashes and publication
of the successful trusted receipt at the gate's fixed `semantic/` location.
No package, judge, original corpus or runtime was repaired. The initial guard
invocation omitted its branch argument; the corrected before/after guarded
checks passed. These setup failures are preserved and are not timing redraws.

## Recipe decisions and handoff

- `decode-retirement-overlap-device-feedback`: NOT_APPLICABLE to its measured
  CUDA-graph/B16/GIL-contention preconditions. Its device-feedback mechanism
  informed the execution form; neither its42.8% gain nor its GPU-idle attribution
  transfers to M4/B1. This form's complete-consumer result rejects nomination.
- `prestage-across-the-guard-drain`: NOT_APPLICABLE to its demonstrated captured
  rollout/occupied-GPU preconditions, which this task did not establish. It
  informed graph-only construction, but the measured TTFT guard blocks it.
  No claimed free host work or CUDA numerical gain transfers.
- `native-fragment-reachability-gates-fuse`: HELD as source/consumer discipline.
  The actual selected LazyPrefillSession was exercised and state-checked;
  a bypassing observer was not used to justify removable cost.

`guard-final.log`, `smoke-final.log` and `contract-final.log` all pass. There is
no routine-outcome recipe, source commit or default change. The worker uses the
stricter TASK handoff deadline18:08:26Z, within dispatch18:08:48Z; no deadline
was extended. The final ten-minute reserve was preserved. Run the supported
worker_handoff check before announcing completion; the supervisor owns the
independent full40 and archive decision.

TASK-DONE qwen-engine-selected-schedule-diagnostic

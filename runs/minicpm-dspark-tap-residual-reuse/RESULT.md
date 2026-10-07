---
slug: minicpm-dspark-tap-residual-reuse
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: identical-tree A/A draw fails timing stability and case guard; no runtime change
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_before: 1137.3169382642457
metric_after: 1122.430845900763
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
recipe_outcomes: minicpm-packed-residual-ownership=HELD;mlx-padded-batch-retains-m1-projection-reduction=HELD;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: minicpm-dspark-projection-fusion-lowering
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: First-window complete-consumer reuse filter has mixed paired signs and opposite width8 case median signs; no runtime source was nominated.
direction_evidence: RESULT.md,runs/minicpm-dspark-tap-residual-reuse/evidence/screen.json
direction_reopen_trigger: A separately registered low-noise complete-consumer screen establishes repeatable recovery and actual consumed lowering, with the full acceptance and qualification budget reserved.
summary: Early source-nomination STOP; retained runtime is exactly the immutable a84 dispatch tree.
---

The task's explicit first-ten-minute negative filter stopped this hypothesis.
No target runtime source was edited or nominated. Empty commit
945987c87f8320a5474d65715af6effb1c87e250 records the terminal branch identity
required by the candidate-class handoff checker; its Git tree is exactly
a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5. No evidence or report was committed.
The diagnostic transformation exists only in the uncommitted reproducible
screen script under runs/. No source, oracle, drafter, environment, frozen
answer, generation protocol, default OFF selection or adopted mechanism changed.

Machine contract v2 has no legacy warnings. The dispatch deadline and explicit
user authority are 2026-10-07T03:13:58Z; older prose allocations ending03:20:37Z
cannot extend it. Collection has a separate03:08:00Z cutoff to reserve report,
handoff and supervisor-observation time. This experiment does not qualify a new
runtime or claim scientific saturation. Independent source-gain confirmation
and any later delivery are manager responsibilities; no source admission is
requested by this STOP.

Memory and evidence: consulted the task's three recipes, recipes/INDEX.md,
EXPERIENCE.md, the campaign OBJECTIVE and dated owner remaining-window authority.
The padded-batch recipe is absent from the dispatch tree and was read from its
existing canonical MAIN path. Packed residual ownership held: both existing
BF16 rounding seams and native packed kernel stayed unchanged, with independent
materialized comparison of all full consumers. Padded M1 projection arithmetic
held because that exact admitted path was retained. Compile-fusion is not
applicable as a new lever: this trial only reuses existing producer outputs;
it neither changes compiler scope nor fuses an arithmetic seam. No isolated
transferable timing mechanism was established, so no new recipe is drafted.

Read skills/enginetailor-profiling/SKILL.md before the screen. This is a pinned
Apple M4/MLX target, so no CUDA vendor probe, Qwen profiling command, nsys or ncu
was used. The dispatch headroom citation reports target verification at
45.518870% inclusive request wall on the accepted source. This is exposure,
not removable wall time. The tested five tap-only packed-residual sites are
only a subset of that verification work. Source topology would remove40 custom
kernel calls at width8, but that count does not establish physical dispatch,
device-busy share or saved memory traffic. Public DOT export after materialized
evaluation cannot prove the compiler's internal physical dispatch; this limit
is recorded rather than replacing it with source counts. No new diagnostic
dylib, broad GPU capture, native MTLBuffer, profiler infrastructure, sweep or
timing redraw was introduced.

Falsifiable hypothesis: capturing the preceding tap from the next layer's
mandatory packed residual output preserves every complete consumer while
recovering repeatable complete-consumer wall time. The diagnostic removed only
the five redundant tap sites and appended x after the next layer's existing
packed_rows call, keeping tap order. It introduced no residual expression,
normalization change or custom kernel. Screen inputs use real weights, native
prefill state and original answer tokens for tool-en-read and retrieve-zh-table.
All widths1..8 were evaluated and fully materialized; each has logits,84 full
native KV arrays and the full packed tap output. Independently owned NumPy
copies of both outputs establish exact content equality, not just reported
offsets/shapes. All16x86=1376 arrays were exact. This screen is non-admitting
and does not cover every moving-offset/growth/near4096 acceptance edge.

The screen retained every five alternating diagnostic pair per case/width,
including all negative samples. At width8 tool-en-read had median gain
+0.685001%,3/5 positive, while retrieve-zh-table had-0.297705%,2/5 positive.
Widths1..8 have mixed signs; no positive effect-size floor was imposed.
The explicit early-STOP rule is triggered by nonrepeatable recovery and lack
of independently established physical removal, not by missing a1% or5% bar.
The final public release observation was2457608 active bytes and0 cached bytes;
that observation is not a native destructor or OS-residency claim.

All registered collections use the retained source, without a timing redraw.
The source-pair draw compares distinct immutable commits with identical runtime
bytes, so its point estimates are A/A observations and cannot admit reuse or
another optimization. Quality, observational comparison and source-gain
decisions retain their separate meanings.

The complete registered draw printed GATE FAIL on2026-10-07T02:30:03Z.
All three actual teacher paths pass430/433 (99.307159%), English262/262
and Chinese168/171 (98.245614%). The primary equal-category geometric mean
is1137.316938->1122.430846ms across identical runtime trees. Pair gains in
original order are-0.336888%,+0.711902%,-0.286817%,+1.271516%,+3.440139%;
median+0.711902%,3/5 positive. The history-zh-correction median ratio is
1.035684025812, exceeding1.03. Thus the fixed rule fails despite a positive
point estimate, independently of the earlier source-nomination STOP. No
negative sample, case, warmup or repeat was removed. These are retained-source
A/A measurements and are explicitly not a performance gain for residual reuse.
Every one of the320 source occurrences is bound in source-pair-review.json
to complete tokens/text/finish and named full-payload decisions. Trusted MAIN
source_gain_review validation passes that ledger. Its hashes verify provenance,
not the truth of the agent's semantic judgment.

The separate corrupt control printed CONTROL PASS: each actual untappedOFF,
tappedT1 and block teacher path was convicted at0/433, with0/262 English and
0/171 Chinese agreement. The faithful joint gate completed all22 registered
state/content edges, including accepted-prefix0/3/7, replacement/bonus EOS,
budget tails1..9, model-derived EOS slots, fresh/reversed/repeated requests,
valid4096 span and overflow rejection. Its recorded peak is8691494158 bytes,
below16GiB. Source-pair and comparison cold preparation/lifecycle peaks remain
separate raw arm fields; cold preparation is excluded from request latency.

Fresh exact945987c8 ON semantics compare against the original6247 candidate
selection, native frozen suite and official BF16 block7/lookupOFF drafter.
Reviewer: Codex bounded task worker /root, minicpm-dspark-tap-residual-reuse.
All complete messages, tools, rubrics and original/candidate answers were read.
Twelve pairs are identical; four are non-regressing changed answers:

- code-zh-fix: "This returns a new sorted list" becomes "This function returns
  a new sorted list"; sorted(items) and input immutability are unchanged.
- code-zh-review: "x = None" becomes "x = 0". The original false equivalence
  claim remains, while0 actually distinguishes the two predicates; this improves
  the example and introduces no new false claim or omission.
- retrieve-zh-exception: "无法进行文档分区的重建" becomes "无法进行任何重建操作，直到该异常解除".
  In the supplied local-index exception context, both retain Mira, restored
  snapshot/checksum validation and the prohibition on rebuilding while blocked.
- retrieve-zh-table: ["B", "C"] becomes ["B=检查缓存，负责人陈","C=修复路径，负责人周"].
  Only unfinished B/C remain; correct task and owner details improve the original
  omission without changing selection or introducing a contradiction.

Original dry_run=false, the erroneous description of None as mutable, missing
project roots, the wrong Chinese docs-directory correction and premature
finalize/commit plan remain original observations rather than factual gold.
No refusal, unreadable text, new damaging truncation or uncertain pair was
observed. Complete paired texts, reasons and changed excerpts are retained in
semantic/pairs.json and semantic/review.json. The trusted absolute MAIN adapter's
CPU --check-review prints SEMANTIC REVIEW ACCEPTED; no model collection was
repeated to attach the review.

The normal-EOS comparison completed all five alternating OFF/ON repeats:
160 measured outputs plus 160 full-suite warmup outputs across ten arms.
The equal-category geometric-mean request latencies are OFF 1599.860540 ms and
ON 1142.384174 ms. These describe the retained engine's two selections; they
are not residual-reuse gains or default-ON admission. All 320 complete output
occurrences were checked against reviewed full payloads and the frozen original
answers. Preparation/lifecycle peak upper bound was 6631591054 bytes; cold
preparation remains excluded from the request metric.

Reproduction uses the pinned immutable portable venv, model snapshot and
official BF16 draft snapshot recorded in collection-receipts.json and the raw
artifacts. Every Metal collection is sequential through the canonical
orchestrate/lock_run.py and the shared metal-measure.lock. The registered runner
is the absolute canonical MAIN orchestrate/acceptance_runner.py, with the
separate --negative-control invocation. Comparison commands are the absolute
canonical MAIN enginetailor/models/minicpm/bench_dspark.py with
--runtime-worktree . --repeats=5, with --fixed64 only for the diagnostic study.
The semantic adapter owns its own bounded lock. No second model service, lease
selection, environment installation or stock-site-packages mutation occurred.

Evidence lives under runs/minicpm-dspark-tap-residual-reuse/. The immutable
first source draw is source-pair.json; source-pair-review.json binds its complete
320 occurrences. evidence/screen.py and screen.json retain the rejected
in-memory transformation and every full-array comparison. evidence/collect.py
and collection-receipts.json retain exact commands, process terminal states and
log hashes. Semantic pairs and the named review are under semantic/. These
files and this report remain uncommitted, as required by the artifact boundary.

The fixed64 diagnostic completed at 2026-10-07T03:04:35.853898Z with all five
alternating OFF/ON repeats, ten fresh-process arms, 160 measured outputs and
160 warmup outputs. Its descriptive OFF/ON geometric-mean request latencies
are 4037.016851/3556.210868 ms. Its lifecycle peak upper bound was 6631591054
bytes. Every complete 64-token payload and post-EOS tail was read. Normal
prefixes preserve the reviewed answers; malformed synthetic role/tool/JSON
fragments, repeated stop controls and truncated continuations after EOS remain
explicitly retained diagnostic observations. They are not executed, hidden,
called equivalent complete normal answers, or used to admit a speedup.

The complete source ledger has 320 occurrences. Normal-EOS and fixed64 each
have 320 occurrences, including every warmup: total 960 worker observations,
plus the separate fresh 16 semantic pairs. No unseen, uncertain or unreviewed
payload remains. The named decisions bind full token IDs, decoded text and
finish reasons to exact candidate/base commits and frozen corpus hashes.
Canonical MAIN source_gain_review validates all three complete ledgers;
evidence/review-policy-check.json and evidence/comparison-reviews.json retain
the checks and hashes. Hash validation is provenance, not an independent
replacement for the recorded semantic judgments.

All five collection jobs are terminal, with exit codes gate=1, control=0,
semantic=0, normal=0 and fixed64=0. Collection took 2796.677168 seconds from
02:17:59.176730Z to 03:04:35.853898Z. No acceptance set was shortened and no
draw was restarted. All model processes ended before the 03:08:00Z collection
cutoff and the dispatch-pinned 03:13:58Z worker deadline.

The final CPU completion audit passes: exact HEAD/dispatch tree equality, clean
tracked source inputs, unchanged 41-package environment inventory, preserved
contract/TASK/runtime/corpus hashes, 1376 independently owned equal screen
arrays, complete 960 occurrence bindings, accepted fresh semantic review,
corruption control, all 22 state edges and the 8691494158-byte peak envelope.
The trusted guard and initial/final smoke pass. The audit receipt is
evidence/completion-audit.json; it expressly records registered GATE FAIL and
cannot convert this STOP into source admission. Worker handoff and supervisor
observation receipts are recorded separately under evidence/.

Final disposition: STOP, no source nomination, no integration request. The
single hypothesis failed its prospectively required first-window recovery
screen. No second lever was dispatched by this worker. Reopening requires a
new bounded manager task with repeatable full-consumer recovery, actual
consumed-lowering evidence and sufficient time for the unchanged complete
acceptance and independent qualification protocols. Empty commit 945987c8 is
the final worker HEAD; there are no worker-owned source/tests/recipes changes
to promote. RESULT.md and all runs/** measurements remain uncommitted.

TASK-DONE minicpm-dspark-tap-residual-reuse

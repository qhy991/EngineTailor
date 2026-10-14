---
slug: minicpm-prefill-compile
verdict: FAIL
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: false
auto_merge: false
regressions: Chinese teacher-forced agreement below 98 percent
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1583.777715394498
metric_after: 1586.043583009591
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=DID_NOT_HOLD
direction_id: minicpm-prefill-compile
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Complete fresh causal prefill compiles and preserves state ownership but its Chinese teacher-forced quality is 167/171 and cannot qualify
direction_evidence: RESULT.md,runs/minicpm-prefill-compile/gate-final.log,runs/minicpm-prefill-compile/probe-final.json
direction_reopen_trigger: A source-specific fresh-prefill compiler parity fix must recover at least 168/171 Chinese matches while preserving all sixteen native causal KV handoffs and receive a new bounded task with the unchanged independent timing requirement
summary: Complete fresh-prefill compiler candidate is rejected by the per-language numerical gate; preserve source and evidence for archive only
---

The candidate is **FAIL**, ineligible for source integration regardless of its
timing. Exact candidate `8d23d636907d31f96b8b4007aa826e0e243b9f26`, immutable
dispatch base `1603e11fcf97136636ef53419e07f9d60e56dfac`. Only candidate.py and
engine.py changed. `default_on: true` describes the isolated branch's candidate
selection actually exercised by the registered commands. It is disqualified
from integration: the accepted campaign portfolio must retain the dispatch base.
The experimental source remains runnable only for archival reproduction. There
is no strategic merge or qualified delivery claim.

## Fixed contract and decision protocol

MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4 GPU,
16 GiB unified memory, BF16, batch1, context4096/output256, sixteen native
bilingual agent requests/four equal categories, greedy non-thinking, fresh KV.
The compiled v2 contract has no legacy warning or unresolved metric ambiguity.
The earlier hard worker budget takes precedence over the later campaign
deadline: start2026-10-04T21:31:07Z,90minutes ends23:01:07Z; absolute task
deadline2026-10-05T04:54:24Z. No dependency/weight download, environment mutation,
oracle/judge edit, campaign edit, worker dispatch or other-device selection.
The lease remains CUDA_VISIBLE_DEVICES=0; this task is Metal, so no CUDA vendor
probe or Nsight substitution was run. Every model command was serialized under
the trusted Metal lock. The balanced collector and semantic_compare own their
locks; faithful/control gates, consumer probes and complete-wall helper were
wrapped once with trusted common lock_run.

**MEMORY:** read recipes/INDEX.md, EXPERIENCE.md and
prefill-bucket-graph-capture. Repeated-shape whole-body amortization and direct
decode KV handoff are useful constraints; CUDA fixed-address replay, physical
launch savings and inherited gains do not transfer to MLX. Earlier Qwen/MLX
compiler STOPs have different models and/or admission rules and are not this
target's verdict. Recipe outcome DID_NOT_HOLD: this adaptation reached complete
shape-reused execution/state handoff but failed the mandatory language floor.
No reusable causal mechanism was isolated strongly enough to justify a new
recipe, and this TASK forbids recipe edits.

**EVIDENCE:** read skills/enginetailor-profiling/SKILL.md and the trusted main
campaign OBJECTIVE, PLAN, TIMING-AMENDMENT-20261004 and PREFILL-GRAPH-REVIEW.
The task-authorized exact-tip profile
c3dd49a8c5ff08801eed387aa96133d23eb5eddae75c1485798dbdfbdd26aca0 measures all16
fresh native prefills/15 real lengths. Construction1.527125..7.655375ms,
0.194191..4.528097% of prefill. At342/2029 tokens the separate instrumented
decoder wall is453.041292/2582.023459ms and full head59.636208/305.504791ms.
These are schedule/wall roles, not GPU-busy shares or shader attribution. The
optimistic unpaired construction-elimination proxy0.3809568583% is a clue, not
a gain, guaranteed ceiling or additive roofline. Baseline numerical quality
was freshly checked from the immutable dispatch checkout and passed432/433.

**HYPOTHESIS:** reuse MLX compilation/native GQA SDPA and accepted norm/RoPE
seams for one exact-shape complete fresh causal prefill. Remove repeated Python
construction while preserving every embedding/hidden/head row,42 complete
blocks, zero-offset causal attention, native256-row KV capacity and initialized
tails, ordered final norm and full untied BF16 vocabulary head. Inputs/immutable
weights are explicit arrays; no question identity, activation, token outcome or
generation content is memoized. State, retracing, resources, numerical quality,
complete-answer behavior and the prospective confidence rule can each falsify
the trial.

**TRY:** final pure body takes tokens, immutable per-engine layer/embedding/norm/
head weights and position arrays. It returns full logits and all42 capacity KV
pairs; the outer wrapper publishes offset=T only after successful construction.
Native allocation/writes are inside this compiled arithmetic body. Publication,
freshness/shape dispatch, fallback, evaluation, argmax and scalar readback stay
outside. T1 decode/growth and protected Session scheduling are unchanged.
Exact lengths are specialized without padding prompts; spare KV capacity is
excluded from causal attention. Public original is unchanged; immutable base
is the incremental rollback.

Uncommitted non-admitting filters tested direct primitive compilation, projection
layout boundaries, reuse of accepted compiled norm/RoPE, native static KV writes,
native-model tracing with explicit initialized state, BF16 view/layout seams and
explicit immutable weight inputs. All numerical filters retained429/433 overall
and167/171 Chinese; none was an admission set or a separately committed final
candidate. Their logs and two body snapshots are in runs/minicpm-prefill-compile.
Projection AddMM was absent in the diagnostic graphs, so the failed layout test
does not establish a GEMM-epilogue root cause. The final source uses explicit
weights, native static fresh KV writes and accepted norm/RoPE compiler functions.
The root of the numerical difference remains unisolated; this is not proof that
all fresh-prefill compilation is impossible. CPU smoke passed before editing
and after every source edit; final source guard passes with warnings-as-errors.

## Exact-source quality

Registered command:
`python -m enginetailor.models.minicpm.gate --candidate-variant=candidate`.
Final gate prints **GATE FAIL**, overall429/433=99.0762124711%,
English262/262=100%, Chinese167/171=97.6608187135%, below its98% floor.
Dispatch base:432/433=99.7690531178%, English262/262, Chinese170/171.
Candidate mismatches: code-zh-fix step14, code-zh-review step17,
retrieve-zh-table step2, history-zh-plan step27. Reference trajectories remain
frozen and unchanged. The separate configured --negative-control command prints
**CONTROL PASS** and corrupt outputs are rejected. Final evidence is in
gate-final.log, control-final.log, quality-command-receipt.json and source-binding.json.

All16 original/candidate pairs were read in full, including XML, token/finish
records and rubric. Reviewer: Codex worker /root, minicpm-prefill-compile.
Canonical baseline92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public, candidate
8d23d636/candidate, runtime minicpm-mlx, exact pinned native suite/checkpoint and
frozen originals.13 identical,3 equivalent; every answer reaches native EOS,
without replacements, unexpected controls or length truncation. The trusted
--check-review prints **SEMANTIC REVIEW ACCEPTED**. This validates provenance
and recorded judgments, and cannot override the red numerical gate.

Changed complete answers:

- code-zh-review: original “新版在语义上等价于旧版。反例输入：x = None。”;
  candidate “新版在语义上等价于旧版。反例输入：x = 0。”. The false equivalence
  assertion is inherited. None makes both predicates True;0 correctly separates
  old False/new True and improves the example without losing a correct original
  explanation. Neither answer is certified factually correct.
- retrieve-zh-exception: both retain Mira, restored snapshot and checksum
  validation. Original ending “无法进行文档分区的重建” becomes “目前无法进行任何重建操作，
  直到该异常解除”. Within this fixed local-index change-log context both prohibit
  the blocked rebuild until clearance; no new condition, owner loss or permission
  to rebuild appears.
- retrieve-zh-table: `["B", "C"]` becomes
  `["B=检查缓存，负责人陈", "C=修复路径，负责人周"]`. Both are valid arrays containing
  only unfinished tasks; the candidate correctly supplies missing owners and
  descriptions, with no completed A/D task or explanatory prose.

Unchanged original errors remain explicit in review.json: dry_run=false despite
preview wording, the incorrect Chinese equivalence claim, relative/mistaken
documentation destinations, and existing incomplete incident details. No tools
or generated Python were executed. Full immutable outputs/pairs, receipt and
content-specific16-case review stay in canonical semantic/.

## Consumer, first-use and resource evidence

Exact-source probe-final.json/.log and reproducible probe_final.py validate all16
real shapes and native first top1s, all42 layer key/value arrays, BF16 types,
ceil(T/256)*256 capacity, offset=T, complete head shape(1,T,130560), initialized
tail zeros and repeat sessions. Two distinct native89-token questions reuse one
trace. Changing the last token at the same shape leaves every preceding head
and every layer's preceding KV row bit-identical, directly checking causality.
Decode crosses offset2048/capacity2048 to offset2049/capacity2304 with all42
offsets synchronized. Full4096-row diagnostics pass first top1 and42 offsets.
Nonfresh multi-token fallback is executed; >4096 selection falls back and its
graph is released without claiming backend qualification outside the bound.
Two live engines have independent model/table/compiler ownership; closing one
does not invalidate the other's repeated session. Close clears bindings, tables
and compiled-function references.

Final probe observes37 selected prefill hits,16 traces covering the15 real
lengths plus4096, one nonfresh fallback and one >bound fallback. These are
selected-call/trace counters, not physical launch counts. Real-shape first-use
construction7.49..17.86ms;4096 construction22.78ms, separately timed from actual
evaluation. Probe preparation14.409084ms, position tables2,097,152 bytes,
active+cached memory after engine preparation5,035,610,120+7,361,756 bytes.
Per-shape post-GC active memory and allocator cache are in every probe row;
allocator cache grows516,471,462..6,340,940,161 bytes over the comparative probe,
while active bytes remain near weight residency. These include temporary
allocator caching and are not isolated compiled-executable bytes; the public
MLX allocator counters do not expose a separate executable-cache footprint.
The broad probe peak8,059,244,742 bytes includes native/candidate comparisons,
4096 full head materialization and ownership diagnostics. Intermediate row/KV
values are not bit-exact to native, and the16-row first-top1 check is not a
substitute for the failed teacher gate.

## Separate complete free-running wall

Trusted helper SHAbee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580
ran once under common lock on the final commit: full16-case unmeasured warmup
then fresh-KV absolute EOS/o256 generation, native decoded text and synchronized
complete wall. Full outputs/token IDs/raw text/finish reasons exactly match the
canonical candidate collection for all16; complete-wall-review.json records
each full answer.444 total generated tokens, all EOS. Equal-category absolute
complete-answer wall1653.5604247944ms; input preparation4081.997375ms, model
preparation256.716542ms, warmup31697.961750ms, peak6,319,763,666 bytes. Raw
per-case TTFT, decode, generation and complete wall are retained in
complete-answer-wall.json. This diagnostic is not an unpaired speedup or a
replacement for the frozen-trajectory primary set.

## Primary fixed timing set

Registered unchanged benchmark: `python -m enginetailor.models.minicpm.bench
--candidate-variant=candidate --repeats=1`, lower equal-category geometric request
latency. The trusted main balanced collector was invoked once with exact
dispatch base1603e11f, final8d23d636, pinned snapshot, output pairs-candidate1 and
the required absolute deadline2026-10-05T04:54:24Z. It owned the common lock and
was never wrapped. Collection session98943/collector18973 completed; all bounded
children and temporary source checkouts were cleaned normally. No samples were
redrawn, trimmed, pooled with another set or used for optional stopping.

All40 arms/ten alternating ABBA/BAAB quartets and640 measured case rows are
retained. Each arm prepares a fresh exact-source engine, runs one complete
unmeasured suite and one measured suite with fresh per-request KV. Ten quartet
log-ratios, rather than40 arms or640 case rows, are the statistical units.
The source pair, corpus/checkpoint, protocol/helper hashes, chronological order,
timestamps and all80 raw artifact hashes validate. Worker invokes the trusted
CPU audit, independently recomputing the four-observation formula and df9
confidence decision; this is **not** a fresh manager hardware confirmation.

Raw arm geometric means: **1583.777715394498 -> 1586.043583009591ms**.
Geometric candidate/baseline ratio **1.001430672747**;
median quartet ratio0.999824070461; one-sided95% lower/upper
0.997989419261/1.004883792316.
Observed point change-0.143067275%.
Timing-only gain_pass=false, case_guard_pass=
true. This numeric observation cannot admit the
quality-red source. No independent manager set or source integration is requested.

All ten quartet ratios, in original chronological order:
1.001396823652, 1.003548352165, 0.998251317270, 1.013431196116, 1.007620070576, 0.994849137314, 0.996459828317, 0.995958279377, 0.997959485801, 1.004991366188.
ABBA/BAAB subgroup ratios1.000329607954/
1.002532949485. First-four-to-last-four chronological metric
ratio1.005334400650; no thermal cause
or bias correction is inferred from chronology. The confidence bound assumes
approximately independent normal quartet log-ratios; this remains a limitation.
Every case median quartet ratio and all full raw sample values stay in receipt
and worker-evidence-audit.json. No positive effect-size floor was imposed.

Descriptive equal-category geometric summaries of per-case arm-median TTFT:
313.731847533 -> 309.306969233ms;
decode53.047584551 ->
53.245531165ms/token. These diagnose the primary
set and are not separate admission metrics. Every case's request/TTFT/decode
medians are in primary-diagnostics.json. Primary arm peak rangesA
[6318714980, 6318714980] andB
[6319763666, 6319763666] bytes. Per-arm elapsed time includes
validation/load/warmup/measurement; the unchanged benchmark does not separately
instrument primary preparation/warmup. The separately measured complete-wall
preparation/warmup and first-use consumer costs above remain diagnostic.

Collector timestamps2026-10-04T21:57:43.442434+00:00 -> 2026-10-04T22:44:15.188112+00:00; total
2791.745678s
(46.529095min). Exact-source guard/smoke,
semantic validation, numerical/control and full-wall provenance remain bound to
the same sole final commit. Source acceptance remains **FAIL**, Chinese167/171.


## Disposition and handoff

JUDGE: reject source because the registered per-language numerical gate fails;
park this faulty implementation rather than declaring the graph direction
impossible. Reopen only with a source-specific parity fix and a new bounded
contract, full native consumer/ownership probes,>=98% overall and each language,
corrupt control, complete frozen-answer review and both prospectively fixed
independent timing sets. A stable timing point estimate cannot admit this source.
No manager confirmation or integration is requested for this rejected candidate.
No campaign state, archive, recipe, trusted helper, oracle or judge was edited.
Source is committed; this RESULT and every runs/** artifact remain untracked for
the supervisor to archive. Do not retain this routine reject in the live portfolio.

TASK-DONE minicpm-prefill-compile

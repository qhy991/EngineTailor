---
slug: minicpm-dspark-tapped-prefill-graph
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: no quality regression; registered paired stability failed
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1098.2663089936084
metric_after: 1092.1349972394944
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;minicpm-prefill-last-position-head=HELD;minicpm-prefill-runtime-normalizer=HELD;torch-compile-fusion-reopens-graph-replay-stop=NOT_APPLICABLE
direction_id: minicpm-dspark-tapped-prefill-graph
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete five-pair draw fails every-pair-positive stability despite green numerical quality and case guardrails.
direction_evidence: RESULT.md,runs/minicpm-dspark-tapped-prefill-graph/source-pair.json,runs/minicpm-dspark-tapped-prefill-graph/evidence/gate.json
direction_reopen_trigger: Separately registered source-bound implementation with measured recoverable whole-consumer headroom and unchanged complete quality/stability sets; never redraw this failed source set.
summary: Archive-only STOP at1f47c2d3; one negative pair rejects source admission despite quality430/433 on all three paths.
---

Dispatch authority: `.task-contract.json`, v2, no legacy warning. Worker begins
at a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5 on its isolated task branch. Deadline
is 2026-10-06T20:47:56Z, including supervisor-observed handoff; it is never extended.
Apple M4/16GiB, pinned BF16 target f9740005, official BF16 drafter114a20fd,
MLX0.31.2/MLX-LM0.31.3, immutable portable venv and MAIN Metal lock are retained.

Before implementation, consulted recipes/INDEX.md, EXPERIENCE.md and the local
skills/enginetailor-profiling/SKILL.md. This is the MiniCPM/Metal lane, so no CUDA
vendor probe, Qwen profiling import, nsys or ncu is applicable. No dependencies
or site-packages are changed.

Evidence: the source-bound manager report supplies37.9334076% inclusive prefill
wall exposure (request1102.463257ms, TTFT211.438208ms), not physical removable
share. Fresh actual native16-prefill feasibility measurements have median
208.644896ms, while the static whole-body prototype reuses at198.468271ms.
It is numerically unsuitable: all16 first tokens match but only13/16 subsequent
8-row handoffs match. All original prototype bytes and samples are preserved.

Hypothesis1: compiling the actual42-layer fresh manual-ON tapped consumer can
reduce complete request latency while preserving full84 native KV arrays,
five complete post-layer taps, native causal attention and final-row head.
Falsification is any registered quality/state/resource failure, any nonpositive
pair, or any case median ratio above1.03. Hypothesis2 is conditional: if the
actual new same-input norm diagnostic reproduces static inverse-count drift,
an explicit FP32 inverse-count array may preserve the required BF16 cast order.

The new same-input diagnostic at real342-token context compares all85 norms.
27 static norms differ (437 total elements); all85 static outputs match the
documented rounded inverse-count prediction0x39fffffe. Runtime factor0x3a000000
restores every norm exactly. This supports the bounded intervention, not unique
production shader causality. The corrected whole-body prototype compares all16
real suite inputs, a moving-token same-length case and a4095 boundary: all1512
full KV arrays, full taps/logits and subsequent handoffs are exact. Peak MLX
allocator6244946092bytes, not whole-system footprint. Supplementary probes
do not replace the teacher gate, real-answer review or complete paired timing.

Implemented only engine.py/candidate.py: actual live token/cos/sin/factor inputs,
engine-owned immutable weights, trace-local native KV allocation and full pure
outputs, followed by external per-request state publication. Selection is fresh
candidate/capture_hidden_taps=True/B1/int32/1..4096/empty native caches. Unsupported
state falls back to the original native tapped consumer. Untapped OFF, the
accepted1..8-row verify body, DSpark draft and acceptance loop stay unchanged.
The final norm still evaluates all positions and only its final row enters the
unchanged full-vocabulary head. Public rollback and all five adopted mechanisms
remain. Every added runtime selection has a VERDICT docstring.

Recipe outcomes: CUDA prefill-bucket capture is NOT_APPLICABLE as an API/shader
claim; its full-state/amortization discipline informs this MLX trial. Last-row
head HELD and is preserved. Runtime normalizer HELD for the newly reproduced
same-input drift and feasibility parity, with performance still unproven.
Inductor graph/replay recipe NOT_APPLICABLE; compiler fusion/reuse remain distinct
and no CUDA launch/tolerance claim transfers. Earlier rejected40-arm sets are
untouched and are not redrawn or relabeled.

Registered command: `python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py .`;
separate identical command with `--negative-control`. Every model command runs
with the pinned venv/SDK/snapshot and one MAIN Metal lock; the semantic adapter
owns its lock. Both trusted bench_dspark protocols require repeats5 and full16
warmup before each arm. No shortening or optional stopping is permitted.

Complete worker source-gain draw at1f47c2d31c297ac4167ae925b70418ceac2401a5
versus exacta84 base: five fresh-process AB/BA pairs,320 full warmup/measured
observations. The gate prints GATE FAIL because pair3 is negative; its numerical
and state portions pass. Source admission is STOP, not an accepted speedup.

| Pair/order | Base ms | Candidate ms | Gain |
|---|---:|---:|---:|
|1 AB|1088.403362|1086.777071|0.149420%|
|2 BA|1102.561422|1082.528198|1.816971%|
|3 AB|1094.217556|1115.590881|-1.953298%|
|4 BA|1091.184231|1081.934944|0.847638%|
|5 AB|1085.319891|1084.463779|0.078881%|

Median pair gain0.149420%; every-pair-positive=false. Aggregate80-per-source
equal-category geomean1098.266309->1092.134997ms is a positive point estimate,
not stability. All16 case median ratios are<=1.03; worst history-zh-correction
is1.020237229586. No sample, anomaly, order or unsuccessful pair is excluded.
The fixed rule has no minimum positive effect-size floor: the negative pair,
not the sub-1% effect size, is the reason source cannot integrate.

Untapped OFF, tapped T1 and genuine block7 each retain430/433 teacher steps,
EN262/262 and ZH168/171, with22 real state/content edges passing. Separate
negative control prints CONTROL PASS with0/433 on all three paths. Genuine
official BF16 drafter, seven proposals/eight verify rows and lookup=false are
retained. Worker gate685.854s and separate control217.869s include lock waits;
the preserved process receipts identify exact commands and terminal codes.
Supervisor verification is separate and is not claimed as worker evidence.

Fresh preserved source cost: inclusive prefill38.3070727% of baseline request
wall and37.8956813% of candidate wall. These are actual derived phase sums,
not physical kernel shares or a roofline ceiling. Each candidate source arm
prepares15 actual complete-body shapes in its full16 warmup and executes the
measured16 without a further body trace. Required KV/tap/logit evaluation and
readback stay in request timing. Cold model preparation is retained in each
fresh arm; no replay-only or cold first-request gain is asserted.

Final committed runtime diagnostic retains all1680 full KV array comparisons
across16 real requests, moving tokens,255-token growth and4095/4096 boundaries;
all complete taps/logits are exact. Full16 reused consumers add no traces.
Growth255->263 allocates512 native capacity, rollback retains the exact prefix,
overflow at4096 is rejected, and allocated-empty state takes the documented
native fallback. Untapped/new-tapped/new-tapped close cycles restore private
classes and all graph/table/factor owners; each releases to8 active/0 cached
bytes. Peak6334091458bytes is an MLX allocator process upper bound. Source-arm
lifecycle peaks are6631591054base/6632639672candidate, both below16GiB; these
are not whole-system footprint measurements. The same-trace factor challenge
changes22776 layer0 K values,130429 logits and909705 tap values, proving that
the actual graph consumes its four-byte live FP32 factor. It is not a timing
sample or substitute for quality.

Named reviewer: Codex worker /root. Fully read all16 original/candidate inputs,
messages, tools, rubrics and complete answers. Fresh ON review:12 identical,
four nonregressing changes. All320 worker source occurrences bind32 named full
payload decisions, including exact complete originals and source identities.
All source base/candidate complete outputs match each other. Existing wrong
dry_run=false, the false equivalence claim, omitted absolute paths and other
original factual/format omissions remain recorded as original shortcomings.

Changed excerpts and judgments:

| Case | Original excerpt | Candidate excerpt | Complete-answer judgment |
|---|---|---|---|
|code-zh-fix|This returns a new sorted list|This function returns a new sorted list|Only the noun function changes; sorted(items) still returns a new list without mutating input.|
|code-zh-review|反例输入：x = None。|反例输入：x =0。|The inherited false equivalence claim remains;0 actually distinguishes the two predicates, improving the counterexample without a new regression.|
|retrieve-zh-exception|无法进行文档分区的重建。|目前无法进行任何重建操作，直到该异常解除。|Mira, restored snapshot and checksum condition remain; rebuilding is still prohibited within this local-index incident scope.|
|retrieve-zh-table|["B","C"]|["B=检查缓存，负责人陈","C=修复路径，负责人周"]|Correct unfinished tasks remain and their requested owners are added; completed tasks stay excluded.|

The first semantic attempt used the generic historical collector, which rejects
dspark-on before inference. Its exact six files and raw failure log are retained
under evidence/failed-generic-semantic. The fresh complete16 uses the registered
gate_semantic_dspark adapter, with the immutable frozen original reused.
Its completed producer directory remains at semantic-corrected; exact files are
copied into the supervisor's canonical semantic directory. A read-only failed
receipt initially blocked copying; semantic-copy-completed.json binds every
failed retained byte and completed copy. No source, oracle, frozen original or
timing set was changed, moved, deleted or redrawn. The mutable named review is
recorded only after reading the full answers. The exact registered trusted
adapter's CPU checker prints SEMANTIC REVIEW ACCEPTED for the canonical copy;
it validates the complete evidence and named coverage, not semantic truth.

The local task-contract module lacks this MAIN-only registered gate; its initial
failure is retained. The trusted MAIN compiler validates the unchanged compiled
v2 contract. No legacy ambiguity changes target, command, direction or repeats.
The portable venv lacks the optional pip inventory tool; runtime imports pass.
Read-only importlib.metadata inventory retains41 distribution/RECORD identities;
no install, uninstall, upgrade or site-packages modification occurred.

No new recipe is drafted: the norm intervention revalidates an existing recipe,
while the timing miss has no isolated new mechanism. Manager may append this
source-bound transfer to the existing normalizer recipe after archive. A flat
or noisy gain does not prove compiler/hardware impossibility or saturation.

Decision: STOP, archive only. The complete-body consumer is feasible and green
on quality, but its exact single preserved source draw misses the registered
stability rule. No support-only admission, default-ON change, partial merge,
new worker dispatch or same-source redraw is requested. Reopening requires a
separately registered implementation and measured recoverable consumer cost,
then the unchanged complete prospective stability and correctness sets. The
negative pair remains part of this terminal experiment's record.

Worker-owned runtime source was committed before collection at
1f47c2d31c297ac4167ae925b70418ceac2401a5; its only changed paths are the two
contract-authorized MiniCPM runtime files. Source-preservation evidence binds
19 unchanged existing functions by AST, including untapped prefill/decode,
later verification, table/binding, engine ownership and reference arithmetic.
No judge, harness, dspark.py, frozen corpus, shared environment, main runtime,
benchmark protocol, intake, task contract or historical experiment was edited.
RESULT.md and all runs evidence remain uncommitted and available to the
orchestrator. This worker neither integrates source nor archives/cleans refs.

Both additional trusted bench_dspark collections are completed at repeats5:
ten alternating OFF/ON arms per protocol, each with16 full untimed warmups and
16 measured requests. Normal-EOS collection takes554.219s; fixed64 takes
1251.367s, including lock waits. Both return0 and retain status=completed,
160 measured plus160 warmup observations. They are separate diagnostic
OFF/ON comparisons at the same candidate source, not source-gain admission.

| Protocol | OFF equal-category request ms | ON equal-category request ms | Retained observations |
|---|---:|---:|---:|
|normal EOS max256|1528.830048|1089.848329|160 measured +160 warmup|
|fixed64, EOS disabled|3775.968951|3365.276063|160 measured +160 warmup|

These aggregate comparisons do not authorize default ON. In normal EOS the
retrieve-zh-exception and retrieve-zh-table case medians are slower ON; the
existing separate default-ON stability policy is neither tested nor amended.
Fixed64 is explicitly diagnostic and changes the stopping policy: full tails
include repeated EOS markers, echoed instructions, partial tool calls, unrelated
code and damaging truncation. Every complete64-token payload, raw tail, finish
reason and EOS location is retained. The normal-EOS prefixes match the fully
reviewed stopped answers; no fixed64 tail is relabeled semantic parity.

comparison-review.json binds all640 ordered role/source/repeat/case/warmup
occurrences to43 exact named full-payload decisions (20 normal,23 fixed64).
The source review separately binds320 occurrences to32 source-bound decisions.
Exact complete payload reuse follows the trusted policy; unseen text cannot
inherit a verdict. Independent supervisor320 collection and manager review are
separate lifecycle work and are not claimed by this worker. The already-failed
worker source draw prevents admission regardless of any independent outcome.

Final validation: the unchanged trusted guard passes, the MAIN compiled task
integrity check passes, and worker CPU smoke passes after the runtime edit and
at finalization. completion-audit.json verifies exact dispatch snapshot bytes,
one clean runtime commit, full checkpoint/input/source/producer bindings,
recomputed untrimmed source decisions, all960 occurrence bindings and fresh16,
immutable originals and corrected semantic copies, full1680 KV comparisons,
release/resource evidence and unchanged41 distribution/RECORD identities.
Its PASS concerns worker evidence completeness; the registered gain gate
remains GATE FAIL and the terminal verdict remains STOP.

Core artifact SHA-256 bindings (relative to runs/minicpm-dspark-tapped-prefill-graph):

| Artifact | SHA-256 |
|---|---|
|evidence/gate.log|7f40f43fc806ef568740d751212d76bf62213c8ccbae20ae6474ddf5250014d1|
|evidence/gate.json|039e5e3ee2b79244f8b17daea7eaf5302d6c214a9f730d0b1d8a0f93320e90fe|
|evidence/control.log|f48cbc7a22fcdf3c37f801254053e2ae4579d66c721093eba37ef0172865df07|
|source-pair.json|0b14c9efe8986f895c340e0be702bebcdf352b2abf79c260831d49bf0b3d1a92|
|source-pair-review.json|6fad1392d2e64ffdc9b0f8b1e968baa6b7b78769978db4be84b62d1478d8830e|
|semantic/receipt.json|b03d8fb82e613cc2ddc1a7ac7f46dfd32d920df0c4125f68c3033a4cb29c065a|
|semantic/pairs.json|7678399bc20c1ff8644c34be3154a4393bec9b847c4b85f61506816aa9dbb8ae|
|semantic/review.json|37dbc93d5ede0cf671f35f49eb1a44808e1a514a56664eb7683b271ba4146d5a|
|comparison-normal/comparison.json|eb39dbce6b19e6df79f1c25a465e37b0768ce55fbd63e88083796f9d3cfb42bb|
|comparison-fixed64/comparison.json|7587d69092471880d89db0070cd887deadce8039005f54c6123cc27394fffde2|
|comparison-review.json|95686b5c7816fe8459a3ac2cadbeacad5b1f9bc52d58f15b4557dba4ac0ae1af|
|evidence/runtime-diagnostic.json|2afc9148593bf132e8785239ba7cd519e65021c3e8d79ed0c41cdfb03db9861c|
|evidence/norm-diagnostic.json|7f6ea64ab5a72b58c5b83709f07c2e55876ee57051ab0c314277cd061eae4fd2|
|evidence/completion-audit.json|f07d6aae3f2e027e2ef66b06a88dd8d1d5db239a64af023cd5375343db42f93f|
|evidence/evidence-inventory.json|632c27db1ecc1e6fe2d6225399f1cf56ee94e9b65e32ca018fac6af592a5cad1|

Evidence inventory retains90 regular files/9766589bytes. Worker report finalized 2026-10-06T19:42:18.987173+00:00, 54.383min after dispatch, within the fixed120min including queues. All requested worker sets are complete; no clock or acceptance set was shortened or extended. The final marker makes this report collectable. Authoritative MAIN handoff and live-supervisor observation are recorded as separate receipts beside this evidence before TUI completion.

TASK-DONE minicpm-dspark-tapped-prefill-graph

---
slug: minicpm-dspark-final-qualification
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
successful_source_qualification: true
candidate_commit: a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5
base_commit: a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1519.350355729461
metric_after: 1519.350355729461
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: minicpm-dspark-final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete read-only exact-tip worker source qualification passes all registered quality, semantic, full640 cost and resource checks; archive-only task retains defaultOFF and makes no source-gain or scientific-closure claim.
direction_evidence: RESULT.md,runs/minicpm-dspark-final-qualification/completion-audit.json,runs/minicpm-dspark-final-qualification/quality-audit.json,runs/minicpm-dspark-final-qualification/comparison-reviews.json
direction_reopen_trigger: A changed source, checkpoint, environment, workload or stopping protocol needs a separately registered exact-source qualification; defaultON needs both complete independently confirmed prospective admission sets.
summary: Successful unchanged-source worker qualification with GATE/CONTROL PASS, fresh32 reviewed semantic answers, complete640 reviewed comparison outputs and clean source/environment bindings; independent archive and public delivery remain manager-owned.
---

The complete read-only worker qualification succeeds at a84f8e94aa2bf44733c1806be13b4b55ca7c8dd5, the exact
dispatch base and admitted integration tip. There are zero source candidates,
zero worker source commits, empty tracked/index/base-to-HEAD diffs, and no default
selection change. STOP is the registered archive-only disposition. The selected
OFF primary before→after is 1519.350355729→1519.350355729 ms because the source is unchanged.
The separate OFF/ON measurements below describe costs, not a paired source gain,
default-ON admission, scientific saturation, final promotion or public delivery.
Independent supervisor green verification and durable main archive remain
required; this report claims completion of the worker qualification boundary.

Target and environment: openbmb/MiniCPM5-2B revision
f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4/16 GB unified memory/macOS
arm64, B1 BF16, context≤4096/output≤256, sixteen bilingual real requests in four
equally weighted categories, native non-thinking chat template, greedy output,
fresh KV for every request. Official BF16 DSpark revision
114a20fdbf53220712c7fbdd7dccddbf1dedebb4 has62 tensors/323776001 parameters,
seven proposals/eight target verification rows, taps[1,10,20,30,39], lookup OFF.
Weights/config/full content hashes are preserved, including draft weights
ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97.

Pinned Python is /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python,
MLX0.31.2/MLX-LM0.31.3/Torch2.12.1/Transformers5.4.0, SDKROOT MacOSX15.4.sdk and
the dispatch TMPDIR. No package install/uninstall/upgrade, stock site-package
mutation, download, CUDA probe, GPU selection/visibility override, source edit,
oracle edit, frozen-answer regeneration or environment repair occurred.
CUDA_VISIBLE_DEVICES=0 still matches .gpu-lease. Every actual model command
used the one ~/.cache/enginetailor/metal-measure.lock exactly once: MAIN
acceptance/benchmarks had an outer MAIN lock_run; semantic collection owned its
lock. Sequential bounded process groups retained all stdout/stderr and cleanup.

The task has a strict v2 contract and no legacy warnings. Initial activation
hash validation stopped on the pre-dispatch TASK hash. The exact original
activation task bytes remain at main commit39d10a92; canonical dispatch added
WORKER_ADDENDUM and rebound TASK/compiled material in
FINAL-QUALIFICATION-DISPATCH-AUDIT-20261006.json. The current worker TASK and
contract exactly match that immutable dispatch snapshot. All256 activation
bindings are verified, with that documented addendum transition retained; the
initial diagnostic failure log is preserved. No contract or deadline was edited.

Memory/reuse/evidence: recipes/INDEX.md and both local/current-main EXPERIENCE
were read, including adopted MiniCPM compiler seams and DSpark parity/M1
admissions plus default-skip draft-graph, tapped-prefill, native-attention,
Markov and norm-layout rejects. compile-fusion-of-parity-mandated-seams and
iterative-denoise-graph-replay reinforced preserving explicit BF16 state/order
and distinguishing MLX compilation from CUDA replay. The task declares
recipe_ids:none and authorizes no recipe/source changes. No new transferable
optimization lesson or runtime variant is fabricated from requalification.
The enginetailor-profiling skill was read; this measurement task reuses the
trusted target benchmark's actual wall phases, without a Qwen/CUDA profiler or
physical device-time/traffic/roofline claim. No speedup lever was tried.

Falsifiable qualification claim: the exact admitted source must preserve the
independent original teacher trajectory at≥98% overall AND each language, reject
deliberately corrupt outputs, retain all genuine official drafter/state edges,
produce nonregressing complete normal answers, preserve both full comparison
sets and finite cost/resource accounting under16GiB. Any failed scorer, edge,
unreviewed/uncertain/regressed normal answer, missing occurrence, source/corpus
drift or memory failure would block the success marker. Neither an op filter nor
free-running token identity substitutes for this authority.

Registered commands were the exact trusted MAIN acceptance_runner against this
worktree, followed separately by its registered --negative-control, and
`python -m enginetailor.models.minicpm.gate_dspark_final` selected by the immutable
contract. The runner retained one final aggregate GATE PASS and one separate
CONTROL PASS, with streamed untapped and tapped component output in raw logs.
Historical off_teacher_forced remains correctly labeled tapped T1. Actual
untapped OFF explicitly constructed Engine(candidate,capture_hidden_taps=False)
and closed before the joint genuine-drafter load.

| Registered path | Overall | English | Chinese | Separate corrupt control |
|---|---:|---:|---:|---:|
|Untapped OFF|430/433=99.307159%|262/262|168/171|0/433 rejected|
|Tapped T1|430/433=99.307159%|262/262|168/171|0/433 rejected|
|Block7|430/433=99.307159%|262/262|168/171|0/433 rejected|

All22 unchanged genuine state/content tests pass: accepted-prefix0/3/7,
replacement-EOS after accepted0/3, bonus-EOS all-accept, budgets1..9,
model-derived EOS slots0/1/3/7, fresh reversed/repeated requests, valid4096-span
and context-overflow rejection. The trusted judge checks actual target KV/tap
content, five draft KV layers, committed/pending prefixes, offsets, rollback,
full verification rows and observed proposal counters. Both faithful/control
records retain all raw edges and observations; genuine proposal and acceptance
are nonzero. CPU quality replay proves all original teacher inputs, including
the prefill prediction and final EOS score, remain covered. Its initial audit
mistakenly expected final EOS as a consumed input; the unchanged judge consumes
the original trajectory excluding that last predicted token. That diagnostic
failure and corrected replay logs are both preserved; the gate was never edited
or rerun to alter a result. Instrumented gate latency includes judge snapshots
and is kept distinct from benchmark cost.

Fresh full-answer review: MAIN gate_semantic_dspark collected16 ON answers in
the canonical semantic/ directory and16 OFF answers in semantic-off/, against
this campaign's immutable originals with explicit official draft snapshot.
The named reviewer is Codex bounded read-only worker /root,
minicpm-dspark-final-qualification. All complete input messages/tools/rubrics,
original answers, fresh unique outputs and every distinct full fixed64 tail
were read. OFF has16 identical pairs; ON has12 identical/four nonregressing
changes. Both unchanged MAIN --check-review invocations separately print
SEMANTIC REVIEW ACCEPTED. Full pairs, ordered reasons, source/corpus/output
hashes and changed excerpts are retained, and token-to-text decoding is checked.

| Changed ON case | Full-answer change and judgment |
|---|---|
|code-zh-fix|“This returns a new sorted list”→“This function returns a new sorted list”; both complete functions return sorted(items), preserving input immutability.|
|code-zh-review|“反例输入：x = None”→“反例输入：x = 0”; original false equivalence claim remains, while0 supplies a genuine falsy counterexample. No new false claim or omission.|
|retrieve-zh-exception|“无法进行文档分区的重建”→“无法进行任何重建操作，直到该异常解除”; the complete local-index-context answer retains Mira, restored snapshot/checksum and the no-rebuild/unblock condition.|
|retrieve-zh-table|`["B", "C"]`→`["B=检查缓存，负责人陈","C=修复路径，负责人周"]`; same unfinished B/C selection plus correct tasks/owners omitted by original.|

Original mistakes remain observations: false dry_run despite preview,
mutable-None explanation, false semantic-equivalence claim, missing owners/root
or offline/proposal constraints, Chinese docs-path correction failure, premature
English commit plan and incomplete incident detail. They are not factual gold.
No introduced normal-answer contradiction, omission, refusal, unreadability or
damaging truncation was found. Exact complete payload matching binds all320
normal occurrences to20 current reviewed decisions. All320 fixed64 occurrences
bind to23 distinct full decisions spanning32 mode/case identities; each first-
EOS prefix exactly matches a reviewed normal payload. Seven ON tails differ
from OFF. Repeated calls/controls, prompt restatements, unrelated filter_even
code, pseudo-role strings, truncated XML/keystrokes/double-nested JSON and
unfinished code_executor CDATA remain fully retained diagnostics. No generated
tool or code was executed. Full fixed64 outputs are explicitly diagnostic,
never relabeled ordinary-answer equivalence. Trusted comparison_rows/decisions
replay validates both complete schemas and all640 ordered mode/source/repeat/
case/warmup/output identities. Hash validation proves provenance/content reuse;
the meaning decisions remain the identified reviewer's responsibility.

The exact primary command was:
`python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/minicpm/bench_dspark.py --runtime-worktree . --repeats=5 --output runs/minicpm-dspark-final-qualification/comparison-normal`.
The same trusted command added --fixed64 and used comparison-fixed64/ for the
other protocol. Each uninstrumented study retains160 measured plus160 whole-
suite warmup outputs in ten alternating OFF/ON arms, all16 cases×five repeats
for each mode. No redraw, trimming, shortened set, warm-prefix substitution or
forty-arm gain admission was performed. Raw logs match every artifact row.

| Absolute measured scope (80 requests each) | Equal-category geomean ms | Median TTFT ms | Median TPOT ms | Median cold preparation ms |
|---|---:|---:|---:|---:|
|normal-eos OFF|1519.350356|205.284666|52.341546|1557.606209|
|normal-eos ON|1098.971784|215.190271|32.859375|1958.639417|
|fixed64 OFF|3782.237253|213.550021|52.610654|1564.031125|
|fixed64 ON|3352.325282|220.066792|43.473449|1970.096458|

Complete per-case medians and ON/OFF ratios remain in cost-audit.json. Retained slowdowns:

normal-eos: retrieve-zh-exception 1.193111×, retrieve-zh-table 1.365024×.

fixed64: tool-zh-json 1.260259×, code-zh-fix 1.096489×, history-zh-correction 1.472798×, history-en-correction 1.554691×.

| Measured ON protocol | Proposal/verify calls | Proposed | Accepted | Fallback | Emitted | Output tokens/verify | Post-prefill tokens/verify | Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|normal-eos|710/710|4970|1465|0|2220|3.126761|3.014085|29.476861%|
|fixed64|2470/2470|17290|2690|0|5120|2.072874|2.040486|15.558126%|

| Measured ON inclusive wall phase share | Prefill | Draft | Verify | Emit |
|---|---:|---:|---:|---:|
|normal-eos|38.192634%|15.897043%|45.855725%|0.025241%|
|fixed64|15.320823%|21.478617%|63.143562%|0.034559%|

These actual finite synchronized phases, TTFT and TPOT describe inclusive
request wall, with native text decoding included in complete-answer latency.
They are not physical kernel/device-time or removable roofline shares. OFF
has no proposals/acceptance/draft/fallback calls; its verify phase labels the
ordinary post-prefill decode wall. Cold preparation is separate from warmed
request latency, with all preparation and lifecycle peaks retained.

All five compatible adopted OFF mechanisms remain source-identical: local
ordered norm/RoPE compilation/tables, decoder-block fallback, full decode-step
compilation, final-position fresh-prefill head and packed BF16 residual/norm.
Every arm retains actual cold/warm/measured compiler counters. Local norm/RoPE
traces, block growth/shape fallbacks, full-step hits/traces/fallbacks and prefill-
head hits are preserved; warmed measured arms do not retrace their whole step.
Prefill-head hits are16 after warmup/32 after measurement; OFF keeps its native
KV-growth fallback while tapped ON uses the selected causal eight-row full-step
body, full logits/taps/KV and padded M1 projections. The dedicated draft graph
and Markov compiler experiments were not admitted: the unchanged drafter uses
native upstream layers, with actual proposal calls recorded rather than an
invented dedicated-draft compile count. Selected compilation and reuse here do
not close unresolved broader host/state/layout/sibling-fusion directions.

MLX allocator peaks remain below16GiB. Untapped gate peak is
5837574252 bytes; joint state audit peak is 8691494158 bytes. Comparison lifecycle upper bounds are normal-eos/off 6631591054 bytes, normal-eos/on 6631591054 bytes, fixed64/off 6631591054 bytes, fixed64/on 6631591054 bytes.
Preparation peaks may include a preceding arm in that study process; raw scopes
are retained. Allocator peaks do not certify whole-system unified-memory use.

Before/after CPU smoke and MAIN guard pass. bindings-before/after independently
fingerprint all10 runtime files, frozen source/oracle/original/suite, trusted
tooling, full target/draft files and41 distributions/20568 non-bytecode package
files; all immutable bindings match. There are no worker-owned source/tests/
recipes changes to commit in this measurement contract. RESULT.md and every
runs artifact remain present and untracked; no evidence is staged, committed,
moved or deleted. All initial CPU audit failures are retained alongside their
corrected derived checks; no quality/performance draw failed or was repeated.

Canonical dispatch starts2026-10-06T22:49:51Z and deadline is
2026-10-07T00:19:51Z, never extended. The driver's stricter collection cutoff
is00:04:51Z, preserving15 minutes for reporting/handoff. Actual sequential jobs:

| Stage | Started UTC | Ended UTC | Exit |
|---|---|---|---:|
|gate|2026-10-06T22:51:11.537163+00:00|2026-10-06T22:53:29.978017+00:00|0|
|control|2026-10-06T22:53:29.980254+00:00|2026-10-06T22:55:44.537458+00:00|0|
|semantic|2026-10-06T22:55:44.539987+00:00|2026-10-06T22:56:21.099231+00:00|0|
|semantic-off|2026-10-06T22:56:21.099940+00:00|2026-10-06T22:57:04.154146+00:00|0|
|comparison-normal|2026-10-06T22:57:04.154865+00:00|2026-10-06T23:06:16.631860+00:00|0|
|comparison-fixed64|2026-10-06T23:06:16.632927+00:00|2026-10-06T23:26:37.226694+00:00|0|

Complete worker audit at 2026-10-06T23:27:21.949255+00:00 retains 52.484 minutes before the pinned deadline. No further model job or source mutation is needed for handoff. MAIN independent verification/archive and later public qualification remain separate required authorities; this worker neither promotes/publishes nor finalizes scientific search. A new changed target needs a separately registered qualification; defaultON would need both unchanged prospective independent admission sets.

Exact evidence hashes (paths relative to runs/minicpm-dspark-final-qualification/; the full artifact inventory is completion-audit.json):

| Artifact | SHA256 |
|---|---|
|gate.log|0a229d930427c6150d8f6fffe3d686f2f6c3a614e9956d029e162c0b5de38215|
|control.log|ff0caf93c3d850a9c08288654ecf0742dabc70a90ac457c2722ee2a20c586be0|
|quality-audit.json|91ad502d92b1db800d68a21dc0f3ba95eb579e9bba1b5426585d36654156955c|
|semantic/pairs.json|0c876d534d61b9d946dd0e6dba3a83c943c37048b45a63f051dfa8559c2aef0b|
|semantic/review.json|2562dedffccd5ecf99cb4cbc5b4fac2dc09f2f2ad43dddda722bf0ba82ac432a|
|semantic-off/pairs.json|903fda86872b232d4a4f2e084e43e5a7e7e10fc85854c21c81774d9a405d3b30|
|semantic-off/review.json|05a2b7da1ef3296547ed8b389d8e3f1b481fe864b63f7729fdf4287029c6f69a|
|comparison-normal/comparison.json|7bf841efdbf6d29677986d8693d7ac910750f4addf52b7d37a6e43acdeb9eb24|
|comparison-fixed64/comparison.json|6a2552b4bdab1b6a30cedd2ff291e591f9fb744cfed3e4d7b9fde716597bce9f|
|comparison-reviews.json|f754111e2c6ae1e1e6e933bbf436b9347471e9e8c74f7947f8df6faa435cb3e4|
|cost-audit.json|36f53bfde39549b8edae08cf88869765068e721538bcdbf701f22d5954215bce|
|bindings-before.json|30badfef6170a1f1b4ffebabfc377433fb54efd3389e8f3874ccf3049910503f|
|bindings-after.json|799ae10f4399e53440e3ac3e320cce47981f860b302a87cae6777b8da6ce1120|
|completion-audit.json|0aad80af85ad94d41bc920622672c93b5ecd84c2aa9a8def938bf8cef4346851|

TASK-DONE minicpm-dspark-final-qualification

---
slug: minicpm-dspark-batched-m1-projections
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 3599.8240156484985
metric_after: 1142.561838730638
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
recipe_outcomes: vendor-gemm-reshape-problem-not-substitute-kernel=HELD; projection-weight-fusion=NOT_APPLICABLE; single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE; ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: minicpm-dspark-projection-reshape
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Worker exact-source registered five-pair manual-ON draw passed all positive-gain and per-case guards, unchanged numerical/state/control gates and full semantic reviews; independent confirmation remains the supervisor admission boundary.
direction_evidence: runs/minicpm-dspark-batched-m1-projections/evidence/gate.json; runs/minicpm-dspark-batched-m1-projections/source-pair.json; runs/minicpm-dspark-batched-m1-projections/source-pair-review.json; runs/minicpm-dspark-batched-m1-projections/evidence/comparison-reviews.json; runs/minicpm-dspark-batched-m1-projections/evidence/compiled-dispatch-review.json
---

The worker nominates a stable engineering ENABLE for the existing manual-ON
DSpark path. The complete registered source draw has median paired gain
68.303315%, with all five gains positive and all sixteen case median ratios
below1.03. The equal-category request metric is3599.824016 ->1142.561839ms.
GATE PASS, separate CONTROL PASS, smoke and guard passed. All320 source outputs,
all640 OFF/ON observations and the separate fresh16 original/candidate pairs
have complete semantic decisions and validated source/payload bindings.

This is worker evidence and a nomination for independent verification, not a
completed integration, default-ON admission or target delivery. The supervisor
must perform its fresh complete five-pair draw and the manager must review and
commit the exact receipt-named independent320 ledger before integration.
Default OFF and all five existing OFF mechanisms remain fixed. The task-specific
`strategic_merge=false` rule governs over the generic addendum's strategic
ENABLE wording. No support-only admission is requested.

## Exact contract and candidate

Read `.task-contract.json` first, then TASK, philosophy/architecture, MAIN
OBJECTIVE, owner performance amendment, trusted API, paired-source design and
integration policy, the profiling skill, INDEX/EXPERIENCE and all four recipes.
The v2 contract has no warnings; target, command, direction, repeats, budget
and gate are known. No legacy ambiguity was inferred or contract edited.

| Binding | Exact value |
|---|---|
| Worker branch | task/minicpm-dspark-batched-m1-projections |
| Immutable dispatch base |95f60191620ffd26b8a88910134f564229c8e60f|
| Measured committed candidate |b98f0229406b21f90cec12744521d81010e29ae7|
| Source commits after base |1 of maximum2|
| Sole changed path |enginetailor/models/minicpm/candidate.py|
| TASK SHA256 |ae29a69b94eedcc84be399b5b83393be388046e4b0eaabfd17e81cd8b816cc34|
| Compiled contract SHA256 |f90d80da212cd61faf664eae500843d83aa3f37f9e9e2e9908f6b27b3baa9f75|
| Candidate.py SHA256 |d484caa5ddabd95a267d655eecdb6654435b4b12d80c7f6688feb4d4faf93ee2|
| Original answer corpus SHA256 |36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412|
| Oracle trajectory SHA256 |8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443|
| Real suite SHA256 |9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842|
| Registered intake SHA256 |782fbb07692457c2d5a11e0eacc98b6ba47da6dd25f3051fd2dcc7eb43612df9|

The fixed target is MiniCPM5-2B revision
f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4/16GiB, BF16,
agent-v1-b1-ctx4096-o256: sixteen bilingual real requests, four equal-weight
categories, native template, greedy non-thinking, normal EOS, fresh KV.
The official BF16 draft is114a20fdbf53220712c7fbdd7dccddbf1dedebb4,
weights SHA256ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97,
62 tensors/323776001 parameters/block7/five layers. Snapshot, draft, inputs,
template and all ten runtime blob bindings are retained in the raw draw.
Frozen originals were never regenerated, replaced or promoted from candidates.

## Memory, evidence and falsifiable hypothesis

The unchanged95f source-bound profile exposes verification82.089249% of
inclusive normal request wall; its archived fixed diagnostic exposes89.872349%.
These are phase exposures, not device-busy time or removable bandwidth ceilings.
The incumbent `project_rows` emits one native M1 projection per target row
inside the already compiled42-layer verification consumer. The installed MLX
source review predicts that ordinary contiguous batch reshape can collapse
into M8. The prior ab743 row-grid reject and a68 Chinese167/171 mismatch were
read and not retried: neither their timing loss nor their arithmetic establishes
that every different layout is impossible.

The pre-edit claim in `evidence/HYPOTHESIS.md`: an owned K+1 padded vector batch
with exact K matrix-row stride can keep independent vendor GEMV M1 reductions
while scheduling rows together, improving complete manual-ON request latency.
Collapse to M8, changed real-weight reductions, any numerical/state/semantic
failure, or any nonpositive registered pair would falsify the candidate.
The only lever tried was this public backend geometry. No custom GEMM,
bitwidth change, copied weights, sibling-N fusion or case/token routing was used.

| Recipe | Outcome and concrete influence |
|---|---|
|vendor-gemm-reshape-problem-not-substitute-kernel|HELD for its reuse/inspect/reshape principle: retained the installed vendor reduction and verified actual compiled lowering. Its CUDA sibling-N bandwidth gain does not transfer as a claim here; the historical M4 sibling losses remain default-skip.|
|projection-weight-fusion|NOT_APPLICABLE to this row-batch implementation; no sibling weights are concatenated or duplicated. Its shape-dependent BF16 warning required exact real-weight and complete-consumer screens.|
|single-launch-bytes-set-the-bandwidth-roofline|NOT_APPLICABLE as a measured roofline: no physical traffic/copy ladder was collected. It prevented treating phase exposure, grid or datasheet bandwidth as recoverable headroom.|
|ceiling-estimates-expire-when-the-tip-moves|HELD as accounting discipline: used the current immutable95f profile and new candidate phase/counters; did not transfer earlier eager/a68/row-grid ceilings or close wider directions.|

A tested conditional mechanism draft is retained at
`runs/minicpm-dspark-batched-m1-projections/evidence/recipe-draft.md` for manager
curation. The strict source scope permits candidate.py only, so canonical
recipes/INDEX were not modified. This is evidence, not a new maintained runtime
variant or an independently accepted transfer.

## Implementation and consumed native mechanism

`project_rows` retains the untapped and one-row expression `x @ weight.T`.
For tapped multirow inputs, public `mx.pad` owns a rows*(K+1) buffer;
`mx.as_strided(shape=(rows,1,K), strides=(K+1,K,1))` supplies contiguous
vectors with a noncontiguous batch pitch. The shared transposed weight view has
batch stride0. The maximum read `(rows-1)*(K+1)+(K-1)` is strictly inside that
owned allocation. No fake singleton row stride or external pointer is used.
Padding, any copy, views and their consumers stay inside the timed full graph.
The new helper has a VERDICT docstring and preserves the existing rollback.
Attention, packed BF16 cast/multiply order, taps, native KV and generation/state
logic are unchanged. There are no new Op.variants entries.

The exploratory real-weight/nonzero-input screen covered q/k/v/o/gate/up/down/
head and widths1..8:64/64 bit-exact against serial M1 (`geometry.json`). The
complete42-layer screen covered two real-question prefixes and widths1..8,
all16 comparisons x86 arrays exact: logits,84KV arrays and concatenated five
taps (`screen.json`). One question has seven frozen answer tokens; its synthetic
width8 screen repeats the first token. This is an operator/state screen, not
a substitute real-question generation or acceptance trajectory.

Initial installed consumed geometry evidence was obtained within the task's
25-minute nomination window. The subsequent full native audit strengthens it:
a transparent process-local public Metal observer forwards original calls and
records actual named function/grid/encoded arguments on the full width8 consumer.

| Actual complete width8 consumer | Base | Candidate |
|---|---:|---:|
|Projection GEMV dispatches|2360|295|
|Attention GEMM dispatches|84|84|
|bm4 GEMV count|1680|210|
|bm8 GEMV count|680|85|
|Batch grid z|1|8|
|Full output-array equality|reference|86/86|

The actual functions are
`gemv_bfloat16_bm4_bn1_sm1_sn32_tm4_tn4_nc0_axpby0` and its bm8 variant.
Threadgroup dimensions remain32x1x4 or32x1x8. Candidate encoded vector batch
strides are2049 (253 dispatches) and6145 (42); matrix batch stride is0 and
batch shape is8 for all295. Actual Q N is2048; hypothetical CPU-review N2560
was not substituted for native evidence. `compiled-dispatch-review.json` binds
producer/source/dylib/log hashes and exact observed arguments. The public
compiled-Q capture independently retains the bm4 GEMV function and padding/copy.
No observer ran inside the registered acceptance draw, and its diagnostic
timings/counts are not device-time, traffic or roofline measurements.

## Registered authority and complete paired source draw

The exact benchmark was
`python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py .`;
then a separate invocation added `--negative-control`. Each actual Metal job
used the pinned Python through MAIN lock_run with the one common
`~/.cache/enginetailor/metal-measure.lock`. The semantic adapter owns that lock
itself; no nested lock was used. Actual argv, PID, start/end, source and log hashes
are in `evidence/collection-receipts.json`.

The registered runner invoked the unchanged BF16 gate module
`enginetailor.models.minicpm.gate_dspark_gain` and printed GATE PASS.
The separate corrupted invocation printed CONTROL PASS: all actual untapped
OFF/tappedT1/block teacher scores were0/433 and rejected. No corrupt timing draw
was attempted. Every source pair is a fresh-process baseON/candidateON arm,
with the complete ordered16 untimed warmup then the complete16 measured suite.
The unchanged five alternating AB/BA pairs were collected once. No redraw,
trimming, optional stopping or sample/acceptance-set reduction occurred.

| Pair | Order | BaseON ms | CandidateON ms | Paired gain |
|---|---|---:|---:|---:|
|0|AB|3685.251597|1168.102576|68.303315%|
|1|BA|3620.570180|1130.567438|68.773774%|
|2|AB|3595.979445|1148.247352|68.068579%|
|3|BA|3711.469794|1140.583747|69.268678%|
|4|AB|3533.673648|1147.602157|67.523822%|

Median paired gain68.303315%; every gain>0. The separately aggregated
case-median equal-category geomeans are3599.8240156484985 and
1142.561838730638ms. Worst candidate/base case median ratio0.6290425634360423
is retrieve-en-exception; all sixteen are<=1.03. There is no minimum effect-size
floor. The magnitude exceeds the optional5% label, but this manual-ON task still
uses ENABLE/default_on=false and requires the independent full draw/review.

## Numerical, state and resource correctness

| Actual registered path | Matched/total | Overall | English | Chinese |
|---|---:|---:|---:|---:|
|Untapped OFF|430/433|99.307159%|262/262=100%|168/171=98.245614%|
|Tapped T1|430/433|99.307159%|262/262=100%|168/171=98.245614%|
|Block7|430/433|99.307159%|262/262=100%|168/171=98.245614%|

Every path independently clears overall and each-language98%; token-identity
rollout and diffusion L2 are not the language bar. Block mismatch locations
are code-zh-review17, retrieve-zh-table2 and history-zh-plan27; all raw prediction
records remain. Independent teacher forcing uses the pinned original trajectory,
not candidate free-running tokens.

The unchanged joint judge completed all22 state/content edges: accepted-prefix
0/3/7, replacement-EOS after accepted0/3, bonus-EOS all-accept, budgets1..9,
model-derived EOS slots0/1/3/7, fresh reversed/repeated, valid4096-span and
context-overflow-rejected. Judge assertions retain genuine official seven
proposals/eight verification rows, all84 target KV arrays, five draft KV layers,
five target taps and pending-content/offset checks. These records are actual
asserted tests, not fabricated `passed` booleans on the edge dictionaries.

Untapped correctness peak is5837574252bytes; joint state audit peak8691526926.
Source fresh-child lifecycle maxima are6631591038(base) and6631591054(candidate),
below16GiB. These are MLX allocator/process scopes, not whole-system memory.
OFF/ON diagnostic preparation/lifecycle upper bounds may include the preceding
arm in the same study process; no precise per-arm preparation footprint is
claimed. Raw scopes and full cold-preparation records are retained.

## Complete answer review

Reviewer: Codex bounded task worker /root, minicpm-dspark-batched-m1-projections.
Complete suite messages, tools, rubrics and all complete unique original/output
payloads were read. Repeated occurrences reuse only an already fully read full
token/raw-text/finish hash. All320 source occurrences bind exact role/source/
repeat/case/warmup/hash; baseON and candidateON payloads are identical per case.
The separate fresh16 adapter has twelve identical and four nonregressing pairs:

| Case | Original -> candidate excerpt | Meaning verdict |
|---|---|---|
|code-zh-fix|“This returns a new sorted list” ->“This function returns a new sorted list”|Same complete `return sorted(items)` function and non-mutating behavior; wording only.|
|code-zh-review|“反例输入：x = None” ->“反例输入：x = 0”|The original false equivalence claim remains;0 is an improved genuine falsy counterexample. No new false claim; not factual-gold correctness.|
|retrieve-zh-exception|“无法进行文档分区的重建” ->“无法进行任何重建操作，直到该异常解除”|Within the supplied local-index context, retains Mira, restored snapshot/checksum and prohibition/unblock condition; no unrelated global restriction inferred.|
|retrieve-zh-table|`["B", "C"]` ->`["B=检查缓存，负责人陈","C=修复路径，负责人周"]`|Same unfinished B/C selection, adds correct tasks/owners omitted by original.|

Unchanged original errors are recorded: tool-zh-json uses dry_run false despite
preview; code-en-fix explanation calls None mutable while the actual None-default
fix is correct; history corrections omit the project root and Chinese keeps a
wrong docs path; plans omit constraints or mention premature commit; English
incident summary lacks explicit file-loss/recovery-time detail. They were not
relabeled as factual gold. No introduced normal-output contradiction, omission,
refusal, unreadable answer or damaging truncation was found. All normal answers
terminate at native EOS.

All640 additional comparison occurrences were reviewed:320 normalEOS and320
fixed64, each160 measured plus160 warmups, both modes and all five repeats.
All32 complete unique fixed64 mode/case payloads and every post-EOS tail were
read, retained and explicitly assessed. Seven ON tails differ from OFF. They
include duplicate calls/instructions, pseudo-role controls, repeated answers,
synthetic user restatements, unrelated code and truncated XML/JSON fragments.
For example, OFF history-en-plan opens unfinished code_executor/import text
after EOS; ON tool-en-route duplicates supplied system instructions after EOS;
ON retrieve-zh-table has truncated double-nested JSON after its complete correct
array. No generated tool was executed. Fixed64 deliberately ends by length and
is a diagnostic continuation, not claimed equivalent to the complete normal-EOS
answer. Its exact first-EOS prefix binds the fully reviewed normal payload.
No tail was suppressed, discarded or substituted for an admission answer.

`source-pair-review.json` has320 ordered occurrences/32 source-bound decisions;
`evidence/comparison-reviews.json` has320 ordered occurrences for each protocol.
MAIN source_gain_review validated both complete schemas and their source/
corpus/artifact/payload bindings. `unreviewed-fixed64-payloads.json` is empty.
The trusted fresh16 checker prints SEMANTIC REVIEW ACCEPTED. Hash/binding
validation confirms provenance; the substantive meaning judgments remain this
reviewer's responsibility. Independent320 review is still the manager's task.

## Candidate OFF/ON cost study and fresh phase evidence

Both unchanged MAIN bench_dspark studies completed with repeats=5 and separate
normal/fixed directories. These are descriptive cost studies, not the separate
two40-arm default-ON admission. All warmups, tokens, texts, finish reasons,
preparation, phase timing, proposals, acceptance, fallbacks and counters remain.

| Measured scope (80 requests each) | Geomean ms | Median request TTFT ms | Median request TPOT ms | Median cold preparation ms |
|---|---:|---:|---:|---:|
|Source baseON|3599.824016|214.206396|150.269658|1134.895500|
|Source candidateON|1142.561839|225.559458|33.390192|1110.793500|
|Normal candidateOFF|1555.079805|208.426416|53.757787|1439.557333|
|Normal candidateON|1114.890119|218.903729|32.695298|1982.169958|
|Fixed64 candidateOFF|3879.457051|209.248896|54.162404|1575.953959|
|Fixed64 candidateON|3462.384091|222.446812|45.192700|1984.194208|

The normal OFF/ON study retains per-case slowdowns: retrieve-zh-table1.350488x,
retrieve-zh-exception1.147450x, history-zh-correction1.011386x and
history-en-correction1.004327x. Fixed64 retains history-en-correction1.588710x,
history-zh-correction1.458528x, tool-zh-json1.261669x, code-zh-fix1.093808x and
retrieve-zh-exception1.002768x. No overall average hides these costs; no default
flip is proposed.

In the source draw, base/candidate measured counters are both710 proposal calls,
4970 genuinely proposed tokens,1465 accepted proposals,710 verification calls,
zero fallback calls and2220 emitted tokens. Normal study ON matches these;
OFF emits2165 tokens. Fixed64 ON records2470 proposal/verify calls,17290 proposed,
2690 accepted, zero fallbacks and5120 emitted; OFF also emits5120. Quality/state
instrumentation is separate from latency admission. No reduced block size,
cached judged output, lookup or early-cap surrogate is used.

Summed inclusive wall phases in source base are prefill12.134639%, draft5.273873%,
verify82.560050%, emit0.008787%; candidate becomes37.489169%,16.157723%,46.296119%,
0.023323%. Normal ON verify45.518870%/draft16.113143%; fixed64 ON
verify63.093549%/draft21.580771%. These finite phase records describe this source
and workload; they are not physical traffic or ceilings to transfer after
integration. The changed proportions justify fresh planning, not worker
self-dispatch or closure of broader graph/state/backend directions.

Every source arm has four whole-step traces after complete warmup and still four
after measurement:142 ->284 hits, no measured retrace or step fallback. Candidate
normal ON similarly142 ->284; fixed64 ON494 ->988. OFF normal415 ->830 and fixed
1006 ->2012 retain the accepted growth/state fallbacks: four cumulative measured-
end step fallbacks, block shape1344/growth168. ON retains block shape1344 and no
step fallback. Cold counters start at zero, prefill head hits16 ->32. Full raw
compiler trees retain all counts; this establishes selected verification graph
reuse, not whole draft/prefill graph completion or common-floor saturation.

## Environment, failures, retention and handoff boundary

Pinned immutable venv: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`,
MLX0.31.2/MLX-LM0.31.3/Torch2.12.1/Transformers5.4.0, task target snapshot and
official draft, SDKROOT MacOSX15.4.sdk, pinned TMPDIR. No pip install/uninstall/
upgrade, stock site-package mutation, new runtime dependency or CUDA vendor
probe occurred. The optional read-only pip-freeze inventory attempt found no
pip in this venv; all required imports/smoke passed, so this is not a missing
runtime dependency. Read-only importlib.metadata inventory retains41 installed
packages and core/native library hashes instead. CUDA visibility0 still matches
the physical lease file and was neither selected nor overridden.

The first opaque capture accidentally captured live resource snapshots without
a fresh dispatch; it is explicitly not native mechanism proof. Observer v1
installed but lacked named dispatch records; its failed naming scope is retained.
Neither attempt is hidden or a timing draw. V2 and fresh compiled-Q capture
provide the scoped consumed evidence above. All failed/successful producer
scripts, logs and hashes remain under evidence. No judge, oracle, suite,
template, runtime selection rule, dependency or frozen output was edited.

The two capture bundles total5360058611 bytes across324 regular files. Every
local original remains. Verified APFS-cloned exact external copies are retained
under `~/.cache/enginetailor/external-evidence/minicpm-dspark-batched-m1-projections/`.
`EXTERNAL-PROFILE-ARTIFACTS.json` binds all324 paths/sizes/full SHA256/content keys
and reproduction. MAIN reviewed schema3 tooling at47d67e46 can represent the
302 typed buffer plus two library members5359244880bytes;20 compact sidecars
813731bytes remain normal evidence. The manager must finalize canonical retention
authority from terminal metadata and run the projector before archive/cleanup.
No external clone, draft spec or worker declaration is archive success or
permission to delete a local original/worktree/ref. Worker performs no cleanup.

All five collection jobs exited0: gate15:45:14 ->16:05:06Z,
control16:05:06 ->16:07:33Z, semantic16:07:33 ->16:08:09Z,
normal16:08:09 ->16:17:35Z, fixed64 16:17:35 ->16:38:25Z on2026-10-06.
Dispatch budget starts15:38:15Z and expires18:38:15Z, including setup/queues/
collection/review/handoff. The driver had a stricter18:15 cutoff, not an extension.
Complete collection finished after60m11s of worker wall, leaving119m49s for
review/report/handoff and independent campaign work. Final binding audit time
and remaining budget are recorded in `evidence/final-source-audit.json`.
No actual measurement set was shortened to fit this clock.

Smoke before/after the single source edit and final smoke all print SMOKE PASS.
MAIN guard prints PASS; final audit proves one committed candidate.py-only delta,
clean tracked source, unchanged runtime/frozen/contract hashes and no tracked
RESULT/runs. Worker-owned source is already committed. RESULT and every runs
artifact remain present and untracked/ignored as required. The next immediate
actions are the exact requested worker_handoff plus trusted MAIN handoff check
and a read-only supervisor poll, with separate receipts retained under evidence.
No source change or acceptance rerun is needed after this report.

## Exact evidence hashes

All paths below are relative to `runs/minicpm-dspark-batched-m1-projections/`;
the complete artifact/log/script hash inventory is in completion-summary and
final-source-audit. Raw measurement artifact bytes are immutable first draws.

| Artifact | SHA256 |
|---|---|
|source-pair.json|64e0095b44a460dcf6dfa19834deb5c876c342913f54a9d48e67ee0d40d76e3f|
|source-pair-review.json|7129490667fdd79ee6bbea6e4d3f8ab2a3cfe194abb78b66f52106422309c586|
|evidence/gate.log|ebfc708a3b92a813fb131661f764fd2bd0f3540735cbaf7941d8f6469f4fcc36|
|evidence/control.log|7c523c26701836cb7ad4899fbb280a59acfdd9dc7b85c0e53a4141bf7d584b66|
|comparison-normal/comparison.json|30b3174ead5df51626a74879eb616fd748e8efab56dfa6d0bd6248dc7d66f0e9|
|comparison-fixed64/comparison.json|83692d879c75551ad47ddf12e2eecded13d99d5086a1ee7a4e4a2e20270faa6e|
|semantic/pairs.json|24a6f7602507d1d2ddc0ebb32a2078684421e1f4e4c423aa40b65a1af167a868|
|semantic/review.json|4354bb4076fe1a682266c10e659f21e2d550968b938afa828d5fecb20baff4ce|
|evidence/comparison-reviews.json|d49788ee9563264fa5bb2dae535e998498bc039562ed87f9ed6afb4264dadea2|
|evidence/all-observation-review.json|362d95984ff15636a2b3ac58fa50fc17183254f74c2693795bebc378dfc12c64|
|evidence/compiled-dispatch-review.json|b3b04db5011d3099ae37d23fbb1287a5083118e6134b866b8db55f813e2354e2|
|evidence/EXTERNAL-PROFILE-ARTIFACTS.json|25b59128f766597c40e7cf1b86e29775c7d27ad8fd3744bc7e424e17ccf41c4b|

TASK-DONE minicpm-dspark-batched-m1-projections

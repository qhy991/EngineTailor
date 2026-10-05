---
slug: minicpm-kv-and-prefix-diagnostics
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1622.3574659793665
metric_after: 1622.3574659793665
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;kv-write-fusion-combined-buffer=DID_NOT_HOLD;single-launch-bytes-set-the-bandwidth-roofline=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-kv-and-prefix-diagnostics
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only state and real-prefix collections complete; full backing reuse/growth and warm shadow parity are observed, but physical copy traffic remains unresolved and no source or prefix policy is admitted.
direction_evidence: RESULT.md,runs/minicpm-kv-and-prefix-diagnostics/authority-audit.json,runs/minicpm-kv-and-prefix-diagnostics/state-report.json,runs/minicpm-kv-and-prefix-diagnostics/state-audit.json,runs/minicpm-kv-and-prefix-diagnostics/prefix-report.json,runs/minicpm-kv-and-prefix-diagnostics/prefix-review.json,runs/minicpm-kv-and-prefix-diagnostics/prefix-audit.json
direction_reopen_trigger: Separately contracted warm workload and original corpus, reviewed intake and registered gate adaptation with complete worker and independent-manager40-arm source sets; physical KV attribution additionally needs actual device busy/traffic and transfer-size attainable bandwidth.
integration_policy: archive_only
successful_source_qualification: false
summary: Unchanged bee04dc4 passes full retained-source quality and80-row primary;40-step state observer and40-arm real-prefix shadow finish without source adoption or physical-traffic closure.
---

# STOP: complete read-only KV and real-prefix diagnostics

The exact dispatch source remains `bee04dc4c4f3f4655bd0cbb0f5d342414911cd09`,
equal to `.task-base`, on `task/minicpm-kv-and-prefix-diagnostics`. No runtime,
oracle, judge, recipe, dependency, template, precision, generation or stopping
bytes changed. There are zero worker source commits, as the measurement contract
requires unchanged HEAD and zero source candidates. RESULT and all evidence
remain uncommitted. No prefix selection was added to the runtime; its existing
candidate default is unchanged. This STOP is an archive-only disposition of the
bounded diagnostic, not source qualification, a gain, delivery or saturation.

The machine v2 contract has no legacy warnings or unresolved command/metric
ambiguities. The dispatch-pinned worker deadline is **2026-10-05T15:25:44Z**;
optional work cutoff is15:10:44Z. Required collection finished14:05:28Z before
optional state/prefix collection. All model jobs, including the supplementary
warmup observer, finished by14:14:45Z. No clock was extended, acceptance set
shortened, arm dropped or primary draw repeated. Report and handoff time remain
inside the original envelope.

## Preserved source, environment and measurement authority

Read `.task-contract.json` before TASK rationale. Consulted PHILOSOPHY,
ARCHITECTURE, profiling skill, recipes/INDEX, EXPERIENCE and all four registered
recipes, manager KV donation/source-input review, HEAD/NORM/QKV/ATTENTION reviews
and the copied comparison/version dossier. The external MLX comparison uses
different core/LM/service schedules and cannot establish this source's gain.

All model commands use the pinned
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`, original
MiniCPM snapshot revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, offline HF,
SDKROOT MacOSX15.4.sdk and prescribed TMPDIR. MLX/Metal0.31.2 and LM0.31.3,
all41 package pins/RECORD hashes, all9 runtime files, task/contract, original
corpus and checkpoint manifest are bound in `source-environment-before.json`
and independently rechecked in `source-environment-after.json`. Snapshot
manifest is `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.
No install, site-packages mutation, CUDA command, another device selection,
model download or HTTP/model service occurred. Inherited lease0 is unchanged.

Every model job owns exactly one common Metal lock. Gate/control/benchmark/wall,
state, prefix and warmup observer use the trusted MAIN `orchestrate.lock_run`
once with `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`.
Trusted MAIN semantic_compare owns its own lock and was never wrapped. Target
imports use this worktree, with no MAIN PYTHONPATH. Each `*.process.json` binds
supervised argv, source, environment, helper/wrapper hashes, PID, start/end,
returncode0, lock and original deadline. State/prefix reports also retain actual
model-process PIDs. Each job terminates before the next starts; no idle model
remains. Native commands close in finally and their owning processes exit;
in-process allocator counters for those original unobserved CLI jobs were not
instrumented. The separately observed native helper and each state/prefix owner
record **8 active /0 cached MLX bytes** after releasing sessions, saved MLX
aliases and compiler closures. These supplementary counters do not retroactively
measure the earlier CLI processes.

Initial CPU smoke passed before measurements (first tool invocation,13:56Z);
`guard-before.log` also passes. Final `smoke-after.log` and `guard-after.log`
pass. Final HEAD/working-tree tracked diff is empty. No new live variants or
VERDICT changes are warranted or permitted by this task.

## Exact retained-source quality and primary measurement

Registered commands, each preserved in its log and process receipt:

```sh
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5
```

Gate prints **GATE PASS**:432/433 overall(99.769%), EN262/262(100%),
ZH170/171(99.415%). Both language floors are>=98%. The separately executed
corrupt control prints **CONTROL PASS**, convicting0/433 predictions. No oracle
trajectory or quality threshold changed. `gate.json`, `control.json`,
`benchmark.json`, logs and `authority-audit.json` retain exact evidence.

One complete registered benchmark has **80 raw rows**, all16 cases×5 repeats,
native fresh KV, original teacher trajectory, unchanged synchronization/token
readback and reverse-order alternate passes. Primary is **1622.357465979ms**.
The front-matter before/after are deliberately the **same single absolute draw**,
not A/A, paired admission, before/after improvement or an effect-size estimate.

| Equal-weight category | Request latency ms |
| --- | ---: |
| tool_use |1511.304411|
| coding |1882.155043|
| retrieval |2379.722827|
| conversation |1023.416665|

Per-case TTFT/decode values, all80 individual timings and allocator peak
5,837,574,252bytes are retained. No descriptive warm timing replaces this cold
primary.

Trusted MAIN `measure_complete_answers.py` SHA
`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`
ran unchanged with exact source/base/snapshot/output and deadline15:25:44Z.
The original unobserved `complete-answer-wall.json` retains all16 native-EOS
answers, **435 generated tokens**, complete text/raw text/token IDs/finish
identical to reviewed exact-source semantic outputs. Separate absolute geometric
means: complete-answer1648.340520ms, generation1648.198739ms,
TTFT289.284631ms, decode57.646008ms/token. Input preparation5885.181958ms,
model preparation866.099375ms and complete16-case warmup32191.753375ms are
outside request timing. Peak is5,837,574,252bytes. These native free-running
walls are a distinct one-pass diagnostic, not the registered teacher metric.

The permitted supplementary return observer saves every raw return before
validation:16 warmup+16 final answers all match canonical complete text/raw/
tokens/EOS(32/32). `native-output-coverage.json` binds original unobserved wall
hash and the immutable helper, observer and close counters. All observed timing
is inadmissible because profiling adds overhead; the original wall draw remains.

## Full original/candidate meaning review

Trusted MAIN collection uses `minicpm-mlx`, exact accepted candidate versus
frozen `92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public` original corpus
SHA`c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`.
All16 complete pairs, input/rubric and raw native XML/EOS are in `semantic/`.
Reviewer **Codex /root** read each entire answer.14 identical,2 equivalent,
0 new regressions and0 uncertain. Trusted `--check-review` prints
**SEMANTIC REVIEW ACCEPTED**; this verifies coverage/provenance, not the truth
of an automated semantic oracle.

| Case | Complete-answer judgment |
| --- | --- |
| tool-zh-search | Identical closed XML search_files call, budget and /workspace/reports; no invented contents. |
| tool-en-read | Identical complete read_file XML and exact meeting.txt path. |
| tool-zh-json | Identical three-field JSON and false boolean; original wrong preview boolean persists. |
| tool-en-route | Identical create_reminder/Asia-Shanghai/integer9 JSON. |
| code-zh-fix | Equivalent complete sorted_copy code and immutability explanation: “This returns” becomes “This function returns”. |
| code-en-fix | Identical None-default function and supplied-list behavior; original imprecise mutable-None wording persists. |
| code-zh-review | Identical incorrect equivalence claim and None counterexample; inherited falsy-versus-None error. |
| code-en-test | Identical complete below/above/inside clamp assertions. |
| retrieve-en-exception | Identical full JSON R19A/Mira/30days/checksum. |
| retrieve-zh-exception | Identical two sentences preserving Mira, restored snapshot/checksum and no rebuild while unresolved. |
| retrieve-en-summary | Identical three bullets, migration/recovery/follow-up; original missing explicit no-file-loss detail persists. |
| retrieve-zh-table | Identical B/C array; original missing owners persists. |
| history-zh-plan | Equivalent complete three-item plan: “输出路径” becomes “输出完整路径”; same relative docs/cache.md and inherited missing root/offline/proposal detail. |
| history-zh-correction | Identical wrong docs/cache.md instead of guides/full root; original error persists. |
| history-en-plan | Identical entire three-step/offline/full destination answer; original premature finalize/commit and omitted source-review/proposal persist. |
| history-en-correction | Identical guides/cache.md; original missing full root persists. |

Original mistakes are regression references, not factual gold. Full changed
excerpts and per-case baseline/candidate assessments are in `semantic/review.json`.

## Native KV allocation/growth observer

The falsifiable claims were written in `HYPOTHESES.md` before diagnostic draws:
ordinary appends may reuse backing storage; native growth changes geometry;
exact real-prefix reuse may save repeated work but changes numerical geometry
and requires restoration and separate quality assessment. No speedup coding
was authorized. Prior selected-tip profile has fresh-prefill486.563709/
2678.686417ms and20-token medians54.379646/54.646292ms; physical busy/share/
traffic/recoverable memory cost was and remains UNKNOWN.

One fresh locked process warms all16 original teacher cases. Observed415 selected
complete-step hits,2 native growth fallbacks,4 capacity programs256/512/2048/
2304, norm/rotation traces1/32 and0 selected block hits exactly match the
dispatch-source expectation. Warmup retains all433 predictions and full42-layer
final schemas. `state-report.json` includes the readable complete selected
42-layer consumer source, actual counters/fallbacks/program capacities,
preparation, peak, data/version/reference binding and cleanup.

The native selected sequence is ordered norm→separate Q/K/V GEMMs→ordered
rotation→two slice_update state publications/layer→full-capacity masked SDPA→
output/residual→ordered norm→native SwiGLU/down/residual→final norm/head.
These are source operations, not measured shader counts or kernel shares.

Exactly20 teacher decode calls follow real tool-zh-search(P342), then exactly20
follow retrieve-en-exception(P2029). Each call retains original teacher input,
native argmax/eval/top1 readback/synchronization and all84 published arrays.
Each untimed snapshot reads full and live typed logical values with public
uint16 buffer reinterpretation, records real byte strides/addresses/shape/dtype/
offset/capacity and hashes **stride-aware owned C-order NumPy copies**. All MLX
view/alias references are released before the next call; only owned CPU values,
integers and hashes survive. Source, exact token replay and all typed hashes
make every observed state reproducible; no model weights were copied.

`state-raw.jsonl` and `state-audit.json` cover3528 full/live buffer record pairs
(2×21snapshots×84roots). Every prior live value remains identical. Short
offset342→362 stays capacity512, with all84 backing addresses reused on each
append. Long2029→2048 stays capacity2048, again84/84 reuse;2048→2049 changes
to2304 and **0/84** prior backing addresses remain. Full offsets/capacities
match across all42 layers. Logical84-root bytes are22,020,096 at512 and
99,090,432 at2304; one-token logical payload43,008bytes.

Observed decode medians53.976000/56.724583ms and CPU buffer-snapshot medians
20.877500/81.684646ms expose observer overhead. They are not unobserved latency,
removable host share, per-kernel additive recovery or physical copy bandwidth.
Pinned DynamicSliceUpdate source can donate unique same-dtype backing and skip
a full copy; its existence does not imply84 full copies. Address reuse is
compatible with donation, not proof of a particular copy path or DRAM traffic.

## Exact real-prefix shadow, distinct from cold primary

CPU audited exact longest common native input-token prefixes: Chinese156 and
English139, with plan/correction suffixes25/27 and29/30. Full prefix IDs and
suffix reconstruction are in `prefix-inputs-and-key.json`. Generic exact keys
seal model/snapshot/weight revision, all9 runtime bytes,41 pins/RECORDs,
tokenizer/template assets, native chat/tools protocol, BF16/generation/EOS and
full prefix token IDs. Selection uses exact input/key equality, never question
IDs or saved outputs/activations. A mismatch takes the full original cold input.

Each prefix is created once per owner with native selected forward, evaluation
of all84 FULL roots and synchronization. Immutable saved CPU snapshots retain
all256 rows AND explicit native offset, avoiding the live-slice state getter/
capacity-shrinking setter. `prefix-full-backing-uint16.npz` contains168 typed
arrays, **22,020,096 raw bytes**, below24MiB. CPU hashes bind each tensor.
Restoration creates independent native cache wrappers/full backing and both
Session/cache offsets, passing separate NumPy copies to MLX without exposing
immutable saved storage. Unique backing donation is possible but not directly
measured. Saved84-value hashes remain intact after every timed request.

Restored multi-token suffix uses unchanged `Session._step(real_suffix)`: actual
route is **nonfresh native fallback/full head**, not fresh last-row head.
Each B suffix increases shape fallback once, without fresh-head/full-step hit;
native causal offsets/masks/past/live rows and original evaluation/readback stay
unchanged. Subsequent native one-token decode uses the selected policy.

One shadow teacher pass covers all433 original positions:4 valid history hits,
12 fresh misses. Score **431/433(99.538%)**, EN262/262, ZH169/171(98.830%).
The additional isolated history-zh-plan step27 mismatch and inherited
retrieve-zh-exception step22 mismatch are retained. Overall and per-language98%
floors pass. This is a **shadow assessment, not a registered admission gate**;
the retained-source gate432/433 above cannot qualify prefix adoption.

One complete16-case native-EOS warmup precedes the fixed40 measured generations.
Each real history request has5 pairs, exactlyAB/BA/AB/BA/AB:20 cold and20 warm
complete raw answers/IDs/EOS, request/generation/TTFT/decode/restore costs, final
native schemas and output counts. No arm is dropped or redrawn. No GPU
diagnostics or B-only model replay occurs between role timings. Symmetric,
separately measured CPU-only saved-value hash checks follow each role and do
not enter native generation/answer walls or add GPU barriers.

| Real request | Cold generation ms | Restore+suffix generation ms | Suffix-only ms | Restore ms | Warm/cold descriptive ratio | Cold/warm tokens |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| history-zh-plan |2204.978167|1930.911709|1929.442042|1.587834|0.875706|36/35, all5pairs|
| history-zh-correction |463.288500|300.680125|299.287041|1.366333|0.649013|5/5, all5pairs|
| history-en-plan |2324.442584|2101.233958|2099.413250|1.820708|0.903973|38/38, all5pairs|
| history-en-correction |466.116041|304.547084|303.220834|1.332209|0.653372|5/5, all5pairs|

All numbers are descriptive medians of preserved raw records, without stable
CI/source nomination/current-primary gain. Chinese plan compares different
generated counts and the other cases still compare distinct warm/cold work.
Shortened wrong answers would fail review; these full Chinese answers differ
only “输出完整路径” versus original “输出路径”, retaining the same destination
and inherited omissions. Its ratio cannot be interpreted as equal-work speed.

Reviewer **Codex /root** read all40 complete arm answers against frozen originals
and rubric: cold15 identical/5 equivalent, warm20 identical,0 regressions/
uncertain. `prefix-review.json` binds every request/repeat/role to report/raw
hashes, full original/measured excerpts and reasoning. Both Chinese correction
roles preserve the original wrong docs directory; English plan preserves
offline/full docs destination and inherited premature commit; English correction
preserves guides with inherited missing root. Other15 pairs have identical
generated counts. Full16 warmup answers match reviewed retained-source outputs.

Owner1 prefix native creation/evaluation costs705.469209/262.489875ms;
complete two-prefix preparation including snapshot/persistence1317.275917ms.
Owner1 model preparation898.827875ms and full16 native warmup32996.776125ms
are separate. Timed-history allocator peak5,238,864,356bytes excludes CPU
snapshot storage and is not an incremental comparison to the whole cold suite.

Four invalidation controls reject a Chinese saved entry for a real English
request, changed source identity, template identity and settings identity BEFORE
execution; each full cold fallback uses the actual unchanged original settings
and matches its complete reviewed canonical answer. No wrong-prefix inference
occurs. Two engine owners run sequentially: owner1 releases saved states and
compiled closures before close; owner2 starts at zero counters and rebuilds its
own two prefixes, retaining matching full hashes and complete Chinese/English
warm plan meanings without prior-owner MLX state. Owner2 prefix preparation
972.901500ms is separate; no second40-arm set or source-admission claim is made.
Both owners close to8 active/0 cached bytes. Complete owners/control/preparation/
peak/cleanup evidence and CPU recomputation are in `prefix-report.json` and
`prefix-audit.json`.

## Recipe outcomes and honest unresolved frontier

| Registered recipe | Outcome and impact on this task |
| --- | --- |
| prefill-bucket-graph-capture | NOT_APPLICABLE: no CUDA capture/prefill source candidate is authorized. Prefix reuse is a distinct warm workload; preparation cannot be hidden in a cold-primary or graph-coverage claim. |
| kv-write-fusion-combined-buffer | DID_NOT_HOLD: required contiguous adjacent K/V producer tail is absent; accepted Q/K/V producers remain separate. No cat/custom store/layout candidate was introduced. This is a missing precondition, not a measured implementation loss. |
| single-launch-bytes-set-the-bandwidth-roofline | HELD as measurement discipline: logical cache bytes/address reuse do not provide physical traffic or an attainable transfer-size roofline. No B200 numbers or datasheet peak were transferred to M4. |
| native-fragment-reachability-gates-fuse | HELD as source/regime discipline:415 selected step hits/0 selected block hits, growth/native fallback and restored full-head suffix are observed explicitly. Native module/eager work is not assigned to compiled removable time. No shader count or numerical ceiling is imported. |

No new transferable recipe is earned or authorized: possible donation and
descriptive prefix effects do not establish physical copy mechanism or a
qualified runtime selection. Existing reusable experience was consulted rather
than replaying rejected QKV/attention/residual/source trials.

**UNRESOLVED:** actual physical device busy/traffic, allocation/copy cost and
transfer-size attainable bandwidth. The manager must retain the unfinished
`minicpm-physical-decode-attribution` memory row; this diagnostic STOP does not
close it, prefill compilation coverage, broader search or the parked residual
ownership issue. Later prefix adoption needs separately contracted warm
workload/originals/intake/registered gate and both full worker/independent-manager
40-arm source sets. This task self-dispatches nothing and confers no final
qualification. Existing source/oracle/frozen corpora/environment and complete
acceptance sets are preserved for deterministic independent verification.

## Handoff

All eight owned model jobs returned0 and released their locks; no model process
remains. Archive evidence is approximately37MiB, below the default128MiB total/
50MiB per-file bounds. The largest tensor artifact is approximately22MiB and
contains only the two real-prefix states, not model weights. Final source,
environment and immutable-output receipts pass. The old trusted control module
is used only command-scoped with MAIN PYTHONPATH and `-P` for worker_handoff;
target imports and judges remain those of this exact worktree. No commit is
created for this zero-source measurement task. RESULT/runs stay untracked.

TASK-DONE minicpm-kv-and-prefix-diagnostics

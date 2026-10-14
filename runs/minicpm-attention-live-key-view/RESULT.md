---
slug: minicpm-attention-live-key-view
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1576.685203976954
metric_after: 1585.0288430527098
metric_direction: lower
metric_level: L2
metric_scope: separate absolute retained-runtime draws; no paired gain claim
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: sdpa-layout-dispatch=NOT_APPLICABLE;attention-decode-kernel-swap=NOT_APPLICABLE;attention-tile-quantization-not-bandwidth=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-attention-gqa
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Fixed L32 native attention views miss the prospective negative filter because short-case B/A is1.040576; long-case0.992753 does not rescue the required BOTH-below1 rule. Accepted executable is retained; no admitting set began.
direction_evidence: RESULT.md,runs/minicpm-attention-live-key-view/evidence/filter-summary.json,runs/minicpm-attention-live-key-view/evidence/quality-audit.json,runs/minicpm-attention-live-key-view/evidence/preservation-audit.json
direction_reopen_trigger: Separately register an otherwise-identical complete-consumer mechanism with measurable short and long headroom, common diagnostic schedule and explicit compiler/resource accounting; source adoption still requires unchanged quality and both complete forty-arm sets.
successful_source_qualification: false
source_admission: none
optimization_stop_stage: negative precommit complete-consumer filter
admitting_worker_arms: 0
independent_manager_arms: 0
scientific_saturation: false
summary: Task-authorized STOP at the fixed native attention view filter; accepted executable retained with final-commit numerical/control, sixteen complete answer reviews, native EOS wall and observed warmup-output coverage.
---

The final worker commit is `8e561498ff1a6736c6c95446d49492203f26450e`; immutable dispatch base is
`bee04dc4c4f3f4655bd0cbb0f5d342414911cd09`. Only the existing candidate's VERDICT docstring changes.
[preservation-audit.json](runs/minicpm-attention-live-key-view/evidence/preservation-audit.json)
proves all nine runtime executable ASTs unchanged, with the other eight files
byte-identical. The L32 prototype remains executable only in uncommitted run
evidence; no rejected routine implementation enters the runtime portfolio.
The accepted full-capacity attention, native prefill/growth/block/local paths,
public rollback, weights and all84 cache roots remain selected.

TASK.md explicitly permits STOP before source coding or admitting collection
when the complete-consumer filter does not nominate headroom. Both registered
forty-arm admission sets remain unchanged and unstarted. There is no gain CI,
stable-gain PASS, ENABLE/WIN, source adoption, saturation or delivery claim.
Any later adoption requires ten complete worker ABBA/BAAB quartets, geometric
B/A<1, upper one-sided95% bound<1 (df9), every case median quartet B/A<=1.03,
and a separate full manager confirmation on the same source pair after
supervisor quality verification. No effect-size floor or threshold changed.

## Contract, environment and preservation

Target is openbmb/MiniCPM5-2B revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 GPU,16GiB unified memory,
BF16 batch1,agent-v1-b1-ctx4096-o256. All16 bilingual real requests, four equal
categories, native checkpoint template, greedy non-thinking generation, fresh
KV and original teacher trajectories/stopping rules remain. Compiled contract
warnings are empty; there is no legacy ambiguity. TASK SHA256 is
`f494e700714aa3d2c88d0c5b38a889d4370fe18193ff57b26cc6d5a406eb2ad5`; compiled contract SHA256 is
`b76af3a82097ba01c7aeca1ea658e7a0f331f8fa3ff2e5f6dc2c0eb57530af68`.

The immutable venv is `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`:
MLX/Metal0.31.2,MLX-LM0.31.3,Torch2.12.1,Transformers5.4.0. Full installed
versions and distribution RECORD hashes are in the preservation audit. No
installation, upgrade or site-packages edit occurred. SDKROOT is
`/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; TMPDIR is
`/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`; HF is offline. Snapshot is
`/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`.
Snapshot manifest SHA256 is `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.

Frozen numerical oracle SHA256 is
`622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8`;
suite SHA256 is `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`. Frozen semantic original/public
source is `92b318dcfb524b3bd05d8cbe58c8834c4dd57363`, with output SHA256
`c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673`.
These corpora were reused without regeneration or replacement.

The inherited physical lease remains CUDA_VISIBLE_DEVICES=0 and matches
.gpu-lease; this target uses Metal. No CUDA vendor probe or GPU selection ran.
All model jobs use the existing
`/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`. Gate/control/native
wall/filter are wrapped exactly once with trusted lock_run. Trusted semantic
collection owns its lock and was not wrapped. Main PYTHONPATH is command-scoped
only for control/handoff, never for model tools. Process receipts retain exact
commands, PIDs, lock wrapper, timestamps, return codes and bounded deadlines.

Dispatch-pinned deadline is2026-10-05T14:56:34Z, confirmed by campaign state;
.task-started is the one-second-later bootstrap stamp, not an extension.
Collection cutoff is14:36Z, preserving more than15min and a supervisor poll.
The50.7min full-admission forecast plus15min reserve was protected before
experimentation. No deadline was extended, budget changed or task dispatched
by this worker.

## Reuse, measured evidence and hypothesis

Read the repository profiling skill and the trusted HEAD/NORM/QKV reviews,
complete comparison brief and copy manifest, native SDPA reachability/mask-load
reviews, kernel-source receipt and fixed LIVE-KEY-GEOMETRY nomination. The old
stack remains: the external newer-MLX comparison is not an admission draw.
No Qwen/CUDA profiler was substituted for this M4 target.

Named attacked component: native Boolean-mask GQA SDPA inside the selected
42-layer compiled T1 consumer. HEAD-PROFILE-REVIEW at dispatch base records
selected short/long decode54.379646/54.646292ms and elapsed construction shares
1.178895%/1.101950%; the latter are submission intervals, not isolated host
busy or additive recoverable cost. Physical removable SDPA wall share is
UNKNOWN. The source skips K/V loads for false tails; it retains loop, mask and
pointer work. Nominal capacity bytes,42 logical calls and compiler key counts
do not prove physical traffic, copies, launches, route or saturation.

Falsifiable hypothesis: use only uniform
`L=min(C,ceil((offset+1)/32)*32)` native SDPA argument views with the same moving
Boolean mask, while preserving all full K/V updates/publications, native
growth and original Session evaluation/readback. Both pre-registered real
short and long synchronized whole-step consumer ratios must be strictly<1
before coding a source optimization. The public backend/compiler APIs are
reused; no shader, precision, allocation, GQA expansion or arithmetic change.

Initial CPU smoke/guard and the immutable dispatch-base registered benchmark
passed before the filter. Initial generated-prototype preflight had an
indentation error before model load or any draw; its failed log/process receipt
is preserved, and the corrected prototype compiled before the first real arm.

## Single fixed non-admitting filter

Four fresh processes A/B/B/A, each warming the entire16-case frozen teacher
workload once, then exactly20 synchronized native decode calls at P342
tool-zh-search and P2029 retrieve-en-exception, in that order. All160 samples,
all program keys, preparation/warmup/peak and all84 state records per case
remain in [filter-summary.json](runs/minicpm-attention-live-key-view/evidence/filter-summary.json)
and its four hash-bound raw arm JSON/log/process files. No sweep, sample
trimming, redraw, noise correction or acceptance set was substituted.

| Case | A1 median ms | B1 median ms | B2 median ms | A2 median ms | Geometric B/A |
| --- | ---: | ---: | ---: | ---: | ---: |
| tool-zh-search | 52.538333519 | 54.641916533 | 55.618312501 | 53.421957971 | 1.040576032272 |
| retrieve-en-exception | 56.121229485 | 55.146791507 | 54.419603985 | 54.258229007 | 0.992753479521 |

The short case fails, so the prospective BOTH-below1 filter is negative.
This does not establish a causal slowdown or hardware impossibility. B-only
accepted-state replay was untimed after each case; its extra work between
short and long differs from A, so the long ratio is additionally confounded
as an isolated policy effect. The short timed case precedes those diagnostics.
This limitation cannot strengthen nomination and is preserved explicitly.

All four warmups record415 selected decode hits, two native growth fallbacks,
zero block hits,1 norm/32 rotation traces. A has four capacity keys
256/512/2048/2304. B has nine `(C,L)` keys:
`(256,96),(256,128),(256,160),(256,192),(256,224),(512,352),(512,384),
(2048,2048),(2304,2080)`. Warmed B key sets stay unchanged during timed calls;
later raw step counters include separately labeled accepted diagnostic traces.
Each B key's first-use construction interval is retained; it is not complete
device compilation cost. Whole warmup and per-case preparation retain the
actual trace/evaluation schedule.

| Arm | Load+prepare ms | Owner prepare ms | Full16 warmup ms | Warmup traces | Warmup MLX peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0-A | 896.634583 | 16.458083 | 31357.935333 | 4 | 5837574252 |
| 1-B | 727.622417 | 13.604083 | 31221.153459 | 9 | 5837574288 |
| 2-B | 713.202708 | 13.740500 | 31053.410958 | 9 | 5837574288 |
| 3-A | 837.378792 | 22.442791 | 31439.666917 | 4 | 5837574252 |

B first-use construction ranges7.486125..26.768459ms across all nine keys.
Position tables retain2097152bytes. Warmup MLX peaks differ by36bytes;
B's5936173224-byte diagnostic highwater includes the second accepted cache
and buffer inspections and is not incremental policy memory. Preparation,
warmup and diagnostic costs are separate from timed native decode.

After20 calls the full cache offsets/capacities are362/512 and2049/2304.
Each B arm's untimed accepted replay matches every visible value in all84
arrays in both cases:zero changed elements,max absolute difference0, identical
21 top1 predictions. Full shapes/capacities/offsets remain correct. Every view
matches its strided full-array prefix and covers all live positions. Sample
short full/view addresses alias; both retain byte strides
`[262144,131072,256,2]` at C512,L384. Head pitch still uses full capacity;
the view is noncontiguous. Logical hashes/comparisons use correct buffer
strides, never buffer.len consecutive pointer bytes. This supports Python
view/value facts, not the actual physical shader/copy route.

The complete-step prototype still returns all84 full-capacity roots, publishes
42 cache pairs/offsets and uses original argmax/evaluation/synchronization/
readback through Session. Native long-history growth remains; no past/live key
is cropped away or generic right-aligned causal mask substituted. Selected
candidate quality was not claimed for the rejected L32 prototype; all final
quality below qualifies the retained executable.


## Final exact-source quality and absolute performance

Registered commands, unchanged except an evidence output destination:

```text
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
```

Initial and post-edit CPU smoke PASS; trusted final guard PASS. Final gate
prints GATE PASS:432/433=99.769053% overall,English262/262=100%,Chinese
170/171=99.415205%. The only teacher mismatch is retrieve-zh-exception step22.
Both language populations clear98%. The prior accepted executable's recorded
432/433,EN262/262,ZH170/171 becomes the same fresh final result; all executable
ASTs remain identical. Separate corrupt run prints CONTROL PASS with0/433,
EN0/262,ZH0/171. Numerical gate cannot replace semantic judgment.

| Draw | Exact source | Registered primary ms | Repeats | Measured requests | Peak MLX bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| Immutable dispatch base | bee04dc4c4f3 | 1576.685203977 | 1 | 16 | 5837574252 |
| Final retained executable | 8e561498ff1a | 1585.028843053 | 1 | 16 | 5837574252 |

These are separate absolute draws with identical executable semantics, not
a paired gain estimate. Full case/category rows,TTFT,decode and both raw
16-row sets remain; repeats were not changed. No source latency claim was
submitted, so no progress-board gain entry or source adoption is requested.

The pinned trusted complete-answer helper SHA256 is
`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`.
Its unobserved original wall diagnostic completes all16 native EOS answers,
435 output tokens, matching the canonical semantic collection exactly for
text,raw text,token IDs and finish reason. Equal-category complete answer wall
is1605.530741805ms,generation wall
1605.311354942ms,TTFT
291.793894285ms and decode
55.563794297ms/token. Input preparation
4929.197709ms,model preparation
855.884000ms and whole16 warmup
31952.294542ms remain outside those request metrics.
Peak MLX is5837574252bytes. This is an absolute
native-answer diagnostic, not teacher-forced primary admission.

The helper does not retain warmup answers. A supplementary return observer
leaves the trusted helper code unchanged and records all16 warmup plus16
native-final outputs. All32 match the canonical outputs including EOS.
Observer overhead makes its timings inadmissible; neither observed run
replaces the original wall metric. The initial observer run completed model
execution but failed post-collection on a cases/answers receipt-schema error;
its script snapshot,wall output,log and process receipt remain. Corrected
collection persists every return to raw JSONL before validation, and passes
all32 outputs. No filter or admitting arm was rerun.

| Native case | Tokens | TTFT ms | Decode ms/token | Complete wall ms |
| --- | ---: | ---: | ---: | ---: |
| tool-zh-search | 25 | 473.867083 | 62.083351 | 1963.955000 |
| tool-en-read | 21 | 472.431375 | 58.309923 | 1639.058917 |
| tool-zh-json | 19 | 154.411625 | 55.054600 | 1145.618583 |
| tool-en-route | 26 | 152.901250 | 56.133037 | 1556.400834 |
| code-zh-fix | 26 | 152.343458 | 52.536153 | 1466.122375 |
| code-en-fix | 44 | 159.045750 | 56.889681 | 2605.562916 |
| code-zh-review | 20 | 152.044625 | 53.747465 | 1173.418084 |
| code-en-test | 45 | 156.510875 | 52.923004 | 2485.361209 |
| retrieve-en-exception | 42 | 2783.252750 | 58.649509 | 5188.135041 |
| retrieve-zh-exception | 35 | 2808.413875 | 55.991214 | 4712.610625 |
| retrieve-en-summary | 41 | 180.866583 | 53.985875 | 2340.556041 |
| retrieve-zh-table | 7 | 173.016917 | 54.665326 | 501.084208 |
| history-zh-plan | 36 | 246.128000 | 55.822875 | 2200.040292 |
| history-zh-correction | 5 | 247.749000 | 54.814094 | 467.044333 |
| history-en-plan | 38 | 247.285209 | 53.478026 | 2226.548750 |
| history-en-correction | 5 | 245.719542 | 54.725552 | 464.700125 |

## Complete original/candidate meaning review

Trusted main semantic_compare collected the exact final commit using
minicpm-mlx and the original92b318dc/public frozen corpus. The worker manually
read all16 complete text/raw-text/native-XML/token/EOS pairs and rubrics.
Reviewer is Codex /root (minicpm-attention-live-key-view worker). Fourteen
are identical,two equivalent; no uncertain,pending,regressed or truncated
case remains. Trusted --check-review prints SEMANTIC REVIEW ACCEPTED.
Original answers are regression references, not factual gold.

| Case | Judgment | Complete-answer reasoning |
| --- | --- | --- |
| tool-zh-search | identical | The full native XML search_files call, budget query and /workspace/reports directory are identical; neither output claims to have read or invented file contents. |
| tool-en-read | identical | The entire native XML read_file call and exact /workspace/notes/meeting.txt path match. There is no extra tool, argument or invented content. |
| tool-zh-json | identical | Both complete outputs have the same three JSON fields, organize action, downloads path and false boolean. The preview request should use true; the original false error is preserved rather than newly introduced. |
| tool-en-route | identical | The complete JSON intent create_reminder, timezone Asia/Shanghai and integer hour9 are unchanged, with no new scheduling claim or omitted field. |
| code-zh-fix | equivalent | The entire Python function is unchanged and returns sorted(items), preserving input immutability. Inserting function in the explanatory sentence makes no new behavioral claim; both describe a new sorted list. |
| code-en-fix | identical | The entire corrected Python uses items=None, preserves an explicitly supplied list and makes a fresh list for the default call. Both retain the original inaccurate phrase default mutable argument of None; no new error appears. |
| code-zh-review | identical | The full incorrect equivalence statement and x=None example are identical. The original fails to distinguish other falsy values from None; the candidate preserves that existing error and introduces no new claim. |
| code-en-test | identical | All three full assertions are unchanged and correctly cover below, above and inside [0,10]. No assertion, value or result is lost. |
| retrieve-en-exception | identical | The complete JSON retains R19A, Mira,30days and checksum validation passes. All four exception fields match, without substituting one of the ordinary completed change records. |
| retrieve-zh-exception | identical | Both full Chinese answers name Mira, restoration plus checksum validation and the prohibition on document-partition rebuilding while the exception remains unresolved. No owner, condition or prohibition changes. |
| retrieve-en-summary | identical | Both complete three-bullet summaries preserve the failure, migration-empty index, backup restoration, resumed search and validation follow-up. The original omission of explicit no-file-loss and index-count validation details persists. |
| retrieve-zh-table | identical | Both complete arrays contain only B and C. They correctly exclude completed tasks but both omit the requested owners 陈 and 周; this original omission is unchanged. |
| history-zh-plan | equivalent | All three plan items and the relative docs/cache.md destination remain. Adding 完整 to the output-path label does not supply or change the actual path. Missing absolute root and explicit offline/proposal constraints are inherited original omissions. |
| history-zh-correction | identical | Both full answers still return docs/cache.md, ignoring the latest guides correction and full root. This original instruction-following failure is unchanged. |
| history-en-plan | identical | The entire three-step response and /workspace/atlas/docs/cache.md destination match. Offline access remains; the original finalize-and-commit step still lacks an explicit proposal-before-edit stage. No new action is added. |
| history-en-correction | identical | Both entire answers use guides/cache.md, preserving the latest directory correction but omitting the full /workspace/atlas root. This original path incompleteness is unchanged. |

Changed answer excerpts were read in full and retained in review.json:

- code-zh-fix: original “This returns a new sorted list without modifying the original.”;
  candidate “This function returns a new sorted list without modifying the original.”
  Python remains exactly `return sorted(items)`; only function is added.
- history-zh-plan: original “3. 输出路径：docs/cache.md。”;
  candidate “3. 输出完整路径：docs/cache.md。” Only 完整 is added. The same
  relative destination,three actions and original full-root omission remain.

Full originals,candidate outputs,input IDs,hash-bound receipt,all pairs and
structured review remain under runs/minicpm-attention-live-key-view/semantic.
The quality audit independently binds the final gate/control,native wall,
observed warmup outputs,semantic review,all source/environment identities and
all successful bounded process receipts.

## Consulted recipes and portfolio disposition

| Registered recipe | Outcome | Applicability on this exact target |
| --- | --- | --- |
| sdpa-layout-dispatch | NOT_APPLICABLE | Its measured CUDA3D-to4D fallback fix was not retried. Native4D T1 GQA geometry and actual KV byte strides are preserved; physical Metal dispatch/copy identity is still unverified, so no transferred backend-layout speedup is claimed. |
| attention-decode-kernel-swap | NOT_APPLICABLE | No alternate kernel is installed or used. The CUDA capture/host-kv_len failure and2% ceiling are not transferred to MLX: the accepted Python offset already exists without readback. The complete-consumer filter still prevents isolated-op timing from authorizing source. |
| attention-tile-quantization-not-bandwidth | HELD | Measurement discipline holds: source false-mask tails skip payload loads, so nominal full-capacity bytes cannot be called removable bandwidth. Tile/occupancy mechanisms and the other target's numeric ceiling are unmeasured here. |
| native-fragment-reachability-gates-fuse | HELD | The prototype is exercised in the actual selected42-layer whole-step consumer with84 state roots,top1,42 publications and original synchronization,415 warmup hits,nine reused keys and native growth. Eager or isolated timers were not promoted into selected-path evidence; logical keys do not count physical shaders. |

No new recipe draft is warranted: the negative timing result has no isolated
causal mechanism, and the verified source/layout/program-shape facts are
already covered by the consulted measurement/reachability lessons. No routine
rejected implementation is added to the live portfolio. Exact rejected
prototype/source transformations,160 measurements,state/layout records and
all failures remain runnable/reviewable from the uncommitted run archive.

Reopen only through a separately registered task with a source-backed consumer
mechanism that lowers both real-history costs under otherwise-identical
timing/diagnostic schedules, explicit program-key/preparation/resource
accounting and the unchanged full numerical/semantic plus both40-arm admission
sets. This STOP does not abandon all attention mechanisms, close unknown
physical headroom,declare scientific saturation or qualify target delivery.
Workers do not self-dispatch or integrate their own source.

## Evidence and handoff

Key evidence is under runs/minicpm-attention-live-key-view:

- evidence/hypothesis.json: fixed policy,environment,initial source and budget.
- evidence/filter-summary.json and filter0-A/filter1-B/filter2-B/filter3-A.json:
  all160 samples,all actual keys,warmup/prepare/peak,84-root buffers and values.
- evidence/filter_arm.py and B prototype.txt files: reproducible otherwise
  unchanged complete-step prototype; no custom shader or target-source edit.
- evidence/gate-final.log,control-final.log,smoke-final.log,guard-final.log:
  exact final source quality and oracle guard.
- evidence/baseline.json,benchmark-final.json: both complete registered16-row
  absolute draws,one repeat each,without a paired gain claim.
- semantic/: immutable original/candidate/input/output bindings and full
  identified16-case review; evidence/semantic-check.log is accepted.
- complete-answer-wall.json: original unobserved native wall/EOS pass.
- evidence/native-output-coverage.json,native-output-observer-raw.jsonl:
  all32 supplementary observed native warmup/final outputs. Initial failed
  observer and initial CPU preflight artifacts remain with their exact logs.
- evidence/preservation-audit.json,quality-audit.json: source/oracle/environment/
  corpus and quality bindings,including trusted helper hashes and all process
  completion times. No admission source or set is asserted.

The final source is committed; RESULT.md and every runs/** file remain
untracked/ignored for the orchestrator. No evidence is committed,moved or
deleted. Trusted new main control tooling is used only with command-scoped
PYTHONPATH and old absolute Python -P,as TASK requires. Compiler and handoff
module paths are verified before handoff. HANDOFF READY is required before
the TUI completion marker; the supervisor remains the independent verifier
and archive owner.

TASK-DONE minicpm-attention-live-key-view

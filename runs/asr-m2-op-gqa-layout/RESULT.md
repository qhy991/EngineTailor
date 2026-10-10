---
slug: asr-m2-op-gqa-layout
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none observed in the fixed quality scope; local AA fails 21 state bands and AB fails 23 state guards
metric_name: complete_sdpa_projection_consumer_latency_ms
metric_before: 1.1445062275115319
metric_after: 1.2910661509750316
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: attention-decode-kernel-swap=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE
direction_id: asr-m2-op-gqa-pair
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The fixed-layout paired-query pipeline executes at TG1024 and passes all complete-output and quality checks. The full 19008-call set fails AA state bands and AB stability guards. No local or request gain is admitted.
direction_evidence: runs/asr-m2-op-gqa-layout/evidence/restoration.json,runs/asr-m2-op-gqa-layout/evidence/analysis.json,runs/asr-m2-op-gqa-layout/evidence/collection-audit.json,runs/asr-m2-op-gqa-layout/evidence/execution.json,runs/asr-m2-op-gqa-layout/evidence/gate.log,runs/asr-m2-op-gqa-layout/semantic/review.json
direction_reopen_trigger: A manager-registered successor needs a distinct source-backed mechanism or justified changed measurement arrangement, prospective local controls, full quality, and separate complete-request paired qualification with independent confirmation. Preserve this completed draw unchanged.
incomplete_requirements: none
summary: One address specialization permits actual TG1024 execution; 27 restored native replays, 27 candidate prechecks and 19008 complete timed outputs are exact; 3612 model-path MSL calls and fresh quality pass; local stability fails, STOP defaultOFF archive_only.
---

The bounded task is complete on candidate `52498c9f251ae43c3a98bdf4acaa4bf70cd93523`, child of immutable dispatch
`5be0df6839ed6bceebcf290a5d40d73a1602598c`. The outcome is **STOP, defaultOFF, archive_only**. The implementation is
correct for the tested task contract. The address specialization resolves this
seed's launch blocker, but the complete fixed comparison does not support a
performance gain. Public construction still selects original native attention.
No source integration, whole-request speedup, independent supervisor acceptance,
scientific saturation, or target delivery is claimed.

Evidence paths below are relative to `runs/asr-m2-op-gqa-layout/evidence/` unless
prefixed with `../semantic/`. Only the three authorized runtime files are committed.
Root RESULT and all runs evidence remain uncommitted for the supervisor.

The decision protocol was `memory -> evidence -> hypothesis -> try -> judge`.
Memory supplied fixed-control and actual-handoff cautions. The current compiled
contract, campaign OBJECTIVE, PLAN, coverage, manager reviews, recipes and archived
results governed the experiment. `consulted-evidence.json` records exact paths
and hashes. The profiling skill was read before source edits. The historical
complete-attention envelopes of 1.149833 to 1.202958 ms and QKV prefix envelopes of
0.633792 to 0.694250 ms are nested diagnostic walls, not additive request headroom.
The predecessor's 27 stock states and 216 exact native calls have a pooled measured
median of 1.461750 ms. That historical native set was reused, never timed again.
Earlier TG256, graph/residual, MLP and output-head results remain unchanged.

The falsifiable hypothesis was that removing generic stride metadata and using the
proved signed32 addresses could permit the seed's unchanged TG1024 pipeline.
The seed `ff1db118a7ee9f460dc4cce68463b6d6709204a1` reported a pipeline maximum of
896 and produced no candidate output. Its reported limit is preserved in
`original-implementation-blocker.json`. Register pressure was not a measured cause.
This task tried exactly one address specialization. It committed the final source
before the first candidate evaluation, then checked the complete fixed set and
fresh model quality. No second geometry, source scheme, pilot, redraw, trimming,
normalization, output reduction, or threshold change occurred.

The target stayed Qwen/Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16, Apple M2 applegpu_g14g,
17179869184 bytes unified memory, macOS 15.7.3 and MLX 0.31.2. Torch is 2.12.1,
Transformers 4.57.6 and qwen-asr 0.0.6. The prescribed venv and existing checkpoint
were used with the dispatch lease `CUDA_VISIBLE_DEVICES=0`. `environment.json`
retains actual device and installed API observations. Six real clips, zh3/en3,
batch one, language hints, empty context, greedy max256, EOS151643/151645 and fresh
request KV remain unchanged. All manual device commands used `orchestrate.lock_run`
with `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Canonical
semantic collection owned its lock. No concurrent model load, package change,
Wiki update, system setting change or unrelated-process intervention occurred.

Original capture custody was verified before candidate use. `reuse-binding.json`
checks all original tensor URIs, SHA256 values, byte counts, source blobs, model,
audio, suite and official corpus bindings. It uses the external manifest's top-level
producer hash `8479fe3960fe81d0e9eb3d40be309384d3ee08d4d193db356fbac1669a126db8`
and reproduction instructions. The inherited per-object MLP wording is stale.
The old failed observer allocation has zero valid rows and supplies no output
evidence. The predecessor's missing completion audit remains a historical gap;
this task does not fabricate a historical receipt.

All 27 Q/live-K/live-V states and full K/V backing arrays were restored from saved
uint16 BF16 bits. Actual Q strides are [2048,128,2048,1]. K and V have strides
[8*capacity*128,capacity*128,128,1], capacity 256 or 512, and zero live-to-backing
offset. Every live prefix matches its full saved backing. All original bits,
actual strides and signed32 access bounds match the manager proof. New pointers
and backing metadata are recorded separately from original capture pointers.
One fresh native SDPA and complete output-projection replay for each restored
state was bit-exact and preserved every input bit. All restoration records were
persisted at 2026-10-09T05:52:15.374710+00:00, before
the first candidate evaluation. No layout normalization or new capture was used.

The source delta is confined to `engine.py`, `mlx_model.py` and
`msl_attention_gqa.py`. `source-vs-seed.patch` and `source-vs-base.patch` retain the
complete differences. Q addresses use query_head*128+lane*4+j. K/V use
(kv_head*capacity+i)*128+lane*4+j. The caller reads actual capacity from the key
cache backing shape and checks the value-cache capacity. It never derives capacity
from live length. Live length and capacity are new int32 scalars. Scale remains
float32. All scalar construction is inside the complete-consumer call.

BN32, TG1024, eight groups, 8192 total threads, independent query arithmetic,
FP32 reductions, BF16 casts, shared scratch, scale handling and geometry output
remain unchanged. Native QKV, normalization, RoPE, cache updates, prefill, output
projection and unsupported-shape fallback remain original. `source-integrity.json`
records static comparisons. There are no added copied weights, persistent KV
expansions or alternate model loads. The geometry output is 128 bytes and the
added scalar inputs total 8 bytes, in addition to the unchanged 4-byte scale.
These are logical sizes, not a measured allocator or DRAM cost.

`authored.metal`, `generated.metal` and `collect.log` retain source and the generated
signature. Q/K/V are device BF16 pointers. Scale is a constant float reference;
live length and capacity are constant int32 references. Generic Q/K/V stride and
shape metadata is absent. The distinct generated kernel is
`custom_kernel_asr_gqa_pair_layout_i32_bn32_tg1024__bfloat16_t`.
Actual geometry evaluates to [1024 threads,32 SIMD groups,32 lanes,8 groups] in
every recorded group. This proves legal execution at requested TG1024. It does
not measure the compiler's new maximum, register count, spill traffic, occupancy,
vector instructions, or a causal explanation for the old limit.

All 27 complete candidate prechecks have the original BF16 shape, finite values,
relative L2=0, maximum absolute error=0 and maximum ULP difference=0. All pass the
fixed L2<=0.005, cosine>=0.9999 and per-element error<=0.03+0.01*abs(reference)
filter. Exact equality is observed for both SDPA and output projection. Q/K/V
bits are unchanged. Both arms use the same original layer.o_proj and weight
objects in one resident model. The local boundary includes fresh SDPA graph
construction, transpose/reshape, original projection, all required outputs,
evaluation and synchronization. Original cache update precedes this local
boundary and remains unchanged in actual full inference.

The state list was frozen in original case order and layer order, with qwen-en
lengths256/257/258 after its first-decode states. Every state runs AA then AB.
Each series has four ABBA warmup arms followed by ten alternating ABBA/BAAB
quartets. Each arm averages all eight individual calls. Positions0/1/2/3 execute
once per cycle, eight cycles per quartet. Four complete outputs remain alive to
the cycle end and are checked outside all four intervals, then released. Candidate
geometry is retained and evaluated too. Every raw label, source, state, position,
cycle, timing and output check is saved.

The fixed draw started at 2026-10-09T05:52:17.909328+00:00, with 53.988302
minutes to the source/local cutoff, exceeding the required 32-minute allowance.
It finished at 2026-10-09T05:53:13.328763+00:00. All **19008 calls**, comprising
**17280 measured and 1728 warmup calls**, and **2376 arm means** are present.
All 19008 complete outputs are bit-exact. The CPU `analyze.py` audit reconstructs
every count, order and arithmetic arm mean and independently checks saved complete
outputs. `collection-audit.json` passes. The slow audit's process sample records
CPU file/subprocess waits; it is outside the completed timing draw and supplies
no kernel-performance attribution.

For each state and quartet the contrast is mean(log B arm means) minus mean(log A
arm means). Each quartet averages all27states equally. The registered interval
uses n10,df9,t1.8331129326536335 and sample SD/sqrt10. Per-state ratios use all20
measured arm means per label.

| Series | A aggregate ms | B aggregate ms | Geometric B/A | 90% log interval | Decision |
|---|---:|---:|---:|---|---|
| AA | 1.150061297 | 1.149116079 | 0.999178115626 | [-0.081080035296,0.079435590683] | FAIL: 21/27 state bands fail |
| AB | 1.144506228 | 1.291066151 | 1.128055155962 | [0.047616826563,0.193373271457] | FAIL: upper95log is positive; 23/27 state guards fail |

AA's aggregate band and zero-containing interval pass, but every required
criterion is conjunctive. AB's point estimate is exploratory because AA fails.
It is not a calibrated causal slowdown or a speed claim. Local promising=false.
Whole-request performance remains unknown. No positive effect-size floor was added.
Host load was25.62 on8cores at the recorded pre-draw observation, with unrelated
applications active. That observation does not establish the cause of variation.
The prescribed interleaving was retained without intervening in those applications.

| State | AA median B/A | Native AB median ms | Candidate AB median ms | AB median B/A |
|---|---:|---:|---:|---:|
| qwen-zh-T1-L0 | 0.927386 | 1.322083 | 1.453411 | 1.099334 |
| qwen-zh-T1-L13 | 0.974868 | 1.280990 | 1.181682 | 0.922476 |
| qwen-zh-T1-L27 | 1.404350 | 1.032448 | 1.382044 | 1.338609 |
| funasr-zh-T1-L0 | 0.907055 | 1.336435 | 1.518891 | 1.136524 |
| funasr-zh-T1-L13 | 0.854685 | 1.823654 | 1.843385 | 1.010820 |
| funasr-zh-T1-L27 | 0.940713 | 1.102221 | 1.309570 | 1.188119 |
| wenet-aishell-zh-T1-L0 | 0.909803 | 1.784182 | 2.010104 | 1.126625 |
| wenet-aishell-zh-T1-L13 | 0.938156 | 1.307099 | 1.457398 | 1.114987 |
| wenet-aishell-zh-T1-L27 | 1.077554 | 1.097513 | 1.277542 | 1.164033 |
| qwen-en-T1-L0 | 1.036451 | 1.149461 | 1.241193 | 1.079804 |
| qwen-en-T1-L13 | 0.918089 | 1.106219 | 1.108792 | 1.002326 |
| qwen-en-T1-L27 | 1.002310 | 1.015336 | 1.253800 | 1.234862 |
| qwen-en-T42-L0 | 0.969153 | 1.042560 | 1.291917 | 1.239177 |
| qwen-en-T42-L13 | 1.034334 | 1.023367 | 1.178393 | 1.151486 |
| qwen-en-T42-L27 | 1.002506 | 1.114823 | 1.264630 | 1.134378 |
| qwen-en-T43-L0 | 1.011328 | 0.799799 | 0.998003 | 1.247816 |
| qwen-en-T43-L13 | 0.915459 | 1.007367 | 1.092466 | 1.084477 |
| qwen-en-T43-L27 | 1.079714 | 1.020581 | 1.153125 | 1.129871 |
| qwen-en-T44-L0 | 1.111793 | 0.812177 | 0.946128 | 1.164928 |
| qwen-en-T44-L13 | 0.947233 | 1.045370 | 1.032060 | 0.987268 |
| qwen-en-T44-L27 | 1.008190 | 1.048565 | 1.133388 | 1.080894 |
| whisper-jfk-en-T1-L0 | 0.941217 | 0.833617 | 1.076984 | 1.291941 |
| whisper-jfk-en-T1-L13 | 1.152689 | 0.981708 | 1.227794 | 1.250671 |
| whisper-jfk-en-T1-L27 | 0.998236 | 1.002162 | 1.201534 | 1.198942 |
| wenet-librispeech-en-T1-L0 | 1.097523 | 1.021443 | 1.212940 | 1.187477 |
| wenet-librispeech-en-T1-L13 | 0.928729 | 0.954159 | 1.086185 | 1.138369 |
| wenet-librispeech-en-T1-L27 | 0.920184 | 1.029703 | 1.097807 | 1.066140 |

Separate untimed observation traversed all six complete official trajectories.
`execution.json` records **3612 evaluated selected MSL decode calls**, all28layers
across129decode steps, and **168 native prefill attention calls**. Every complete
MSL SDPA output and original output-projection result was evaluated and saved.
Six dependency graphs have a CustomKernel-to-original-Matmul path, checked in
`dependency-proof.json`. Fresh cache starts, exact original offset increments,
backing capacities and native prefill selection are recorded. This is actual
execution and dependency proof, not a physical one-shader or profiler claim.

Fresh registered gate prints **GATE PASS**,134/135, with zh27/27 and en107/108.
The same qwen-en teacher step0 differs as in the original. Fresh registered
`--control` prints **CONTROL PASS** after rejecting0/135 deliberately corrupted
predictions. `quality-commands.json` records actual commands, PIDs, exits, source
and times. No unpaired whole-request benchmark was substituted for the local
primary metric. Final smoke and oracle/source guard pass.

Canonical semantic collection uses this campaign's frozen original-output,
original5be0df6/public and exact52498c9f/candidate, without regenerating originals.
I read all six complete original/candidate raw texts, decoded transcripts, token
sequences and stopping records. All are identical. The original ASR answers are
regression references, not independently certified factual gold. Reviewer is
Codex /root worker asr-m2-op-gqa-layout. The judgments are:

- qwen-zh: Both complete transcripts preserve 甚至 and 几乎 in the statement that transactions nearly stagnate. No qualification, claim or phrase is added or omitted. All eight tokens and the EOS ending match.
- funasr-zh: Both complete transcripts retain the invitation to experience the speech recognition model released by 达摩院. The institution, invitation and model type are unchanged, with no extra claim or missing phrase. All twelve tokens and EOS match.
- wenet-aishell-zh: Both complete transcripts retain 广州市房地产中介协会分析 and its final punctuation. The original attribution is a short fragment in both outputs; the candidate introduces no new truncation or entity substitution. All seven tokens and EOS match.
- qwen-en: Both full transcripts retain the initial Uh huh and Oh yeah, his limited popularity when the speaker started listening, the negation about solo music succeeding, and the contrast with successful writing for other people. The original awkward but and phrase remains. No clause, negation or relationship changes. All 46 greedy tokens and EOS match; the official teacher trajectory separately contains 45 tokens.
- whisper-jfk-en: Both complete clauses retain the address to fellow Americans, ask not what the country can do for you, and ask what you can do for the country. Negation and acting roles are unchanged. Neither clause is omitted or reversed. All 27 tokens and EOS match.
- wenet-librispeech-en: Both complete sentences preserve the first great sorrow of his life and the distinction between the loss of cotton itself and the fantasy, hopes and dreams built around it. The not so much qualification and final clause remain intact. No interpretation, omission or truncation is introduced. All 36 tokens and EOS match.

The canonical review check prints **SEMANTIC REVIEW ACCEPTED**. Full outputs,
source/model/audio/corpus bindings, review and completed receipt remain in
`../semantic/`. Numerical and semantic acceptance do not override failed timing
criteria or authorize source integration.

Actual Metal KernelWiki retrieval is in `wiki-retrieval.json` and `wiki-*.txt`.
The installed skill, knowledge README and optimization workflow were read.
Query `GQA shared K/V loads --limit 5` and attention,msl-programming,msl-optimization,
measurement gets with --follow-sources all completed. Observed revision
`3187b040f81d98873446cd7e9a8e1ea919eb802a` matches the reviewed version.
Manager native source hashes at MLX68cf2fddd8de5edd8ab3d926391772b2e2cedad8
were verified before reuse. The complete source IDs, versions and evidence
classes remain in retrieval outputs and `wiki-applicability.json`.

Attention supplied the inferred GQA reuse mechanism. The source-reported MSL
pages supplied explicit generated address spaces, bounded indexing, retained
outputs and synchronization rules. Relevant source IDs include
mlx-custom-metal-impl-0312,mlx-custom-metal-guide-0312,mlx-msl-utils-v0312 and
apple-threadgroup-sizing. Measurement supplied completion-boundary discipline.
The installed0.31.2doc has no force_fused. Newer APIs, M4/M5 timings, CUDA results
and unpublished local records were not treated as M2 performance evidence.

Recipe sdpa-layout-dispatch=HELD for inspecting actual layouts, selected generated
signature and evaluated geometry. Its CUDA speedup does not transfer.
attention-decode-kernel-swap=NOT_APPLICABLE to its literal CUDA-graph restriction;
its criticality caution prevents converting this local result into request savings.
attention-tile-quantization-not-bandwidth=NOT_APPLICABLE to its measured B200
occupancy mechanism; no M2 bandwidth or register diagnosis is inferred.
No new recipe is warranted by this one pipeline feasibility result with failed
local calibration. The exact source and full evidence preserve the mechanism.

`external-objects.json` records all56 original/replayed/timed/execution tensor
objects outside Git with URI,hash,size,producer and reproduction. The original
27captures total53670948bytes. New outputs have their own task namespace.
`process-closure.json` verifies all owned model commands terminated. The source
and local collection finished before dispatch+60minutes, and all quality/report
and handoff work stays within dispatch+90minutes,07:16:17UTC.

The first CPU custody audit incorrectly required the manager-owned PLAN.md to
remain unchanged. The manager had appended this task's startup observation. The
read-time hash and checker error are preserved; the corrected audit requires
immutable archives and source to stay unchanged and records mutable context
separately. No experiment data, source, acceptance criterion or draw was changed.
The corrected pre-handoff audit passes all116checks.

All explicit worker experiment requirements are complete. Request performance,
physical resource attribution and independent supervisor verification remain
outside this completed local experiment. Final publication uses the prescribed
campaign .state.lock through orchestrate.lock_run. The finalizer publishes this
report's marker, invokes canonical worker_handoff, saves actual stdout to
worker-handoff.log and writes completion-audit.json within the same CPU section.
The final audit distinguishes the complete experiment from its failed timing
criteria and confirms defaultOFF/archive_only. The supervisor owns subsequent
independent verification and archival; this worker does not dispatch a successor.

TASK-DONE asr-m2-op-gqa-layout

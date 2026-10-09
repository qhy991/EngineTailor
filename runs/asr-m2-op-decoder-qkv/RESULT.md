---
slug: asr-m2-op-decoder-qkv
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none observed in the fixed quality scope
metric_name: complete_text_attention_consumer_latency_ms
metric_before: 1.3880736691354103
metric_after: 1.5769676606735965
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=HELD;sdpa-layout-dispatch=HELD
direction_id: asr-m2-op-decoder-qkv
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact segmented QKV and full quality pass; the fixed complete-consumer comparison is locally_promising=false. Source remains archive-only and defaultOFF under the task contract; no request gain is admitted.
direction_evidence: runs/asr-m2-op-decoder-qkv/evidence/analysis.json,runs/asr-m2-op-decoder-qkv/evidence/collection-audit.json,runs/asr-m2-op-decoder-qkv/evidence/execution.json,runs/asr-m2-op-decoder-qkv/semantic/receipt.json
direction_reopen_trigger: A new manager-registered direction with changed measured preconditions and a prospectively qualified stability protocol, followed by separate whole-request admission and independent confirmation. Do not redraw this completed set unchanged.
summary: One committed segmented MSL QKV entry preserves all 707 original parameter owners;27 exact stock states and 19008 complete calls;3612 evaluated selected decode calls;gate/control/semantic PASS;mandatory STOP/defaultOFF/archive_only.
---

Completed the bounded experiment on `1fb1e285abf4a069cbda95f2f414f207cc60c4a4`, a child of immutable dispatch
`5be0df6839ed6bceebcf290a5d40d73a1602598c`. The disposition is STOP, default OFF, archive_only.
The implementation is correct for the tested contract. Public construction uses
native QKV; only explicit candidate construction selects this experiment.
No end-to-end speedup, source integration, target delivery, or search saturation is claimed.

Evidence paths below are relative to `runs/asr-m2-op-decoder-qkv/evidence/`.
Only engine.py, mlx_model.py, and msl_qkv_gemv.py are committed. This report and
runs/** remain uncommitted for independent supervisor verification and archival.

## Decision protocol

Memory: Read the current compiled contract first, then TASK, philosophy and
architecture, campaign OBJECTIVE/PLAN/coverage, decoder review and source bindings,
the path-profile and earlier MLP/GQA reports, recipes/INDEX and EXPERIENCE.
Historical failed controls and source outcomes remain unchanged. The previous
missing-handoff cases informed the final artifact checks, not the current verdict.
Read-time context hashes are in consulted.json. PLAN and coverage remain mutable
manager context; neither is treated as an immutable experiment input.

Evidence: Fresh stock TextAttention replay passed all 216 calls across 27 states.
The pooled 135 measured median is 2.285334 ms, with state medians
1.715667..5.983667 ms.
The earlier source-bound profile has full-attention medians 1.149833..1.202958 ms and
QKV/norm/RoPE prefix 0.633792..0.694250 ms. These overlapping diagnostic envelopes
are not additive recoverable time or GPU-busy attribution.

Hypothesis: One segmented submission can remove two projection constructions while
preserving original weight reads, reduction order, and the complete attention
consumer. Extra buffer arguments, pointer selection, metadata, and geometry output
can offset that saving. Native packed reuse was reviewed first. A separate packed
copy adds 469762048 bytes across 28 layers; rebinding removes original owners, and
N4096 changes native BM4 to BM8. This task preserves the original buffers and BM4.

Try: Implemented one fixed source mechanism after the exact native prerequisite.
Committed it before all candidate checks and timing. No subsequent runtime edit,
geometry sweep, graph, split-K, precision change, second fusion, or favorable redraw.

Judge: All 27 direct Q/K/V prechecks and complete attention/cache comparisons pass
bit-exactly. Every 19,008 timed complete output and cache comparison passes. AA is
FAIL and AB's own interval/state criteria are
FAIL; locally_promising=false.
Full-model quality passes, but this task never admits runtime source or request gains.

## Target and source

The target remains Qwen/Qwen3-ASR-1.7B at revision
d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2 applegpu_g14g,
17179869184 unified-memory bytes, macOS 15.7.3 and MLX 0.31.2. Torch 2.12.1,
Transformers 4.57.6 and qwen-asr 0.0.6 remain installed and unchanged.
The prescribed venv/checkpoint and dispatch CUDA_VISIBLE_DEVICES=0 are recorded in
environment.json. Every manual device process used orchestrate.lock_run with the
existing metal-measure.lock. Canonical semantic collection owned its own lock.
No concurrent model, package change, system setting change, or unrelated-app intervention occurred.

Six real clips, Chinese 3/English 3, batch 1, supplied language, empty context,
greedy max 256, EOS 151643/151645, and fresh request KV are unchanged. The oracle,
gate, suite, checkpoint, frozen originals, and registered benchmark remain intact.
Source guard and smoke pass. immutable-inputs.json and source-binding-check.json
bind the authoritative bytes; actual quality receipts also bind source and corpus.

The MSL entry uses BM4/BN1/SM1/SN32/TM4/TN4, TG128, 16 rows/group and 256 groups:
128 Q groups, 64 K groups, 64 V groups. Grid 32,768 threads covers every row once.
Each lane processes four adjacent terms in each of 16 K128 blocks, accumulates FP32,
reduces at shuffle offsets 16,8,4,2,1, and stores original BF16 rounding.
Weight/output selection is uniform within each group. All inputs are generated
device BF16 pointers. Original strides arrive as constant int64 arrays; physical
address arithmetic uses size_t. Local row/column indices are proved bounded.
All 84 actual decoder QKV weights have strides [2048,1], and captured normalized
hidden inputs have strides [2048,2048,1]. No hidden continuity copy is requested.

Original Q/K norms, both RoPE calls, cache update/growth, native SDPA, output layout,
and output projection remain in the complete consumer. The preceding input norm
remains outside. Native prefill and unsupported shapes use original projections.
The earlier MLP reduction source supplied the arithmetic pattern, while its BM8
geometry and activation epilogue are excluded. Native binary shader selection is
source-inferred from pinned MLX 68cf2fddd8de5edd8ab3d926391772b2e2cedad8, not profiled.
Authored/generated source and templates remain in authored.metal,generated.metal,
collect-run.log and source.patch. Actual evaluated geometry is [128,4,32,256] in
all 256 groups. API selections are not physical dispatch or instruction counts.

All 707 original parameter owners, pointers, values, shapes, and strides match
before/after preparation and after collection. Private Python array traversal,
including callable closures, finds 707 parameter arrays and zero other model arrays.
Packed/prepared weight bytes=0. Producer factory preparation took 1.761875 ms.
Active MLX bytes stayed 4,076,133,640 to 4,076,133,640 at preparation.
The first producer construction/evaluation took 520.464541 ms,
including generated-source logging and JIT, so it is not isolated compiler time.
Each candidate call allocates three BF16 outputs totaling 8192 bytes and a 4,096-byte
geometry output. The geometry cost remains in the candidate path.

Measured MLX allocator maxima in the retained-quartet draw are
native peak 4145626388 bytes / active max 4143516936 bytes,
candidate peak 4145634580 bytes / active max 4143516936 bytes.
These are live allocator observations with increasing quartet retention, not a
causal memory difference or measured DRAM traffic. Register use, occupancy, spills,
vector instructions, physical dispatch count, and hardware limiter remain unknown.

## Captures, replay, and fixed draw

Capture ran all six complete official trajectories at immutable stock HEAD.
It selected layers 0,13,27 on each first decode and qwen-en pre-update offsets 255,256,257.
The 27 states preserve suite order, trajectory order, and layer order. Each external
object contains the normalized hidden input, original Q/K/V projections, full
pre-update cache, complete output, and full post-update cache. Metadata records
actual shape, BF16 bits, strides, pointer identity, offsets, capacity, and hashes.
Host uint16 copies completed before the original consumer could donate or mutate
cache storage. Saved pre/post prefixes and unused tails independently agree.
Original bits are not reconstructed through a floating-point conversion.

The native prerequisite retained 3 warmups + 5 measurements for each state,216 calls.
Every output, full cache, metadata, and hidden input matched exactly. All 216 saved
complete outputs are independently checked in custody-audit.json. Native timing
sum is 644.840095 ms; this is not a multiplied geometric mean.
The immutable original method's AST matches Git and supplies both AA labels and A.
B executes the committed candidate. Both use one resident model's original weights.

Before each call, the same hidden input and full pre-update cache are reconstructed
from retained bits and materialized outside timing. Timing includes fresh graph
construction, all TextAttention operations, any cache growth, full output/state
evaluation, and synchronization. An already-updated cache is never reused.
State identities and all 19,008 expected rows were frozen before sampling.
Each state runs AA then AB; each series has 4 ABBA warmup arms and 10 alternating
ABBA/BAAB quartets. Each arm averages 8 calls, with positions 0,1,2,3 executed once per
cycle. All 32 complete outputs, cache storage, and inputs survive until quartet end.
All complete comparisons, output serialization, and log writes follow the 32 intervals.
No per-cycle validation occurs. All 32 results are released before the next quartet.
This is the prospectively changed arrangement, not a redraw of the earlier encoder set.

The draw ran from 2026-10-09T07:39:24.475623+00:00 to 2026-10-09T07:42:22.968276+00:00.
Its available 2505.524 seconds exceeded the required 1920 second
allowance before the dispatch+50 minute cutoff. It completed 19,008 calls, including
17,280 measured and 1,728 warmup calls, and 2,376 arm means. Arithmetic timing sum is
36771.464119 ms. Every sample is retained without trimming,
normalization, optional timing-based stopping, resumption, or replacement.
Every timed full cache was compared elementwise against the retained expected
storage. Hashes bind those successful comparisons to external original bytes;
repeated cache bytes are not redundantly stored. All timed attention outputs are
saved externally and independently rechecked. collection-audit.json reconstructs
every source/label/order/cycle/position, arithmetic arm mean, and complete output.

For each state/quartet, the statistic is mean(logBarmmeans)-mean(logAarmmeans).
Each quartet averages its27 state contrasts equally. The interval uses n=10, df=9, 
t=1.8331129326536335 and sample SD/sqrt10. State guards use all 20 measured arm means
per label. AA requires its interval to contain 0, aggregate ratio in[1/1.03,1.03],
and every state median ratio in that band. AB requires AA PASS,upper95log<0,
and every state median ratio<=1.03. There is no positive effect-size floor.

| Series | Aggregate A ms | Aggregate B ms | B/A | 90% log interval | State guard failures |
|---|---:|---:|---:|---|---:|
| AA | 1.421758214 | 1.421811176 | 1.000037251335 | [-0.029938965416, 0.030013466699] | 23/27 |
| AB | 1.388073669 | 1.576967661 | 1.136083549266 | [0.098618720702, 0.156555008265] | 25/27 |

AA criteria: {"all_state_bands": false, "interval_contains_zero": true, "aggregate_band": true}. AB criteria: {"all_state_bands": false, "upper95_log_lt_zero": false}.
Failed AA leaves AB exploratory. Its point estimate is not a calibrated speedup or causal slowdown.
No local result establishes whole-request savings. Host load 39.07 on 8cores and active unrelated applications were observed before the draw. These observations do not identify the source of variation.

| State | AA median B/A | AB native median ms | AB candidate median ms | AB median B/A |
|---|---:|---:|---:|---:|
| qwen-zh-T1-L0 | 1.048839 | 1.369531 | 1.656589 | 1.209603 |
| qwen-zh-T1-L13 | 0.954618 | 1.635154 | 1.527998 | 0.934467 |
| qwen-zh-T1-L27 | 0.858156 | 1.961979 | 2.047844 | 1.043764 |
| funasr-zh-T1-L0 | 1.162437 | 2.652435 | 3.177122 | 1.197814 |
| funasr-zh-T1-L13 | 1.078132 | 3.215307 | 3.772037 | 1.173150 |
| funasr-zh-T1-L27 | 0.805444 | 1.783294 | 1.811724 | 1.015942 |
| wenet-aishell-zh-T1-L0 | 1.051129 | 1.489490 | 1.734203 | 1.164293 |
| wenet-aishell-zh-T1-L13 | 0.847693 | 1.260169 | 1.475497 | 1.170872 |
| wenet-aishell-zh-T1-L27 | 1.011485 | 1.020557 | 1.188003 | 1.164072 |
| qwen-en-T1-L0 | 0.862485 | 1.477248 | 1.608419 | 1.088795 |
| qwen-en-T1-L13 | 0.794112 | 1.001854 | 1.114836 | 1.112773 |
| qwen-en-T1-L27 | 1.037325 | 0.930159 | 1.158219 | 1.245184 |
| qwen-en-T42-L0 | 1.016340 | 1.342982 | 1.504839 | 1.120521 |
| qwen-en-T42-L13 | 1.047121 | 1.501383 | 1.618383 | 1.077928 |
| qwen-en-T42-L27 | 0.936538 | 1.945091 | 2.037563 | 1.047541 |
| qwen-en-T43-L0 | 0.983249 | 1.505086 | 1.750224 | 1.162873 |
| qwen-en-T43-L13 | 1.057897 | 1.221737 | 1.399182 | 1.145240 |
| qwen-en-T43-L27 | 1.068689 | 1.329854 | 1.394474 | 1.048592 |
| qwen-en-T44-L0 | 1.107565 | 0.948255 | 1.249781 | 1.317980 |
| qwen-en-T44-L13 | 0.998698 | 0.921242 | 1.159266 | 1.258372 |
| qwen-en-T44-L27 | 1.034880 | 1.119859 | 1.378461 | 1.230923 |
| whisper-jfk-en-T1-L0 | 1.055158 | 1.029560 | 1.146737 | 1.113813 |
| whisper-jfk-en-T1-L13 | 0.899039 | 0.961232 | 1.084763 | 1.128513 |
| whisper-jfk-en-T1-L27 | 1.109629 | 0.909016 | 1.086607 | 1.195366 |
| wenet-librispeech-en-T1-L0 | 1.073011 | 0.859917 | 1.114060 | 1.295543 |
| wenet-librispeech-en-T1-L13 | 0.893668 | 0.941167 | 1.101930 | 1.170812 |
| wenet-librispeech-en-T1-L27 | 0.944939 | 0.934049 | 1.077922 | 1.154031 |

## Full quality and execution

A separate complete original-trajectory observation proved 3,612 evaluated selected
MSL decode calls and 168 native prefill calls. All 28 layers across 129 decode steps
produced complete Q/K/V and attention outputs, saved externally. Every geometry
output was evaluated and checked. Six dependency graphs connect CustomKernel
outputs to the original output Matmul. Fresh cache starts and exact increments
are recorded. Execution proof does not rely on a selection flag or call count alone.

The registered candidate gate prints GATE PASS,134/135, zh 27/27, en 107/108.
Stock capture scores the same 134/135; qwen-en teacher step 0 remains the original
mismatch. The separate corrupt control prints CONTROL PASS after rejecting 0/135.
The exact commands, exits, PIDs, timestamps, source SHA, and full logs are retained.
No gate timing or unrelated whole-request benchmark replaces the operator metric.

Canonical semantic collection compares this exact candidate against the campaign's
frozen original 5be0df6/public outputs without regenerating them. I read all six
complete original/candidate raw texts, transcripts, token lists, and stopping records.
Reviewer: Codex /root worker asr-m2-op-decoder-qkv. Each comparison is a regression
judgment against the original, not a claim that the original is factual gold.
The named reasons are:

- qwen-zh: identical. Both complete transcripts say that transactions nearly stagnate, preserving 甚至 and 几乎. No qualifier, punctuation, or phrase changes. All eight tokens and EOS agree.
- funasr-zh: identical. Both complete transcripts invite everyone to experience the speech recognition model released by 达摩院. The institution, invitation, and model type are unchanged, with no added or omitted phrase. All twelve tokens and EOS agree.
- wenet-aishell-zh: identical. Both outputs retain the complete attribution 广州市房地产中介协会分析 and its punctuation. The short fragment already appears in the frozen original. The candidate adds no new truncation or entity change; all seven tokens and EOS agree.
- qwen-en: identical. Read both complete transcripts, including the opening interjections, the statement that he was not yet popular when the speaker began listening, the negation about solo music doing well, and the contrast with writing successfully for others. Every clause and the original awkward but and wording are unchanged. Both have 46 greedy tokens and EOS; the independent official teacher trajectory has 45 tokens.
- whisper-jfk-en: identical. Both complete clauses retain the address to fellow Americans, the ask not negation, and the reciprocal country/citizen roles. Neither clause is shortened or reversed. All 27 tokens, punctuation, and EOS agree.
- wenet-librispeech-en: identical. Both sentences retain the first great sorrow and the qualification that it was not so much the cotton itself as the fantasy, hopes, and dreams around it. The complete final clause remains. No new claim, omission, or truncation appears; all 36 tokens and EOS agree.

The actual canonical --check-review prints SEMANTIC REVIEW ACCEPTED. Full pairs,
source/model/audio/corpus hashes, review, and completed receipt remain in ../semantic/.
Numerical and semantic PASS do not override local calibration or archive-only policy.

## Knowledge, recipes, and custody

Used the installed Metal KernelWiki skill, README, and optimization workflow.
Actual query "MSL GEMV projection launch --limit 5" and msl-programming,
msl-optimization,gemm-moe retrievals with --follow-sources are preserved in full.
Observed revision 3187b040f81d98873446cd7e9a8e1ea919eb802a matches the reviewed revision.
wiki-applicability.json records the page/source IDs, versions, evidence classes,
and M2 boundaries. Relevant IDs include mlx-custom-metal-impl-0312,
mlx-custom-metal-guide-0312,mlx-msl-utils-v0312,apple-msl-compute-tech10580,
and apple-threadgroup-sizing. Source-reported patterns informed address spaces,
strides, legal geometry, and full consumer validation. M4/M5 timings, newer APIs,
and unpublished artifact_refs are not M2 speed or instruction evidence.
The Wiki, environment, and packages were not changed.

projection-weight-fusion=HELD for reviewing sibling projection reuse and preserving
owners/rounding while checking the downstream consumer. Its CUDA/M4 gains do not
transfer. sdpa-layout-dispatch=HELD for actual layout/signature/selection checks;
native SDPA and its 4D GQA layout are preserved. Neither HELD means a speed win.
No new recipe is justified by a single implementation with no admitted gain.

The first collector startup failed on the copied method's unresolved KVCache
annotation before any model or draw. collect.log preserves the error. Supplying
the unused annotation name left the exact method body unchanged; collect-run.log
contains the only draw. A CPU address-audit filter was narrowed from all attention
weights to the actual decoder path. The first CPU statistical auditor was stopped
because it repeatedly spawned Git; the successor caches the same HEAD once.
The original audit log and correction record remain. These tooling corrections
changed no runtime source, acceptance rule, sample, output, or fixed schedule.

external-objects.json retains 83 tensor objects totaling 224785990 bytes
outside Git, with URI, hash, size, producer hashes, and reproduction instructions.
All source/raw data/generated MSL/analysis/quality artifacts are retained in runs/.
The runtime source is unchanged since the candidate commit. The source/draw
finished before 08:21:10 UTC and the hard task deadline is 09:01:10 UTC.
Process-closure.json verifies owned model processes exited. Remaining unknowns
are request performance and hardware resource attribution; independent supervisor
verification and archival remain the supervisor's responsibility.

Every required worker experiment stage is complete. Terminal publication uses
orchestrate.lock_run and the absolute campaign .state.lock. Its CPU-only finalizer
publishes this report, invokes canonical worker_handoff, records actual stdout in
worker-handoff.log, and writes completion-audit.json in the same bounded section.
The completion audit proves task completion separately from failed or unadmitted
performance. No source promotion, new worker dispatch, or remote push occurs.

TASK-DONE asr-m2-op-decoder-qkv

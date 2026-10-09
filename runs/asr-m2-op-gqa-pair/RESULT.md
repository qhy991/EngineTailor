---
slug: asr-m2-op-gqa-pair
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: candidate decode cannot launch the required TG1024; candidate numerical and semantic quality remain unknown
metric_name: complete_sdpa_projection_consumer_latency_ms
metric_before: 1.46175
metric_after:
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: attention-decode-kernel-swap=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE
direction_id: asr-m2-op-gqa-pair
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The one committed paired-query kernel requires TG1024 but its compiled Metal pipeline reports a maximum of896 threads; first candidate output and registered quality commands fail before scoring. No fixed comparison started.
direction_evidence: RESULT.md,runs/asr-m2-op-gqa-pair/evidence/implementation-blocker.json,runs/asr-m2-op-gqa-pair/evidence/collect.log,runs/asr-m2-op-gqa-pair/evidence/native-audit.json,runs/asr-m2-op-gqa-pair/evidence/quality-commands.json,runs/asr-m2-op-gqa-pair/evidence/semantic-check.log
direction_reopen_trigger: A new manager-authorized task with concrete compiler/resource evidence for a legal paired-query implementation at its prospectively fixed geometry; then fresh output, execution, quality and fixed timing evidence. Do not infer impossibility of GQA sharing from this pipeline limit.
summary: Captured27real stock states and216exact native prerequisite calls; committed one paired-query TG1024 implementation; pipeline limit896 blocks all candidate outputs, local sampling and full quality; FAIL defaultOFF archive_only.
---

The bounded task terminates **FAIL / PARKED / IMPLEMENTATION_BLOCKED**, with
**defaultOFF / archive_only**. Candidate **ff1db118a7ee9f460dc4cce68463b6d6709204a1** is the only worker commit,
child of immutable dispatch **5be0df6839ed6bceebcf290a5d40d73a1602598c**. The first candidate evaluation raised:

```
ValueError: Thread group size (1024) is greater than  the maximum allowed threads per threadgroup (896).
```

This is an observed pipeline launch constraint. It does not establish a numerical
regression, a performance loss, an M2-wide threadgroup limit, or impossibility of
shared K/V loads. Candidate correctness and request performance remain unknown.
The TASK requires this compiler/resource limit to be recorded as an implementation
blocker and prohibits a second geometry. No alternate geometry, second mechanism,
source correction, timing pilot or draw was attempted. The registered candidate
gate and control both exited1 at the same launch failure; neither printed PASS or
produced a complete score. `gate: FAIL` records failure of the required command,
not a completed below-threshold numerical score. No source is eligible for adoption.

All artifact paths below are relative to `runs/asr-m2-op-gqa-pair/evidence/` unless
prefixed with `../semantic/`. Root RESULT and all run evidence are uncommitted.

The decision protocol was **memory -> evidence -> hypothesis -> try -> judge**.
Memory supplied the unchanged-control and handoff cautions. Current contracts and
archived files were checked before reuse. Read the campaign OBJECTIVE, PLAN and
OPTIMIZATION-COVERAGE, manager GQA review/retrieval, all five required historical
RESULT files, recipe index/EXPERIENCE and the profiling skill. Their hashes are in
`consulted-evidence.json`. The earlier TG256 experiment changed key partitions;
its archived code/results remain unchanged and none of its graph/residual paths
was restored. Its capacity-mask arrays were not reused as current stock fixtures.
The historical complete-attention medians1.149833..1.202958ms are nested diagnostic
walls, not additive request headroom or measured physical bandwidth.

Pinned MLX source assigns each native query head one group, with query_head/2
selecting the shared KV head. The hypothesis was that one group computing both
queries could reuse K/V fragments while preserving BN32, lane width32 and the
per-query arithmetic. Extra live accumulators and fewer groups could offset any
benefit. The trial authored that single mechanism after the stock prerequisite,
committed it before candidate checks, then stopped at the observed resource limit.
The hypothesis's latency sign is untested. `decision-protocol.txt` records this
sequence; `analysis.json` explicitly leaves AA, AB and candidate latency null.

The fixed target remained Qwen/Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16, Apple M2 with
17179869184 bytes unified memory, applegpu_g14g, macOS15.7.3 and MLX0.31.2.
The prescribed venv and local checkpoint were used, with dispatch lease
`CUDA_VISIBLE_DEVICES=0`. Every manual device command used `orchestrate.lock_run`
with `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; the canonical
semantic collector acquired its own lock without nesting. One model loaded at a
time. No package, system setting, unrelated process, audio, language hint, precision,
greedy max256, EOS151643/151645, fresh-request KV, oracle or frozen original changed.
`environment.json`, `quality-commands.json` and `../semantic/request.json` bind this.

Before source edits, `capture.py` replayed all six complete official trajectories
at stock HEAD. The observed predictions scored134/135, zh27/27 and en107/108 under
the original scorer; the single qwen-en prefill mismatch is unchanged baseline
behavior. This baseline score is not a candidate gate receipt. The panel contains
first-decode states at layers0/13/27 for each case, plus those layers at qwen-en
live lengths256,257,258, for27 distinct states in suite order. The three additional
qwen-en lengths follow that case's first-decode states. Each record binds teacher
step/token, live length, capacity, source and original corpus/suite/model hashes.

Each capture retains Q, live K/V after the original cache update, native SDPA,
complete original output projection, and both full K/V backing snapshots. Actual
BF16 values, pointers, shapes, element strides and live-to-backing offsets are
in `capture.json`; tensors are outside Git. Q strides are[2048,128,2048,1]. K/V
strides are[262144,32768,128,1] at capacity256 and[524288,65536,128,1] at capacity512,
with zero live-to-backing byte offsets. Snapshot `copy.copy` wrappers and the
same-itemsize CPU uint16-view/DLPack export preserve original BF16 bits. The nine
archived proof/source files and installed header were rehashed in
`reuse-binding.json`. Native replay after complete trajectories proves the retained
snapshots still contain their original values. Saved uint16 arrays are original
bits, not numeric FP32 conversions presented as storage.

All27 native replays exactly matched both captured outputs and preserved every
Q/K/V bit. Each state ran three warmup and five measured complete calls, retaining
all216 observations,81 warmup and135 measured. The local boundary starts at the
captured Q/K/V and includes native SDPA, original transpose/reshape and output
projection, evaluation and synchronization. Original cache updates precede this
local boundary. `native-calls.jsonl`, `native-prerequisite.json` and
`native-audit.json` retain and independently recount all records, state medians,
original bit hashes and saved live-prefix/backing agreement.

The pooled native measured median is **1.461750ms**. The27 state medians range
**0.772542..3.000125ms**. These are complete host walls, not pure GPU time, a stable
paired effect, or additive request savings. `metric_after` is deliberately empty.

| Case / live KV length | Layer 0 ms | Layer 13 ms | Layer 27 ms |
|---|---:|---:|---:|
| qwen-zh / 74 | 2.693833 | 2.927667 | 2.020208 |
| funasr-zh / 91 | 1.427416 | 1.622417 | 0.869542 |
| wenet-aishell-zh / 75 | 1.159125 | 1.672750 | 1.617792 |
| qwen-en / 215 | 1.282250 | 0.772542 | 3.000125 |
| qwen-en / 256 | 1.956667 | 1.854500 | 1.842333 |
| qwen-en / 257 | 1.095167 | 0.908792 | 1.235625 |
| qwen-en / 258 | 0.829709 | 1.518083 | 1.112625 |
| whisper-jfk-en / 162 | 1.424792 | 1.359584 | 1.093375 |
| wenet-librispeech-en / 133 | 1.070542 | 1.461750 | 1.215750 |

The three committed files are `engine.py`, `mlx_model.py` and
`msl_attention_gqa.py`. Public construction leaves native attention selected;
explicit candidate construction enables the helper only for BF16
B1/Hq16/Hkv8/M1/D128 and live lengths74..258, with the original no-mask decode
semantics. Other inputs use native attention. QKV projections, normalization,
RoPE, cache update and output projection remain original. `unchanged-source-proof.json`
checks identical ASTs for KVCache, audio attention/encoder and decoder classes;
`guard.log` confirms judges and oracle are untouched.

The helper requests grid(1024,8,1), threadgroup(1024,1,1): eight groups and8192
threads. Each lane handles four adjacent D elements and each group carries two
independent FP32 score/max/sum/output chains, reading each source K/V fragment once.
The native32-key partition schedule, fast exponential, SIMD reductions, division
and BF16 output cast are retained in authored code. This is source intent, not
verified candidate arithmetic. No evaluated candidate output exists.

Source-declared shared scratch is8704bytes per group versus4352 in the pinned
single-query source. Query/output arrays each double their logical scalar count;
this is not a measured register count or spill diagnosis. The helper adds a
128-byte geometry output per call and a4-byte scale scalar, included in the
intended consumer boundary. There are no persistent copied weights or prepared
expanded KV tensors. `ensure_row_contiguous=False` passes original strides.
The geometry buffer would report actual group/SIMD widths, but it never evaluated.
`authored.metal`, `generated.metal`, `source.patch` and the verbose log retain
source/signature/templates. The pipeline reported maximum896 before dispatch;
no silently reduced group was accepted. `custom_kernel.cpp` shows the pinned
`maxTotalThreadsPerThreadgroup` check. The cause of that resource limit was not
isolated by register, occupancy or instruction measurements.

`collect.py` restores saved bits/layouts and uses one model's identical original
projection objects for A and B. It reached the first candidate launch after its
first native replay assertion. The candidate failed before any complete candidate
precheck record was written. In particular, new restoration pointer metadata was
not durably saved before this failure and is explicitly incomplete. The fixed
27-state AA/AB protocol was never entered: **0/19008 calls**, including0/17280
measured and0/1728 warmup. There is no draw-start record, raw timing file, AA
calibration, AB ratio, interval or speed claim. The32-minute sampling feasibility
check was not reached. Preserved collector/analyzer scripts describe the original
registered schedule; their presence does not claim collection. No interruption
was resumed and no completed control was redrawn.

The separate model observation completed only the first case's28 native prefill
attention calls, then failed at the first decode evaluation with the same896
limit. Its first decode dependency graph contains the selected CustomKernel and
original projection, but construction is not execution proof. **0/3612 MSL calls
have evaluated-output proof**. All-six-case native prefill and complete candidate
cache behavior remain unproved. `execution-incomplete.json` retains the partial
observation. The external execution array was preallocated with zero valid rows;
`external-objects.json` labels it as an incomplete allocation, never output evidence.

Fresh canonical candidate gate, corrupt control and semantic collection all
exited1 at this resource error. `quality-commands.json` records actual commands,
PIDs, source and start/end times; full stdout remains in their logs. Semantic
collection reused this campaign's frozen originals and failed before producing
candidate answers or a completed receipt. The CPU canonical `--check-review`
also exited1: `collection must have a completed receipt`. No canonical semantic
PASS is claimed. I read all six complete original texts, token lists and EOS
records. `semantic-review-incomplete.json` records Codex /root judgments of
uncertain for every case because all six candidate transcripts/stopping records
are missing. It explicitly covers the Chinese qualifiers/invitation/attribution,
the long English negations and writing contrast, both JFK clauses, and the
LibriSpeech cotton/fantasy contrast. Original correctness is not rejudged and
missing candidate evidence is not labeled equivalent.

Actual Metal KernelWiki use is retained in `wiki-retrieval.json`, `wiki-*.txt`
and `wiki-applicability.json`. Read installed skill, knowledge README and workflow;
queried `GQA shared K/V loads --limit 5`; retrieved attention, msl-programming,
msl-optimization and measurement, each with `--follow-sources`. Observed revision
`3187b040f81d98873446cd7e9a8e1ea919eb802a` matches the reviewed revision. The manager's
native SDPA source hashes at MLX`68cf2fddd8de5edd8ab3d926391772b2e2cedad8` also match.
Page/source IDs, versions and evidence classes are retained. Attention/measurement
are inferred workflow guidance; the MSL pages are source-reported, with official
MSL/custom-kernel documents. Applicable IDs include mlx-custom-metal-impl-0312,
mlx-custom-metal-guide-0312, mlx-msl-utils-v0312 and apple-threadgroup-sizing.
The newer force_fused API, M4/M5 timings, unpublished local records and CUDA
hardware conclusions were not adopted. The Wiki and environment were not updated.

Recipe outcomes are concrete. `sdpa-layout-dispatch=HELD` for checking actual
shape/layout, selected source and launch legality; its CUDA speedup does not
transfer. `attention-decode-kernel-swap=NOT_APPLICABLE` to its literal CUDA graph
restriction, with its criticality caution retained.
`attention-tile-quantization-not-bandwidth=NOT_APPLICABLE` to its measured B200
occupancy mechanism; no M2 bandwidth/occupancy diagnosis was inferred. No new
recipe is warranted by one pipeline-specific limit. Source and generated artifacts
are archived evidence, not a new maintained runtime recommendation.

CPU smoke before edits, after edits and at finish passed. Final source guard passed.
No source changed after the candidate commit. The27 capture objects total53670948
bytes outside Git, with URI/hash/size, producer and reproduction records; the
separate failed observer allocation is retained and clearly marked. All owned
model jobs exited and their recorded processes are absent in `process-closure.json`.
Source/local work stopped at05:14:10UTC, well before the dispatch+60-minute cutoff
06:06:12UTC; the90-minute hard cap is06:36:12UTC. Quality, reporting and handoff
remain within the original cap. No runtime source enters main from this worker.

Remaining experiment requirements are explicitly incomplete:27 candidate output
checks and restoration custody;19008 local comparison calls and their AA/AB
judgment;3612 evaluated selected MSL calls and all-case prefill/cache observation;
completed registered numerical gate/control; six candidate transcripts, semantic
comparison and accepted review. These are consequences of the TASK's required
compiler-blocker disposition, not passed checks or a smaller substitute success.
The terminal failure handling, report and source/evidence custody are completed
through canonical `worker_handoff` and the actual final `completion-audit.json`.
The direction stays parked. A manager-owned successor needs concrete legal
resource/geometry evidence and fresh qualification; this worker does not dispatch it.

TASK-DONE asr-m2-op-gqa-pair

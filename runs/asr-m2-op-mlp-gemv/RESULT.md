---
slug: asr-m2-op-mlp-gemv
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none observed in the fixed quality scope
metric_name: complete_mlp_consumer_latency_ms
metric_before: 2.665976699167899
metric_after: 3.1953260358191047
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE;projection-weight-fusion=HELD
direction_id: asr-m2-op-mlp-gemv
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One fixed dual GEMV SwiGLU MSL producer is correct on the bounded scope; the complete local draw fails AA calibration and AB criteria. Mandatory archive-only defaultOFF disposition; request gain remains unknown.
direction_evidence: RESULT.md,runs/asr-m2-op-mlp-gemv/evidence/analysis.json,runs/asr-m2-op-mlp-gemv/evidence/collection-audit.json,runs/asr-m2-op-mlp-gemv/evidence/execution.json,runs/asr-m2-op-mlp-gemv/evidence/gate.log,runs/asr-m2-op-mlp-gemv/evidence/control.log,runs/asr-m2-op-mlp-gemv/semantic/review.json
direction_reopen_trigger: A new manager-registered mechanism justified by concrete native dispatch or resource evidence, with prospectively qualified local controls and a separate E2E admission task plus independent confirmation. Preserve this fixed draw without unchanged retry.
summary: One committed MSL mechanism;18real stock states,1584fixed complete-MLP calls and all outputs exact;3612selected real-ASR MSL calls;gate/control/semantic PASS;no admitted speed gain.
---

Completed the bounded experiment on **e696d1d67d31e3f39e178686dcd88e5f163d95cb**, child of immutable stock
**5be0df6839ed6bceebcf290a5d40d73a1602598c**. **STOP / archive_only / default OFF** is the TASK's required
disposition and agrees with the observed non-promising local result. The
implementation is correct for the tested contract. Public remains native MLX;
only explicit `Engine(variant="candidate")` selects this archived experiment.
No end-to-end gain, integration, deployment qualification or saturation is claimed.

Evidence references below are relative to `runs/asr-m2-op-mlp-gemv/evidence/`, except `../semantic/`.
Only the three authorized runtime files are committed. Root RESULT.md and runs/**
remain uncommitted for the supervisor. Independent supervisor verification and
archival are separate lifecycle steps.

## Memory -> evidence -> hypothesis -> try -> judge

**Memory.** Prior handoff failures establish why gate PASS cannot end this task.
Current compiled contract and live files govern all choices; historical metrics
are cited context, never substituted measurements. Read the required philosophy,
architecture, campaign OBJECTIVE/PLAN/coverage/phase0/wiki evidence and all three
recipes. `consulted-evidence.json` binds these reads. Prior native concatenation
and graph trials remain unchanged; none of their source mechanisms was restored.

**Evidence.** The source-bound historical profile reaches 3612 decode MLP calls,
with complete-MLP diagnostic medians1.464583..1.481625ms and nested front
medians0.892..0.916ms. Those walls are not additive recoverable E2E cost.
The earlier native concatenation had mixed9/18local signs; its later request
comparison and controls did not admit a win. Installed Linear uses `x @ weight.T`;
installed SiLU already uses `mx.compile(shapeless=True)`. Both files are copied
and hashed in `native/installed-manifest.json`.

**Hypothesis.** One dual GEMV can share input loads and remove intermediate
producer outputs/submissions while preserving the original BF16 arithmetic
boundaries. Weight reads and native down remain necessary; a lower source node
count does not establish lower latency. No measured M2 bandwidth roofline,
instruction mix, register/spill attribution or thermal cause is asserted.

**Try.** Chose one mapping from pinned native MLX dispatch before measurement,
implemented it once and committed before candidate prechecks, timing and quality.
No compile fix, second geometry, sweep or source change followed that commit.
Captured18 actual original-source first-decode inputs and complete outputs;
ran the exact fixed local set and fresh full-model quality.

**Judge.** All18prechecks and1584warmup/measured complete outputs are bit-exact.
AA calibration fails; AB also fails its prospective conditions. Quality passes
but cannot authorize speed admission. Full request gain remains unknown.
`decision-protocol.txt` retains the compact decision record.

## Target, selected source and fixed geometry

Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec,
original BF16; Apple M2 applegpu_g14g,17179869184unified-memory bytes,
macOS15.7.3; MLX0.31.2,torch2.12.1,transformers4.57.6,qwen-asr0.0.6.
`environment.json` records the prescribed venv/model path and dispatch lease
CUDA_VISIBLE_DEVICES=0. Every device process used the global Metal lock through
`orchestrate.lock_run`; canonical semantic collection owned its own lock.
No packages, system settings, unrelated applications, oracle, corpus or benchmark
implementation were changed. Six real clips,zh3/en3,B1,language hints,empty
context,greedy max256,EOS151643/151645 and fresh request KV remain fixed.

`native/manifest.json` preserves exact source URLs/copies/hashes at
MLX68cf2fddd8de5edd8ab3d926391772b2e2cedad8. The actual native source is
`mlx/backend/metal/kernels/gemv.metal` with Steel utility support, selected by
`matmul.cpp::gemv_axbpy`; the initially guessed Steel/gemv/gemv.h URL returned404
and is retained as an unsuccessful lookup. The source-selected M1,N6144,K2048
mapping is **BM8/BN1/SM1/SN32/TM4/TN4**,192groups of256threads,32outputs/group.
The candidate uses the same four adjacent K values per lane,16K blocks and
shuffle-down16/8/4/2/1 reduction tree for both projections. Requested MLX grid is
**(49152,1,1)**,threadgroup **(256,1,1)**,template T=bfloat16.

The producer explicitly rounds each gate/up result to BF16, uses the native
Sigmoid expression including BF16 exp/return semantics, rounds SiLU to BF16,
then rounds its multiplication with up to BF16. Native down receives that
6144-wide result unchanged. Selection is restricted to BF16 B1,M1,D2048 and
6144x2048 gate/up weights; strides are explicit in the generated signature.
`ensure_row_contiguous=False` avoids an implicit input-contiguous conversion.
Public and prefill execute the original return expression. Generation, attention,
KV and residual scheduling are unchanged. `source.patch` preserves the exact delta.

**Weight preparation/copies/persistent added weight bytes:0.** Original gate/up/down
arrays remain owned by the original modules; no concatenation, parameter mutation,
model duplication or persistent activation cache exists. Logical gate+up weight
payload is50331648bytes per layer; the complete consumer also reads the25165824byte
down table. These are logical tensor sizes, not measured DRAM traffic.
Authored and generated MSL, full generated buffer signature and evaluated outputs
are in `authored.metal`, `generated.metal`, `collect.log` and external objects.
No profiler-based hardware instruction or occupancy claim is made.

## Actual Wiki and recipe use

Applied metal-kernelwiki by reading SKILL.md,README and optimization workflow,
running query `GEMV SwiGLU SIMD --limit 5` and `get --follow-sources` for all five
required pages. Exact commands/full outputs are preserved. Observed Wiki revision
**3187b040f81d98873446cd7e9a8e1ea919eb802a** matches the reviewed revision; no update.

| Pages/source IDs | Evidence and version | Applied boundary |
|---|---|---|
| msl-programming,msl-optimization; mlx-custom-metal-impl-0312,mlx-custom-metal-guide-0312,mlx-msl-utils-v0312,apple-msl-spec-41 | documented/source-reported; MLX0.31.2 source and MSL4.1 document | Actual generated device pointers,strides,full SIMD participation and fixed work; no4.1-only API or inferred vector instruction |
| gemm-moe,msl-matrix; mlx-metal-matmul-host-0312,mlx-steel-mma-0312,mlx-splitk-pr,mlx-gather-tiling-pr | source-reported/inferred | M1 GEMV selected from exact source; no padded8x8 matrix route,M5 NAX or MoE gather substitution |
| mlx-swiglu; mlx-silu-0312,mlx-sigmoid-metal-0312,mlx-bf16-math-0312,mlx-compiled-metal-0312,local-mlx-swiglu-20261007 | native0.31.2 source; M4 local record only context | Preserve already compiled SiLU and every BF16 seam; no activation-only timing or all-FP32 epilogue |

M4/macOS27/MLX0.31.2 local primitive records, unpublished artifact_refs, M5 features
and0.32.3 live docs are not M2 speed or binary-dispatch evidence. No external local
record was replayed. Full source IDs and applicability are in `wiki-retrieval.json`.

- **single-launch-bytes-set-the-bandwidth-roofline — NOT_APPLICABLE** to quantitative
  headroom: no measured M2 transfer-size roofline exists. Its warning is retained;
  no B200 bandwidth ratio or fixed-cost estimate is transferred.
- **vendor-gemm-reshape-problem-not-substitute-kernel — NOT_APPLICABLE** to its CUDA
  instruction/bandwidth mechanism. Inspected and reused native reduction structure
  and native down; did not repeat the previously tested wider native GEMM.
- **projection-weight-fusion — HELD** for the same-input structural opportunity and
  requirement to preserve originals/check actual BF16 outputs. This producer uses
  separate original weights; exactness is measured, not inferred from algebra.
  HELD is not a transferred speed win.

The observed local loss with a failed control does not identify a general hardware
cause. Existing recipes cover the supported lessons; no speculative new recipe is
added and no routine reject is proposed for maintained runtime integration.

## Captures and complete local protocol

`capture.py` ran while HEAD was exactly stock. For every clip it performed original
prefill then the first supplied official teacher token, retaining actual TextMLP
inputs and final down outputs at layers0/13/27. All18replays were bit-exact.
`capture.json` binds case/layer/token/position,prompt,audio URI/hash,original source,
model/suite/corpus IDs,actual shape/dtype/strides and complete values. Input/output
strides are[2048,2048,1]; gate/up[2048,1],down[6144,1]. Original input bits remain
immutable. Export uses retained CPU same-itemsize uint16 view plus DLPack and a
bit copy, supported by pinned `View::eval_cpu` shared-buffer code and an explicit
bit roundtrip proof. No numeric float32 cast is labeled original BF16 storage.

Prechecks compare every complete candidate output against the frozen stock output:
same shape/BF16,finite,relativeL2<=0.005,cosine>=0.9999 and each absolute error
<=0.03+0.01*abs(reference). **18/18exact,maxAbs0,relativeL2=0,maxULP0**.
The minor floating cosine evaluation minimum0.9999999999999998 is retained.
The immutable original TextMLP method is extracted from the stock Git AST and
bound to the same weight objects for A; independent stock replay exactly matches
each captured output. B invokes the committed selected candidate TextMLP.

Lexical case order then layers0/13/27; each state runs AA before AB. Every series
uses four ABBA warmups then10alternating ABBA/BAAB quartets. All **1584calls**
(144warmups+1440measured) completed. AA labels invoke the identical original
callable. Every call includes new graph construction,all projections/activations,
complete-output evaluation and synchronization, with inputs/weights pre-evaluated.
Every output has its own lifetime and remains retained through the draw. Output
observation/export occurs only after the fixed set; no capture/export/observer is
inside any timing interval. Raw sample writes are outside each interval.
No sample was discarded,normalized,replaced,redrawn or pooled from earlier runs.
All1584saved complete outputs are bit-exact; CPU audit recomputed every result.

The registered quartet statistic is mean(logB)-mean(logA),averaged equally over
18states per q. The interval uses n10,df9,t1.8331129326536335 and unbiased SD/sqrt10.

| Series | Aggregate A ms | Aggregate B ms | exp(mean log B/A) | 90% log interval | Decision |
|---|---:|---:|---:|---|---|
| AA | 2.529968607 | 2.642072236 | 1.044310285 | [-0.030794524,0.117507830] | FAIL aggregate band and16/18state bands; interval includes0 |
| AB | 2.665976699 | 3.195326036 | 1.198557376 | [0.128246197,0.233991096] | FAIL upper95bound<0 and14/18state guards |

Aggregates are equal-count geometric summaries of complete-consumer host latency,
not whole-request metrics. AA requires the90%interval to include0,aggregate ratio
and every state median ratio in[1/1.03,1.03]. AB requires AA PASS,upper95%log bound<0
and every state medianB/A<=1.03. There is no positive effect-size minimum.
**Locally promising=false**. B is descriptively lower in3/18states; all signs and
raw quartets remain in `analysis.json`. Failed control precludes an admitted speed
effect; the larger AB point estimate is not treated as a calibrated causal loss.

| State | AA median B/A | AB A median ms | AB B median ms | AB median B/A |
|---|---:|---:|---:|---:|
| funasr-zh-L0 | 1.388347 | 2.174208 | 2.362896 | 1.086784 |
| funasr-zh-L13 | 1.041226 | 2.549958 | 3.079605 | 1.207708 |
| funasr-zh-L27 | 1.256988 | 1.869875 | 2.248875 | 1.202687 |
| qwen-en-L0 | 1.302139 | 2.663875 | 2.407875 | 0.903899 |
| qwen-en-L13 | 0.987373 | 2.000021 | 2.707708 | 1.353840 |
| qwen-en-L27 | 1.129913 | 1.913187 | 3.245709 | 1.696493 |
| qwen-zh-L0 | 1.044394 | 2.772271 | 3.034604 | 1.094628 |
| qwen-zh-L13 | 0.963075 | 2.807708 | 2.970708 | 1.058055 |
| qwen-zh-L27 | 0.722973 | 2.452271 | 2.716813 | 1.107876 |
| wenet-aishell-zh-L0 | 1.159095 | 3.634480 | 3.167166 | 0.871422 |
| wenet-aishell-zh-L13 | 0.743316 | 2.321959 | 3.179708 | 1.369408 |
| wenet-aishell-zh-L27 | 0.936555 | 2.966583 | 3.262500 | 1.099750 |
| wenet-librispeech-en-L0 | 1.272178 | 2.178209 | 3.294396 | 1.512433 |
| wenet-librispeech-en-L13 | 1.017750 | 2.250188 | 3.197709 | 1.421085 |
| wenet-librispeech-en-L27 | 1.033680 | 3.484813 | 2.906875 | 0.834155 |
| whisper-jfk-en-L0 | 0.666678 | 2.667875 | 3.115562 | 1.167807 |
| whisper-jfk-en-L13 | 1.691320 | 2.309917 | 3.862833 | 1.672282 |
| whisper-jfk-en-L27 | 1.117593 | 3.163771 | 3.256771 | 1.029395 |

## Full-model execution and fresh quality

Separate untimed observation completed all six official trajectories. **3612actual
selected MSL calls**,all28layers across129decode steps, and **168native prefill
MLP calls** were observed. Every producer6144output and complete2048MLP output was
evaluated and saved. Six first-decode graphs prove the CustomKernel output feeds
native down and the evaluated consumer root. These are execution/graph proofs,
not profiler-derived GPU launch counts or additive request savings. See execution.json.

Fresh registered gate: **GATE PASS134/135=99.259259%**,zh27/27,en107/108;
the same qwen-en prefill mismatch as stock. Fresh registered corrupt control:
**CONTROL PASS**,corrupted actual predictions0/135 rejected. CPU smoke before,
after and final PASS; canonical guard PASS. Exact commands,PIDs,exits,source SHA
and timestamps are in quality-commands.json. Gate wall context is not a speed
measurement. No40arm request comparison was authorized or run.

Canonical trusted-main semantic collection used this exact committed candidate
and the campaign's frozen5be0df6/public original-output,without regeneration.
All six full decoded/raw transcripts,token sequences and EOS are identical.
Reviewer Codex /root worker asr-m2-op-mlp-gemv read every complete pair;
canonical check-review printed **SEMANTIC REVIEW ACCEPTED**. The unchanged
official qwen-en45teacher tokens versus46greedy tokens remains explicit.
The following reviews judge regression against the original,not ASR factual truth.

- **qwen-zh — identical.** Original and candidate: 甚至出现交易几乎停滞的情况。
  Review: The complete utterance preserves 甚至 and 几乎: trading nearly stagnates, rather than an absolute halt. The candidate adds no claim and omits no qualifier; the complete token sequence and EOS are unchanged.

- **funasr-zh — identical.** Original and candidate: 欢迎大家来体验达摩院推出的语音识别模型。
  Review: Both complete transcripts invite everyone to experience the speech recognition model released by 达摩院. The invitation, producer and model type remain intact; no entity substitution, added claim or lost phrase appears.

- **wenet-aishell-zh — identical.** Original and candidate: 广州市房地产中介协会分析。
  Review: The complete attribution to 广州市房地产中介协会 and 分析 is unchanged. The same short utterance ends at the same EOS; its fragmentary form belongs to the original and is not new candidate truncation.

- **qwen-en — identical.** Original and candidate: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.
  Review: Both full transcripts retain Uh huh and Oh yeah, the not-yet-big timing when the speaker began listening, the negative claim about solo music, and the contrast with successful writing for other people. The awkward original but and wording is unchanged. No negation, relationship, clause or final phrase changed; both greedy outputs contain46tokens, separate from the official45token teacher trajectory.

- **whisper-jfk-en — identical.** Original and candidate: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.
  Review: Read both complete clauses and the address to fellow Americans. The first preserves ask not and country acting for you; the second preserves you acting for country. There is no reversal of roles or negation and neither clause is omitted.

- **wenet-librispeech-en — identical.** Original and candidate: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.
  Review: Both sentences retain the first great sorrow and the qualification not so much the loss of cotton itself, followed by the fantasy, hopes and dreams built around it. The contrast and complete final clause are preserved; no new loss, addition or truncation occurs.

## Custody, disposition and completion

`external-objects.json` binds **43tensor archives / 65983804bytes**
outside Git with URI/hash/size,producer hashes and reproduction commands.
All scripts,raw rows,source copies,generated shader,capture metadata,analysis and
quality receipts remain in the run directory. The draw finished before dispatch+40min;
no later source or candidate sampling occurred. The requested work stays within
the dispatch budget. Current required artifacts/checks are enumerated and verified
in `completion-audit.json`; the canonical actual receipt is `worker-handoff.log`.

No required worker experiment stage remains incomplete. No request gain is known.
The final report and run evidence remain untracked; source is committed on the task
branch. The supervisor owns independent verification/archive; this worker neither
promotes source nor dispatches follow-up work. A future performance trial requires
a separately registered and qualified arrangement,full quality and independent
confirmation. No inference of saturation or hardware impossibility follows here.

TASK-DONE asr-m2-op-mlp-gemv

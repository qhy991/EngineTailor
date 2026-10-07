---
slug: asr-m2-observer-boundary-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1406.9514041049974
metric_after: 1413.2984860739782
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE
direction_id: asr-m2-observer-boundary-profile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Both fixed observer blocks show slightly higher sparse aggregate latency and mixed case/phase effects; observer causality remains unknown, while all eighteen native dual-output consumer envelopes are retained with zero source candidates.
direction_evidence: RESULT.md,runs/asr-m2-observer-boundary-profile/evidence/analysis.json,runs/asr-m2-observer-boundary-profile/evidence/consumer-summary.json,runs/asr-m2-observer-boundary-profile/evidence/audit.json,runs/asr-m2-observer-boundary-profile/evidence/lifecycle.json,runs/asr-m2-observer-boundary-profile/semantic/receipt.json
direction_reopen_trigger: Manager-owned prospective apparatus decision based on concrete new evidence; any source/MSL trial requires a separately registered bounded task and an admissible performance anchor.
calibration_status: not attempted
measurement_validity: complete fixed diagnostic set
summary: Eight observer arms and eighteen actual BF16 dual-output captures complete; gate/control/semantic/smoke pass with unchanged dispatch HEAD, no source candidates and no gain admission.
---

# Observer and native consumer diagnosis — STOP

The bounded read-only diagnosis is complete. Block0 DSSD has S/D **1.003331013039**;
block1 SDDS has S/D **1.005692836083**. Removing row observer subprocesses does
not produce a uniform improvement. Case and phase associations are mixed,
including reversals between blocks. **Observer/interference causality remains
unknown.** This is neither a formal calibration nor evidence that the prior five
failed controls have become valid. No source gain, source admission, hardware
ceiling, campaign saturation or target delivery is claimed.

The front-matter before/after values are descriptive geometric means across the
four D and four S arms, respectively. Both modes execute the same candidate
source. Their ratio is an apparatus association, not an optimization effect.
TASK requires STOP for this complete zero-candidate diagnosis.

## Contract, source and environment custody

Branch `task/asr-m2-observer-boundary-profile`; dispatch and final HEAD
`67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`, tree
`fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd`. All tracked source and index remain
unchanged. This exact TASK forbids source/recipe edits and commits, so there is
no worker-owned code to commit. Only untracked evidence helpers and RESULT.md
were authored. No judge, benchmark, suite, frozen original, package, knowledge
checkout, model file, system setting or unrelated application was changed.

Target is Qwen/Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16; Apple M2
`applegpu_g14g`, one Metal GPU, 17179869184 unified-memory bytes, macOS15.7.3.
The pinned venv is
`/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`;
checkpoint is
`/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`.
Observed package versions are MLX/MLX-Metal0.31.2, Torch2.12.1,
Transformers4.57.6, qwen-asr0.0.6 and NumPy2.4.3. Only the dispatch lease
`CUDA_VISIBLE_DEVICES=0` was retained. No alternative GPU or CUDA vendor probe
was used.

The fixed workload remains six real clips, zh3/en3, batch1, supplied language
hint, empty context, greedy generation, maximum256 tokens, EOS151643/151645,
fresh request KV and frozen official trajectories. Intake hash remains
`65969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0`,
with selected ecosystem candidates none. Numerical corpus hash is
`6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`;
suite hash is
`fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`;
canonical checkpoint-file manifest hash is
`c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301`.

Compiled contract hash is
`520ec3e32465c282c12fbba2896e9f39251d66ee2bca9b0a11998d7cab7cb9f6`;
collector hash is
`50be39eec5a0c6102fdb0b7c3a7fb679011395e90b4e70c5204650d14b24f944`.
Detailed original function/file hashes, TASK/model/environment provenance,
device report and source binding are in `evidence/provenance.json`. Every
artifact path below is relative to `runs/asr-m2-observer-boundary-profile/`.

## Five-step decision protocol

**Memory:** read recipes/INDEX.md, EXPERIENCE.md, both declared recipe bodies
and the prior archive-only handoff guidance; verified source custody and handoff
against the current contract and implementation. Recipe outcomes below describe
their exact source/transfer preconditions.

**Evidence:** read project philosophy/architecture, the trusted-main observer
replan, the complete shared-Engine RESULT, prior actual-path diagnostic and both
owner Wiki/MSL requirements. The archived shared-Engine A/A still fails the
aggregate neutrality band and three case bands despite one resident Engine;
1122 external host snapshots and a large AISHELL TTFT association motivate an
observer intervention, but do not establish its cause. The actual path contains
BF16 hidden2048 residual/post-norm and originally had no direct boundary timer.
Read the repository enginetailor-profiling skill. Its CUDA Qwen3 tools are a
different lane; this task uses its own registered diagnostic and original ASR
functions, with no extra profiler or calibration set.

**Hypotheses:** (1) per-row vm_stat/sysctl subprocess observation might alter
subsequent complete-request timing; (2) materialized actual-model residual and
post-norm operands can expose the missing native dual-output consumer envelope.
**Try:** the exact two-block crossover plus separate eighteen-capture native
diagnosis, without any candidate implementation. **Judge:** mixed associations
leave observer causality unresolved; the native consumer costs are observed
exploratory envelopes only. Both fixed sets are complete, all quality checks
pass, and the terminal verdict is STOP.

## Stage1 — fixed observer crossover

Original `contract.validate_corpus` ran once before loading one candidate Engine.
Its Engine object4393225344 and model object5886479808 remain identical across all
96 rows. All weights stayed resident across eight arms. Original
`bench.measure_case` creates fresh Session/KV and owns audio preparation,
encoder/prefill, fixed-trajectory decode, scalar predictions and synchronization.
Original `bench.summarize` and `gate.score` own aggregation and scoring. No
timing/scoring implementation was copied, patched or replaced.

Before collection, `preflight.json` and `balance-proof.json` prove per-case D/S
position equality. Block0 uses DSSD, block1 SDDS. O_i is the canonical order
rotated left by i mod6; positions0/1 measure O_i and positions2/3 its reverse.
Every arm warms ORIGINAL canonical order once and then measures one declared
pass, repeats1. `audit.json` verifies actual case slots, both modes' position
balance, raw-to-arm equality, all sixteen unchanged scores and exact primaries.
All48 warmup and48 measured rows, predictions, phases, orders, host conditions
and identities are retained in `raw.jsonl` and eight `arm-*.json` files.

D preserves the archived before/after row vm_stat then sysctl commands. S
substitutes only those row subprocesses with in-process UTC/perf_counter,
getloadavg and rusage. Both preserve the same four full arm snapshots and
command order: vm_stat, sysctl vm.swapusage, memory_pressure -Q, pmset -g batt,
pmset -g therm, and ps -axo pid,ppid,%cpu,%mem,rss,etime,comm. No observer
subprocess runs inside protected measure_case. Required original waits,
generation settings and model calls remain unchanged.

| Block | Order | D primary ms | S primary ms | S/D |
|---|---|---:|---:|---:|
| 0 | DSSD | 1164.354625 | 1168.233105 | 1.003331013 |
| 1 | SDDS | 1700.093950 | 1709.772307 | 1.005692836 |

Each mode's block primary is the geometric mean of its two arm primaries.
All eight individual arm primaries remain in raw arm files. Both blocks are
reported without interval/noise qualification, trimming, normalization or extra
blocks. The substantial between-block drift affects both modes and has no
established cause.

All per-case phases are reported below as S/D; each phase value is the
geometric mean of the two mode rows in that block. Full unrounded D/S phase
values and pooled case medians are in `analysis.json`.

| Block | Case | Request S/D | Prepare S/D | TTFT S/D | Decode S/D |
|---|---|---:|---:|---:|---:|
| 0 | qwen-zh | 0.961751 | 0.891638 | 0.925877 | 0.986619 |
| 0 | funasr-zh | 0.955560 | 1.671820 | 0.934328 | 0.965815 |
| 0 | wenet-aishell-zh | 0.977238 | 2.049473 | 1.002377 | 0.959915 |
| 0 | qwen-en | 1.016285 | 1.510045 | 0.933424 | 1.036691 |
| 0 | whisper-jfk-en | 1.051294 | 1.579014 | 1.146099 | 1.018667 |
| 0 | wenet-librispeech-en | 1.063176 | 1.310881 | 1.010818 | 1.073798 |
| 1 | qwen-zh | 0.984176 | 0.757439 | 0.985795 | 0.985478 |
| 1 | funasr-zh | 0.861626 | 0.829774 | 0.787380 | 0.929584 |
| 1 | wenet-aishell-zh | 1.183589 | 1.380649 | 1.306753 | 0.973966 |
| 1 | qwen-en | 0.981374 | 0.720505 | 0.928911 | 1.005458 |
| 1 | whisper-jfk-en | 1.019721 | 1.065108 | 1.069574 | 0.984925 |
| 1 | wenet-librispeech-en | 1.030110 | 1.168639 | 1.098917 | 1.003225 |

AISHELL request association changes from S/D0.977238 to1.183589; its TTFT
changes from1.002377 to1.306753 while decode stays below1. Qwen-en request
association also reverses. This set does not support a uniform observer-caused
request penalty, nor prove absence of observer effects. Causality is unknown.

There are226 snapshots:192 row observations (96 dense,96 in-process),32 full
arm snapshots, and2 full global observations. Exactly396 observer subprocess
commands plus one separate hardware-report command completed with returncode0.
Every command's argv, full stdout/stderr, completion wall time, child user/system
CPU and placement are in `commands-observer.json` and embedded snapshots.

| Mode/scope | Commands | Completion wall s | Child user s | Child system s |
|---|---:|---:|---:|---:|
| D row | 192 | 3.400964 | 0.527748 | 0.871053 |
| S row | 0 | 0 | 0 | 0 |
| D full arm | 96 | 4.554449 | 0.568088 | 1.490289 |
| S full arm | 96 | 2.779333 | 0.517043 | 1.251878 |

The two global snapshots add12 commands,0.215600s completion wall and0.156570s
combined child CPU. Command duration is outside the request timer; subtracting it
from request latency would be invalid. Observed one-minute load min/median/max
is5.570313/6.898438/17.585938, and swap-used range9018.69–10945.31MiB. Those
conditions are associations, not attribution. GPU temperature/frequency,
physical-page attribution and non-cooperating GPU activity remain unknown.

## Stage2 — actual native complete-consumer envelope

This is a separate untimed diagnostic after all primary arms. Hooks delegate
the original selected layer0 call, selected attention call and selected
post_attention_layernorm call. They retain the layer input residual r, actual
attention result x, checkpoint weight w, original native sum and normalized
output. Other modules retain their original calls. No benchmark, scorer or
oracle is hooked. `hooks.json` records original function/package hashes and
restoration; all hooks were restored before every primitive timing and before
the separate quality jobs.

Exactly18 x/r/w triples were captured: each of six cases at prefill and decoder
steps1 and3, using the original reference tokens with step2 executed normally.
Diagnostic prefix predictions and original input identity are retained separately.
All operands and native outputs are BF16; w is the original checkpoint's BF16
2048-vector, epsilon1e-6. Logical x/r/s/y shape is[1,T,2048]. Physical strides
and buffer aliasing remain null with an explicit unavailable-API reason; no GPU
layout is inferred from saved tensors or CPU conversion.

Inputs were evaluated outside each primitive interval. The original r+x sum
and original installed nn.RMSNorm call then produced fresh outputs, with BOTH
sum and normalized output alive and evaluated. Synchronization brackets the
same default stream before perf_counter and after eval(sum,normalized), before
the end timestamp. CPU checks and saving are outside the timer. Original BF16
sum and normalization/weight rounding remain governed by mx.fast.rms_norm;
`installed-normalization.txt` retains the exact installed Python owner and hash.

Each triple has exactly3 warmups and5 timed fresh-output calls:54 warmup and90
timed samples total. `consumers/00..17.json` and paired operands/output
safetensors retain actual inputs, all native capture outputs, all primitive
outputs, all timings and metadata. All144 primitive calls match their original
native sum and normalized output exactly. The CPU audit independently verifies
288 saved output-byte comparisons, shape/type, file hashes and fixed counts,
without another model or primitive execution.

The table gives median5 host completion milliseconds, with prefill T and the
two separately captured decode positions; every timed raw sample is retained.

| Case | Prefill T | Prefill ms | Decode1 ms | Decode3 ms |
|---|---:|---:|---:|---:|
| qwen-zh | 73 | 0.814167 | 0.501000 | 0.466250 |
| funasr-zh | 90 | 1.001458 | 0.961000 | 0.333667 |
| wenet-aishell-zh | 74 | 0.891458 | 0.490792 | 0.561042 |
| qwen-en | 214 | 1.646916 | 0.373291 | 0.401417 |
| whisper-jfk-en | 161 | 1.540708 | 0.447417 | 0.480583 |
| wenet-librispeech-en | 108 | 0.694000 | 0.322917 | 0.364042 |

Variation remains: funasr decode1's five samples range0.840417–5.512167ms;
AISHELL decode1 ranges0.357042–1.687625ms. Those samples were retained without
trimming. This synchronized native complete-consumer envelope includes host
construction/submission/completion and two live outputs. It is **not GPU
duration, launch count, additive E2E recovery, an MSL candidate or a performance
acceptance**. It supplies actual consumer inputs/cost evidence for a later legal
task; multiplying a layer0 envelope by layer/token count cannot establish a
model gain.

The Engine was closed in finally at2026-10-07T16:07:53.090401Z, with model=None
and26 active MLX bytes, before lock release and separate quality jobs.
`lifecycle.json` records exactly one initialization and one close. Diagnostic
collection completed in192.069279s with no remaining model-bearing collector.

## Actual Wiki retrieval and recipe dispositions

Before diagnose.py authoring, read installed SKILL.md, linked README, workflow
and measurement, plus both trusted-main owner requirements. Executed actual
installed `wiki.py query` for measurement, mlx execution and mlx custom rms
(limit5), then `get measurement`, `get mlx-execution` and `get mlx-custom-rms`,
all with --follow-sources. Exact commands and full outputs are retained under
`evidence/metal-kernelwiki/`. Its `provenance-applicability.json` retains page/source
IDs, URLs/artifact_refs, revisions, evidence classes, device/runtime scope,
M2 applicability and used/rejected mechanism for every registered source.
Knowledge revision is3187b040f81d98873446cd7e9a8e1ea919eb802a; no knowledge write.

| Page/source context | Application to this M2/MLX0.31.2 task |
|---|---|
| measurement; mlx-eval-api, mlx-synchronize-api | Documented completion/phase distinction; retain original timing/waits, full warmup and raw data. Live0.32.3 API metadata is not an installed0.31.2 guarantee. |
| mlx-execution; mlx-lazy-evaluation, mlx-compilation, mlx-compile-fusion-0312 | Preserve actual lazy evaluation/scalar boundaries; reject compilation/async substitutions. Source-reported v0.31.2 fusion eligibility is context, not a dispatch or performance observation. |
| mlx-custom-rms; mlx-normalization-0312, mlx-custom-metal-guide-0312, mlx-custom-metal-impl-0312 | Version-matched source guidance motivates evaluating BOTH residual and normalized output and preserving actual BF16 weight/rounding/lifetime. Reject custom kernels and layout guesses in this diagnostic. |
| local-mlx-custom-rms-20261007 and other linked M4 experiments | Locally measured model-free M4/MLX0.31.2 with external unpublished artifact_refs. Use limitations and output-lifetime caution; no raw replay, M2 timing transfer or model-gain claim. |
| apple-mlx-m5-research; current MLX custom Metal/SDPA docs | Distinct hardware/live API scope. No M5 capability/timing transfer and no new force_fused/compile_options parameter presumed on installed0.31.2. |

`growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE`: the original B200
cuDNN/cuBLAS growing-window ramp versus saturated-window mechanism is not this
offline ASR workload and was not reproduced. The bounded recurring ASR shape
set makes its warning about prewarming a useful methodological analogy: every
arm warms identical original-order shapes/trajectories. This does not demonstrate
first-touch attribution, its2.8x result or that warming removes M2 variation.

`residual-add-norm-fusion=NOT_APPLICABLE`: the original FlashInfer
fused_add_rmsnorm precondition does not hold on this Metal lane; launch-gap
exposure was not measured and no fusion was tried. Its M1/M4 transfers warn that
local primitive/dispatch reductions failed E2E admission, and guide this task's
separation of native envelope from gain. They neither reject M2 fusion nor
qualify a new kernel. No recipe edit or draft is warranted for this diagnosis.

The owner's actual MSL-forward requirement remains **unfulfilled** by this task,
as explicitly required by its read-only boundary. An original MSL source/kernel
must execute in a separately registered actual ASR forward trial; native Metal
library calls, Wiki retrieval and these consumer timers do not fulfill it.

## Numerical gate and complete semantic review

Separate registered `python -m enginetailor.models.qwen3_asr.gate
--variant=candidate` produced **GATE PASS**:134/135=99.259259%, zh27/27=100%,
en107/108=99.074074%. Every warmup and measured arm has the same unchanged
score. The sole qwen-en teacher step0 mismatch was already present in the
archived original-source gate. Separate --control produced **CONTROL PASS**:
corrupted actual predictions0/135 rejected by the unchanged score. Gate/control
logs retain exact model/suite/reference/source hashes; no threshold changed.

Trusted-main semantic_compare.py used runtimeqwen3-asr-mlx, the configured suite
and checkpoint, baseline67687ff/public, unchanged candidate67687ff/candidate
and the exact frozen original-output corpus. Only the candidate was run; frozen
originals were verified/copied, never regenerated. All six complete decoded/raw
transcripts, token IDs, EOS records and readability counters were read. The
reviewer is `Codex worker /root, task/asr-m2-observer-boundary-profile`.
`semantic/review.json` records individual reasons and full matching excerpts;
--check-review produced **SEMANTIC REVIEW ACCEPTED**.

| Case | Complete review |
|---|---|
| qwen-zh | Identical full trading-almost-stalled statement, qualifier and ending preserved. |
| funasr-zh | Identical invitation to try Damo Academy's speech-recognition model, institution/action preserved. |
| wenet-aishell-zh | Identical Guangzhou real-estate intermediary association statement and analysis wording. |
| qwen-en | Identical full conversation, original disfluency, solo-music negation and success-writing-for-others contrast retained. |
| whisper-jfk-en | Identical complete two-sentence address, both ask-not/ask-what clauses and direction preserved. |
| wenet-librispeech-en | Identical complete sorrow/cotton-loss passage, fantasy/hopes/dreams contrast and ending retained. |

All six finish at EOS with zero replacement characters/unexpected controls.
Free-running qwen-en preserves its original46-token output; the separate frozen
official teacher trajectory has45 tokens. Output lengths were not shortened to
obtain timing. The existing tokenizer-regex warning remains in logs; no tokenizer
flag or package was changed. The trusted check accepted exact input/output
bindings. Regression parity does not independently certify transcription accuracy;
hash checks bind the named reviewer's judgment rather than establish its truth.

## Reproduction and handoff

Expanded argv/environment are in `evidence/commands.json`. Collection, gate and
control each ran through `python -m orchestrate.lock_run --lock
/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock -- <command>`.
Semantic collection owned the same explicit lock itself, without nesting.
Registered benchmark inner command is `python
runs/asr-m2-observer-boundary-profile/evidence/diagnose.py`; its create-only fixed
dataset must not be rerun over or redrawn from this evidence. `audit.py` is
CPU-only and does not replay the model/primitive or collect more arms.

Initial smoke passed before helper authoring, smoke passed after each Python
helper edit, and final CPU smoke passed. Raw arms, captures, every primitive
output, command/host records, original function/input/source identity, quality
receipts, full pairs and named review remain untracked for supervisor custody.
`evidence/evidence-manifest.json` binds the finished evidence; `handoff.log`
retains the final worker_handoff receipt. No source/recipe commit was made,
consistent with the immutable measurement contract. Supervisor independent
verification/archive remains its authority.

Task started2026-10-07T15:58:33Z and completes within its45-minute wall budget and
absolute21:45:56Z deadline. No self-dispatch, source admission or extra calibration
set follows this STOP. Observer causality and admissible performance calibration
remain unresolved manager decisions; graph and actual-MSL optimization remain
outside this diagnostic's completed scope.

TASK-DONE asr-m2-observer-boundary-profile

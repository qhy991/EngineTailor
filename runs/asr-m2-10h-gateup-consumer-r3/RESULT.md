---
slug: asr-m2-10h-gateup-consumer-r3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after: 2751.58239602073
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=HELD;vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: asr-m2-10h-native-projections
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Decode gate/up consolidation is correct on the fixed M2 ASR scope; the complete-consumer draw has mixed signs and only unpaired request context, so no calibrated gain is established and archive-only disposition remains mandatory.
direction_evidence: RESULT.md,runs/asr-m2-10h-gateup-consumer-r3/evidence/comparison.json,runs/asr-m2-10h-gateup-consumer-r3/evidence/execution.json,runs/asr-m2-10h-gateup-consumer-r3/evidence/benchmark.json,runs/asr-m2-10h-gateup-consumer-r3/semantic/review.json
direction_reopen_trigger: A separately registered task with qualified apparatus, prospectively fixed ten-quartet paired positive confidence and 3percent case guardrails, plus fresh independent confirmation; preserve this completed draw and all prior failed controls.
summary: One decode gate/up fusion executes inside the unchanged authored MSL full-step path; full numerical/control/semantic quality passes, local18-state720-sample timings are mixed, and source remains STOP archive-only defaultOFF.
---

Completed the bounded worker experiment on **649e8f57522d62bbca7adfb69a7386aad815c14b**, a child of immutable dispatch base **b46ed5c2417d43ca1151633130472dcd703d4765**. The implementation is correct for the tested TASK contract. The mandatory verdict is **STOP / archive_only / default OFF**. The public stock engine remains the default. The capability anchor is satisfied; no calibrated performance gain, source integration, deployment qualification or frontier closure is claimed.

Evidence paths below are relative to `runs/asr-m2-10h-gateup-consumer-r3/`. Only the three authorized runtime files are committed. `RESULT.md` and all run evidence remain uncommitted for supervisor archival. Independent supervisor verification and archival remain the manager/supervisor's next lifecycle action.

## 1. Memory → fixed authority and retrieval

Read `.task-contract.json` before TASK; inspected the task branch, immutable base, lease, philosophy and architecture. Memory supplied calibration and handoff cautions only. Current source, fixed contract and fresh artifacts decide this task. Read trusted-main OBJECTIVE, PLAN and PHASE0-REVIEW, the manager's incomplete `asr-m2-10h-full-step-paired` report and the preceding full-step RESULT. The old comparison remains a failed incomplete12/40-arm set: no continuation, redraw, shortened-set statistic or source ranking was performed. `consulted-evidence.json` binds those reports. `preserved-controls.json` preserves references and hashes for all eight historical failed A/A controls.

Applied the `metal-kernelwiki` skill, README and workflow, and retrieved `msl-programming`, `msl-optimization`, `mlx-custom-rms`, `mlx-execution` and `measurement` with registered source context. Complete retrieval outputs and `wiki-applicability.json` are retained. Checked MLX v0.31.2 [compilation](https://github.com/ml-explore/mlx/blob/v0.31.2/docs/src/usage/compile.rst) and [Linear implementation](https://github.com/ml-explore/mlx/blob/v0.31.2/python/mlx/nn/layers/linear.py). Used stable compiled callables, explicit completion, unchanged MSL address/geometry contracts and both-output dependency checks. M4/M5 records do not supply M2 performance evidence; newer API options were not adopted.

Recipe decisions, with exact TASK IDs:

- **projection-weight-fusion — HELD**, narrowly for its conditional structure and correctness warning. Gate/up share a real input; concatenation and preserved original row views are legal, and exact BF16 equality is measured rather than presumed. Its M4/D1024 negative transfer required a fresh complete M2/D2048 consumer screen. HELD does not assert a speed transfer.
- **vendor-gemm-reshape-problem-not-substitute-kernel — NOT_APPLICABLE** to its CUDA instruction/bandwidth performance mechanism. Reused installed MLX matmul for a shape transformation, but did not establish B200-like instruction mix or bytes-per-launch bandwidth behavior on M2. The retained M4 negative transfer prevents selection by analogy.
- **single-launch-bytes-set-the-bandwidth-roofline — NOT_APPLICABLE** to quantitative headroom: no measured M2 transfer-size bandwidth roofline exists in this task and no vendor-peak gap is asserted. Its warning prevents converting local host timings into additive GPU recovery. No extra bandwidth-control campaign was launched.

No new general performance lesson follows from this bounded mixed-sign local result, so no new recipe or extra runtime variant was created.

## 2. Evidence → actual complete consumer before refinement

The environment remains Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2/16GiB, macOS15.7.3, MLX0.31.2, torch2.12.1, transformers4.57.6 and qwen-asr0.0.6. `environment.json` records the requested venv, snapshot, actual ten-core M2, leased `CUDA_VISIBLE_DEVICES=0` and global Metal lock. No package, system setting, unrelated process, judge, suite or original corpus was changed. All device work was serial under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; semantic collection acquired its own lock without nesting. Each process owned one Engine and closed it in `finally`.

Restored engine.py, mlx_model.py and msl_residual_rms.py byte-for-byte from **19b7f552c76ea465ba1e08e8a251bbaa76cb487c** before capture. `capture.py` asserts all three byte bindings. The TG256 MSL and engine.py remain byte-identical to that prototype in the final commit. `reused-evidence.json` binds unchanged full-step scheduling, prefill consumer and full-KV host methods by AST, and cites archived MSL primitive/mask/growth/state/publication proofs only for unchanged behavior.

Captured **exactly18** attended/residual pairs at layers0/13/27 on the first teacher decode of all six real clips, with one original Engine. `capture.json` binds audio URI/hash, complete prompt IDs, teacher token, position, tensor shape/dtype/hash, source, suite, reference and checkpoint manifest. Position is73/90/74/214/161/132 respectively. Inputs and outputs are real BF16 B1x1x2048 tensors. Compile output lifting exposes the actual complete-step inputs; it extends diagnostic lifetimes and is not a timing or GPU-dispatch claim. The intended first decode advances its own session once; isolated consumer replay has no KV argument and cannot advance production KV.

Each unchanged compiled complete consumer received three warmups and five measured fresh calls: **54 warmups +90 measured samples**. Construction and completion are retained separately, with completion after root evaluation and default-stream synchronization. Pooled original completion medians across six states at layers0/13/27 are1.719501/2.082709/2.192895ms; construction medians are0.040167/0.033792/0.041417ms. These host envelopes include MSL, separate gate/up, activation/down and residual; they are not additive E2E headroom. Every original consumer graph includes dependency paths from both authored MSL outputs to the evaluated root.

## 3. Hypothesis → one fixed local experiment

Hypothesis: consolidate sibling M1 gate/up projections over the same normalized input into one existing MLX matmul while keeping the complete MSL+MLP+residual consumer and all other model arithmetic. This may reduce per-call work, but a larger N may change BF16 accumulation or produce no useful latency change. `local-plan.json` was written before candidate comparison and its digest is bound by `comparison.json`.

The plan fixes the same18 captured states, three warmups per path/state, **ABBA followed by BAAB**, five fresh completed calls per slot and **720 measured samples**. No source sweep, geometry variation, trimmed state, optional stopping, repeated draw, additional E2E pair or new A/A set was used.

## 4. Try → committed mechanism, storage and complete-consumer results

`mechanism.patch` shows the sole refinement relative to19b7f552: after strict load and evaluation, each of28 text MLPs prepares one **12288x2048 BF16** table, then original gate/up linears receive exact6144-row views. The loading dictionary is released before replacement so it cannot retain a second gate/up model. Preparation and view evaluation finish before compiled callables bind their weights. Public construction does not select this preparation. The decode block calls one matrix multiplication, split at6144, original `nn.silu`, multiply and down projection. Prefill retains the original separate projections. QKV, attention, mask, MSL geometry, precision, native KV ownership/growth, generation and stopping behavior are unchanged.

`preparation.json` records28 completed preparations, totaling **791.217544ms** for concatenation-through-evaluation, excluding later row-view assignment. Each table is50,331,648bytes; the28 tables total**1,409,286,144bytes**, replacing the same gate/up storage rather than duplicating a model. Observed active bytes before each allocation were4,698,463,496 and immediately after its evaluation4,748,795,144; the next layer returned to the prior active level. Preparation peak was**4,748,795,144bytes**. Python buffer metadata reports actual contiguous byte strides **[4096,2]** for combined and both row views, itemsize2, and shapes12288x2048 versus6144x2048. The buffer format string is `B`; tensor dtype is separately checked as BF16. All28 gate and up arrays equal their exact table slices. Physical allocation addresses were not measured.

A is the original complete compiled consumer with separate projections over those immutable row views; B is the full compiled consumer using the selected fused decode method. Both contain MSL, norm, activation/down and final residual. All18 A outputs remain exactly equal to their pre-refinement saved outputs, checking the changed storage boundary. All18 initial B outputs and all**108 warmup +720 timed** returned outputs match A exactly: shape/dtype/finite checks pass, max absolute error0, relativeL2=0, first differing elementnull. Saved complete original/candidate outputs preserve this evidence; there is no invented local acceptance tolerance.

| Real state | A completion median ms | B completion median ms | B/A |
|---|---:|---:|---:|
| qwen-zh-L0 | 1.502771 | 1.396458 | 0.929256 |
| qwen-zh-L13 | 1.350563 | 1.418458 | 1.050272 |
| qwen-zh-L27 | 1.317938 | 1.296625 | 0.983829 |
| funasr-zh-L0 | 1.339542 | 1.289916 | 0.962954 |
| funasr-zh-L13 | 1.291688 | 1.281416 | 0.992048 |
| funasr-zh-L27 | 1.241854 | 1.284979 | 1.034726 |
| wenet-aishell-zh-L0 | 1.279583 | 1.278708 | 0.999316 |
| wenet-aishell-zh-L13 | 1.293937 | 1.326792 | 1.025391 |
| wenet-aishell-zh-L27 | 1.357646 | 1.335438 | 0.983642 |
| qwen-en-L0 | 1.347792 | 1.358251 | 1.007760 |
| qwen-en-L13 | 1.504271 | 1.458333 | 0.969462 |
| qwen-en-L27 | 1.487875 | 1.500145 | 1.008247 |
| whisper-jfk-en-L0 | 1.699041 | 1.496250 | 0.880644 |
| whisper-jfk-en-L13 | 1.451208 | 1.540709 | 1.061673 |
| whisper-jfk-en-L27 | 1.448062 | 1.449396 | 1.000921 |
| wenet-librispeech-en-L0 | 1.485771 | 1.885687 | 1.269165 |
| wenet-librispeech-en-L13 | 1.659334 | 1.756979 | 1.058847 |
| wenet-librispeech-en-L27 | 1.567729 | 1.524208 | 0.972239 |

B has a lower median in**9/18states**, with the other nine retained. Pooled layer medians A→B are1.427188→1.391042ms at0,1.415438→1.436584ms at13 and1.426334→1.418251ms at27. `layer-summary.json` contains construction/completion median/min/max and sample counts; `comparison.json` retains every sample and state summary. The signs are mixed and exploratory. There is no calibrated local or request gain and no impossibility conclusion.

Fresh actual execution on the final commit covers all six complete official trajectories: **129 decode calls**,168 prefill layer calls and six fresh28-cache resets. Each of the two capacity-specialized complete-step traces selects `mlp.decode` for all28 layers. Their evaluated graphs contain169 Matmul nodes,28 Split nodes and28 authored CustomKernel nodes, versus the archived197 Matmul structure; these are graph nodes, not measured physical dispatches. For every MSL kernel, both outputs have a graph path to the prediction that was actually evaluated, together with all56 returned KV arrays. Capacity256 and512 are exercised. `execution.json` binds all calls, graph hashes, source and fresh quality. Every recorded prefill call uses separate projections with M>1. Unchanged mask/full-state causality is reused by exact source binding instead of repeating expensive old captures.

CPU smoke passed before restoration, after restoration and after the refinement. The dispatch-base guard passed on the exact committed candidate. `candidate.patch` contains the three-file archive delta; `mechanism.patch` isolates the new gate/up mechanism. No source edit followed the commit or semantic collection.

## 5. Judge → exact-source quality, request context and final disposition

| Requirement | Fresh evidence |
|---|---|
| Registered gate | **GATE PASS134/135 =99.2593percent**, zh27/27, en107/108; `gate.log` |
| Prior→candidate numerical result | Archived stock/prototype134/135→fresh134/135; same qwen-en prefill mismatch |
| Corrupt control | **CONTROL PASS**, corrupt0/135 rejected; `control.log` |
| Complete consumer |18/18states and828warmup/measured outputs exact with all numerical details |
| Actual selected execution |129decode calls, all28 fused layers, both MSL output dependencies,168 separate-prefill calls |
| Full semantic comparison | Six complete pairs identical, named review and **SEMANTIC REVIEW ACCEPTED** |
| Registered benchmark | Exact repeats5 command; all30rows and original six-case warmup; every repetition passes scorer |
| Source and artifacts | Only three authorized runtime files committed; report/runs uncommitted;36 tensor objects outside Git |

The exact configured candidate benchmark reports **2751.582396021ms**, equal-language geometric mean of per-case request medians, with peak MLX memory **4307787166bytes**. This is unpaired current context, not a before→after performance comparison. `metric_before` is deliberately empty: no matched stock measurement was authorized here. Its unchanged timing boundary includes audio decode/features, encoder, prefill, fixed-trajectory decode and completion; load, immutable asset validation and original warmup are excluded. Fresh quality and request timings include any row-view effect on prefill. No historical ratio, gain label or SGLang serving comparison is inferred.

| Case | Candidate request median ms |
|---|---:|
| qwen-zh | 1370.706792 |
| funasr-zh | 1743.002083 |
| wenet-aishell-zh | 1415.795375 |
| qwen-en | 6127.624916 |
| whisper-jfk-en | 4424.860833 |
| wenet-librispeech-en | 4732.170500 |

Trusted-main semantic comparison used b46ed5c/public and the campaign's frozen `original-output`, exact candidate 649e8f57522d62bbca7adfb69a7386aad815c14b/candidate, the existing suite and snapshot, greedy max256 and checkpoint EOS. The original corpus was checked and copied, not regenerated. Reviewer **Codex /root worker asr-m2-10h-gateup-consumer-r3** read all complete raw/decoded pairs, token sequences and stop metadata. All six are identical; the free-running qwen-en output has46tokens while its official teacher trajectory has45, an unchanged baseline distinction rather than a candidate regression.

- **qwen-zh — identical.** Original and candidate: 甚至出现交易几乎停滞的情况。
  Review: The complete sentence retains both the intensifier 甚至 and the near-stagnation qualifier 几乎. It does not turn near-stagnation into an absolute halt, omit trading, or add a claim.

- **funasr-zh — identical.** Original and candidate: 欢迎大家来体验达摩院推出的语音识别模型。
  Review: The full invitation to experience the speech recognition model remains intact, including 达摩院 as the named producer and 推出. No entity substitution, omitted invitation, or new qualification appears.

- **wenet-aishell-zh — identical.** Original and candidate: 广州市房地产中介协会分析。
  Review: The complete Guangzhou real-estate intermediary association attribution and 分析 are unchanged. The short utterance ends at the same EOS; its brevity is present in the original, not a new truncation.

- **qwen-en — identical.** Original and candidate: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.
  Review: Read the whole transcript, including Uh huh and Oh yeah, the was not yet big timing, the negative statement about solo music, and the contrasting success writing for other people. All words and the awkward original but and phrasing are preserved; there is no changed negation, speaker relation, omission, or new truncation.

- **whisper-jfk-en — identical.** Original and candidate: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.
  Review: Both clauses are complete. The first preserves ask not and country acting for you; the second preserves you acting for country. The address to fellow Americans and the contrast are unchanged, with no reversed roles or dropped clause.

- **wenet-librispeech-en — identical.** Original and candidate: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.
  Review: Both sentences preserve the first great sorrow and the contrast between losing cotton itself and losing the fantasy, hopes, and dreams built around it. The not so much qualification and complete final clause remain; nothing is omitted or added.

`semantic/review.json` retains full excerpts and assessments. No new omissions, changed negation, entities, claims, unreadability or truncation were observed. Original ASR truth was not independently rescored. `semantic-review-command.json` and `semantic-review.log` bind the accepted review check; `final-commands.json` records exact gate/control/benchmark/collection argv, candidate SHA, times, PIDs and successful completion.

`external-objects.json` records**36 tensor objects/376236bytes** with URI, hash, size, producer and reproduction instructions. Objects contain the18 captured input/output triples and18 complete comparison output pairs; no tensors or device binaries are in Git. Source-bound MSL primitive proofs are reused, not relabeled as newly executed primitive tests. No temporary failure or partial current-task sample set is hidden. The prior incomplete comparison and eight failed controls remain immutable.

All device stages finished at **2026-10-08T04:22:38.296388+00:00**, before the04:42:58Z device cutoff. The final artifact/current-state audit is `completion-audit.json`; canonical worker handoff is captured in `handoff.log`. No required experiment stage remains incomplete. The exact-source code is retained only for archive, with its VERDICT and default-off candidate selection. Future gain admission still requires qualified apparatus, prospectively fixed ten-quartet paired positive confidence,3percent per-case guardrails and fresh independent confirmation. The worker does not self-dispatch or promote source.

TASK-DONE asr-m2-10h-gateup-consumer-r3

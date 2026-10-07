---
slug: asr-m2-astra-msl-full-step
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed in full-state numerical or semantic checks; comparative performance unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after: 1731.5093005962804
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: asr-m2-step-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One complete explicit-state decode graph executes unchanged TG256 MSL and preserves all logits predictions and KV state across changing tokens positions and native growth; this correctness-only contract prohibits performance admission and integration.
direction_evidence: RESULT.md,runs/asr-m2-astra-msl-full-step/evidence/step-after.json,runs/asr-m2-astra-msl-full-step/evidence/execution-production.json,runs/asr-m2-astra-msl-full-step/evidence/execution-lifted.json,runs/asr-m2-astra-msl-full-step/evidence/final-commands.json
direction_reopen_trigger: A separate registered gain task with qualified A/A ten-quartet paired-log positive confidence and 3percent per-case guardrails followed by fresh independent confirmation.
summary: Complete decode-step compilation capability is correct on the pinned ASR target; STOP archive-only default-off with full state primitive gate control and semantic evidence.
---

Completed the bounded correctness-capability trial on **19b7f552c76ea465ba1e08e8a251bbaa76cb487c**, from dispatch base **ddc2f47903777c0898971b9ce48b2e0bce3855f1**. The implementation is correct for the task's tested contract. The mandatory disposition is **STOP / archive_only / default OFF**. Only the three declared runtime files are committed. `RESULT.md` and `runs/**` remain uncommitted for supervisor collection. `public` remains Engine's default; explicit `candidate` selects the complete-step prototype. No accepted performance gain, source integration, scientific saturation or deployment qualification is claimed.

Evidence paths below are relative to `runs/asr-m2-astra-msl-full-step/`. `evidence/candidate.patch` is the exact committed delta. The completion audit and canonical handoff receipt accompany the final report; supervisor independent verification and archival remain its responsibility.

**1. Memory → retrieval and fixed authority.** Read `.task-contract.json` first, TASK, philosophy and architecture; inspected the actual task branch, base and leased device. Memory supplied prior calibration/handoff cautions, while live source and current checks determine this result. Read the trusted archived block RESULT and `manager-evidence/msl-block-compile-audit.json`. Applied the specified archive patch and checked all three files byte-for-byte against **fa1b6cca64d4d1cd578a7dbe91b4708eab370d8c** before capturing any state. The MSL file remains byte-identical to **ceffcb74fcde411a3ce0253f93d8b32f7ef5f7cb** throughout. `evidence/consulted-evidence.json` binds the read artifacts.

Used the required Metal KernelWiki skill, README and workflow. Actual retrieval commands and complete outputs are retained for `msl-programming`, `msl-optimization`, `mlx-custom-rms`, `mlx-execution`, `mlx-kv-cache`, `mlx-cache-mask-alignment` and `measurement`, including source IDs, URLs, revisions and unpublished artifact references. `wiki-applicability.json` explains each M2 transfer boundary. Checked the [MLX v0.31.2 compilation guide](https://github.com/ml-explore/mlx/blob/v0.31.2/docs/src/usage/compile.rst) and installed API docstrings in `installed-api.log`. Dynamic array RoPE offsets, explicit slice updates, Boolean attention masks and compile output lifting are present in the installed API. Newer documentation and M4 experiments supply structure, not M2 speed evidence. No package or system setting changed.

Consulted `compile-fusion-of-parity-mandated-seams`, including its whole-step transfers, threshold-only old rejection and failed subsequent stability confirmation. Its explicit-state, immutable-weight, capacity-specialized structure informed this candidate. The recipe outcome is **NOT_APPLICABLE** to its original performance rule: no parity-mandated elementwise seam or calibrated dispatch-bound GPU share was established here. Structural transfer is demonstrated, but no M4 gain is transferred or old rejection relabeled. No new general performance lesson warrants another recipe; the allowed source scope stays at three files.

**2. Evidence → prior complete step before editing.** The target remains Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2 applegpu_g14g, 17179869184 unified-memory bytes, macOS15.7.3, MLX0.31.2, torch2.12.1, transformers4.57.6 and qwen-asr0.0.6. Used the requested venv and model snapshot with only dispatch-leased `CUDA_VISIBLE_DEVICES=0`; `environment.json` records the live device and versions. Six real clips retain language hints, empty context, batch1, greedy max256, checkpoint EOS151643/151645, fresh request KV and frozen official trajectories.

Every device job used `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; the trusted semantic collector acquired its own lock without nesting. Only one Engine was live at a time. No unrelated process was modified.

Before the new graph implementation, `capture-step.py` replayed the exact prior prototype and saved **nine complete states**: first decode for qwen-zh73, funasr-zh90, wenet-aishell-zh74, qwen-en214, whisper-jfk-en161 and wenet-librispeech-en132, plus qwen-en255/256/257. Each tensor object contains the teacher token, dynamic position, all56 complete input KV arrays, all56 complete output arrays, logits and prediction. The JSON records every input/output offset and capacity, audio and prompt binding, checkpoint/suite/reference hashes, object URI/size/hash, producer and reproduction instructions. Independent diagnostic clones never advanced the live request.

Each state received **three warmups and five fresh measured calls**:27 warmups and45 samples, all retained in `step-before.json`. The complete prior production decoder was used with its separate compiled blocks. Timing excludes only clone preparation/evaluation for this isolated diagnostic, and includes token validation/device-array creation, embedding, block calls with validation/native growth/state publication, final norm/head/argmax, scalar readback, complete output-state evaluation and synchronization. Construction was recorded before scalar readback; completion after all outputs and synchronization.

The nine state medians range **0.693875–2.293416ms construction** and **48.712750–53.918041ms completion**. Their observed construction fractions are **1.387–4.278percent**. The first prior call envelope was6.028958ms build/65.628625ms completion. These are host envelopes, not profiler GPU time or additive end-to-end recovery. No block-time multiplication was used.

**3. Hypothesis.** One reusable whole-step callable, with immutable loaded weights bound once and dynamic token/position/full-KV inputs, can remove repeated host graph construction while retaining all model semantics. `decision.json` recorded that hypothesis and the fixed nine-state ABBA draw before implementation. Capacity specialization is limited to native256/512 state sizes; no geometry, precision, context, audio, output limit or stopping-rule change is part of this trial.

**4. Try → one complete graph and exact state checks.** The candidate composes the existing pure blocks inside a single `mx.compile(step, shapeless=False)` boundary. The graph embeds the token, executes all28 blocks and unchanged TG256 MSL consumers, applies final RMSNorm and the tied embedding projection, computes argmax, and returns prediction plus all56 complete updated KV arrays. It captures no mutable cache object or first token/position. There is one bound callable per Engine, not a per-token lambda or a Python loop over separately compiled blocks.

Host code validates all caches, performs native256-token growth, prepares the array position and full state tuple, then publishes every returned KV and increments offsets. Those costs remain inside ordinary request timing. Prefill retains the prior compiled consumer and native attention/cache behavior. Scalar readback, generation loop and stopping rules are unchanged. The old separately compiled-block runtime helpers were removed; the pure block builder is consumed by the selected whole-step graph, the consumer by prefill, and the public path is the required rollback. No second configuration owner or engine wrapper was added.

All nine prechecks matched **logits and predictions exactly**, all56 KV arrays exactly, and all offsets/capacities. Poisoned unused K/V slots (finite37/-29) preserved predictions and matched full prior output state. The CPU audit of saved captures separately verifies all historical rows and unwritten suffixes, including zero-filled native growth suffixes. `step-after.json` and `saved-state-cpu-audit.json` retain these checks.

Only then ran the prescribed draw, once: three warmups per path, then **A B B A with five fresh calls per slot**, on each state. A reconstructs the exact prior Git methods for separate compiled blocks over the same immutable loaded weights; B calls the selected whole-step host entry. A's diagnostic host driver explicitly performs embedding, each prior block's unchanged validation/growth/publication, final norm/head and argmax. Both paths use identical cloned full state, and all returned predictions/full state are compared. B's logits are checked separately with output lifting; timed B keeps production output lifetime. All **54 warmups and180 timed samples** passed, with no trimming, redraw or added timing shape/geometry. The diagnostic driver and clone/check overhead outside each timing interval make this a local construction experiment, not a substitute for request-level pairing.

| State | Position | Build A ms | Build B ms | Completion A ms | Completion B ms |
|---|---:|---:|---:|---:|---:|
| qwen-zh | 73 | 0.780333 | 0.660500 | 47.237583 | 46.293167 |
| funasr-zh | 90 | 0.797813 | 0.693833 | 45.904730 | 47.038271 |
| wenet-aishell-zh | 74 | 0.794063 | 0.691312 | 46.011750 | 45.868167 |
| qwen-en | 214 | 0.817770 | 0.666166 | 47.340208 | 48.172687 |
| qwen-en | 255 | 0.778104 | 0.741355 | 45.407188 | 49.267916 |
| qwen-en | 256 | 0.872938 | 0.851125 | 50.136167 | 49.066083 |
| qwen-en | 257 | 0.792521 | 0.666125 | 49.767542 | 49.301812 |
| whisper-jfk-en | 161 | 0.782229 | 0.703646 | 46.816626 | 46.169354 |
| wenet-librispeech-en | 132 | 0.776959 | 0.671458 | 46.297854 | 46.254374 |

B's completed-call median is lower for6/9 states; the three unfavorable states remain in the table and raw evidence. No gain is admitted. Across B's timed calls, median graph-call construction is0.602604ms and median surrounding validation/preparation/publication envelope is0.0864995ms. These component medians are not additive E2E savings. First B call:15.350709ms build/672.160209ms completion; first capacity512 call:5.992875/54.986167ms. These envelopes include deferred compilation and execution, not pure compiler time. Diagnostic peak was4698463496bytes. Source hashes bind the precommit diagnostic to the final committed source.

No source compilation, numerical or state failure occurred, and no repaired or second source candidate was tried. CPU smoke passed before reuse, after reuse, after implementation and on the final commit; the oracle guard passed against the actual dispatch base. Final logs retain a tokenizer regex warning from the installed stack; no tokenizer option was changed, and canonical evidence confirms pinned prompt IDs and identical complete output pairs. The device-information call also emitted its API deprecation warning, retained in `environment.log`.

**Actual whole-step execution and MSL dependencies.** On the exact final commit, `execution-proof.py` completed separate production-only and lifted-output passes over all six original trajectories. Each pass evaluates **129 actual whole-step calls**, plus168 prefill consumer calls. All129 decode predictions and **7224 full decode KV arrays** match the prior prototype at identical cloned inputs, with all offsets/capacities and object-identity publication checks. Prefill adds168 exact hidden and336 exact full-KV comparisons. Every request starts with28 empty caches. The lifted pass additionally checks all129 complete logits against the prior prototype; every element is exact.

There is **one stable whole-step callable**,129 calls, exactly **two traces** and127 reuse calls. It handles87 distinct teacher-token values and117 distinct positions:127 calls use capacity256 and two use512. The graph's closed-over names are blocks, embedding, norm and the MLX namespace, with dynamic token/state/position arguments. Twenty-eight stable prefill consumers each trace the six actual prefill lengths. These are Python trace counts, not GPU dispatch counts.

The two actual production step graphs show1 embedding Gather,85 RMSNorm primitives (84 block input/Q/K norms plus final norm),197 Matmuls (196 block projections plus tied head),56 dynamic KV updates,56 RoPE operations,28 native SDPAs,28 authored CustomKernels and1 argmax ArgReduce. For both outputs of every CustomKernel, the retained graph contains an explicit dependency path to the returned prediction (or returned prefill hidden array). The arrays at those roots were actually evaluated, synchronized, checked and hashed; graph export alone is not the proof. Growth nodes can appear upstream of the graph input because the export includes the actual lazy host-prepared arrays.

The separate lifted pass evaluates **7560 actual MSL result arrays** and checks all **3612 actual decode masks** against `physical_slot <= current_position`. It exposes both MSL outputs, masks and full logits via installed compile output lifting, intentionally extending lifetimes. Production and lifted passes have identical hashes for all297 returned-output groups. All graphs and dependency paths are retained; two complete-step graphs per pass and168 prefill graphs per pass. Production/lifted diagnostic peaks are4698463496bytes. Export, clone comparison and extra evaluation make these passes diagnostic only. Physical dispatch counts, traffic, registers/spills, occupancy and GPU-busy attribution remain unknown. One compiled step is not claimed to be one GPU kernel.

**5. Judge → exact-commit quality and terminal disposition.**

| Requirement | Result |
|---|---|
| Registered numerical gate | **GATE PASS134/135 =99.2593percent**, zh27/27, en107/108; `gate.log` |
| Numerical prior→candidate |134/135→134/135; same qwen-en prefill-step mismatch; no comparative latency claim |
| Corrupt control | **CONTROL PASS**, corrupted0/135 predictions rejected; `control.log` |
| TG256 primitive |18 original captures plus zero, finite random, cancellation, mixed magnitude and step-two views: **23/23 PASS**, exact BF16 sums, normalized max0ULP; both outputs evaluated with finite shape/dtype checks |
| Actual whole-step and state |129 steps/pass, exact complete logits/predictions/KV, native growth, six resets,3612 actual masks and all MSL output dependencies |
| Frozen-original review |All six complete outputs identical; named substantive review and **SEMANTIC REVIEW ACCEPTED** |
| Registered benchmark |Unchanged five-repeat command, original six-case warmup and scorer, all30 samples retained; every repetition passes quality |
| Source/artifact boundary |Only three runtime files committed; report/runs uncommitted;68 hash/size-verified tensor objects outside Git |

The **candidate-only, unaccepted** complete-request metric is **1731.509300596280ms**, with peak MLX memory **4307249840bytes**. The ordinary benchmark has no diagnostic hooks. Its original boundary runs from audio decode/features through encoder, prefill, fixed-trajectory decoding and completion synchronization; asset validation, model loading and the original warmup remain excluded. Normal host state preparation/publication is included. `final-commands.json` records the exact argv, commit, start/end and return status of both execution proofs, primitive, gate, control, benchmark and semantic collection. No E2E baseline is fabricated and no cross-task latency ratio is computed.

| Case | Candidate request median ms |
|---|---:|
| qwen-zh | 840.989333 |
| funasr-zh | 1139.905167 |
| wenet-aishell-zh | 814.495833 |
| qwen-en | 3942.607209 |
| whisper-jfk-en | 2869.343541 |
| wenet-librispeech-en | 3050.948209 |

Trusted-main `orchestrate/semantic_compare.py` used runtime `qwen3-asr-mlx`, original ddc2f479/public, exact candidate 19b7f552c76ea465ba1e08e8a251bbaa76cb487c/candidate, the existing target suite/snapshot, and `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/campaigns/qwen3-asr-m2-astra-msl-3h-20261008/original-output`. Originals were not regenerated. Reviewer **Codex /root worker asr-m2-astra-msl-full-step** read every complete raw/decoded pair, token sequence and finish metadata. The Chinese near-stagnation qualifier, Damo Academy invitation and Guangzhou association phrase are unchanged. English interjections/negations, solo-music versus writing-for-others contrast, both JFK clauses and country/you roles, and the sorrow/cotton/fantasy/hopes/dreams contrast are intact. Case-specific reasons and full excerpts are in `semantic/review.json`; the original ASR truth was not independently rescored. No new omissions, contradictions, unreadability or truncation were observed.

`external-objects.json` manifests **68 objects /700475663bytes**, with verified SHA256, byte size, URI, producer and reproduction/restore instructions:36 original primitive objects, nine complete-state captures and23 final primitive output objects. No tensor or device binary is committed. `preserved-controls.json` records the seven previous failed A/A reports and their hashes; no new control draw or historical mutation occurred.

The capability anchor is satisfied, but **STOP/defaultOFF/archive_only remains required**. Future gain admission still needs qualified A/A, registered ten-quartet paired-log positive confidence and3percent per-case guardrails, followed by fresh independent confirmation. This task assesses complete-step compiler correctness; it does not complete common-optimization performance coverage. No self-dispatch, source integration, target publication or claim of frontier closure is made.

The final current-state requirement audit is `evidence/completion-audit.json`; the canonical worker handoff receipt is `evidence/handoff.log`. Completion is within45minutes of dispatch and before the source cutoff.

TASK-DONE asr-m2-astra-msl-full-step

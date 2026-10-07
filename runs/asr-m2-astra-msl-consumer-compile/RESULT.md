---
slug: asr-m2-astra-msl-consumer-compile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed in registered numerical and semantic checks; comparative performance unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after: 1180.1658676941806
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: asr-m2-local-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact compiled TG256 post-attention consumer is executable and preserves all fixed local outputs and full quality checks; local timing is mixed and this capability-only contract forbids E2E gain admission or source integration.
direction_evidence: RESULT.md,runs/asr-m2-astra-msl-consumer-compile/evidence/consumer-summary.json,runs/asr-m2-astra-msl-consumer-compile/evidence/execution-production.json,runs/asr-m2-astra-msl-consumer-compile/evidence/execution-lifted.json,runs/asr-m2-astra-msl-consumer-compile/evidence/final-commands.json
direction_reopen_trigger: A separately registered gain task with qualified A/A, ten-quartet paired-log positive confidence and 3percent per-case guardrails, followed by fresh independent confirmation.
summary: Correct compiled-consumer capability on exact source with complete quality and execution proof; STOP archive-only default-off, without performance admission.
---

Completed the bounded compiled-consumer trial at **c279dac19413bcafe08638df0c6ae152aa3448cd**, from dispatch base **ddc2f47903777c0898971b9ce48b2e0bce3855f1**. The implementation is correct for the configured capability anchor. Its required disposition is **STOP / archive_only / default OFF**. Only the three allowed runtime files are committed. `Engine` still defaults to stock `public`; explicit `candidate` selects the compiled prototype. No source is integrated or published. `RESULT.md` and `runs/**` remain uncommitted for the supervisor.

All evidence references below are relative to `runs/asr-m2-astra-msl-consumer-compile/`, unless an absolute or upstream archive path is named.

**1. Memory → reused boundaries.** Read the compiled task first, TASK, repository philosophy/architecture, recipe index, EXPERIENCE, repository profiling skill, and installed Metal KernelWiki SKILL/README/workflow. Memory supplied calibration and final-handoff cautions; task-local source and measurements below are current evidence. Read both previous MSL RESULTs, both manager audits and the path-profile RESULT; `evidence/consulted-evidence.json` retains their exact paths and hashes. The first TG256 implementation was independently checked in its own archive; TG32 was slower in all 12 decode captures of its prior fixed local draw. Applied the exact first three-file patch from `runs/asr-m2-astra-msl-residual-rms/diff.patch`, candidate `ceffcb74fcde411a3ce0253f93d8b32f7ef5f7cb`. The second TG32 implementation was not adopted.

Retrieved `msl-programming`, `msl-optimization`, `mlx-custom-rms`, and `mlx-execution` with full source metadata. Actual query/get outputs, commands, source IDs, URLs, revision notes and unpublished `artifact_ref` limitations are in `evidence/wiki-*.txt` and `wiki-applicability.json`. Installed MLX **0.31.2** governs: `installed-api.log` records compile, implicit outputs, graph export, synchronization and already-compiled `nn.silu`. The [versioned compilation guide](https://github.com/ml-explore/mlx/blob/v0.31.2/docs/src/usage/compile.rst) was also inspected. Existing compiled SiLU/GELU are baseline behavior; this trial composes a larger pure consumer. M4 primitive records and M1/M4 recipe gains are not M2 evidence; no MSL4.1-only interface, new dependency or system change was used.

Recipe `compile-fusion-of-parity-mandated-seams` is **NOT_APPLICABLE** to its original optimization preconditions: this consumer is not the recipe's parity-mandated explicit norm/RoPE chain, and dispatch-bound GPU behavior is not established. Its fixed-shape reuse, rounding, narrow-scope negative results and full-state transfer limits informed this trial. Local construction savings do not transfer its E2E gains or close decoder-block/full-step compilation. No new recipe was drafted because the result adds no validated general mechanism beyond that existing compiler guidance.

**2. Evidence → exact consumer before refinement.** Fixed Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16; Apple M2 `applegpu_g14g`, 17179869184-byte unified memory, macOS 15.7.3; six real clips, language hints, empty context, greedy generation, fresh request KV, max 256 and checkpoint EOS 151643/151645. The supplied venv/snapshot and only leased `CUDA_VISIBLE_DEVICES=0` were used (`evidence/environment.json`). Device processes were serialized through `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Canonical semantic collection owned that lock without nesting. No running experiment or unrelated process was altered.

The cited native postnorm/MLP envelopes identified a real consumer but were not summed as E2E recovery. Before compiling, `consumer-diagnostic.py before` verified all 18 source/audio/prompt/input hashes, dispatch-to-capture source equivalence, BF16 D2048/epsilon 1e-6, saved postnorm weight identity, and layer-0 postnorm/gate/up/down weights against original checkpoint keys. `validate_corpus` checked the frozen suite and full snapshot manifest. Actual prefill T values are 73, 90, 74, 214, 161 and **132** (LibriSpeech); decode T=1.

The eager TG256 complete consumer performed exactly three recorded warmups and five measured fresh outputs per capture: **54 warmups and 90 timed calls**. One separate untimed eager reference output per capture was constructed and retained for hidden-output comparisons before the warmup draw; it was not counted as a measured sample. This same reference setup is explicit in the after-draw script. Inputs were evaluated once outside this isolated diagnostic. Timing begins before the callable, records its Python/build return, then evaluates the complete production hidden output and synchronizes before ending. Allocations, contiguous preparation and all operations the production caller needs remain inside the interval. Array comparison/hashing is outside it. A Python return is lazy graph construction, not device completion.

Before refinement, per-capture median build cost was **0.020458–0.036750 ms decode** and **0.029042–0.059291 ms prefill**. Complete synchronized consumer medians were **1.147834–1.482167 ms decode** and **4.167750–8.557042 ms prefill**. Build/complete ratios were **1.78–2.55% decode**, **0.46–1.32% prefill**. These are isolated host intervals, not GPU-busy attribution or an additive E2E bound. Complete raw samples are `evidence/consumer-before.json`.

**3. Hypothesis.** One shape-specialized compiled pure consumer per decoder layer can avoid repeated Python construction while preserving the exact TG256 MSL and existing MLP arithmetic. The boundary is attended tensor plus original residual → TG256 residual/post-RMSNorm → existing TextMLP → final residual addition. Attention, caches, scheduling, weight layout, generation and precision remain outside and unchanged. No claim that custom Metal plus compilation becomes one fused GPU dispatch was made. The hypothesis and pre-edit measured shares are recorded in `evidence/decision.json`.

**4. Try → one implementation and fixed local draw.** After strict weight loading and `mx.eval(model.parameters())`, each candidate layer captures its immutable loaded norm weight, epsilon and MLP and creates exactly one `mx.compile(consumer, shapeless=False)` callable for the Engine lifetime. Different shapes/dtypes specialize normally; there is no unsafe shapeless branch, per-token lambda, environment-only selector or silent eager fallback. The whole `msl_residual_rms.py` file is byte-identical to the first archived version (`evidence/tg256-identity.json`), which proves both SOURCE and kernel factory unchanged: T=BF16, grid `(256,T,1)`, threadgroup `(256,1,1)`, two outputs and both cross-group barriers. BF16 residual rounding, FP32 reduction/precise rsqrt, BF16 cast before weight multiplication and original MLP operation ordering are retained.

No compiler, kernel or numerical failure occurred, so no refinement repair or second source candidate was attempted. CPU smoke passed before reuse, after reuse, after compilation and on the final commit. The source guard passed. `evidence/candidate.diff` is the exact committed three-file delta; after-draw runtime hashes equal final committed bytes.

For each of all 18 captures, A=exact eager TG256 complete consumer and B=compiled same consumer. Recorded exactly three warmups per path, then **A B B A**, five fresh calls per slot: **108 warmups and 360 timed outputs**. Every output comparison was finite, shape/dtype correct and byte-identical, with maximum hidden absolute error **0**. No samples were trimmed or redrawn. The eager reference construction noted above is a separate untimed setup call; it did not replace any prescribed warmup or slot. `evidence/consumer-after.json` retains every sample and comparison; `consumer-summary.json` derives the following medians.

| Capture | T | Build A / B, ms | Completion A / B, ms | Local completion B/A |
|---|---:|---:|---:|---:|
| qwen-zh / prefill | 73 | 0.048083 / 0.012708 | 5.005584 / 4.374688 | 0.873962 |
| qwen-zh / decode-1 | 1 | 0.031750 / 0.011270 | 1.278895 / 1.223708 | 0.956848 |
| qwen-zh / decode-3 | 1 | 0.027270 / 0.010000 | 1.142459 / 1.128208 | 0.987526 |
| funasr-zh / prefill | 90 | 0.035375 / 0.010167 | 4.104042 / 4.060147 | 0.989304 |
| funasr-zh / decode-1 | 1 | 0.028417 / 0.009396 | 1.162667 / 1.124417 | 0.967102 |
| funasr-zh / decode-3 | 1 | 0.023166 / 0.009021 | 1.169605 / 1.122126 | 0.959406 |
| wenet-aishell-zh / prefill | 74 | 0.029625 / 0.010125 | 4.072334 / 4.006854 | 0.983921 |
| wenet-aishell-zh / decode-1 | 1 | 0.027917 / 0.010375 | 1.171500 / 1.114333 | 0.951202 |
| wenet-aishell-zh / decode-3 | 1 | 0.027104 / 0.009187 | 1.179104 / 1.175521 | 0.996961 |
| qwen-en / prefill | 214 | 0.041792 / 0.015437 | 8.360708 / 8.518958 | 1.018928 |
| qwen-en / decode-1 | 1 | 0.029229 / 0.008334 | 1.134104 / 1.220000 | 1.075739 |
| qwen-en / decode-3 | 1 | 0.025791 / 0.009104 | 1.158625 / 1.112729 | 0.960388 |
| whisper-jfk-en / prefill | 161 | 0.033834 / 0.009791 | 6.518687 / 6.394021 | 0.980876 |
| whisper-jfk-en / decode-1 | 1 | 0.026562 / 0.008521 | 1.125792 / 1.105583 | 0.982050 |
| whisper-jfk-en / decode-3 | 1 | 0.026416 / 0.009021 | 1.113333 / 1.106604 | 0.993956 |
| wenet-librispeech-en / prefill | 132 | 0.031104 / 0.011605 | 6.466979 / 6.252854 | 0.966890 |
| wenet-librispeech-en / decode-1 | 1 | 0.027021 / 0.008104 | 1.143001 / 1.120916 | 0.980679 |
| wenet-librispeech-en / decode-3 | 1 | 0.027959 / 0.008167 | 1.116000 / 1.115105 | 0.999198 |

B's build medians were **0.008104–0.011271 ms decode**, **0.009792–0.015438 ms prefill**. Completed-time medians were lower for B in **11/12 decode** and **5/6 prefill** captures; retain the opposite results too. Ratios span **0.951202–1.075739 decode**, **0.873962–1.018928 prefill**. This is the prescribed local diagnostic, not a stable E2E gain decision.

The first B prefill call (T73) took **0.152875 ms** to return and **414.313500 ms** through evaluated completion, including deferred compilation/code-generation work; its three warmups totaled **426.386709 ms**. First B decode took **0.113125 / 1.303958 ms** build/completion. First B calls for the other five unseen prefill shapes took 0.112292–0.134459 ms build and 4.155084–8.289458 ms completion. Every first call and every warmup remains in raw evidence. Isolated after-draw peak MLX memory was **4,698,463,496 bytes**. These are completed first-call envelopes, not a separately isolated compiler-only GPU time.

After the source-only commit, unchanged primitive quality checked all **18 real captures plus zero, finite random, cancellation, mixed magnitude and step-two views**. All **23/23** passed: BF16 sums exact and normalized max **0 BF16 ULP**, inside the unchanged per-element <=1 rule. Both outputs were evaluated, and generated MSL/signature/template/grid/threadgroup are retained in `evidence/primitive-final.log`. All raw tensor binaries stay outside Git, with URI/size/SHA-256/producer/reproduction records in `evidence/external-objects.json` (36 original captured objects and 23 exact-candidate check files).

**Actual compiled execution and reuse.** `evidence/execution-proof.py` uses installed runtime graph export and evaluation in two separate diagnostic passes on the exact commit. It never disables compilation or substitutes eager execution, and is never imported by the final gate or ordinary benchmark.

- **Production output-only pass:** all six complete frozen trajectories invoked **28 stable compiled function objects**, **135 calls each**, totaling **3,780 evaluated hidden outputs**: **168 prefill and 3,612 decode**. Each instance traced exactly **seven** BF16 input shapes, hence **196 trace events and 3,584 cache-hit calls**. Tracing counts are Python compiler observations, not GPU-dispatch counts. Before evaluating each actual returned hidden array, the runtime DOT graph contained one authored `CustomKernel` node with **both output dependency paths reaching that hidden output**. One representative graph per layer/shape is retained in `graphs-production/`; per-call checks, final hidden hashes, loaded weight hashes and all actual shapes are in `execution-production.json`. Graph labels alone are not the proof: each returned real array was then evaluated, synchronized, checked finite and hashed.
- **Lifted-output pass:** the diagnostic uses the installed `mx.compile(outputs=...)` facility to expose both MSL outputs from the same compiled body. This deliberately extends their lifetime compared with ordinary forward. It evaluates and hashes **7,560 actual MSL result arrays**, alongside all 3,780 production hidden results, in real ASR prefill/decode for every clip. It again has 28 stable callables and 196 traces; these are not saved tracing placeholders. **Every hidden shape/dtype/hash matches the output-only pass**. `execution-lifted.json` and `graphs-lifted/` retain the proof. The lifted pass establishes actual intermediate execution; it is not a claim that its extra output lifetime is the ordinary benchmark's lifetime.

Both passes scored 134/135 against the frozen trajectory. Diagnostic peak memory was **4,748,795,144 bytes** for each pass. Their per-layer synchronization, graph export, extra intermediate lifetime and hashing make their durations unsuitable for performance comparison. Physical kernel dispatches, register occupancy/spill and traffic remain unknown. The observed compiled graph has `CustomKernel`, separate matrix multiplications and a compiled elementwise activation chain; no single-kernel consumer or whole-step compilation claim follows.

**5. Judge → exact committed quality, context and terminal disposition.**

| Requirement | Authoritative evidence and outcome |
|---|---|
| CPU structure and source scope | Four smoke PASS logs; `guard.log` PASS; three allowed committed files |
| TG256 identity and primitive quality | `tg256-identity.json`; `primitive-final.json`, 23/23 PASS, max 0 ULP |
| Complete consumer preservation | `consumer-before.json` and `consumer-after.json`; all prescribed outputs byte-identical |
| Compiled reuse and real execution | `execution-production.json`, `execution-lifted.json`; 3,780 calls/pass and both MSL results evaluated/consumed |
| Registered numerical acceptance | `gate.log`: **GATE PASS 134/135**, zh **27/27**, en **107/108** |
| Before→after numerical quality | Bootstrap **134/135 → 134/135**, with the same qwen-en step-0 mismatch |
| Corrupt control | `control.log`: **CONTROL PASS**, corrupt predictions **0/135** rejected |
| Ordinary whole-request context | `benchmark.json`: unchanged registered command, five repetitions, **30 samples**, original six-request warmup and scorer |
| Frozen-original behavior | `semantic/`: six complete transcript pairs identical; named review; `semantic-check.log` **SEMANTIC REVIEW ACCEPTED** |
| Current completion/artifact binding | `completion-audit.json` and canonical `handoff.log` |

The unaccepted candidate-only registered metric is **1180.165867694 ms**, with measured peak MLX memory **4,307,249,672 bytes**. Each repetition passed the unchanged numerical score. The benchmark still includes audio decode/features, encoder, prefill, fixed-trajectory decoding and completion synchronization, and excludes asset validation, loading and its original warmup. No compilation or runtime work was manually pre-staged before that benchmark process: it constructed a fresh Engine and executed the unchanged six-case warmup itself. Cold/shape compilation and diagnostic warmup costs are separately reported above; the benchmark source was not instrumented or edited. `final-commands.json` retains exact argv, candidate SHA, start/end times and zero return codes.

| Case | Whole-request candidate median, ms |
|---|---:|
| qwen-zh | 582.198875 |
| funasr-zh | 809.664417 |
| wenet-aishell-zh | 520.572209 |
| qwen-en | 2798.934917 |
| whisper-jfk-en | 1779.742083 |
| wenet-librispeech-en | 2210.299042 |

No E2E baseline is fabricated for comparison with this candidate context. The separate historical stock/prototype measurements are not paired with this run, and no cross-task gain ratio is derived.

Canonical semantic collection used trusted-main `orchestrate/semantic_compare.py`, runtime `qwen3-asr-mlx`, original `ddc2f479/public`, this exact committed `candidate`, the fixed suite/checkpoint, and `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/campaigns/qwen3-asr-m2-astra-msl-3h-20261008/original-output`. Originals were reused, never regenerated. Reviewer **Codex /root worker asr-m2-astra-msl-consumer-compile** read every complete pair. The Chinese trading-stagnation qualifier, Damo Academy invitation and Guangzhou association phrase are unchanged. The English interjections/negations/solo-career contrast, both JFK clauses and country/citizen roles, and sorrow/cotton/fantasy/hopes/dreams contrast are all unchanged. Full token IDs, decoded/raw text, EOS and character checks match. Complete excerpts and case-specific reasoning are in `semantic/review.json`; this is regression judgment, not an independent ASR ground-truth score. Existing tokenizer warnings remain recorded without changing tokenizer/reference semantics.

The correctness capability anchor is satisfied; **performance/source admission remains unavailable by design**. Seven failed calibration controls remain preserved. A future gain claim requires a separately registered qualified A/A, ten-quartet paired-log positive confidence with 3% per-case guardrails and fresh independent confirmation. Mixed local completion results do not establish saturation or compiler impossibility. Local consumer compilation does not complete decoder-block/full-step graph work. No trial source integration, default promotion, public delivery or self-dispatch occurred. The only added maintained surface on this task branch is the bounded candidate; supervisor archival owns its future disposition.

Canonical `worker_handoff` is run after this final report marker; its exact output is retained in `evidence/handoff.log`. The worker does not claim the supervisor's later independent verification or archival actions.

TASK-DONE asr-m2-astra-msl-consumer-compile

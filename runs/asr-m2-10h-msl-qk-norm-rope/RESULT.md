---
slug: asr-m2-10h-msl-qk-norm-rope
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in numerical, semantic, or complete-state checks; performance unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: null
metric_after: 2666.912379325714
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
recipe_outcomes: qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: asr-m2-10h-msl-qk-norm-rope
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Native-order QK MSL preserves all captured states and full ASR quality, but exploratory mixed block signs and unqualified apparatus do not admit a source gain.
direction_evidence: RESULT.md,runs/asr-m2-10h-msl-qk-norm-rope/evidence/audit.json,runs/asr-m2-10h-msl-qk-norm-rope/evidence/paired.json,runs/asr-m2-10h-msl-qk-norm-rope/evidence/execution.json
direction_reopen_trigger: Qualified apparatus and a new registered ten-quartet positive-confidence paired protocol with 3 percent case guards and independent confirmation.
summary: Authored TG32 native-order QK RMSNorm/RoPE executes in full decode with exact local state and unchanged quality; archive-only STOP with no gain admission.
---

# Result and scope

Candidate `8045e5e54deb02986121fb705dc7173b184920dd` implements one authored Q/K RMSNorm-to-RoPE MSL primitive at B1/M1/Q16/K8/D128. The only selected geometry is 24 threadgroups of 32 threads, four adjacent norm values per lane, grid(768,1,1). It is selected only by the explicit candidate engine. The public default remains unchanged. Contract verdict is STOP/archive_only/defaultOFF, even though the correctness capability anchor is demonstrated. No WIN, ENABLE, stable latency gain, target delivery or campaign saturation is claimed.

Exact target: Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2 16 GiB, macOS15.7.3, MLX0.31.2; six pinned clips, supplied language hint, empty context, greedy max256, checkpoint EOS151643/151645, fresh request KV and frozen official trajectories. Venv `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`; model `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`; only dispatch lease CUDA_VISIBLE_DEVICES=0. All model work used `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; semantic collector owned its own lock. Each process used one Engine and closed it in finally.

# Memory -> evidence -> hypothesis -> try -> judge

Memory: consulted recipes/INDEX.md, EXPERIENCE.md, all three task recipes, the existing legacy `candidate_metal_qk_norm_rope.py`, and the M4 archived RESULT. The M4 trials had mixed/negative worker timings and failed independent semantic receipt validation; none supplies M2 quality or performance evidence. Prior ASR control/observer memory also warned that green quality does not qualify the apparatus or finish handoff. Read the enginetailor-profiling skill and retrieved actual Metal KernelWiki pages msl-programming, msl-optimization, mlx-rope-qk, mlx-execution and measurement with registered source metadata under evidence/wiki/. Their M4/MLX0.31.2 probes, live0.32.3 documentation and MSL4.1 guidance do not establish M2 runtime capability.

Evidence: restored exact engine.py, mlx_model.py and TG256 msl_residual_rms.py from19b7f552 before any adaptation. The manager source review and downloaded rms_norm.metal, normalization.cpp, defines.h, rope.metal and rope.cpp bind MLX commit68cf2fddd8de5edd8ab3d926391772b2e2cedad8. Native D128 normalization uses32threads with four adjacent reads, FP32 reduction and BF16 normalized rounding before weight multiplication. RoPE uses FP32 frequency/angle, fast sin/cos and FP32 two-product rotate-half before final BF16. The old fused product uses different norm/trig/product rounding, so only head routing/lazy construction informed reuse.

Captured27 actual complete-step states: layers0/13/27 at first decode of all six clips, plus qwen-en positions255/256/257. Raw Q/K, distinct norm weights, position, hidden input, complete input/output KV and original block output are saved outside Git. capture.json binds model manifest, official corpus, suite, audio and prompt to exact source. Native boundary measurements used3warmups+5fresh calls each for QK and complete block,432 total calls. Every baseline replay was exact. QK median completion envelope0.388458..1.482708ms; complete block2.997208..16.607000ms. Construction and completion remain separate in raw rows. These synchronized nested envelopes are not additive headroom or GPU duration; the older path profile supplied the task's nominated wall share, not a new GPU-busy attribution.

Hypothesis: one source-bound native-order MSL can replace both norms and both RoPE operations while preserving real ASR values, state and full quality. decision.json records TG32 before candidate timing. All32 SIMD lanes participate in reduction; a threadgroup barrier publishes the normalized row before rotated reads. Dynamic int32[1] position remains an input array, without per-layer item or CPU sync. Separate Q/K weights remain BF16 inputs. No precision, projection, KV, mask, SDPA, output projection, MLP, audio encoder, prefill, generation or synchronization change was added to the restored prototype.

Try: authored msl_qk_norm_rope.py and wired it only into make_decode_block. Existing TG256 residual MSL and engine.py remain byte-identical to19b7f552. CPU smoke passed before restoration, after restoration, after candidate editing and at final source. Generated signature is in precheck-final.log; position is a constant-address-space int array, Q/K and weights are device BF16 pointers. The actual native input strides were Q[2048,2048,128,1], K[1024,1024,128,1]; native output strides Q[2048,128,128,1], K[1024,128,128,1]. layout.json records the Metal metadata probe. Kernel object is lazy and cached; imports remain CPU-safe. No emitted-vector, no-spill, pipeline occupancy or physical dispatch-count claim is made.

The first diagnostic precheck encountered a Python zero-length suffix reduction at position255 after12 exact states. This was a diagnostic reporting failure, not a shader compile/numeric failure. The original log and partial JSON remain; check-final.py uses an explicit zero identity for empty suffixes. No candidate source or geometry changed. A runner invoked before semantic validation completed exited before any device work; final-device.log preserves it. The subsequent runner began after SEMANTIC REVIEW ACCEPTED. No fixed timing draw was restarted or trimmed.

Judge: all27 candidate Q/K outputs, full block outputs, full K/V, historical key rows, unwritten suffixes and new keys are exact, finite and shape/dtype matched; maximum absolute/relative error and BF16 ULP distance are0. Full per-state comparisons and first-difference fields are in precheck-final.json. Tensor URI/hash/byte-size/producer/reproduction records are in external-manifest.json, with raw arrays at `/Users/haiyan-infiniai/Agent4Kernel/enginetailor-artifacts/asr-m2-10h-msl-qk-norm-rope/`. Diagnostic state clones never publish into production requests.

# Exact committed quality and execution

On `8045e5e54deb02986121fb705dc7173b184920dd`, registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed GATE PASS:134/135=99.259259%, Chinese27/27 and English107/108. The only official-reference mismatch is qwen-en step0, before this M1 mechanism. Corrupt `--control` printed CONTROL PASS with0/135. These match the earlier prototype quality counts but are fresh source-bound results. Dispatch-base guard and final CPU smoke passed.

The canonical qwen3-asr-mlx semantic collector used frozen b46ed5c/public originals and this exact candidate/candidate, without regenerating originals. Reviewer Codex /root read every complete text/token/EOS pair. All six pairs are identical, all finish with EOS151645, no replacement characters or unexpected controls. The Guangzhou statement, Damo invitation, stagnation statement, solo-versus-songwriter contrast, JFK ask-not contrast and cotton/hope contrast all retain their full meaning. The original disfluency in qwen-en is unchanged. Case-specific reasoning and excerpts are in semantic/review.json; trusted --check-review printed SEMANTIC REVIEW ACCEPTED. Original ASR truth is not independently certified.

execution.json proves129 actual decode calls across all six complete frozen trajectories,28 QK consumers per step,57 evaluated returned arrays per call, fresh28-cache reset per request and actual256->512growth. Each of3612 layer calls records both evaluated Q/K outputs and exact equality of K to its newly stored cache row. Compiled graph dependencies connect both outputs of all56 custom primitive nodes (28 QK and28 existing residual) to evaluated prediction; stored-key dependency paths are retained for both capacity specializations. This combines evaluated full-model results, stored state and graph causality; it does not infer execution from a selector alone. The diagnostic lifts Q/K outputs and changes their lifetime, so its wall time is not production timing. Unchanged prior component semantics are backed by byte equality and the full registered gate.

# Fixed exploratory complete-block draw

A is the exact19b7f552 make_decode_block function extracted from its Git AST and bound to the same immutable loaded weights; B is the committed adapted function. Both use identical compile specialization and cloned complete input state. Each state gets3warmups per arm, ABBA then BAAB,3fresh calls per slot: exactly648 measured and162 warmup calls. Every output and full KV comparison was exact. Construction/completion and all raw signs are retained in paired.json. Clone/check preparation is excluded only from this diagnostic. No redraw, trimming, optional stop, extra state or geometry sweep occurred.

Descriptive geometric mean of per-state median B/A is0.988196874;17/27 state medians favor B and10 do not. This is mixed exploratory evidence, not the registered ten-quartet E2E admission protocol.

| State | A median ms | B median ms | B/A |
|---|---:|---:|---:|
| qwen-zh-p73-L0 | 2.072396 | 2.159896 | 1.042221 |
| qwen-zh-p73-L13 | 2.740458 | 2.511709 | 0.916529 |
| qwen-zh-p73-L27 | 2.684271 | 2.353667 | 0.876836 |
| funasr-zh-p90-L0 | 2.955083 | 2.838354 | 0.960499 |
| funasr-zh-p90-L13 | 2.972042 | 2.997125 | 1.008440 |
| funasr-zh-p90-L27 | 3.149541 | 3.055104 | 0.970015 |
| wenet-aishell-zh-p74-L0 | 2.842646 | 2.785334 | 0.979838 |
| wenet-aishell-zh-p74-L13 | 2.935812 | 2.782542 | 0.947793 |
| wenet-aishell-zh-p74-L27 | 2.825771 | 2.790646 | 0.987570 |
| qwen-en-p214-L0 | 2.749354 | 2.657229 | 0.966492 |
| qwen-en-p214-L13 | 2.710666 | 2.518500 | 0.929107 |
| qwen-en-p214-L27 | 2.193042 | 2.469771 | 1.126185 |
| qwen-en-p255-L0 | 2.845437 | 2.613146 | 0.918364 |
| qwen-en-p255-L13 | 2.821563 | 2.885584 | 1.022690 |
| qwen-en-p255-L27 | 2.630395 | 2.685062 | 1.020783 |
| qwen-en-p256-L0 | 2.857166 | 2.765416 | 0.967888 |
| qwen-en-p256-L13 | 3.074875 | 3.073521 | 0.999560 |
| qwen-en-p256-L27 | 2.609937 | 2.796375 | 1.071434 |
| qwen-en-p257-L0 | 2.882354 | 3.010833 | 1.044574 |
| qwen-en-p257-L13 | 3.136188 | 3.057104 | 0.974784 |
| qwen-en-p257-L27 | 2.983125 | 2.878625 | 0.964970 |
| whisper-jfk-en-p161-L0 | 2.734792 | 2.702813 | 0.988307 |
| whisper-jfk-en-p161-L13 | 2.697854 | 2.738895 | 1.015213 |
| whisper-jfk-en-p161-L27 | 2.427708 | 2.614896 | 1.077105 |
| wenet-librispeech-en-p132-L0 | 2.738542 | 2.777458 | 1.014211 |
| wenet-librispeech-en-p132-L13 | 2.811416 | 2.727875 | 0.970285 |
| wenet-librispeech-en-p132-L27 | 2.916459 | 2.792438 | 0.957475 |

# Registered request context

Ran exactly `python -m enginetailor.models.qwen3_asr.bench --variant=candidate --repeats=5 --output=runs/asr-m2-10h-msl-qk-norm-rope/evidence/benchmark.json`. All30 rows retained and all five numerical trajectory scorings passed. Equal-language geometric mean request latency is2666.912379ms. This is unpaired context; no dispatch-stock request before value was measured in this task and metric_before is null. No E2E A/B or A/A was added. Baseline consumer numbers above remain diagnostic and are not substituted for the primary request metric.

# Recipe disposition and closure

- qk-norm-rope-fusion-under-graph=NOT_APPLICABLE: CUDA/SGL preconditions and prior M4 product timings do not transfer; its warning to measure the complete consumer informed this trial. No speed claim follows from fusion.
- cross-backend-norm-rope-cast-parity=HELD: native cast locations and operation order were preserved; all27 Q/K and full state comparisons are exact and full quality passes.
- native-fragment-reachability-gates-fuse=HELD: traced and evaluated complete decode proves this candidate reaches the measured regime, including new-key storage, rather than relying on a flag or isolated primitive.

No new recipe is drafted: this reinforces existing arithmetic and reachability lessons without a new independently qualified performance mechanism. Direction is TESTED_STOP, not abandoned. Reopen only through a manager-registered qualified apparatus and prospective paired admission with confidence and case guards.

# Budget and artifact boundary

Dispatch marker is2026-10-08T06:28:43Z. The task prose also lists a future source cutoff11:00:46Z and deadline11:45:46Z, inconsistent with that live marker; the stricter45minutes-from-dispatch was used for closure. Device work ended07:06:29Z,37m46s after dispatch: the35minute device milestone was missed by2m46s. This timing deviation is retained and blocks any claim of full budget-protocol compliance; no additional GPU work followed. Report generated2026-10-08T07:11:04.927066+00:00; actual handoff time is recorded in handoff.log. The40minute report/handoff target is assessed from that receipt, not inferred. The45minute hard cap ends07:13:43Z.

Only four allowed runtime files are committed. Root RESULT.md and all runs evidence remain uncommitted; no main/campaign/target ref was changed. Final audit.json validates source/artifact boundaries, fixed counts, hashes and exact candidate binding. The task is delivered as a bounded archived STOP with successful correctness capability and an explicit milestone deviation, not performance admission. HANDOFF READY is required before the visible completion marker.

TASK-DONE asr-m2-10h-msl-qk-norm-rope

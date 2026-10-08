---
slug: asr-m2-10h-audio-encoder-compile-r1
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after: 2581.5229190794544
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=HELD
direction_id: asr-m2-10h-audio-encoder-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete encoder compilation preserves every tested BF16 output and full ASR quality; exploratory local timings have mixed signs and unpaired request context cannot establish gain. Mandatory archive-only disposition remains in force.
direction_evidence: RESULT.md,runs/asr-m2-10h-audio-encoder-compile-r1/evidence/comparison.json,runs/asr-m2-10h-audio-encoder-compile-r1/evidence/execution.json,runs/asr-m2-10h-audio-encoder-compile-r1/evidence/benchmark.json,runs/asr-m2-10h-audio-encoder-compile-r1/semantic/review.json
direction_reopen_trigger: Separately registered task with qualified apparatus, fixed ten-quartet positive paired confidence and 3percent case guardrails, followed by fresh independent confirmation. Preserve this complete draw and all historical controls.
summary: One stable complete audio encoder callable covers all six real inputs with exact BF16 outputs; numerical/control/semantic/smoke/guard pass on the committed candidate. STOP archive-only defaultOFF; no calibrated performance admission.
---

Completed the bounded worker experiment on **4b8db51f31071e4b508559b91cd63fd538673447**, child of immutable dispatch base **b46ed5c2417d43ca1151633130472dcd703d4765**. The implementation is correct for the tested TASK scope and satisfies its correctness capability anchor. The verdict remains **STOP / archive_only / default OFF**, as required by the compiled contract. No source gain, integration, target qualification, or prefill-frontier closure is claimed. Source changes are committed only in the three allowed runtime files. RESULT.md and all runs evidence remain uncommitted for supervisor archival.

Evidence references below are relative to `runs/asr-m2-10h-audio-encoder-compile-r1/`. No package, judge, oracle, corpus, suite, metric, benchmark, generation setting or historical run was changed. No source repair, second mechanism, A/A draw, shape sweep, additional paired E2E set, trimming, redraw or optional stopping occurred.

**1. Memory → exact authority and applicable experience.** Read the compiled contract before TASK, then the branch/base/lease, philosophy, architecture, profiling skill, recipe index and experience ledger. Prior memory supplied calibration and lifecycle cautions; current source and fresh artifacts determine this result. Read the archived path-profile report, latest gateup-r3 report and manager audit, plus the full-step report. The gate/up649e8f5 candidate was independently correct but mixed and unadopted; none of that refinement is accumulated. `consulted-evidence.json` and `reused-evidence.json` bind the source records. Existing failed calibration controls and the incomplete prior full-step paired trial remain unchanged.

Applied Metal KernelWiki and retrieved `msl-programming`, `msl-optimization`, `mlx-execution` and `measurement` with registered sources. Complete retrievals and applicability are in `wiki-*.txt` and `wiki-applicability.json`. Relevant sources include the MLX0.31.2 custom-kernel signature implementation, normalization kernels/dispatch, Apple address-space and synchronization contracts, and MLX compile/eval/synchronize documentation. The online compile/synchronize pages show0.32.3; the installed0.31.2 docstrings in baseline.json and actual local behavior govern the API. M4/M5 observations and MSL4.1 capabilities do not establish an M2 result. No new dependency or unsupported API was adopted.

Recipe outcomes are narrow: **prefill-bucket-graph-capture=NOT_APPLICABLE** to its CUDA capture and fixed-buffer performance mechanism. Its cold/replay and shape-amortization warnings apply, but no CUDA graph or transferred speed claim exists. **compile-fusion-of-parity-mandated-seams=HELD** for stable callable reuse and preservation of the original BF16 seam on installed MLX. Earlier M4 prefix/tail and full-step negative confirmations prevent extrapolating local construction or graph size into gain. The present encoder outputs are exact, but this does not reproduce that recipe's M1/M4 speed results or prove device fusion. No new portable performance lesson warrants a recipe or additional runtime variant.

**2. Evidence → measure the original complete encoder first.** Restored engine.py, mlx_model.py and msl_residual_rms.py byte-for-byte from **19b7f552c76ea465ba1e08e8a251bbaa76cb487c**; `restoration.json` records all three expected/actual Git blobs, asserted before model work. Initial smoke and restored-source smoke passed. The inherited authored TG256 MSL, text full-step graph, KV ownership, MLP and generation bytes/contracts remain unchanged, as checked by whole-file/AST comparisons in reused-evidence.json. Source-bound prior MSL primitive, both-output dependency, mask, full-KV, growth and publication proofs transfer only for those unchanged components. The expensive old capability ladder was not repeated.

Environment: Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16; Apple M2 applegpu_g14g with17179869184bytes unified memory, macOS15.7.3; MLX/MLX-Metal0.31.2, torch2.12.1, transformers4.57.6 and qwen-asr0.0.6. Used the prescribed qwen3-asr-20261007 venv and existing Qwen3-ASR-1.7B weights. Dispatch CUDA_VISIBLE_DEVICES=0 remained unchanged. Every model-bearing stage ran serially under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; semantic collection acquired that same lock itself, without nesting. Each diagnostic closed its one Engine in finally; canonical gate/benchmark/collector own their normal lifecycle.

The original consumer takes the actual official-processor trimmed, materialized BF16 mel and returns every completed encoder output. CPU preprocessing/input preparation are outside this local boundary, and remain inside the unchanged request benchmark. baseline.py captures complete original outputs, audio/prompt/source/model/suite bindings, dtypes, window groups and token counts in baseline.json and external safetensors. It ran exactly18 warmups and30 measured calls, three plus five per input. Construction and completion are separate. Initial corpus validation was27.246607s and Engine load/preparation7.835512s; comparison Engine load was16.833200s. These separate-process setup observations are not latency arms.

| Case | Actual mel BF16 | Output BF16 | Original attention window lengths | Initial original median ms |
|---|---|---|---|---:|
| qwen-zh | 128x420 | 55x2048 | 55 | 47.221000 |
| funasr-zh | 128x554 | 72x2048 | 72 | 101.737666 |
| wenet-aishell-zh | 128x428 | 56x2048 | 56 | 128.746791 |
| qwen-en | 128x1505 | 196x2048 | 104,92 | 275.291291 |
| whisper-jfk-en | 128x1100 | 143x2048 | 104,39 | 381.378041 |
| wenet-librispeech-en | 128x873 | 114x2048 | 104,10 | 492.996042 |

The current original encoder medians span47.221–492.996ms. The earlier path profile's80.313–345.422ms encoder envelopes and22.787–26.910percent encoder-plus-LM-prefill raw wall shares are historical nonadditive diagnostics, not recoverable GPU share. The attacked consumer is the entire still-uncompiled audio encoder. GPU-busy share, device dispatch counts, thermal/frequency behavior, traffic and register pressure remain unknown; no causal paging/thermal explanation is inferred from timing variability.

**3. Hypothesis → one prospective comparison.** A stable, shape-specialized compiler boundary around the complete existing encoder may reduce repeated graph construction while preserving BF16 arithmetic and full ASR quality. It may also add compile cost or fail to improve completed-call latency. `local-plan.json` was frozen after baseline collection and before candidate source/timing; comparison.json binds its hash. It fixes the six original inputs, A=original complete encoder, B=compiled complete encoder, A three warmups then B three warmups per case, followed by ABBA then BAAB with five fresh calls per slot. All240 measured samples and36 warmups are retained with signs and complete outputs.

**4. Try → smallest complete source path and observed execution.** Relative to the restored prototype, only engine.py changes: after strict weight load/evaluation, Engine binds one `mx.compile(audio_tower.__call__, shapeless=False)` for candidate. Session invokes the selected callable and inserts its outputs into the prompt. Public still selects the same uncompiled audio_tower; close releases the callable before releasing the model. There is no new configuration authority, universal wrapper, captured first audio, encoded-output cache, explicit constant memoization, altered precision, fallback, or change to text/MSL/KV behavior.

The callable includes the unchanged chunk padding/stacking, three convolutions and GELU, conv output projection, sinusoidal positions and original BF16 cast seam, original window grouping, all24 audio layers for each group, final norm, and both output projections. Shape-dependent Python grouping is specialized, not treated as shapeless. Weights bind once and mel remains an explicit array argument. Source is committed before fresh device qualification.

comparison.json records **one binding,138 compiled calls, six traces and132 reuse calls**. All276 warmup/measured A/B outputs have the expected shape/dtype, are finite, and have max absolute error0, relativeL2=0 and no first difference against the saved original. The later CPU saved-output audit verifies raw BF16 bytes too. No cast/window divergence appeared that required a repair. Trace counts describe Python tracing, not GPU kernels or a single fused dispatch. Trace-count observers were limited to diagnostics; ordinary gate/control/benchmark/semantic processes ran without them.

| Case | A complete median ms | B complete median ms | B/A | A construction median ms | B construction median ms | First B construction / completion ms |
|---|---:|---:|---:|---:|---:|---:|
| qwen-zh | 68.466167 | 61.396229 | 0.896738 | 3.137105 | 2.043916 | 130.535375 / 4273.606916 |
| funasr-zh | 196.086354 | 219.046584 | 1.117092 | 6.434750 | 2.729542 | 35.197167 / 200.877000 |
| wenet-aishell-zh | 80.293541 | 79.148459 | 0.985739 | 4.587000 | 2.879021 | 21.054500 / 71.028208 |
| qwen-en | 384.459938 | 368.376896 | 0.958167 | 5.034605 | 4.742354 | 75.057875 / 374.776875 |
| whisper-jfk-en | 288.855167 | 285.556750 | 0.988581 | 10.156459 | 5.070667 | 80.258833 / 292.534125 |
| wenet-librispeech-en | 240.411708 | 230.607605 | 0.959220 | 5.660146 | 5.944333 | 138.518875 / 279.163542 |

B has a lower pooled per-case completion median in5/6 cases; funasr-zh is11.709percent higher. Slot medians also have mixed signs and substantial variation. All samples remain in comparison.json, including the first compiled invocation's4273.607ms completion envelope. That first-call envelope includes compiler/runtime preparation and execution; it is not a pure compiler duration or steady-state result. Construction medians are not additive E2E savings. Initial baseline peak was4698463496bytes; comparison peak after Engine load was4308051368bytes. Different peak/reset scopes prevent treating their subtraction as a compiler memory saving.

On the exact commit, execution.py observed all six complete greedy real requests. Every request called the selected encoder once; all six evaluated encoder arrays equal the actual prompt-embedding slice, and the CPU audit further matches their BF16 bytes to the original arrays. Six distinct shapes produced six traces and zero reuse in that separate six-request process. The local repeated-input process supplies the reuse evidence. Each request allocated28 distinct empty KV caches. The unchanged complete text graph executed130 free-running decode calls; the difference from129 official-trajectory steps is the unchanged46-token versus45-token qwen-en free-running/official distinction. Both authored MSL outputs remain on the evaluated unchanged text graph, using the transferred exact-source dependency proofs. No new full-KV or primitive suite was substituted.

execution.json retains all six full outputs, mel/features/inserted-embedding hashes, prompt/audio bindings, preparation times, initial request envelopes and final offsets. Diagnostic peak after load was4255243720bytes. The first complete qwen-zh request envelope was3019.906166ms including536.471375ms preparation; each of the other five first-shape envelopes is retained. Instrumentation extends output lifetimes, so these observations are not benchmark samples.

**5. Judge → exact-commit quality, benchmark and archive-only decision.**

| Requirement | Evidence |
|---|---|
| CPU smoke | PASS before restoration, after restoration, after source edit and on exact committed candidate |
| Guard against immutable dispatch base | PASS; guard-dispatch-base.log |
| Registered numerical gate | GATE PASS134/135=99.259259percent; zh27/27, en107/108=99.074074percent |
| Prior prototype → current numerical count | Historical134/135 → fresh134/135; same qwen-en step0 mismatch, no new mismatch |
| Corrupt control | CONTROL PASS;0/135 corrupted predictions rejected |
| Encoder equality | Six originals,276 local comparison outputs and six full-request outputs bitwise exact; all finite, BF16 shapes preserved |
| Full semantic review | All six complete original/candidate transcripts, tokens and EOS identical; SEMANTIC REVIEW ACCEPTED |
| Registered benchmark | Exactly five repeats,30 measured rows, unchanged full-suite warmup and per-repeat numerical checks |

The primary candidate request metric is **2581.522919079ms**, an **unpaired context**, with peak MLX memory **4306332408bytes**. No matching request A arm was authorized or collected; metric_before is null. Do not compare this against a previous task's timing as a source gain. Audio decode/features, encoder, prompt prefill, fresh request state, full frozen-trajectory decode and completion remain in the canonical boundary. Immutable asset validation, model load and standard warmup remain excluded by the trusted benchmark. No diagnostic hook was active.

| Case | Candidate request median ms | Preparation median ms | TTFT median ms | Decode median ms |
|---|---:|---:|---:|---:|
| qwen-zh | 1333.727459 | 15.777708 | 742.174250 | 529.571084 |
| funasr-zh | 1421.345500 | 30.409000 | 679.684083 | 741.661417 |
| wenet-aishell-zh | 1320.634083 | 16.806583 | 825.764167 | 522.553041 |
| qwen-en | 5893.005292 | 91.210583 | 1916.504083 | 4069.516333 |
| whisper-jfk-en | 4235.594083 | 190.008125 | 1854.791667 | 2884.058667 |
| wenet-librispeech-en | 4736.477667 | 34.174208 | 1357.627292 | 3572.437584 |

Independent component medians need not sum to request medians. `final-commands.json` records exact argv, candidate SHA, PIDs, start/end and zero exits for execution, gate, control, benchmark and canonical semantic collection. The initial guard invocation omitted `--worktree` and incorrectly compared against the main merge base; its failure is preserved in guard.log. Correct invocation explicitly read this worktree's .task-base and passed. No oracle or infrastructure source repair was needed. Installed tokenizer-regex warnings are retained; prompt hashes and complete original outputs were verified without changing tokenizer behavior.

Trusted-main semantic_compare.py used `qwen3-asr-mlx`, b46ed5c/public and the campaign's existing original-output directory, exact committed candidate/candidate, fixed six-case suite and snapshot. Frozen originals were verified/copied, never regenerated. Reviewer **Codex /root worker asr-m2-10h-audio-encoder-compile-r1** read every complete decoded/raw transcript, token sequence and finish field. Review judgments and full excerpts are in semantic/review.json. The receipt validator binds that review; it is not an independent semantic oracle. Every output has EOS, zero replacement characters and zero unexpected controls.

- **qwen-zh — identical.** Both full outputs: 甚至出现交易几乎停滞的情况。
  Review: The complete sentence preserves 甚至 and 几乎: trading nearly stagnates, rather than absolutely stops. The event, qualification and punctuation are unchanged; no claim is added or omitted.

- **funasr-zh — identical.** Both full outputs: 欢迎大家来体验达摩院推出的语音识别模型。
  Review: The complete invitation, the named producer 达摩院, and its released speech-recognition model are preserved. There is no entity substitution, omitted invitation, added claim or changed ending.

- **wenet-aishell-zh — identical.** Both full outputs: 广州市房地产中介协会分析。
  Review: The Guangzhou real-estate intermediary association and the attribution 分析 remain intact. This short original utterance ends at the identical EOS; its brevity is not a new truncation.

- **qwen-en — identical.** Both full outputs: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.
  Review: Read both complete transcripts: the interjections, not-yet-popular timing, negative assessment of solo music, and contrasting success writing for others all remain. The awkward original but and phrasing is unchanged. No negation, relation, clause or ending is changed.

- **whisper-jfk-en — identical.** Both full outputs: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.
  Review: Both complete clauses preserve ask not, country acting for you, and you acting for country. The address to fellow Americans and the reversal of roles between clauses are intact; no role reversal within a clause, omission or new claim occurs.

- **wenet-librispeech-en — identical.** Both full outputs: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.
  Review: Both complete sentences preserve the first great sorrow and the not-so-much contrast between the cotton itself and the fantasy, hopes and dreams built around it. The final clause, negation and emphasis remain intact with no omission or new truncation.

`external-objects.json` manifests **288 objects /130176379bytes**, each with URI, SHA256, size, producer/hash and reproduction instructions. It covers six captured mel/original-output objects, all276 local output objects and six full-request objects. `audit-objects.py` independently reads their safetensors headers and raw BF16 bytes using CPU only; saved-output-audit.json records exact equality and hash/size verification. Tensor/device objects remain outside Git at `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/asr-m2-10h-audio-encoder-compile-r1/objects`.

All device stages finished at **2026-10-08T05:14:04.381608Z**,20minutes39seconds after04:53:25Z dispatch, before the stricter relative35-minute device cutoff. The task uses that relative budget despite later absolute times in the compiled policy. The final current-state audit is evidence/completion-audit.json and the canonical handoff is evidence/handoff.log. Only the three allowed runtime files are in the worker commit; no report or run evidence is committed. The supervisor still owns independent verification and archive; worker handoff does not claim those later lifecycle actions.

The complete-encoder capability is demonstrated on this fixed scope. Performance admission remains unresolved. Reopen only through a new manager-registered task with qualified apparatus, the required ten-quartet paired positive-confidence rule and3percent case guardrails, plus independent confirmation and all quality checks. This worker does not self-dispatch. Existing recipes adequately own the mechanism; no duplicated configuration or additional maintained variant was introduced.

TASK-DONE asr-m2-10h-audio-encoder-compile-r1

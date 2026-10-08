---
slug: asr-m2-10h-text-prefill-compile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none observed in full state or semantic checks; comparative performance unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before:
metric_after: 2910.879986444017
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: asr-m2-10h-prefill-compile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete text prefill compilation preserves every output and fresh KV state on six real inputs and passes exact-commit quality; local timing is mixed and the contract prohibits gain admission or integration.
direction_evidence: RESULT.md,runs/asr-m2-10h-text-prefill-compile/evidence/comparison.json,runs/asr-m2-10h-text-prefill-compile/evidence/saved-state-source-audit.json,runs/asr-m2-10h-text-prefill-compile/evidence/execution.json,runs/asr-m2-10h-text-prefill-compile/semantic/review.json
direction_reopen_trigger: A new manager-registered task with qualified apparatus, ten-quartet positive paired confidence, 3percent case guards and independent confirmation plus complete quality.
summary: Correct complete prefill graph with full explicit KV, six shape traces, unchanged MSL and M1 decoding; mixed local timings, mandatory STOP archive-only default-off.
---

Completed the bounded worker experiment on commit **0b3d2641c5ddf71ae795f6b6acfea7bba3503a01**. The implementation is correct in the tested scope. The task mandates **STOP / archive_only / default OFF**, and no speedup or source integration is claimed. Public remains the original stock path. Only the three authorized runtime files are committed; RESULT.md and runs remain uncommitted for supervisor archival. Evidence paths below are relative to `runs/asr-m2-10h-text-prefill-compile/`.

**1. Memory -> evidence retrieval.** Read the compiled contract first, then TASK, philosophy, architecture and the two named recipes. Memory supplied the fixed-draw and canonical-handoff cautions; live contract, source and artifacts govern this result. Read the archived full-step, gate/up649e8f5 and encoder4b8db51 reports, and this campaign's manager audits/PLAN. Gate/up had nine of18 lower local medians; encoder had five of6. Both were quality-qualified archive-only trials with mixed timing, not adopted source. The prior paired task timed out after12of40arms, so it supplies no complete comparison. These outcomes do not close text prefill.

Restored all three exact files from19b7f552c76ea465ba1e08e8a251bbaa76cb487c before collecting the original consumer. Baseline source SHA256s equal that commit's blobs. `saved-state-source-audit.json` proves the TG256 MSL file is byte-identical and the audio encoder, native KV allocation/update, attention, MLP geometry, consumer, M1 graph, decode, generation and close ASTs remain unchanged. `reused-evidence.json` binds the earlier primitive23/23 and production/lifted complete-state/mask/MSL proofs to the exact unchanged component source. No primitive ladder, full-decode diagnostic comparison, extra A/A draw, or rejected gate/up/encoder source was accumulated.

Retrieved Metal KernelWiki pages `msl-programming`, `msl-optimization`, `mlx-execution`, `mlx-kv-cache`, `mlx-cache-mask-alignment` and `measurement`, each with registered source metadata in `evidence/wiki-*.txt`. Relevant source IDs include `mlx-custom-metal-guide-0312`, `mlx-rms-metal-0312`, `mlx-normalization-0312`, `mlx-fast-kv-cache`, `mlx-lm-cache-0313`, `local-mlx-cache-mask-20261007`, `mlx-eval-api` and `mlx-synchronize-api`. The installed M2/MLX0.31.2 governs; newer API options, M4 failures and CUDA capture wins were not transferred as M2 performance facts. The cache lessons require explicit state, every suffix, correct masks and growth. This target retains its native nonrotating cache and causal SDPA.

Recipe `prefill-bucket-graph-capture` informed a stable callable, repeat-shape reuse, full decode-consumed KV and first-call reporting. Its CUDA graph performance rule is **NOT_APPLICABLE** to this MLX trial; no capture speedup or amortization claim is imported. `compile-fusion-of-parity-mandated-seams` informed immutable weights, explicit state and preservation of operation/cast order. Its original dispatch-bound parity-seam performance rule is **NOT_APPLICABLE**: no calibrated GPU dispatch share was established. Its failed M4 confirmations remain failures. No new portable performance mechanism warrants another recipe.

**2. Evidence -> original actual consumer.** Used the specified venv, original BF16 Qwen3-ASR-1.7B revisiond69410f1c275f2b0fa60cbb9960edfcdb0ae0aec and only dispatch-leased CUDA_VISIBLE_DEVICES=0. `environment.json` records actual packages/device/OS. Six real clips preserve supplied language, empty context, B1, greedy max256, EOS151643/151645 and frozen official trajectories. All model processes serialized under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`, one Engine at a time, with finally cleanup. Semantic collection owned its lock without nesting. Packages, oracle, gate, benchmark and originals were unchanged.

`diagnostic.py baseline` used one original prototype Engine, normal CPU preparation/audio encoding and original embedding insertion. Saved actual combined BF16 embeddings at lengths73/90/74/214/161/132, original encoder outputs, full last-position logits/prediction, all56 full resulting K/V arrays, all28 offsets/capacities, audio/prompt/model/suite/source bindings. Exactly3warmups+5fresh completed original calls per input were measured, without populated-KV reuse. The six initial completion medians were:

| Case | Prompt length | Original construction ms | Original completion ms |
|---|---:|---:|---:|
| qwen-zh | 73 | 3.975333 | 254.628042 |
| funasr-zh | 90 | 4.555792 | 795.799209 |
| wenet-aishell-zh | 74 | 4.669833 | 707.045084 |
| qwen-en | 214 | 6.172708 | 1555.856875 |
| whisper-jfk-en | 161 | 5.524792 | 1306.142500 |
| wenet-librispeech-en | 132 | 5.244041 | 1146.498625 |

The isolated consumer starts with materialized combined embeddings and fresh empty cache construction; it ends after final norm/tied head/argmax, scalar readback, all full KV outputs and synchronization. Audio preparation/encoding are excluded only here. Construction and completion are separate, non-additive envelopes. These observed costs motivate the scope; they do not establish a recoverable GPU share.

**3. Hypothesis -> one complete boundary.** A single shape-specialized `mx.compile` around the original complete text forward can reduce repeated host graph construction while preserving numerical order and request ownership. The callable binds after immutable weight loading and receives dynamic embeddings. Trace-local native cache containers never escape; prediction, full logits and all56 full K/V arrays are explicit outputs. Host code publishes those arrays and the prompt-length offsets into the Session's fresh28cache objects. Ordinary scalar readback and completion boundaries are preserved. There is no new selector, geometry, precision, encoded-output cache, request cache, fallback or duplicate whole forward. Existing candidate/public selection is the only selection surface.

**4. Try -> frozen complete comparison and state isolation.** `draw.json` froze the single six-input draw before candidate timing:3warmups per A/B, then ABBA and BAAB with5fresh calls per slot. All240measured samples and36warmups are retained in `comparison.json`. A is the restored original text prefill; B is the compiled complete prefill in the same Engine. There was no redraw, trim, optional stop, shape sweep, second benchmark or E2E pair. Validation/CPU copies are outside these isolated intervals and can affect surrounding context; diagnostic observations are not the registered request metric.

All276 local sample outputs match the original full logits, prediction and all56 full K/V arrays exactly, with preserved BF16 state shape/dtype, finite outputs, zero maximum error and no first difference. All six first-call prechecks also match. `audit.py` independently reads native safetensors bytes on CPU: all58 outputs per saved original/candidate pair are bitwise exact, and every unused suffix in all56 buffers is zero and equal. No sampled rows or shortened state was used.

One untimed permutation probe per real length swaps two distinct actual audio-embedding rows: (9,63), (9,80), (9,64), (9,204), (9,151), (9,122). Each modified embedding differs from its input; original and compiled full outputs/states match, and all previously retained first-request outputs remain unchanged. Full permutation input and both output states are saved. These are dynamic-input/aliasing diagnostics, not performance rows or changes to the canonical suite.

| Case | A completion median ms | B completion median ms | B/A | ABBA B-A ms | BAAB B-A ms | First B envelope ms |
|---|---:|---:|---:|---:|---:|---:|
| qwen-zh | 479.416833 | 489.943124 | 1.021956 | -11.168208 | -8.453833 | 1078.298333 |
| funasr-zh | 502.039854 | 512.331834 | 1.020500 | +24.898750 | +686.278333 | 442.943375 |
| wenet-aishell-zh | 463.368896 | 423.063104 | 0.913016 | -17.072250 | -157.979647 | 271.046000 |
| qwen-en | 1031.414791 | 1029.198771 | 0.997851 | +7.309209 | -3.766958 | 663.540750 |
| whisper-jfk-en | 760.629583 | 736.222001 | 0.967911 | +44.685543 | -182.288771 | 567.982917 |
| wenet-librispeech-en | 811.220750 | 819.889167 | 1.010686 | +1.344897 | +28.584063 | 565.187708 |

Quartet differences compare the arithmetic means of the two within-arm slot medians. Three of6case medians favor B; seven of12quartet differences favor B. Every sign is preserved, including the qwen-zh overall-median/quartet-sign difference. No inference or favorable statistic selection is made. First-call envelopes include compiler/runtime preparation plus execution; they are not pure compilation durations. Host construction medians fell from4.342646..6.832396ms to2.667541..3.338520ms across cases, but this is not additive E2E recovery.

One stable callable received150calls:138comparison warmup/measured B calls plus6prechecks and6permutations. It produced6shape traces and144reuses; `comparison.json` records its unchanged identity. Initial baseline and comparison process peak MLX memory were both4698463496bytes. No memory saving is inferred from matching peaks.

`execution.py` then observed the exact committed production selection through all six complete official replays:6selected prefill calls,6shape traces,28fresh distinct empty caches per request, and129unchanged M1 decode calls. All six actual runtime embedding inputs and58prefill outputs equal the saved originals. Every returned KV array is the same object published into its Session cache. The qwen-en trajectory crossed offset256, growing all28layers from256to512; final offsets/capacities and all predictions are retained. The six actual prefill graph exports each contain28authored CustomKernels and28SDPAs, with both outputs of each MSL kernel connected to the returned prediction. Those prediction/logit/KV roots were evaluated and synchronized; export alone is not the evidence. Unchanged M1 dependency/mask/state proofs transfer by source identity. Physical dispatch count, GPU-busy share, register/spill/occupancy and causal timing attribution remain unknown. Execution instrumentation extends output lifetimes and is diagnostic only; peak was4698463496bytes.

**5. Judge -> exact-commit complete quality and context.**

| Requirement | Result / evidence |
|---|---|
| CPU smoke | PASS before restoration, after restoration, after edit, and final exact source; smoke-*.log |
| Oracle/source guard | PASS before and after work and on committed candidate; guard-final.log |
| Public rollback | Stock b46ed5c public-specialized complete AST equality; public-source-audit.json |
| Registered numerical gate | GATE PASS134/135=99.259259%; Chinese27/27; English107/108=99.074074%; gate.log |
| Prior -> fresh numerical result | Historical134/135 -> fresh134/135; same qwen-en step0 mismatch |
| Corrupt control | CONTROL PASS;0/135corrupted predictions rejected; control.log |
| Full semantic review | Six complete original/candidate transcript/token/EOS pairs identical; SEMANTIC REVIEW ACCEPTED |
| Registered benchmark | Exactly5repeats/30rows plus original full-suite warmup; all per-repeat gate scores pass |

The exact registered primary candidate request metric is **2910.879986444ms**, with peak MLX memory **4307249648bytes**. This is **unpaired context**, with metric_before null. No matched request A arm was authorized, and no historical timing ratio is used. The canonical boundary includes audio file decode/features, encoder, prefill, fresh KV, complete frozen-trajectory decoding and synchronization. Immutable asset checks, model load and canonical warmup remain excluded. No diagnostic hook was active in the benchmark.

| Case | Candidate request median ms | Preparation ms | TTFT ms | Decode ms |
|---|---:|---:|---:|---:|
| qwen-zh | 1415.852417 | 20.883959 | 846.067792 | 589.664542 |
| funasr-zh | 1934.957708 | 28.587708 | 1208.836125 | 770.705291 |
| wenet-aishell-zh | 1784.932250 | 15.566792 | 1319.036875 | 465.895375 |
| qwen-en | 5833.387041 | 70.219333 | 1469.718333 | 4341.325833 |
| whisper-jfk-en | 4506.312250 | 142.640000 | 1943.361458 | 2405.713459 |
| wenet-librispeech-en | 4732.520750 | 28.229125 | 1448.450958 | 3479.432125 |

Component medians need not sum to a request median. `quality-commands.json` retains exact commands, candidate SHA, process IDs, start/end and zero exits. Installed tokenizer-regex warnings remain visible; fixed prompt hashes and original output equality were verified without changing tokenizer behavior. The first CPU public-AST audit omitted normalization of the unchanged stock two-entry builders map and failed its comparison; the corrected audit asserts that map's identical functions before resolving it. No runtime source was altered for that diagnostic repair.

Trusted-main semantic collection used `qwen3-asr-mlx`, this campaign's b46ed5c/public frozen originals, exact committed candidate/candidate and the pinned six-case suite/snapshot. Original answers were verified/copied, never regenerated. Reviewer **Codex /root worker asr-m2-10h-text-prefill-compile** read both complete decoded/raw transcripts, full token sequences and finish metadata for every case. All pairs have identical tokens/text/EOS and zero replacement characters or unexpected controls. The validator binds the named structured judgment; it is not an independent semantic oracle.

- **qwen-zh — identical.** Both complete outputs: 甚至出现交易几乎停滞的情况。
  Review: Both complete sentences preserve the occurrence of trading nearly stagnating. The emphasis 甚至 and qualifier 几乎 are unchanged; the candidate neither makes the stoppage absolute nor removes the qualifier.

- **funasr-zh — identical.** Both complete outputs: 欢迎大家来体验达摩院推出的语音识别模型。
  Review: Both complete sentences invite everyone to try the speech recognition model released by 达摩院. The invitation, named organization, action and model type are unchanged; there is no substituted entity or omitted clause.

- **wenet-aishell-zh — identical.** Both complete outputs: 广州市房地产中介协会分析。
  Review: Both complete outputs attribute analysis to 广州市房地产中介协会. The city, real estate intermediary association and 分析 attribution are unchanged. The short original phrase ends at the same EOS; its brevity is not newly introduced truncation.

- **qwen-en — identical.** Both complete outputs: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.
  Review: Both full transcripts preserve the interjections, the speaker starting to listen before the person was popular, the poor reception of solo music, and the contrasting success writing for other people. Both negations and the final clause remain. The original awkward 'but and' wording is unchanged; no new contradiction or omission appears.

- **whisper-jfk-en — identical.** Both complete outputs: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.
  Review: Both complete clauses retain the address to fellow Americans, the instruction to ask not what the country can do for you, and to ask what you can do for the country. Negation and the actor/recipient roles in each clause are preserved without omission or reversal.

- **wenet-librispeech-en — identical.** Both complete outputs: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.
  Review: Both complete sentences preserve the first great sorrow and the distinction between losing the cotton itself and losing the fantasy, hopes and dreams built around it. The not-so-much contrast, list and final referent remain intact; no new claim or damaged ending appears.

`external-objects.json` manifests24tensor objects /720756630bytes under `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/asr-m2-10h-text-prefill-compile/objects`, with exact paths, SHA256, sizes, tensor metadata, producer/hash and reproduction instructions. This covers6combined-input/encoder captures,6original full output states,6compiled prechecks and6permutation pairs. All were CPU hash/size/byte checked. Timed fullKV dumps were deliberately not repeated; all sample metrics and full checks remain in JSON.

Device work ended **2026-10-08T05:54:00.100626+00:00**,19minutes52seconds after05:34:08Z dispatch, before the stricter35-minute relative device cutoff06:09:08Z. The relative40-minute report/handoff and45-minute task caps take precedence over the later absolute times in the contract. `completion-audit.json` and `handoff.log` provide final current-state closure. Only worker source is committed. Supervisor independent verification and archival remain separate lifecycle work.

This correctness capability is established on the fixed six-input scope; comparative performance and gain admission remain unresolved. Reopen only through the registered direction's new qualified measurement and independent-confirmation requirements. The worker does not self-dispatch. No new configuration authority or duplicated forward was introduced; native trace-local caches reuse the existing owner and returned array state becomes the ordinary Session state.

TASK-DONE asr-m2-10h-text-prefill-compile

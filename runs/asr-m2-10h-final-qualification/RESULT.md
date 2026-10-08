---
slug: asr-m2-10h-final-qualification
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 3734.3626819427177
metric_after: 3734.3626819427177
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: asr-m2-10h-final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact stock source passes quality with thirty retained timing rows; no optimization delta or qualified gain; twenty-minute collection and twenty-five-minute handoff milestones missed.
direction_evidence: RESULT.md,runs/asr-m2-10h-final-qualification/evidence/bench.json,runs/asr-m2-10h-final-qualification/evidence/gate.json,runs/asr-m2-10h-final-qualification/evidence/control.json,runs/asr-m2-10h-final-qualification/semantic/review.json
summary: Stock exact-source quality PASS; STOP archive-only with unpaired timing and explicit schedule noncompliance.
---

Exact source quality checks passed on unchanged dispatch HEAD `b46ed5c2417d43ca1151633130472dcd703d4765`. This is STOP/defaultOFF/archive_only with zero source candidates. Full task schedule compliance FAILED: the 20-minute model-command milestone and 25-minute handoff milestone were missed. Do not promote these observations to an unqualified claim of full protocol compliance. Report written 2026-10-08T11:31:48.321762+00:00, 30.072 minutes after dispatch; hard task cutoff is 2026-10-08T11:31:44Z, campaign deadline 11:45:46Z. No extension or redraw was used.

The selected candidate and public both use `enginetailor.models.qwen3_asr.mlx_model.load_official_qwen3_asr` through unchanged `engine.py`. Selected source is stock BF16 MLX; no authored MSL prototype is selected. HEAD, index, runtime, judges, packages, suite and originals were left unchanged. No worker-owned change exists, so no commit or empty commit was made. RESULT and runs remain uncommitted for supervisor archive.

Memory -> evidence -> hypothesis -> try -> judge:

1. Memory: consulted recipes/INDEX.md, ASR entries in EXPERIENCE.md, and Metal KernelWiki measurement/mlx-execution with registered source scope. Task recipe_ids is none. Existing failed controls prohibit treating an unpaired context as gain. Wiki M4 observations and newer documentation are not M2 performance evidence.
2. Evidence: read current trusted campaign OBJECTIVE, PLAN and OPTIMIZATION-COVERAGE. Exact source is stock. Provenance JSON binds Python 3.12.14, installed package inventory (zero environment.lock mismatches), M2 16GiB/macOS15.7.3, MLX0.31.2, original BF16 checkpoint revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, source, suite, official trajectory, and campaign frozen original corpus. No new profiling was authorized or performed.
3. Hypothesis: unchanged selected source preserves registered >=98% overall/per-language teacher-forced agreement and complete frozen transcription meaning; no optimization hypothesis or source edit is authorized.
4. Try: initial and final CPU smoke PASS; registered candidate gate PASS 134/135 (99.259259%), zh27/27 (100%), en107/108 (99.074074%). Only mismatch is qwen-en teacher-forced step0. Separate corrupt control PASS by rejecting 0/135 matches. Guard PASS. One canonical full-suite warmup and five repeats completed; all30 measured rows, predictions, case and phase fields retained. Per-repeat trajectory quality and summary independently recomputed in measurement-audit.json.
5. Judge: six complete frozen-public/candidate semantic pairs reviewed by named Codex worker; all text/raw/token/stop outputs identical, all EOS151645 and no control/replacement characters. Canonical --check-review printed SEMANTIC REVIEW ACCEPTED. Source quality PASS is distinct from the missed schedule milestones, unqualified performance/noise and incomplete search.

Primary current-context metric: **3734.362681943 ms**. Identical before/after fields denote the same single datum, not two arms. Chinese equal-case geomean 2283.755203279 ms; English 6106.374544989 ms. Peak MLX memory 4307249672 bytes. Timing includes audio decoding/features, encoder, prefill and complete frozen-trajectory decode with required synchronization; excludes immutable asset validation, model load and warmup. Every request has fresh KV. Canonical warmup loop completes all six cases; the unmodified benchmark does not serialize warmup rows. Case phase medians are separately calculated and are not additive.

| Case | Median latency ms | Median preparation ms | Median TTFT ms | Median decode ms |
|---|---:|---:|---:|---:|
| qwen-zh | 1270.356042 | 18.038584 | 838.438542 | 572.286083 |
| funasr-zh | 3038.747750 | 33.789250 | 1583.662792 | 1236.522041 |
| wenet-aishell-zh | 3085.521250 | 36.243041 | 2385.487500 | 871.989958 |
| qwen-en | 10609.641583 | 88.423750 | 2596.908250 | 7348.136416 |
| whisper-jfk-en | 4568.952416 | 118.038208 | 2168.459250 | 2590.760750 |
| wenet-librispeech-en | 4697.134208 | 61.484084 | 2098.566208 | 2836.547875 |

Semantic decisions (complete pairs and both full output/token sequences are in semantic/pairs.json):

- qwen-zh: identical. Original and candidate excerpt: “甚至出现交易几乎停滞的情况。” The entire statement that trading nearly stagnated is preserved, including the degree qualifier 几乎. No claim, omission or negation changes. Both sequences end at EOS 151645; no length truncation or unexpected controls.
- funasr-zh: identical. Original and candidate excerpt: “欢迎大家来体验达摩院推出的语音识别模型。” The complete invitation to experience the speech recognition model introduced by 达摩院 is preserved, including the named organization and model function. Both sequences end at EOS 151645; no length truncation or unexpected controls.
- wenet-aishell-zh: identical. Original and candidate excerpt: “广州市房地产中介协会分析。” The full short utterance naming 广州市房地产中介协会 and its analysis is preserved. Its sentence-fragment character is already in the frozen original and is not a new truncation. Both sequences end at EOS 151645; no length truncation or unexpected controls.
- qwen-en: identical. Original and candidate excerpt: “Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.” Both complete answers retain the opening interjections, the claim that he was not yet very big, the limited success of his solo music, and the contrast with successful writing for other people. The awkward phrase but and is unchanged; no new ASR claim or omission appears. Both sequences end at EOS 151645; no length truncation or unexpected controls.
- whisper-jfk-en: identical. Original and candidate excerpt: “And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.” Both complete sentences retain fellow Americans and the crucial ask not contrast between country helping you and you helping the country. No reversed negation, missing clause or added claim appears. Both sequences end at EOS 151645; no length truncation or unexpected controls.
- wenet-librispeech-en: identical. Original and candidate excerpt: “It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.” The first great sorrow and the contrast between loss of cotton and loss of fantasy, hopes and dreams are identical. No change to objects, causal contrast, or final phrase appears. Both sequences end at EOS 151645; no length truncation or unexpected controls.

The free-running qwen-en original/candidate each contain46 tokens; the independent official teacher-forced trajectory has45. These are different registered checks, not a reason to replace either corpus. Original recognition errors or awkward wording remain regression references, not factual gold. The existing tokenizer regex warning is retained in logs; no tokenizer setting or package was changed, and the trusted input/decode/provenance checks accepted the evidence.

Performance/noise admission remains unqualified. Current PLAN/coverage retain eight failed A/A controls, incomplete comparisons, and archive-only prototypes. Prior actual-MSL/full-step19b7f552 and later gate/up, encoder, prefill and QK prototypes belong to their exact prior source archives; they are not this selected source. PLAN records attention0781f2c and source-pair21982ce5 as red archives without independent completed qualification/handoff. This task changes none of those dispositions and draws no extra profile, context, calibration or comparison.

Unresolved common coverage: local/block/full-step compilation performance, host scheduling/synchronization, state/allocation reuse, constants/weight preparation, fusion, attention/GEMM and prefill. Batch/prefix reuse and quantization/speculation remain out of scope. No scientific saturation, optimized default, accepted speedup, HTTP serving result or public-entry hardware_qualified receipt is established. Public ASR interface/spec/deployment qualification is separately unsupported. Reopening performance admission requires a new prospectively registered qualified apparatus/source comparison and independent confirmation through the manager; this worker does not self-dispatch.

Commands used the specified immutable venv/model path, CUDA_VISIBLE_DEVICES=0 matching .gpu-lease, and existing Metal lock. Gate/control/benchmark ran separately through orchestrate.lock_run; semantic_compare acquired its own lock without nesting. Canonical routines close each Engine in finally, and each command exited0. No tensor/device binary was generated or copied into this task evidence. Audio and model remain at their existing external paths, bound by suite/model manifest and semantic request hashes.

Evidence: evidence/provenance.json, gate.log/json, control.log/json, bench.log/json, measurement-audit.json, guard.log, smoke-before.log, smoke-after.log, semantic-collect.log, semantic-check.log; semantic/receipt.json, request.json, original.json, candidate.json, pairs.json, pairs.md, review.json. Canonical handoff output is retained in evidence/handoff.log. Independent supervisor verification/archive is the next owner stage, not claimed completed by this worker.

TASK-DONE asr-m2-10h-final-qualification

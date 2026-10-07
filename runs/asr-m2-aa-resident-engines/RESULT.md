---
slug: asr-m2-aa-resident-engines
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1567.0989866349867
metric_after: 1586.0169206458722
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: asr-m2-aa-resident-engines
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete unchanged-source two-resident-Engine A/A control; calibration FAIL; zero source optimization candidates.
direction_evidence: RESULT.md,runs/asr-m2-aa-resident-engines/evidence/analysis.json,runs/asr-m2-aa-resident-engines/evidence/collection-receipt.json,runs/asr-m2-aa-resident-engines/semantic/receipt.json
calibration_status: FAIL
summary: Forty valid serial arms from two label-owned BF16 Engines; calibration FAIL; gate/control and six complete frozen-original reviews PASS; unchanged dispatch HEAD.
---

# Resident-Engine A/A calibration

Completed the prospectively fixed control with **calibration FAIL** and task verdict **STOP**. This is read-only measurement, with zero source candidates. A and B both select the same unchanged implementation. Front-matter before/after fields are label aggregates, not an optimization speedup. No source, oracle, gate, benchmark, environment, suite, frozen answer or recipe was modified. No source commit was made: this task's source_change_paths is empty and its explicit unchanged-HEAD/no-commit rule applies.

## Memory → evidence → hypothesis → try → judge

Read recipes/INDEX.md, EXPERIENCE.md, the declared growing-window-ramp-cost-is-first-touch recipe, the prior immutable persistent-process RESULT, and AA-RESIDENT-PROTOCOL-20261007.md. The recipe's bounded growing-shape B200/cuDNN first-touch mechanism was not isolated on this ASR/M2 workload: NOT_APPLICABLE. Its useful measurement lesson was to retain one actual full-suite warmup per arm. No new generalizable kernel mechanism was tested, so no recipe draft or maintained variant is warranted.

Prior evidence reported single-Engine stock1188.185617 ms, reconstructed-Engine A/B1681.204626/1734.520301 ms, B/A1.031712781530485, and two failing case ratios despite a log interval containing zero. Load averages and timing gaps motivate a model-lifetime control; they do not prove the cause of drift. Read skills/enginetailor-profiling/SKILL.md. This contract authorizes no source speedup or added profiler campaign; GPU-busy shares, shader names and recoverable kernel headroom remain unknown. No unrelated Qwen3/CUDA profiling tool was substituted.

Hypothesis: two label-owned resident Engines in the same bounded process may remove the neutrality failure remaining after interpreter persistence. Falsification is any failure of the unchanged log-interval, aggregate-deviation or per-case criterion. Model residency is the only new control mechanism; it is not a deployed runtime optimization.

Try: unchanged canonical five-repeat stock CLI first, then sequential EngineA(candidate) and EngineB(candidate) construction with explicit completion between loads. PID 78887 retained both only during this job. Each arm validated the exact corpus/snapshot outside timing, warmed the complete suite once and measured it once in original suite order using bench.measure_case. bench.summarize alone owns arm aggregation; gate.score accepted every measured prediction set. Ten quartets alternate ABBA/BAAB. Forty arms,240 measured and240 warmup case rows, predictions and all phases are retained. No sample was discarded, trimmed, redrawn or replaced. No timing/scoring code was copied, altered or monkeypatched; no answer, audio or request KV was cached by the wrapper.

Judge: calibration FAIL. Resident model lifetime alone did not establish the registered neutrality anchor on this host. A new control would require a new causal observation and a separately preregistered protocol; this worker does not redraw or self-dispatch.

## Source, target and completion boundaries

Branch task/asr-m2-aa-resident-engines; HEAD and immutable dispatch base 67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b; tree fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd; clean tracked/index state. Contract SHA256 08a12e7ffad92bd7b59c966232f457ed51c2d93a2dfcf7a7cce70b93a37710c0; collector SHA256 fecf06a1308756d892379512e931ba59bb0265b7bc26cd6e367cd2ddfe9ab35d. environment.json records exact function names/object IDs/source hashes and task-local module paths. Every arm records the same source/contract/corpus binding and selected model identity; analyzer checked all forty, source after collection and canonical function results.

Python 3.12.14 (main, Aug 25 2026, 13:50:33) [Clang 22.1.3 ]; executable /Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv/bin/python. Installed packages {"mlx": "0.31.2", "mlx-metal": "0.31.2", "numpy": "2.4.3", "qwen-asr": "0.0.6", "soundfile": "0.14.0", "torch": "2.12.1", "transformers": "4.57.6"}. Target Apple M2/applegpu_g14g,17179869184 bytes unified memory,macOS15.7.3,MLX0.31.2. installed-applicability.json retains actual Metal device info and installed eval/synchronize/compile/clear-cache documentation. Model Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec at /Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B; original BF16, batch1,three Chinese/three English real clips, supplied language, empty context,greedy,max256,EOS151643/151645. Dispatch CUDA_VISIBLE_DEVICES=0 remained unchanged; no CUDA probe or alternate device selection occurred. Prepared venv/site-packages were not changed.

The stock and resident collection ran under one orchestrate.lock_run Metal lock at /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock. Gate and control each acquired it separately after both resident models were closed. Canonical trusted-main semantic_compare.py owned the same lock without nesting. No model/service survives job exit. collection-receipt.json records both model_released=true, completion synchronization and post-release allocator/cache/RSS. This is a local Metal task; no broker CUDA job was launched.

Immutable timing includes audio-file decode/features, encoder,prefill and fixed-reference-trajectory decode, with scalar .item() waits and request-boundary default-stream synchronization. It excludes asset validation, load and existing warmup. Each measure_case owns a fresh Session whose model.new_caches creates new256-token-step per-layer caches. Model lifetime is retained; request KV is not. MLX-LM rotating/cache rules do not replace this ASR's actual ownership.

## Fixed-set measurements

Separate stock five-repeat primary: 1162.3879271305275 ms. Control collection elapsed 1841.4276360420045 s, from 2026-10-07T11:55:20.849908+00:00 to 2026-10-07T12:26:02.288877+00:00. Twenty arm primaries per label: A geometric mean 1567.0989866349867 ms; B 1586.0169206458722 ms. For each quartet, mean(log(two B primaries)) minus mean(log(two A primaries)); mean over ten quartet logs, sample SD(ddof1),SE=SD/sqrt10,df9 critical1.8331129326536335. Case ratios use median(all20 B)/median(all20 A). All samples retained.

Mean log B/A 0.011999661014071527; SD 0.04079454959359458; SE 0.012900369283645519; ratio 1.0120719457878713; absolute deviation 1.2071945787871297%. Ninety-percent log interval [-0.011648172755786761, 0.03564749478392981]; ratio interval [0.988419404569873, 1.0362904842975889].

| Criterion | Result |
|---|---|
| ninety_percent_two_sided_log_interval_contains_zero | PASS |
| absolute_geomean_ratio_deviation_le_0_03 | PASS |
| all_case_median_ratios_in_bounds | FAIL |

| Case | Median A ms | Median B ms | B/A | Bound result |
|---|---:|---:|---:|---|
| qwen-zh | 1004.5936460373923 | 953.4303750260733 | 0.9490706802565078 | FAIL |
| funasr-zh | 942.2120625386015 | 988.0239375634119 | 1.0486216180478305 | FAIL |
| wenet-aishell-zh | 655.795312486589 | 673.6140415305272 | 1.0271711747624037 | PASS |
| qwen-en | 3543.8676874618977 | 3534.104041522369 | 0.9972449180385395 | PASS |
| whisper-jfk-en | 2404.679687519092 | 2439.3424579757266 | 1.014414714207694 | PASS |
| wenet-librispeech-en | 2715.86847899016 | 2777.365854475647 | 1.0226437237153523 | PASS |

Bounds[1/1.03,1.03]. Every measured/warmup latency,prepare,TTFT,decode,prediction and UTC is in the forty arm JSONs and analysis.json. All forty raw arm primaries in physical order follow.

| Quartet | Order | Position0 ms | Position1 ms | Position2 ms | Position3 ms | Log B/A | B/A |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ABBA | 1437.1915782925892 | 1762.7325854190922 | 1583.6611855160302 | 1584.481132752416 | 0.10182833685135328 | 1.1071933911098026 |
| 1 | BAAB | 1695.1203086616117 | 1569.3526652476965 | 1605.9775052798104 | 1584.2573613751072 | 0.03173682236379083 | 1.0322458055429464 |
| 2 | ABBA | 1516.8761462211112 | 1508.73392855631 | 1557.0986542645596 | 1539.4560224445352 | 0.003006459415832552 | 1.0030109833474783 |
| 3 | BAAB | 1537.1899214823 | 1651.0184723176358 | 1577.385887930039 | 1595.6369315308687 | -0.029966159527482716 | 0.9704783744395883 |
| 4 | ABBA | 1474.6541821150374 | 1538.318599197364 | 1547.3346397229043 | 1566.594098157644 | 0.014948228286171705 | 1.0150605118330198 |
| 5 | BAAB | 1552.60525677048 | 1553.9757254837405 | 1556.0921967956729 | 1643.3561113830588 | 0.026840291672464822 | 1.0272037366716558 |
| 6 | ABBA | 1554.0499929817393 | 1525.80953394432 | 1547.8462844031558 | 1548.6609844099423 | -0.00943275829489032 | 0.9906115906159062 |
| 7 | BAAB | 1568.1367211302318 | 1785.4319656318314 | 1574.4227073103943 | 1636.6898501416824 | -0.04549256136729518 | 0.9555267103577563 |
| 8 | ABBA | 1560.3360868295417 | 1616.0363034493837 | 1551.128850827004 | 1623.221583373541 | -0.00517733150707933 | 0.9948360477740713 |
| 9 | BAAB | 1692.3284418521725 | 1562.9959916834011 | 1527.8950099020183 | 1503.5074403193507 | 0.03170528224784963 | 1.0322132489039826 |

## Numerical and complete-answer quality

Registered python -m enginetailor.models.qwen3_asr.gate --variant=candidate: **GATE PASS**, 134/135=0.9925925925925926; languages {"en": {"agreement": 0.9907407407407407, "matched": 107, "total": 108}, "zh": {"agreement": 1.0, "matched": 27, "total": 27}}. Overall AND each language meet98%; internal corrupt control rejected. Separate unchanged --control: **CONTROL PASS**, actual corrupted 0/135. Every measured arm also passed the trusted score; no faster-but-wrong arm was accepted. CPU smoke first and after evidence-helper edits PASS; final smoke is preserved as smoke-final.log.

Trusted-main semantic_compare.py used runtime qwen3-asr-mlx,original67687ff/public,candidate same exact source, configured suite/snapshot and frozen original-output reference. Originals were never regenerated. Complete paired transcripts,raw text,token IDs,finish reasons and source/output/corpus hashes remain in semantic/. Read all six complete pairs; reviewer Codex worker / asr-m2-aa-resident-engines; method Read all six complete original and candidate transcripts, special-token raw text, token IDs and EOS records. Compare claims, words, negation, entities, additions, omissions, readability and damaging truncation relative to the frozen original behavior.. --check-review produced **SEMANTIC REVIEW ACCEPTED**. This validates the bound review; the semantic judgment remains the agent's responsibility.

| Case | Verdict | Recorded reasoning |
|---|---|---|
| qwen-zh | identical | Read both complete outputs: the statement that trading almost stopped is unchanged word for word, including punctuation, every token and EOS. No new claim, omission, unreadable output or truncation. |
| funasr-zh | identical | Read both complete outputs: the welcome, Damo Academy entity and speech-recognition model are all preserved exactly. Text, raw text, every token and EOS match; no entity change, addition, omission or truncation. |
| wenet-aishell-zh | identical | Read both complete outputs: the Guangzhou real-estate intermediary association and analysis fragment are identical. The original fragment is retained without any new shortening, added words or entity change; tokens and EOS match. |
| qwen-en | identical | Read both complete outputs: the opening interjections, initial-popularity negation, solo-music contrast and success writing for others all match. The original awkward phrase but and is unchanged. No clause, word or token is lost or added, and EOS is unchanged. |
| whisper-jfk-en | identical | Read both complete outputs: both country and citizen clauses match exactly, including ask not and its negation. All words, punctuation, raw text, tokens and EOS agree; no reversal, omission, extra claim or truncation. |
| wenet-librispeech-en | identical | Read both complete outputs: the first-sorrow sentence and the contrast between cotton loss and fantasy, hopes and dreams are preserved completely. Both sentences, negation, tokens and EOS match, with no omission, contradiction or new truncation. |

## Metal KernelWiki application

Read installed SKILL,knowledge README/workflow and owner instruction; executed installed wiki query "MLX model reuse cache lifetime" and get measurement/mlx-execution/mlx-kv-cache --follow-sources before authoring the wrapper. Exact command/output records are in metal-kernelwiki/. Installed repository revision3187b040f81d98873446cd7e9a8e1ea919eb802a is verified in installed-applicability.json. No knowledge or package writes.

| Page/source IDs | Evidence and revision/device/runtime/workload scope | Concrete use or rejection |
|---|---|---|
| measurement; mlx-execution / mlx-lazy-evaluation,mlx-eval-api,mlx-synchronize-api | Documented official mechanisms; live0.32.3 docs metadata, not installed0.31.2 binary evidence | Preserve actual output completion and default-stream synchronization; retain load/first-use separately from warmed full-request latency. Installed0.31.2 docstrings and this M2's immutable Engine/bench are authoritative locally. |
| mlx-execution / mlx-compile-fusion-0312 | Source-reported v0.31.2 tag compile.cpp; no binary dispatch correspondence proved | Initialization/compile reuse is a plausible lifetime mechanism, not an established cause. No compile settings or kernel candidate was added. |
| mlx-kv-cache / mlx-fast-kv-cache,mlx-cache-code,mlx-generate-code | Documented live0.32.3 guide and source-reported mutable MLX-LM main; other cache types and workloads | Separate model residency from request KV. Inspect ASR Session/new_caches directly; reject prefix reuse,KV retention,rotating capacity or quantization as protocol changes. |
| measurement / apple-mlx-m5-research; mlx-execution / local-mlx-m4-r1,local-mlx-boundaries-20261007 | External M4/M5 study and locally-measured model-free M4/MLX0.31.2/macOS27 probes; raw local artifact_refs unpublished | Diagnostic context only. No M4/M5 gain,compiler fusion or primitive speed transferred to M2 ASR; no external artifact replay claim. |

## Host, memory and custody limits

Each Engine holds4076104960 BF16 parameter bytes in707 arrays; load identities prove distinct Engine/model/parameter objects. Two resident active bytes after load8152267272,plus allocator cache933503540; system free-memory observation then9%. These are two-resident measurement counters,not a one-engine deployment peak. Max measured-pass MLX active peak 8383383304 bytes; max observed allocator cache 2269313244 bytes (sampled boundary maximum,no separate cache high-water API); max observed process current RSS 150798336 bytes; process cumulative OS maximum RSS 3191472128 bytes. RSS and MLX allocations are distinct reported counters,not interchangeable totals. Current/peak counters,system pressure,vm_stat/swap,power,thermal,UTC and elapsed observations remain in raw load/arm/receipt records.

Observed load-average1/5/15-minute ranges [[5.8505859375, 22.00927734375], [6.283203125, 10.81201171875], [7.2138671875, 8.93798828125]]. pmset power/thermal-warning reports do not establish GPU temperature/frequency,quiescence or no throttling. Non-cooperating application interference,actual shader/pipeline counts and causal attribution remain unknown. No unrelated applications were stopped; no power/thread/compile/memory limits were altered. Double residency can affect memory pressure; this result does not establish a causal memory explanation.

Both models closed and synchronized in finally before separate checks. Post-release counters: {"mlx_active_bytes": 26, "mlx_cache_bytes": 0, "mlx_peak_active_bytes": 8383383304}. RESULT.md and all runs/** stay untracked/ignored for orchestrator collection; no worker-owned source exists to commit. HANDOFF READY is required separately before TUI completion. Independent supervisor verification/archive and campaign decisions remain with the manager/supervisor; this worker claims no integration,saturation or fourth control.

TASK-DONE asr-m2-aa-resident-engines

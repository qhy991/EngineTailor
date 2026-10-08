---
slug: asr-m2-24h-encoder-source-pair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: numerical and semantic quality unchanged; descriptive latency guards fail for funasr-zh and wenet-aishell-zh
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 2987.99318656742
metric_after: 3023.6149164683466
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: asr-m2-24h-encoder-comparison
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete exact-source comparison has B/A1.011921623536848 and positive upper95log0.059470839138700715; two cases exceed1.03; fresh quality passes but apparatus remains unqualified and no gain is admitted.
direction_evidence: RESULT.md,runs/asr-m2-24h-encoder-source-pair/evidence/analysis.json,runs/asr-m2-24h-encoder-source-pair/evidence/collection-audit.json,runs/asr-m2-24h-encoder-source-pair/evidence/source-reuse-proof.json,runs/asr-m2-24h-encoder-source-pair/evidence/semantic-check.log
direction_reopen_trigger: A separately registered prospective qualified apparatus and stable positive exact-source anchor with independent confirmation; preserve this complete draw and every prior failed or incomplete set.
summary: Completed40arms and480requests with707shared parameter proofs and fresh gate/control/semantic PASS; mandatory STOP archive_only defaultOFF, no performance admission.
---

Completed this bounded task as **STOP / archive_only / default OFF**. The restored implementation is correct for the tested TASK scope. The complete exploratory comparison does not establish a gain: stock/public **2987.993186567ms**, exact encoder candidate **3023.614916468ms**, B/A **1.011921623536848**. The positive upper confidence bound and two descriptive case guards fail. The apparatus also remains unqualified from its permanently failed A/A control. No source promotion, target qualification, encoder-only causal speed estimate or scientific saturation is claimed. Independent supervisor verification and archive are subsequent supervisor-owned actions.

Worker commit **a4a5455940a1fab3b3c98102048dda1bce26f8af** is one child of immutable dispatch **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. It restores exactly `engine.py`, `mlx_model.py` and `msl_residual_rms.py` from **4b8db51f31071e4b508559b91cd63fd538673447**. No other source, package, oracle, gate, corpus, default selector, precision or generation setting changed. Candidate-only whole-audio-encoder compilation and the inherited whole-text-step/TG256 MSL remain default OFF. The source includes its archived VERDICT declarations. No source commit followed collection or semantic binding. RESULT.md and runs/** remain uncommitted.

Evidence paths below are relative to `runs/asr-m2-24h-encoder-source-pair/`.

**Memory -> evidence -> hypothesis -> try -> judge.** `evidence/decision-protocol.md` records the prospective decision before timing. Read the machine contract first, TASK, philosophy/architecture, recipe INDEX, EXPERIENCE, profiling skill and the required trusted-main replan and archives. Prior memory located the encoder evidence and canonical handoff requirement; current files and hashes supplied the facts. The archived complete encoder has original47.221..492.996ms local envelopes,276 exact outputs, six stable shape traces, and mixed local medians (5/6 lower, funasr B/A1.117092). These identify a real consumer and unresolved request effect; they do not establish recoverable GPU share or a request speedup. GPU-busy share, device dispatch counts, traffic and register pressure remain unknown. TASK prohibited a new local/profile draw, so none was run.

The hypothesis was that this exact complete encoder+text-step+MSL source could change full-request completion while preserving outputs and shared immutable weights. The worker restored it once, committed before measurement, and ran one new prescribed40arm comparison. Full source quality passes, but the complete result and failed apparatus calibration admit no gain. The task therefore closes as TESTED_STOP. No self-dispatch, repeat draw or source adoption follows it.

**Actual skill and recipe use.** Read `/Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/SKILL.md`, `knowledge/README.md` and `knowledge/references/optimization-workflow.md`. Observed repository revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**, matching reviewed3187b040. Actual query: `python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query 'MLX compile encoder residual RMSNorm measurement' --limit 8`; followed by `get <page> --follow-sources` for mlx-execution,measurement,mlx-custom-rms,msl-programming,msl-optimization. `evidence/wiki/` and `skill-use.json` preserve commands, complete output, page/source IDs, versions and evidence classes.

Used documented completion and stable shape/state principles from mlx-eval-api,mlx-synchronize-api,mlx-compilation, and source-reported0.31.2 signature/layout/BF16/dual-output constraints from mlx-custom-metal-guide-0312,mlx-custom-metal-impl-0312,mlx-rms-metal-0312,mlx-normalization-0312. Installed MLX0.31.2 and actual M2 evidence govern applicability. The0.32.3-only options, MSL4.1 generic pointers, M5 hardware and M1/M4 speed observations were rejected as M2 evidence. local-msl-usage-20261007 and local-mlx-custom-rms-20261007 are bounded M4 experiments with unpublished raw artifacts; their cautions transfer, their speeds do not. No vector-instruction, register-residency or physical-single-kernel claim is made.

Both declared recipes were read. **prefill-bucket-graph-capture=NOT_APPLICABLE** to a CUDA capture/performance transfer; it reinforced fixed shape/state, warmup and cold/replay distinctions. **compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE** to a new performance-transfer/admission verdict; its stable callable, numerical order and explicit state constraints guided reuse of already-proven capability. Neither recipe's M1/M4/CUDA gain transfers. No new mechanism or portable lesson warranted a new recipe or runtime variant.

**Exact source and reused execution.** `source-reuse-proof.json` verifies all three new runtime blobs against4b8 and HEAD. The inherited mlx_model.py and msl_residual_rms.py are byte-identical to19b7f552; Session.__init__/decode_top1 and Engine.generate/new_session/teacher_forced/synchronize have identical ASTs. The entire engine.py is explicitly **not** equal to19b7: the selected encoder call differs. The exact4b8 encoder archive binds276 complete local outputs, six traces, actual prompt insertion and six fresh greedy requests, including130 free-running text graph calls. The old official-trajectory full-step execution binds129 decode and168 prefill consumer calls and23 primitive checks. `inherited-capability-proof.json` verifies the additional archived execution/primitive/state records. Reuse is limited to unchanged behavior; no old latency or calibration conclusion transfers.

All288 external encoder objects /130176379bytes were checked against URI, SHA256, size and producer hashes. Their reproduction manifests remain in source-reuse-proof.json and the trusted encoder archive. Tensor binaries stay at their existing external locations; no new large dump was created. `preservation-audit.json` verifies frozen preparation files and consulted historical records unchanged. Prior complete failures and incomplete draws were not redrawn, pooled or relabeled.

**Target and unchanged request boundary.** Qwen/Qwen3-ASR-1.7B revisiond69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16; Apple M2 applegpu_g14g,17179869184bytes unified memory, macOS15.7.3. Packages: MLX0.31.2, torch2.12.1, transformers4.57.6, qwen-asr0.0.6. Used the prescribed qwen3-asr-20261007 venv, existing Qwen3-ASR-1.7B model directory and dispatch CUDA_VISIBLE_DEVICES=0. Runtime ancestry records gpt-6-astra/xhigh; the tracked Goal remained active through work.

Batch1, six real zh3/en3 clips, supplied language, empty context, greedy max256, checkpoint EOS151643/151645, fresh Session/KV and fixed official teacher trajectories remain unchanged. Original bench.measure_case includes audio decode/features, encoder, prompt prefill, complete fixed-trajectory decode and completion synchronization. Corpus validation, model load and prescribed warmup remain outside request timing. No cached audio/features/encoded outputs, request-state reuse, partial-output timing, hot-method patch, new profiler or unpaired benchmark was introduced.

**Collector and ownership preparation.** Copied the proven corrected collector SHA256b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3. The complete collector-diff.patch changes only B revision, task namespace and descriptive metadata. Plan, analysis, observer, constructors, shared loader, validation/measure/summarize/score functions, review handshake and deadlines remain unchanged. Collector SHA256 is **ad1c88591ad642b12c3a62c395390e03fb86731f507a32459181ea2d33fc66ee**. Original stock/public and exact4b8/candidate load in separate asr_encoder_source_pair_a/b namespaces; byte-identical protected reference/contract aliases and actual qualified functions are recorded in provenance/source-selection. Collector and plan were frozen before timing.

All four CPU positive/negative BF16 observer checks passed with original bits unchanged. All **707 actual parameter pairs** passed:704 identical MLX objects, three convolution transpose pairs with equal retained original/CPU uint16-view/export pointer, shape, strides and exact bits. All4076104960logical parameter bytes per view are covered. Each of two checkpoint shards materialized once; mx.load was restored and loader dictionaries and six observer export-owner sets were released before requests. No second full checkpoint payload, direct BF16 export, value cast, contiguous-copy or independent-load fallback was used for the model audit.

Active memory after either constructor was4698463496bytes, peak5009641276bytes; after ownership audit active4076133640/cache933507636bytes. Candidate graph callables retain immutable weight references until close. Both views ran all six complete greedy inputs: all **12 full original/actual pairs** match in tokens, raw/decoded text and EOS. Prompt/audio bindings and the named full-pair review are preserved in source-view-precheck/review. This preparation review is separate from the later canonical semantic review.

**Budget, ordering and lifetime.** Dispatch2026-10-08T15:56:42Z; fixed collection cutoff17:31:42Z; total task cap17:56:42Z. Preparation/review finished16:03:37.841608Z,415.842seconds after dispatch, with5284.159seconds (**88.069minutes**) remaining; the required75minutes passed. Timing ran16:03:37.846619Z..16:31:15.659659Z, **27.630217minutes**. All model-bearing work was serialized under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; semantic collection owned its lock without nesting.

One interpreter completed ten quartets, even ABBA/odd BAAB, rotating canonical cases by qmod6; positions0/1 forward and2/3 reverse. Each arm warmed canonical six once and measured six once: **40arms,240warmup and240measured requests**. Every arm's warmup and measured scorer passes134/135. All predictions, phase timings, ordering, source identities and40arm files remain in evidence; no trimming, normalization, pilot, redraw, resume or optional stopping occurred. CPU audit independently reconstructed counts/orders/scores/primaries, all quartet signs/ratios, exact n10 statistics, six case medians, source binding and process exit: **COLLECTION AUDIT PASS315**.

Both views closed in finally at16:31:19.471501Z; cache0, active114714bytes remained in process. This is not claimed as zero live allocation. The collector then exited0, and PID67626 was verified absent at16:31:38.810582Z before any quality process started. `collector-exit.json` records the actual process-lifetime release. No model-bearing process from collection remained resident for quality.

**Complete descriptive statistics.** For each quartet d=mean(log two B primaries)-mean(log two A primaries). Across n10: mean **0.011851120768116**, unbiased sample SD **0.082148114774804**, SE **0.025977514817731**, df9,t1.8331129326536335. Mean±tSE is **[-0.035768597602468,0.059470839138701]**; ratio interval **[0.964863539388614,1.061274812840684]**. exp(mean)=1.011921623536848, a descriptive1.192162percent higher B latency. The upper one-sided95percent log bound **0.059470839138701** is not below0. Seven quartets favor B and three favor A; all remain in the estimator.

| Quartet | Order | Log B/A | B/A |
|---|---|---:|---:|
| 0 | ABBA | -0.024050543899 | 0.976236365718 |
| 1 | BAAB | +0.053442115582 | 1.054895927963 |
| 2 | ABBA | -0.075130511540 | 0.927622412998 |
| 3 | BAAB | +0.189514648932 | 1.208662829479 |
| 4 | ABBA | -0.027420891754 | 0.972951648007 |
| 5 | BAAB | +0.104177238208 | 1.109797135940 |
| 6 | ABBA | -0.069746098977 | 0.932630585707 |
| 7 | BAAB | -0.025118312266 | 0.975194527728 |
| 8 | ABBA | -0.006624830277 | 0.993397065533 |
| 9 | BAAB | -0.000531606327 | 0.999468534951 |

Every case uses all20measured samples per label; the one-direction descriptive guard is B/A<=1.03.

| Case | Stock median ms | Candidate median ms | B/A | Guard |
|---|---:|---:|---:|---|
| qwen-zh | 1841.076999 | 1843.498063 | 1.001315025434 | PASS |
| funasr-zh | 1885.141333 | 1995.561021 | 1.058573691846 | FAIL |
| wenet-aishell-zh | 1658.004395 | 1811.793271 | 1.092755408520 | FAIL |
| qwen-en | 5833.640563 | 5805.070229 | 0.995102486475 | PASS |
| whisper-jfk-en | 4334.971188 | 4183.924792 | 0.965156309235 | PASS |
| wenet-librispeech-en | 4452.207208 | 4392.776500 | 0.986651405632 | PASS |

Phase medians, stock -> candidate, in milliseconds; independent medians do not necessarily sum to the request median.

| Case | Preparation | TTFT | Decode |
|---|---:|---:|---:|
| qwen-zh | 22.573250 -> 24.319104 | 1234.547937 -> 1279.567750 | 579.250000 -> 558.532208 |
| funasr-zh | 21.623479 -> 24.278667 | 986.356291 -> 1065.585334 | 894.321000 -> 936.644959 |
| wenet-aishell-zh | 23.279229 -> 26.643271 | 1179.426667 -> 1297.215750 | 515.306521 -> 522.101375 |
| qwen-en | 88.058750 -> 73.681624 | 2040.178625 -> 2221.856334 | 3725.191166 -> 3653.917230 |
| whisper-jfk-en | 113.920105 -> 133.425542 | 2129.462562 -> 2080.782000 | 2215.011958 -> 2074.811459 |
| wenet-librispeech-en | 34.550083 -> 28.095271 | 1626.016959 -> 1616.985521 | 2872.406104 -> 2895.240167 |

Host snapshots were taken before/after only. Load averages changed7.729/7.319/20.252 to51.240/57.459/65.827; swap used9959.19MiB to13343.50MiB. Power and thermal observations remain in provenance/terminal. These endpoints do not identify the cause or timing of individual excursions. No sample was removed or normalized and no unrelated process or system setting was changed.

**Fresh exact-commit quality and semantic judgment.** The registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed **GATE PASS134/135=99.259259percent**, zh27/27,en107/108. Stock measured arms and the fresh candidate retain the same qwen-en prefill-step0 mismatch. The exact `--control` command printed **CONTROL PASS**, corrupted0/135 rejected. Both exited0 under the global lock. CPU smoke passed before restoration, after restoration, after collector preparation and at finish. Source guard passed against the immutable dispatch base; judges/oracle are untouched.

Trusted-main semantic_compare.py used runtimeqwen3-asr-mlx, this campaign's frozen b63d5d6/public originals, exact new candidate commit/candidate, pinned suite, snapshot and generation. Frozen originals were validated/copied, never regenerated. All six complete outputs, token IDs and EOS are identical. Reviewer **Codex /root worker asr-m2-24h-encoder-source-pair** read all complete canonical pairs and recorded case-specific judgments. The trusted --check-review printed **SEMANTIC REVIEW ACCEPTED**,exit0. Semantic judgment remains the named reviewer's responsibility; the validator establishes binding and review completeness. Existing tokenizer-regex and device-info deprecation warnings remain in logs; no option or package was changed, and exact prompt/token validation passed.

- **qwen-zh — identical.** Original and candidate: 甚至出现交易几乎停滞的情况。 Review: Both complete sentences preserve 甚至 and 几乎: the trading is nearly stagnant. Same qualification, action and ending; no added assertion or omission.

- **funasr-zh — identical.** Original and candidate: 欢迎大家来体验达摩院推出的语音识别模型。 Review: Both complete invitations retain everyone, the Damo Academy producer and the speech-recognition model it released. No entity, action or ending changes.

- **wenet-aishell-zh — identical.** Original and candidate: 广州市房地产中介协会分析。 Review: The full Guangzhou real-estate intermediary association attribution and 分析 are unchanged. The short frozen utterance ends at the same EOS and is not newly truncated.

- **qwen-en — identical.** Original and candidate: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. Review: Both full transcripts retain interjections, the not-yet-popular timing, unsuccessful solo music, and contrasting success writing for other people. The original but and disfluency remains; no negation or clause is lost.

- **whisper-jfk-en — identical.** Original and candidate: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. Review: Both full sentences retain the fellow-Americans address and both reciprocal ask-not/ask clauses. Country-for-you versus you-for-country roles are unchanged.

- **wenet-librispeech-en — identical.** Original and candidate: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. Review: Both sentences preserve the first great sorrow and not-so-much contrast between loss of cotton and the fantasy, hopes and dreams around it. Negation, emphasis and ending are unchanged.

Quality PASS does not qualify this apparatus or admit performance source. The direction remains unresolved for qualified gain; mixed timings do not prove hardware impossibility. Reopening requires a separately registered prospective qualified apparatus and positive stable exact-source anchor plus independent confirmation. This complete draw and all prior failed/incomplete sets remain immutable.

**Handoff.** The implementation, full fixed collection, source/ownership/output proofs, actual skill use, both recipe dispositions, fresh quality and semantic review are complete. Only worker-owned runtime source is committed. RESULT.md and all run evidence remain outside the index. The completion audit is `evidence/completion-audit.json`; canonical worker_handoff writes `evidence/handoff.log` and must report HANDOFF READY before the TUI completion marker. Independent verification/archive remain supervisor-owned and are not claimed here. No extra maintained abstraction, configuration authority or runtime variant was introduced beyond the required exact archived source restoration.

TASK-DONE asr-m2-24h-encoder-source-pair

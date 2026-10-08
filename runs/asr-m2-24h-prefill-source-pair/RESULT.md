---
slug: asr-m2-24h-prefill-source-pair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: numerical and semantic quality unchanged; descriptive latency guards fail for qwen-zh and qwen-en; apparatus remains unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 3058.146356497347
metric_after: 2929.3438662055282
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: asr-m2-24h-prefill-comparison
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete exact-source comparison gives B/A0.957882169367675 but upper95log0.0188943224381813 is positive and qwen-zh1.191056288292253 and qwen-en1.033551028154558 exceed1.03; fresh quality passes, apparatus remains unqualified, no gain admission.
direction_evidence: RESULT.md,runs/asr-m2-24h-prefill-source-pair/evidence/analysis.json,runs/asr-m2-24h-prefill-source-pair/evidence/collection-audit.json,runs/asr-m2-24h-prefill-source-pair/evidence/source-reuse-proof.json,runs/asr-m2-24h-prefill-source-pair/evidence/semantic-check.log
direction_reopen_trigger: A separately qualified prospective apparatus and separately registered exact-source stable positive anchor with fresh independent confirmation; preserve this completed draw and prior failed or incomplete sets.
summary: All40arms and480requests completed with707shared parameter proofs, exact archived prefill source and fresh gate/control/semantic PASS; mandatory STOP archive_only defaultOFF, no performance admission.
---

Completed the bounded task as **STOP / archive_only / default OFF**. The restored implementation is correct for the tested TASK scope. The complete exploratory comparison gives stock/public **3058.146356497 ms** and exact prefill candidate **2929.343866206 ms**, B/A **0.957882169367675**. This 4.211783 percent lower point estimate does not establish a stable gain: the upper confidence bound is positive and two case guards fail. The apparatus also retains its prior failed A/A calibration. No source admission, isolated prefill-only causal gain, target delivery or scientific saturation is claimed. Independent supervisor verification and archival remain supervisor-owned.

Worker commit **687b85fff7ae54defaba62aa390e033f484467ec** is one child of dispatch **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. Only `engine.py`, `mlx_model.py` and `msl_residual_rms.py` were restored from **0b3d2641c5ddf71ae795f6b6acfea7bba3503a01**, byte for byte, and committed once. Public stays stock and remains the default; explicit candidate selects complete text-prefill compilation plus inherited complete decode-step/TG256 residual MSL. Native audio is unchanged. No source commit followed timing or semantic binding. RESULT.md and all runs/** evidence are uncommitted.

Evidence references below are relative to `runs/asr-m2-24h-prefill-source-pair/`.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the compiled contract first, TASK/directive, philosophy/architecture, recipe INDEX/EXPERIENCE, profiling skill, both declared recipes and the required Metal KernelWiki resources. Current trusted-main REPLAN-FIRST-THREE.md and PLAN.md, the prefill archive, corrected shared-source-pair, failed shared-view-aa and encoder-source-pair records supplied source and protocol evidence. Memory supplied fixed-set and handoff cautions; current files supplied the facts. `evidence/decision-protocol.md` was frozen before sampling.

Prior complete text-prefill completion254.628..1555.857ms identifies a real consumer, not calibrated recoverable wall share. Six actual combined BF16 lengths73/90/74/214/161/132 preserve full prediction/logits and56fullKV outputs, fresh cache state, offsets/capacities and permutation behavior. Archived local240measured calls,150compiled calls/6traces/144reuses and production6prefill/129decode calls establish capability. Historical3/6lower medians and unpaired2910.879986ms are not comparisons with today's stock. GPU-busy share, physical kernel count, register/spill behavior and causal timing attribution remain unknown. No capability ladder, extra profiler or unpaired benchmark was repeated.

The hypothesis was that this exact complete-source candidate could preserve output/state ownership while yielding a descriptive complete-request comparison under the corrected shared-backing apparatus. Compilation can reduce repeated graph construction, but the A/B source delta includes inherited decode/MSL and cannot isolate text-prefill-only recovery. The one authorized trial was the exact restoration and frozen40arm comparison. Judgment retains all signs, dispersion and case regressions. CorrectnessPASS does not qualify this apparatus.

**Actual skill and recipe use.** Metal KernelWiki observed revision **3187b040f81d98873446cd7e9a8e1ea919eb802a** matches the reviewed revision. Read SKILL.md, knowledge/README.md and optimization-workflow.md. Ran query `MLX compile execution measurement KV cache MSL RMSNorm --limit 8` and `get --follow-sources` for mlx-execution,measurement,mlx-kv-cache,msl-programming,msl-optimization. `evidence/skill-retrieval.json` preserves exact commands/full outputs, page/source IDs, versions and evidence classes.

Used documented completion/stable-state principles from mlx-compilation,mlx-eval-api,mlx-synchronize-api and version-scoped source mechanisms from mlx-fast-kv-cache,mlx-lm-cache-0313,mlx-custom-metal-guide-0312,mlx-custom-metal-impl-0312,mlx-rms-metal-0312,mlx-normalization-0312. Installed M2/MLX0.31.2 and exact archived execution govern applicability. Native nonrotating fresh KV, full state publication, original BF16 rounding and dual-output lifetimes are preserved. Reject0.32.3-only options, prefix reuse, rotating/quantized caches, MSL4.1 assumptions, M5 capabilities and M1/M4 speed observations as this target's evidence. local-msl-usage-20261007 and local-mlx-custom-rms-20261007 are bounded M4 observations with unpublished external records; their cautions transfer, their performance does not.

Both declared recipes are **NOT_APPLICABLE** as performance-transfer results. `prefill-bucket-graph-capture` informed stable shape reuse, complete decode-consumed KV and warm/cold distinctions; its CUDA capture win is not an MLX win. `compile-fusion-of-parity-mandated-seams` informed immutable weights, operation/cast order and explicit state; no calibrated M2 dispatch share or qualified gain exists. No new portable lesson warrants a new recipe. No additional selector or maintained abstraction was introduced.

**Source and reused capability custody.** `source-reuse-proof.json` verifies three exact runtime blobs and47source/evidence records, including all24prefill external tensor objects /720756630bytes. The entire engine/model files differ from19b7; only named unchanged audio/decode/KV AST components transfer. ResidualMSL bytes are identical. `prefill-capability-binding.json` verifies six archived graph hashes, producer hash, all58output/fresh-state proofs and stock equality to the prior public-path audit baseline. The source-bound production proof evaluates all58roots, publishes identical returned cache arrays and crosses256to512capacity on qwen-en. Actual28CustomKernel dependencies per prefill graph are archived execution evidence, not a claim that the whole graph becomes one physical kernel.

`inherited-msl-binding.json` additionally checks all source hashes in the19b7production/lifted records against their exact commit, shared corpus identity,23primitive checks and68external objects /700475663bytes. Only unchanged behavior transfers. Fresh candidate quality below is independently collected in this worktree. Existing tensor objects remain external with URI/hash/size/producer/reproduction manifests; no new large dump was created. `preservation-audit.json` verifies frozen preparation files and consulted history unchanged. Prior failed and incomplete draws are preserved, not redrawn, pooled or relabeled.

Preparation diagnostics retained: the first reuse-audit script incorrectly required two hash-bound external manager records to be Git-tracked; the corrected audit checks their archived-manifest hash/size and labels external status. An initial guard command used unsupported --base without --worktree and selected an unrelated merge-base. The correct canonical --worktree invocation reads .task-base and passes. A postcollection custody assertion initially confused the full JSON manifest-file hash with contract.snapshot_identity's canonical manifest.files hash; source inspection resolved the distinction and exact file-list hashes match. No runtime, judge, evidence or threshold changed in these corrections.

**Target and timing boundary.** Qwen/Qwen3-ASR-1.7B revisiond69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, originalBF16; AppleM2 applegpu_g14g,17179869184unified-memory bytes, macOS15.7.3. Packages are MLX0.31.2,torch2.12.1,transformers4.57.6,qwen-asr0.0.6. Used the prescribed qwen3-asr-20261007 venv, existing Qwen3-ASR-1.7B model directory and dispatch CUDA_VISIBLE_DEVICES=0. No dependency or system setting changed.

Six real zh3/en3 clips, B1, supplied language, empty context, greedy max256, EOS151643/151645, fresh request Session/KV and frozen official trajectories remain fixed. Original bench.measure_case covers audio/features, encoder, prefill, complete fixed-trajectory decode and completion synchronization. Validation, model load and prescribed warmup are outside request timing. No audio/feature/encoded-output/answer cache, populated-KV reuse, partial timing or hot-method patch was introduced. Every Metal job used the global metal-measure.lock; canonical semantic collection owned its lock without nesting.

**Collector, backing and precheck.** Original corrected collector SHA256b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3 was copied exactly except B revision and descriptive metadata. Full diff and invariants are retained. Plan, analysis, observer, original constructors, load cache, protected aliases, validate_corpus,measure_case,summarize,score,review handshake and95minute deadline are unchanged. Frozen collector SHA256 **2168c0d9bc03cf3a754d0843e082e3b20852c9d3e807d78f33ac5808c66890db**. Separate asr_source_pair_a/b namespaces select exact stock/public and0b3d264/candidate; source-selection/provenance retain actual qualified classes and source mappings, separately from the legacy literal loader description.

All four CPU observer positive/negative checks passed with original bits unchanged. Every **707actual BF16 parameter pair** passed:704identical MLX objects plus three convolution transpose pairs with equal retained original/CPU uint16-view/export pointer,shape,strides and exact bits. Covered4076104960logical bytes per view. Each of two checkpoint shards materialized once; original mx.load was restored, loader dictionaries and six observer-owner sets released before requests. No second full checkpoint payload, directBF16export, value cast, contiguous-copy or independent-load workaround occurred.

Active MLX memory after each constructor was4698463496bytes; peak5009641276. After loader/observer release active4076133640/cache933507636. All12complete original/source-view greedy pairs were read and matched tokens,raw/decoded text and EOS exactly before timing. Prompt/audio bindings and named case-specific judgment are in source-view-precheck/review. This precheck is separate from canonical semantic review.

Both views closed in finally, but active memory remained **3365648638bytes** with cache0. Therefore close()/cache clearing did not prove zero live backing. `process-release.json` confirms collectorPID97900 exited with status0 and was absent before separate quality processes launched. This process boundary releases its remaining references; no zero-allocation claim is made from close alone.

**Budget and complete fixed set.** Dispatch2026-10-08T16:50:21Z; preparation/review completed16:58:47.077Z,506.077seconds after dispatch, with5193.923seconds to cutoff, exceeding the4500second prerequisite. First arm16:58:47.078Z; final arm17:26:08.924Z; draw **27.3640932minutes**. Cleanup finished17:26:12.526Z, well before18:25:21Z collection cutoff and18:50:21Z total cap. Finishing reserve remained available.

All10quartets completed: evenABBA,oddBAAB, rotate canonical cases byqmod6, forward positions0/1 and reverse2/3. Each arm warms six once and measures six once: **40arms,240warmup and240measured rows**. Every arm in both phases scores134/135. All predictions, orders, phase timings and identities are preserved incrementally in40arm files andraw.jsonl. No trim, normalization, redraw, optional stopping, sample reduction or resume. CPU recomputation returned **COLLECTION AUDIT PASS307**; it checks counts,orders,scores,primaries,n10statistics,case ratios,source/plan/budget/lifecycle bindings. This validates evidence, not calibration or independent supervisor acceptance.

**Complete descriptive statistics.** For each quartet d=mean(log twoB primaries)-mean(log twoA primaries). Acrossn10,df9,t1.8331129326536335: mean **-0.04303050506064654**, unbiasedSD **0.10682565984947126**, SE **0.033781239767472916**. Mean±tSE is **[-0.10495533255947437, 0.018894322438181288]**; exp interval **[0.9003647386765002, 1.0190739496765127]**. Upper one-sided95percent log bound **0.018894322438181288** is positive. Six negative and four positive quartets. B/A **0.9578821693676746** is descriptive only.

| Quartet | Order | Log B/A | B/A | Sign |
|---|---|---:|---:|---|
| 0 | ABBA | +0.047480548972 | 1.048625804073 | B higher |
| 1 | BAAB | -0.085145811330 | 0.918378364668 | B lower |
| 2 | ABBA | +0.003789473821 | 1.003796662955 | B higher |
| 3 | BAAB | -0.311174844393 | 0.732585776155 | B lower |
| 4 | ABBA | -0.037835710066 | 0.962871117930 | B lower |
| 5 | BAAB | +0.067778449029 | 1.070128194273 | B higher |
| 6 | ABBA | -0.070349842892 | 0.932067685607 | B lower |
| 7 | BAAB | -0.003320544205 | 0.996684962705 | B lower |
| 8 | ABBA | -0.059657861586 | 0.942086802535 | B lower |
| 9 | BAAB | +0.018131092043 | 1.018296458203 | B higher |

Every case uses all20measured samples per label; descriptive guard B/A<=1.03.

| Case | Stock median ms | Candidate median ms | B/A | Guard |
|---|---:|---:|---:|---|
| qwen-zh | 1590.400417 | 1894.256417 | 1.191056288292 | FAIL |
| funasr-zh | 1976.404062 | 1872.125125 | 0.947238047601 | PASS |
| wenet-aishell-zh | 1789.880875 | 1816.454249 | 1.014846448628 | PASS |
| qwen-en | 5682.422730 | 5873.073854 | 1.033551028155 | FAIL |
| whisper-jfk-en | 4212.071292 | 4201.769375 | 0.997554192163 | PASS |
| wenet-librispeech-en | 4717.716896 | 4547.867104 | 0.963997459848 | PASS |

Phase medians, stock -> candidate, milliseconds; independent medians need not sum to request median.

| Case | Preparation | TTFT | Decode |
|---|---:|---:|---:|
| qwen-zh | 15.024791 -> 15.358542 | 1067.984375 -> 1253.102354 | 601.947000 -> 601.800063 |
| funasr-zh | 14.158292 -> 18.447333 | 1028.187042 -> 1020.212813 | 936.636021 -> 843.909250 |
| wenet-aishell-zh | 21.276605 -> 20.283979 | 1220.941625 -> 1299.159125 | 530.360312 -> 517.295124 |
| qwen-en | 72.563062 -> 67.336729 | 2231.678167 -> 2272.199958 | 3649.283313 -> 3581.736688 |
| whisper-jfk-en | 114.905167 -> 129.308521 | 2042.510583 -> 2100.996230 | 2085.087438 -> 2120.246479 |
| wenet-librispeech-en | 24.489021 -> 31.169896 | 1692.336272 -> 1600.992917 | 2955.971167 -> 2852.858854 |

The large quartet3 stock excursion is retained. Host endpoints show load averages2.356/3.795/15.406 ->163.379/143.196/127.065 and swap used11118.38MiB ->13183.81MiB. These before/after observations do not locate interference or establish its cause. No sample was removed or normalized and no unrelated process was changed.

**Fresh quality and semantic review.** Registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` prints **GATE PASS134/135=99.259259percent**, Chinese27/27,English107/108; the existing qwen-en step0 mismatch is unchanged. Stock measured quality134/135 -> fresh candidate134/135. Exact `--control` prints **CONTROL PASS**, corrupted0/135 rejected. Both exit0 under the global lock. Smoke passes before restoration, after restoration, before collection and at finish. Correct dispatch-base guard passes; trusted oracle/gate are untouched.

Trusted-main semantic_compare.py uses runtimeqwen3-asr-mlx, the campaign's frozen b63d5d6/public originals, exact new candidate/candidate, pinned suite,snapshot and generation. Frozen originals were validated/copied, never regenerated. All six complete output pairs were read; raw/decoded text,tokens,prompt/audio bindings and EOS are identical. Reviewer **Codex /root worker asr-m2-24h-prefill-source-pair** recorded substantive judgments. Trusted --check-review prints **SEMANTIC REVIEW ACCEPTED**,exit0. This binds the evidence and completed review; the reviewer remains responsible for semantic judgment. Existing tokenizer-regex and deprecated-device-info warnings remain in logs; exact prompt/output validation passed without settings or package changes.

- **qwen-zh — identical.** Original and candidate: 甚至出现交易几乎停滞的情况。 Review: The complete sentence preserves even/nearly and trading almost stagnating, with the same qualification and ending; no added assertion or omission.

- **funasr-zh — identical.** Original and candidate: 欢迎大家来体验达摩院推出的语音识别模型。 Review: The complete invitation preserves everyone, Damo Academy as producer, and its speech-recognition model; no entity, action or ending changes.

- **wenet-aishell-zh — identical.** Original and candidate: 广州市房地产中介协会分析。 Review: The complete attribution to the Guangzhou real-estate intermediary association and its analysis is unchanged; the same short utterance ends at the same EOS, without new truncation.

- **qwen-en — identical.** Original and candidate: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. Review: The full transcript preserves interjections, not-yet-popular timing, the negative assessment of solo music and contrasting success writing for others. The original but and disfluency is unchanged; neither negation nor the final clause is lost.

- **whisper-jfk-en — identical.** Original and candidate: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. Review: Both full clauses preserve the address to fellow Americans and ask-not/ask contrast. The country-for-you and you-for-country roles and negation are unchanged.

- **wenet-librispeech-en — identical.** Original and candidate: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. Review: Both sentences preserve the first great sorrow and not-so-much contrast between loss of cotton and the fantasy, hopes and dreams built around it; no omission, new claim or damaged ending.

QualityPASS yields the required STOP/defaultOFF/archive_only. Reopening needs a separately qualified prospective apparatus and separately registered stable positive exact-source anchor with fresh independent confirmation. This complete draw and prior failed/incomplete sets remain immutable; mixed timing does not prove hardware impossibility or saturation. The worker does not self-dispatch.

**Handoff.** Only the three required runtime files are committed. RESULT.md and all run evidence stay untracked/ignored and outside the index. The canonical worker_handoff receipt is `evidence/handoff.log`; `evidence/completion-audit.json` checks the final deliverables. Supervisor independent verification and archival follow this worker handoff and are not claimed here. The required exact restoration adds no additional maintained variant or configuration authority beyond its explicit existing public/candidate selection.

TASK-DONE asr-m2-24h-prefill-source-pair

---
slug: asr-m2-24h-qk-source-pair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: No numerical or semantic regression; funasr-zh exceeds descriptive 3percent timing guard; apparatus remains unqualified.
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 2858.6669613646013
metric_after: 2902.2035574311058
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: asr-m2-24h-qk-comparison
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact8045 source passes fresh quality and all40arms but B/A1.015229684554, positive upper confidence bound and funasr-zh1.031024815 fail descriptive criteria; failed apparatus forbids admission.
direction_evidence: RESULT.md,runs/asr-m2-24h-qk-source-pair/evidence/analysis.json,runs/asr-m2-24h-qk-source-pair/evidence/collection-audit.json,runs/asr-m2-24h-qk-source-pair/evidence/historical-reuse-audit.json,runs/asr-m2-24h-qk-source-pair/evidence/semantic-check.log
direction_reopen_trigger: Separately registered qualified apparatus with a concrete evidence-backed prerequisite change and fresh prospective paired independent confirmation; never redraw this unchanged set.
summary: Complete40arm exact stock/public versus8045/candidate comparison with fresh numerical/control/semantic PASS; mandatory STOP archive_only defaultOFF and no gain admission.
---

The bounded worker result is **STOP / archive_only / defaultOFF**. The restored source is correct within the registered quality scope. All40arms and480requests are retained. The comparison supplies no accepted gain: aggregate B/A is **1.015229684554**, the upper one-sided95percent log bound is positive, and funasr-zh exceeds the descriptive3percent guard. The apparatus's earlier complete A/A failure remains permanent. No source adoption, independent supervisor qualification, target delivery or scientific saturation is claimed.

Only the four allowed runtime files were restored byte-for-byte from **8045e5e54deb02986121fb705dc7173b184920dd**, in the single worker commit **0c3f2535a86eb10f096f74dbc136084204ca0b59** above dispatch **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. No source edit or later commit followed collection. Public remains stock; candidate selects inherited TG256 residual MSL and the complete decode-step graph with native-order QK RMSNorm/RoPE. QK is B1/M1/Q16/K8/D128, one TG32 per head,24groups/grid768, BF16, epsilon1e-6, base1e6 and dynamic int32 position. Separate original Q/K weights, original rounding, KV/attention consumers and selector defaults are preserved. Other archived attention, encoder, prefill and gate-up prototypes were not accumulated. Existing VERDICT docstrings retain STOP/default-off scope. `collector-invariants.json` and `historical-reuse-audit.json` bind exact Git blobs and source hashes; source guard passed.

Evidence paths below are relative to `runs/asr-m2-24h-qk-source-pair/`. Root RESULT.md and all runs evidence remain uncommitted for supervisor archival. Only worker source is committed.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the compiled contract first, TASK, worker directive, philosophy, architecture, recipe INDEX and ASR EXPERIENCE, the three declared recipes, required main archives/replan and source review. Prior memory guided fixed-protocol and handoff checks; facts were checked in current canonical artifacts. `evidence/decision-protocol.md` was frozen before sampling. The profiling skill was read; the exact TASK forbids new local profiling or a repeated capability ladder and binds the archived source evidence instead. No CUDA profiler or vendor probe was run on this Metal target.

The source-bound historical record contains27actual states,810exact local rows (162warmup/648measured),129complete decode calls and six fresh28-cache resets. Every current ASR runtime hash matches its corresponding historical proof. The original zero-length-suffix diagnostic reporting failure and corrected report remain preserved; no kernel geometry change or historical relabeling occurred. Native QK completion0.388458..1.482708ms and complete-block2.997208..16.607000ms are nested diagnostics, not additive recovery or GPU-busy share.17of27lower local medians are mixed observations, not a ranking. The hypothesis was that this exact complete source could preserve all outputs and support a contemporary full-request comparison over identical weights. It made no advance speed assumption.

Actual execution is reused through immutable source identity, not an environment flag. The old proof has129decode steps,28QK consumers per step,57evaluated arrays per call, full new-key equality and256/512capacity graphs connecting both outputs of56custom nodes (28QK plus28residual) to prediction/state. Those diagnostic lifted outputs and graph dependencies do not establish a physical shader trace or physical dispatch count. `evidence/reused-execution-proof.json` and `historical-reuse-audit.json` identify the precise archived proof and limits. No810row redraw or new local tensor dump was made. The historical external manifest retains66objects with URI, hash, size, producer and reproduction instructions outsideGit; its immutable canonical path/hash is in `prior-inspection.json`. All17consulted archive files pass preservation checks.

**Actual skill use.** Used metal-kernelwiki revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**, read SKILL.md, knowledge/README.md and optimization-workflow.md, ran query `MSL SIMD RMSNorm RoPE MLX evaluation --limit 5`, and retrieved msl-programming,msl-optimization,mlx-rope-qk,mlx-execution,measurement with `--follow-sources`. Exact commands, full output, source IDs, revisions and evidence classes are in `evidence/skill-use.json` and `wiki-*.log`. Applicable source mechanisms include v0.31.2 custom signatures, RMSNorm cast-before-weight, native FP32 RoPE intermediates, explicit state and evaluated completion. M4batch/layout/long-position failures, MSL4.1 features, current0.32.3 API additions, M5 tooling and CUDA graph speed claims were not transferred to this M2/MLX0.31.2 trial. No package or precision change occurred.

Recipe dispositions: `qk-norm-rope-fusion-under-graph=NOT_APPLICABLE` for its concrete CUDA/SGL performance preconditions; its warning that launch reduction does not prove whole-consumer recovery was used. The pre-sampling note called that limited warning HELD; this final structured classification distinguishes the warning from the recipe's inapplicable backend implementation. `cross-backend-norm-rope-cast-parity=HELD`: preserved the exact native BF16 seams and independent norm weights, backed by old exact states and fresh full quality. `native-fragment-reachability-gates-fuse=HELD`: reused source-bound full-decode execution and cache consumption proof rather than relying on a selector. No new generalizable independently qualified mechanism was established, so no duplicate recipe was added.

**Target and timing boundary.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec; original BF16; Apple M2 applegpu_g14g,17179869184bytes unified memory, macOS15.7.3. MLX0.31.2,torch2.12.1,transformers4.57.6,qwen-asr0.0.6. Used the pinned `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv` and `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`, dispatch CUDA_VISIBLE_DEVICES=0. Process/session evidence confirms gpt-6-astra/xhigh; observed config and launch flags support configured fast0. The tracked Goal remained active through completion work. These are configuration observations, not remote service telemetry.

Six real zh3/en3 clips, supplied language hint, empty context, greedy max256, checkpoint EOS151643/151645, fresh request KV and frozen official trajectories remain fixed. Original `contract.validate_corpus`, `bench.measure_case`, `bench.summarize`, `gate.score` own validation, timing and scoring. Each timed request includes audio decode/features, encoder, prefill, fixed-trajectory decode and final synchronization; asset validation, checkpoint loading and prescribed warmup are outside timing. All function/source identities, full predictions and phase latencies are retained. This compares **stock versus the complete8045source**, including inherited whole-step/residual changes; it does not isolate a QK-only causal effect.

**Exact apparatus and ownership.** Reused the newly archived corrected shared-source-pair collector SHA256 **b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3**. Current collector SHA256 is **4d0676fa9a2022971eba1ac70a93434a0717e3ba1e0226c69cc5e94be1aad8e3**. Full diff is in `evidence/collector-diff.patch`. Only task/source metadata and B's module inventory/order changed: QK module loads before mlx_model. Full AST equality after reversing these allowed changes is recorded in `collector-adaptation-audit.json`; plan, analysis, shared loader,707parameter observer, precheck handshake and95minute cutoff are unchanged. Original A/public and B/candidate constructors own execution. Only byte-identical protected reference/contract dependencies are aliased. Source/plan/selection/backing/output proofs were sealed before sampling in `pre-sampling-seal.json`.

The four CPU model-free observer controls passed: identical objects and independent transposes of one backing accepted; distinct equal arrays and distinct equal transposes rejected; original bits unchanged. The retained CPU uint16-view exporter follows the pinned same-itemsize shared-buffer implementation, not a general view-alias promise. All **707actual BF16 parameter pairs** passed:704identical MLX objects and three independent convolution transpose pairs with equal retained pointer/shape/strides and exact bits. Both shards loaded once. Temporary loader refs and six exporter owner sets were released; original mx.load restored before requests. Each view has4076104960logical parameter bytes. Active memory after either constructor was4698463496bytes, peak5009641276; after loader/audit active4076133640/cache933507636. No direct-BF16 export, value casting, contiguous-copy fallback, second full checkpoint payload, hot-method patch or request cache was used.

Both views completed all six greedy inputs before timing. I read all12original/actual full transcripts, token arrays, raw text and EOS with audio/prompt bindings; each exactly matches frozen b63d5d6/public originals. Case-specific reasons and full excerpts are in `source-view-review.json`. This precheck is separate from the later canonical semantic review.

**Budget and complete set.** Dispatch2026-10-08T17:43:38Z; fixed collection cutoff19:18:38Z; hard cap19:43:38Z. Preparation finished17:49:37.369Z,359.371seconds after dispatch, with5340.631seconds (89.011minutes) left to cutoff, exceeding the required75minutes. The fixed set ran17:49:37.382Z..18:16:12.300Z, **26.581978minutes**. Cleanup ended18:16:15.338Z; collector exit0 and missing PID24072 were verified at18:16:57.945Z before quality began18:16:58.149Z. Thus the full25minute quality/report/handoff reserve was preserved.

One interpreter held the continuous global `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Exactly10position-balanced quartets alternated evenABBA/oddBAAB, case rotation qmod6, positions0/1forward and2/3reverse. Every arm warmed all six canonical cases once then measured six once: **40arms,240warmup,240measured rows**. All80arm-phase scores are134/135. No samples were trimmed, normalized, redrawn, resumed, pooled with old rows or stopped based on signs. Host observations occurred before/after only.

Both engines closed in finally, but **close left3365648410active bytes/cache0**. This is retained explicitly; close or cache clearing did not prove all backing references died. The confirmed process exit is the release boundary before fresh quality loads (`collector-exit.json`). No collection failure occurred. The CPU historical audit initially treated fresh_resets as a scalar; its schema is six per-case records. That reporting check was corrected without changing data, runtime, collection or thresholds, and the original mistake is retained in its audit record.

**Complete comparison.** StockA **2858.666961365ms**, candidateB **2902.203557431ms**; B/A **1.015229684554**, a descriptive1.522968percent higher latency. Each quartet uses mean(log twoB primaries)-mean(log twoA primaries). Across n10: mean **0.015114877094963**, sampleSD **0.070394261928703**, SE **0.022260620190118**, df9,t1.8331129326536335. Mean±tSE is **[-0.025691353664433,0.055921107854359]**; exponentiated interval **[0.974635860977374,1.057514250877258]**. Upper one-sided95percent log bound **0.055921107854359** fails `<0`. Six quartets favorB and four favorA. All signs are retained:

| Quartet | Order | Log B/A | B/A |
|---|---|---:|---:|
| 0 | ABBA | +0.192791979305 | 1.212630515038 |
| 1 | BAAB | -0.042575132761 | 0.958318461704 |
| 2 | ABBA | -0.016478218481 | 0.983656804697 |
| 3 | BAAB | -0.013206893372 | 0.986879934980 |
| 4 | ABBA | -0.036702158348 | 0.963963200990 |
| 5 | BAAB | +0.059856168258 | 1.061683831728 |
| 6 | ABBA | -0.006866467745 | 0.993157052580 |
| 7 | BAAB | -0.032980919620 | 0.967557020768 |
| 8 | ABBA | +0.012002207020 | 1.012074522532 |
| 9 | BAAB | +0.035308206693 | 1.035938942918 |

Every case median uses all20samples per label; the unchanged descriptive guard is B/A<=1.03:

| Case | A median ms | B median ms | B/A | Guard |
|---|---:|---:|---:|---|
| qwen-zh | 1840.958083456 | 1839.023395500 | 0.998949086362 | PASS |
| funasr-zh | 1894.510353974 | 1953.287187498 | 1.031024815146 | FAIL |
| wenet-aishell-zh | 1794.362374989 | 1571.993874968 | 0.876073805871 | PASS |
| qwen-en | 5769.273228943 | 5821.000187483 | 1.008965940160 | PASS |
| whisper-jfk-en | 4094.547812012 | 4177.309020539 | 1.020212539290 | PASS |
| wenet-librispeech-en | 4297.759750509 | 4368.995749508 | 1.016575146852 | PASS |

funasr-zh fails at1.031024815146. `evidence/analysis.json` is the full immutable result. CPU audit independently reconstructed count, order, scores, primaries, n10statistics, case medians, source/plan/collector bindings and lifetimes: **COLLECTION AUDIT PASS308**. This establishes saved-evidence consistency, not calibration or independent source qualification. The corrected historical stock/stock A/A already failed with4.053611percent aggregate deviation and three failed case bands; no favorable result here could override that failure.

Host load averages changed3.185/8.336/37.361 to17.602/24.669/48.319; swap used11250.50MiB to13354.19MiB. Endpoint observations cannot locate interference per arm or establish a latency cause; none was used to remove or normalize rows. No system intervention occurred.

**Fresh quality and semantics on the committed candidate.** Registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed **GATE PASS**,134/135=99.259259percent (zh27/27,en107/108). The stockA and candidateB collection phases each retain134/135; qwen-en prefill step0 is the unchanged mismatch. The exact `--control` command printed **CONTROL PASS**, corrupt0/135 rejected. Both exited0 under separate acquisitions of the same global lock; command arrays, timestamps, source commit and corpus hashes are in `quality-commands.json`,gate/control logs and parsed records. Numerical quality before/after is134/135->134/135; these quality counts are distinct from the request timing above.

The trusted absolute-path `orchestrate/semantic_compare.py --runtime qwen3-asr-mlx` reused this campaign's frozen b63d5d6/public corpus without regeneration and collected0c3f253/candidate under its own lock. I read all six complete canonical pairs. Chinese transaction stagnation, Damo invitation and Guangzhou association statements are unchanged. The English musician account retains both negations, solo-versus-writing contrast and original disfluency; JFK retains both reciprocal requests and ask-not inversion; LibriSpeech retains both sentences and cotton-versus-hopes contrast. All decoded/raw texts,tokens,EOS and bindings are identical with no new omission, contradiction, refusal, unreadability or truncation. Frozen originals are regression references, not factual gold. Named reasoning, full excerpts and evidence are in `semantic/`; `--check-review` printed **SEMANTIC REVIEW ACCEPTED**,exit0. The existing tokenizer regex warning was preserved; no tokenizer/template/settings change was made and the trusted validator accepted the exact bindings.

**Completion and disposition.** CPU smoke passes before restoration, after restoration, after apparatus preparation and at finish; the final required check is recorded in `evidence/smoke-final.log`. Source, judge, recipe coverage, evidence binding, full fixed set, fresh quality, budget and uncommitted artifact boundary are audited in `completion-audit.json`. Canonical worker handoff is accepted only by **HANDOFF READY** in `evidence/handoff.log`; it does not claim independent supervisor verification. Independent guard/quality verification and archival remain supervisor-owned. Current source remains defaultOFF and archive_only. No subsequent experiment is self-dispatched. Reopening needs a separately registered qualified apparatus and prospective independent confirmation, never an unchanged redraw. No new maintained abstraction, runtime mode or duplicated recipe was added.

TASK-DONE asr-m2-24h-qk-source-pair

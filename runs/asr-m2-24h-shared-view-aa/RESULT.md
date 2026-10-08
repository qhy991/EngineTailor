---
slug: asr-m2-24h-shared-view-aa
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: numerical and semantic quality unchanged; calibration fails aggregate deviation and three case bands
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 3042.6749566207272
metric_after: 2919.33676345816
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: asr-m2-24h-shared-view-aa
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete40arm stock-stock neutral draw fails aggregate deviation4.053611percent and funasr-zh,wenet-aishell-zh,wenet-librispeech-en bands; all quality and source-view checks pass; calibrationFAIL and no gain admission.
direction_evidence: RESULT.md,runs/asr-m2-24h-shared-view-aa/evidence/calibration-outcome.json,runs/asr-m2-24h-shared-view-aa/evidence/collection-audit.json,runs/asr-m2-24h-shared-view-aa/evidence/analysis.json,runs/asr-m2-24h-shared-view-aa/evidence/semantic-check.log
direction_reopen_trigger: A separately registered successor requires a concrete evidence-backed apparatus change; this complete failed set must never be redrawn unchanged, resumed, pooled or relabeled.
summary: Complete fixed40arm calibrationFAIL with numerical/control/semantic/ownership/source checksPASS; unchanged stock HEAD, mandatory STOP archive_only defaultOFF.
---

The bounded task is complete as **STOP / archive_only / defaultOFF**. **A/A calibration failed** on the complete fixed set. Source quality passes for the tested target. No source optimization, accepted gain, source adoption, delivery qualification or scientific saturation is claimed. Independent supervisor verification and archival follow worker handoff.

HEAD remains immutable dispatch **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. This measurement-only TASK explicitly forbids source/recipe commits and empty commits; none were made. RESULT.md and runs/** remain uncommitted. No worker-owned source change exists to commit.

Evidence references below are relative to `runs/asr-m2-24h-shared-view-aa/`. Final worker outcome is in `evidence/calibration-outcome.json`. Immutable `analysis.json` retains its collection-time pending-quality field; the final outcome binds completed quality checks and records calibrationFAIL separately from sourceSTOP.

**Memory -> evidence -> hypothesis -> try -> judge.** Read .task-contract.json first, TASK.md, philosophy, architecture, recipe INDEX, EXPERIENCE and enginetailor-profiling. Read trusted-main SHARED-VIEW-AA-PROTOCOL.md, corrected shared-source-pair RESULT and its collector/invariants/ownership/full-output precheck/analysis/audit, prior zero-arm shared-weights-aa-r2 RESULT, BF16 observer REVIEW/probe and pinned implementation. Memory guided exact fixed-set and handoff checks; current files supplied the facts. `evidence/decision-protocol.md` records the five steps before timing.

The prior source-pair completed40arms in29.662954minutes with707shared parameters and12complete output pairs. This supplied feasibility evidence, not apparatus neutrality or recoverable optimization headroom. The tested hypothesis was that two exact stock/public source namespaces over one immutable checkpoint backing set would satisfy the unchanged fixed neutrality criteria. Correct source/backing/output behavior was required before sampling. The observed complete set falsifies neutrality through aggregate and per-case limits. No extra profiler, unpaired benchmark or source trial was run. GPU-busy share and a causal source of latency variation remain unknown. Recipe_ids is none; no recipe was fabricated.

**Actual skill consumption.** Used metal-kernelwiki at **3187b040f81d98873446cd7e9a8e1ea919eb802a**, read SKILL.md, knowledge/README.md and optimization-workflow.md, ran query `MLX 测量 求值 --limit 3`, then retrieved `measurement` and `mlx-execution` with `--follow-sources`. Exact commands/output, pages, sourceIDs and applicability are in `evidence/skill-use.json` and `wiki-*.log`. Applicable documented sources `mlx-eval-api` and `mlx-synchronize-api` distinguish graph construction from actual completion. Their0.32.3 API pages are not evidence for new installed0.31.2 behavior; this task retains its pinned benchmark/source boundary. M4/M5 local primitive timings, compile/async changes and custom Metal transforms were not adopted. This stock control executes no newly authored MSL. The profiling skill was read; CUDA and Qwen3 language-model tools were inapplicable to this fixed Metal ASR calibration.

**Target and full request boundary.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16; Apple M2 applegpu_g14g,17179869184bytes unified memory, macOS15.7.3. Packages: MLX0.31.2, torch2.12.1, transformers4.57.6, qwen-asr0.0.6. Used `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`, checkpoint `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B` and dispatch CUDA_VISIBLE_DEVICES=0. No package, source, oracle, gate, benchmark, corpus or system setting changed.

Six real zh3/en3 clips; batch1; supplied language hint; empty context; greedy max_new_tokens256; EOS151643/151645; fresh request KV and frozen official trajectories. Unchanged `bench.measure_case` covers audio/features, encoder, prefill, fixed-trajectory decode and completion synchronization. Model loading, corpus validation and prescribed warmup remain outside request timing. No feature/encoder/output cache or request KV reuse was introduced. The collector directly uses original `contract.validate_corpus`, `bench.measure_case`, `bench.summarize`, `gate.score`; exact qualified function identities are retained and CPU-verified.

All device work was serial under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Collector and exact gate/control used `python -m orchestrate.lock_run --lock <path> -- <command>`. Canonical semantic collection owned its lock without nesting. Active Codex process model flags gpt-6-astra/xhigh and active tracked Goal are recorded in `evidence/worker-runtime.json`.

**Evidence-only collector adaptation.** Reused prior corrected collector SHA256 **b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3**. Complete `collector-diff.patch` changes B to exact stock/public, removes MSL from B module inventory, gives the new namespaces task-specific names and applies prospective neutrality analysis. The95minute cutoff and75minute prerequisite already existed and were retained. Plan/precheck/identity/host/memory functions are AST-identical. The ownership function is AST-identical except B's constructor selection becomes public; shard cache and707parameter observer are preserved. No hot method is replaced.

Both `asr_shared_view_aa_a` and `asr_shared_view_aa_b` load engine.py/mlx_model.py from dispatch Git blobs. Only byte-identical protected reference/contract dependencies are aliased; neither namespace imports MSL. Actual source mapping, qualified functions and public selections are recorded in provenance/source-selection. Current collector SHA256 **343b9aa50d9a0ce7a3ef2236e9c14af022f71a922c738cf0b922f48d57f7598e** and plan were frozen read-only before timing. Corpus validation occurs once in the collector; quality jobs use their own trusted validation.

`prior-inspection.json` hashes consulted artifacts; `preservation-audit.json` verifies them unchanged after collection. All old complete failures and partial/zero sets remain immutable. No samples were pooled or reused.

**Shared backing and outputs.** Repeated four CPU observer checks: identical object and two transposes of one backing accepted; distinct equal arrays and distinct equal transposes rejected; original bits unchanged. Pinned0.31.2 CPU View::eval_cpu explicitly shares same-itemsize storage and preserves strides. The uint16 export retained original/view/export owners; this is a bounded source-backed observer, not a general view-alias guarantee. Source copies, hashes and actual probe output are in `evidence/bf16-observer/`.

All **707 actual BF16 parameter pairs** passed:704 exact MLX object identities and three convolution transpose pairs with equal retained uint16 export pointer/shape/strides and bit equality. Each view has4076104960logical parameter bytes. Each of the two checkpoint shards materialized once; original mx.load was restored and temporary loader references released before requests. Six export-owner sets were released after the audit. No direct BF16 DLPack, value casting, contiguous-copy workaround or independent-load fallback occurred. Active memory after either constructor was4698463496bytes, peak5009641276; after audit active4076133640/cache933507636. All707records and progress are preserved.

Both views ran all six complete greedy inputs. All **12 full original/output pairs** were read before timing; decoded/raw text, tokenIDs and EOS matched frozen b63d5d6 originals exactly. Prompt/audio bindings and named case-specific review are in source-view-precheck/review. This preparation proof does not replace the separate canonical semantic review.

**Budget and fixed set.** Dispatch2026-10-08T13:45:17Z; collection cutoff15:20:17Z; task hard cap15:45:17Z. Preparation/review finished13:52:28.793Z,431.793seconds after dispatch, with5268.207seconds (87.803minutes) to cutoff; required4500seconds passed. First arm13:52:28.796Z, last arm14:21:20.552Z: **28.862596minutes**. Cleanup completed14:21:24.590Z, exit0, leaving more than the required25minute quality reserve. Both model views closed in finally; after close active26bytes/cache0 before quality loads.

One locked interpreter completed ten quartets, even ABBA and odd BAAB. Rotate cases by qmod6; positions0/1forward,2/3reverse. Each arm warmed all six canonical cases once and measured all six once: **40arms,240warmup rows,240measured rows**. Every warmup and measured scorer passed134/135. All predictions, phase latencies, orders and source identities remain in raw.jsonl and40arm files. No pilot, trim, normalization, redraw, optional stopping, favorable subset or resume occurred.

**Calibration statistics.** Equal-language geometric mean fixed-trajectory request latency aggregates: **A3042.674956621ms / B2919.336763458ms**. These are labels of identical source; they do not represent a source optimization. B/A **0.959463894460962**, absolute deviation **4.053610554%**, exceeding3%.

Each quartet d=mean(log two B primaries)-mean(log two A primaries). Across n10,df9,t1.8331129326536335: mean **-0.041380593777606**, unbiased SD **0.106007986256392**, SE **0.033522668673802**.90% log interval **[-0.102831431260616,0.020070243705404]**; ratio interval **[0.902279056706079,1.020273005266124]**. Interval includes0/1, but qualification requires every conjunct.

| Criterion | Outcome |
|---|---|
|40complete arms,480retained valid rows|PASS|
|90% log interval contains0|PASS|
|Absolute aggregate deviation <=3%|FAIL,4.053610554%|
|Every case median ratio in[1/1.03,1.03]|FAIL,three cases|
|Shared backing, exact source and12precheck outputs|PASS|
|Numerical/control/canonical semantic quality|PASS|
|Independent supervisor verification|Pending supervisor; not claimed by worker|

| Quartet | Order | Log B/A | B/A |
|---|---|---:|---:|
| 0 | ABBA | -0.170735500230 | 0.843044529068 |
| 1 | BAAB | -0.183510574901 | 0.832343073746 |
| 2 | ABBA | -0.010287787026 | 0.989764951247 |
| 3 | BAAB | -0.203417676650 | 0.815937372256 |
| 4 | ABBA | +0.112980973089 | 1.119610630014 |
| 5 | BAAB | +0.006194003151 | 1.006213225656 |
| 6 | ABBA | -0.015963520362 | 0.984163221318 |
| 7 | BAAB | +0.014995051215 | 1.015108041052 |
| 8 | ABBA | +0.014587154687 | 1.014694066441 |
| 9 | BAAB | +0.021351939251 | 1.021581523014 |

Each case uses all20samples per label; inclusive interval[0.970873786407767,1.03].

| Case | A median ms | B median ms | B/A | Band |
|---|---:|---:|---:|---|
| qwen-zh | 1747.432958044 | 1792.537103989 | 1.025811660320 | PASS |
| funasr-zh | 1859.155562532 | 1917.167979002 | 1.031203637629 | FAIL |
| wenet-aishell-zh | 1614.955125493 | 1749.550458509 | 1.083343079255 | FAIL |
| qwen-en | 5695.868645504 | 5635.378896026 | 0.989380065932 | PASS |
| whisper-jfk-en | 4017.849374970 | 4116.917499457 | 1.024657003098 | PASS |
| wenet-librispeech-en | 4457.323562470 | 4325.437416497 | 0.970411359165 | FAIL |

funasr-zh,wenet-aishell-zh and wenet-librispeech-en fail. CPU audit independently reconstructed exact counts/order, scores and primaries, n10statistics, every quartet/case ratio, source/function/plan/collector bindings and lifetimes: **COLLECTION AUDIT PASS327**. This validates the saved evidence; it does not override failed calibration or replace supervisor verification.

Host observations occur before/after only. Load averages changed7.122/9.054/32.076 to416.347/391.466/315.447; swap used10732.06MiB to13493.69MiB. AC power/pmset data are retained. These endpoint observations neither locate interference in time nor establish the cause of individual arm latency. No observation was used to remove or normalize samples. No system intervention occurred.

**Exact-source quality.** Registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed **GATE PASS**,134/135=99.259259%, zh27/27,en107/108. Both measured labels and every warmup also score134/135; qwen-en prefill step0 is the unchanged stock mismatch. Exact corresponding `--control` printed **CONTROL PASS**, corrupted0/135 rejected. Both exit0. Source guard PASS. CPU smoke PASS before helper creation, after collector creation and at final verification.

Trusted canonical `semantic_compare.py --runtime qwen3-asr-mlx` used frozen b63d5d6/public originals versus b63d5d6/candidate with the exact suite/model/protocol. All six complete decoded/raw texts, tokens and EOS are identical. I read every full pair and recorded an identified review: the Chinese transaction-stagnation statement, Damo Academy invitation and Guangzhou association statement are unchanged; qwen-en retains its negations, solo-music/writing contrast and original disfluency; JFK retains both complementary requests and ask-not inversion; LibriSpeech retains both sentences and cotton/fantasy distinction. No extra claim, omission, refusal, unreadability or truncation was introduced. Frozen originals are regression references, not factual audio gold. `--check-review` printed **SEMANTIC REVIEW ACCEPTED**,exit0. An existing tokenizer regex warning remained visible; settings and prompt were preserved and the trusted validator accepted the exact binding.

All paired answers, hashes, review reasoning and receipt are under semantic/. Gate/control logs and parsed records are in evidence/. No large binary was created. Existing model/audio assets remain external with their canonical manifests, identity and hashes. No runtime variant, new maintained abstraction or duplicate policy owner was added; source mirrors and helpers are archival evidence only.

**Handoff.** The completed set permanently fails this unchanged arrangement. Any successor needs a separately registered concrete evidence-backed prerequisite change; no self-dispatch, redraw or source admission follows this result. RESULT.md and runs/** stay outside the index. Canonical `python -m orchestrate.campaign.worker_handoff --slug asr-m2-24h-shared-view-aa` supplies the final worker receipt in evidence/handoff.log. Independent supervisor verification and archival remain supervisor-owned.

TASK-DONE asr-m2-24h-shared-view-aa

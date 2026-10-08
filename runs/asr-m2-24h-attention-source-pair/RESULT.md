---
slug: asr-m2-24h-attention-source-pair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: no numerical or semantic regression; descriptive wenet-aishell-zh and wenet-librispeech-en case ratios exceed1.03; apparatus remains unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 3098.082122312715
metric_after: 2957.665253473502
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: attention-decode-kernel-swap=NOT_APPLICABLE;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE;sdpa-layout-dispatch=HELD
direction_id: asr-m2-24h-attention-consumer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact0781source completed40arms and full quality; descriptive upper95percent log bound0.086493673 is positive and two case ratios exceed1.03; unqualified apparatus forbids gain admission.
direction_evidence: RESULT.md,runs/asr-m2-24h-attention-source-pair/evidence/analysis.json,runs/asr-m2-24h-attention-source-pair/evidence/collection-audit.json,runs/asr-m2-24h-attention-source-pair/evidence/quality-status.json,runs/asr-m2-24h-attention-source-pair/evidence/semantic-check.log
direction_reopen_trigger: A separately qualified prospective apparatus anchor and separately registered source-bound comparison with fresh independent confirmation; retain this completed set unchanged.
summary: Complete exactTG256attention source comparison and fresh quality chain; mandatory STOP archive_only defaultOFF with no admitted gain.
---

Completed the bounded task on candidate **38f89b205ec5a3755459913eee21cd57066d4387**, with immutable stock dispatch **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. Exactly four files—`engine.py`, `mlx_model.py`, `msl_residual_rms.py`, `msl_decode_attention.py`—were restored byte-for-byte from **0781f2cfc6e671465816460299ff82e4ac43da9d** and committed once before collection. The implementation is correct for the tested target. The task outcome is **STOP / archive_only / defaultOFF**, as prospectively required. There is no accepted gain, integration, target delivery, independent supervisor qualification or saturation claim.

Every evidence path below is relative to `runs/asr-m2-24h-attention-source-pair/`. `RESULT.md` and all `runs/**` material remain uncommitted for the supervisor. The sole candidate commit contains only the four allowed runtime files. No source commit followed sampling or semantic collection. Default `Engine(..., variant="public")` is preserved. Explicit `candidate` reaches the restored whole-step graph, residual MSL and eight-SIMD/TG256 attention; prefill attention remains native. The original VERDICT docstrings and Apple/MLX MIT license remain byte-identical.

**Memory → evidence → hypothesis → try → judge.** Read the compiled contract first, TASK, philosophy, architecture, recipe index, EXPERIENCE, profiling skill and all three declared recipes. Memory supplied calibration/custody cautions; the current archive and source were verified before reuse. `evidence/decision-protocol.md` records the full decision. The falsifiable hypothesis was that exact0781can complete a whole-request comparison over one immutable checkpoint backing while preserving full model quality and source-owned request execution. TG256 reduces SIMD key partitions from the reviewed native32 to8, trading reduction work against parallelism; this comparison includes the entire restored candidate closure and cannot isolate an attention-only causal effect.

The top attention evidence is historical synchronized complete-attention envelopes **1.149833..1.202958ms**, with QKV/norm/RoPE prefixes **0.633792..0.694250ms**. These nested envelopes are not additive recoverable request latency or GPU-busy share. No physical occupancy, bandwidth, register, shader dispatch-count or device-busy attribution is available. The task explicitly required exact reuse rather than a new profiler/local timing run.

**Historical evidence custody and limits.** Read and hash-verified the manager attention archive review, previous task RESULT, paired/execution/precheck artifacts and reuse proof, the native attention source review, the corrected shared-source collector/ownership/precheck/analysis, and the failed shared-view A/A outcome. `evidence/reused-evidence.json` binds22consulted artifact records and all four restored runtime blobs. `preservation-audit.json` confirms those records stayed unchanged. Prior failed controls, incomplete sets, complete source comparison and completed A/A were neither redrawn nor relabeled.

The archived810local rows remain162warmup/648measured with15/27lower B state medians. Direct inspection confirms every row's shape/dtype and finite checks, exactKV, and nonuniversally-exact hidden outputs. Paired and execution runtime hashes match0781. The primitive precheck's full Python wrapper hash does **not** match0781although its generated MSL body does; it is not exact-commit primitive precheck proof. Fresh model quality was collected here.

The exact source-bound execution record contains129decode rows, native prefill observations,168prefill residual observations and six fresh28-layer cache resets. Both archived capacity256/512graph files were hash-verified; each records28attention and28residual nodes with output paths to prediction. `evidence/reused-capability-summary.json` retains this bounded reuse. Graph/lifted execution proof is not a physical shader trace or one-GPU-kernel claim. Existing external tensor records stay in their prior archive/manifests; this task created no new tensor dump or large binary.

**Actual Metal KernelWiki use.** Observed repository revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**, matching the reviewed revision. Read SKILL.md, knowledge/README.md and optimization-workflow.md. Ran query `MSL attention SIMD reduction MLX compile measurement --limit 5`, then `get --follow-sources` for `msl-programming`, `msl-optimization`, `attention`, `mlx-execution`, `measurement`. Full command/output hashes, page/sourceIDs, versions, evidence classes and used/rejected mechanisms are in `skill-commands.json`, `skill-use.json` and `wiki-*.txt`.

Applicable source IDs include `mlx-custom-metal-impl-0312`, `mlx-custom-metal-guide-0312`, `mlx-rms-metal-0312`, `mlx-compile-fusion-0312`, `mlx-eval-api`, `mlx-synchronize-api`, and `apple-threadgroup-sizing`. They informed explicit layouts/address spaces, synchronization, BF16 rounding and completion boundaries. MLX0.32.3live docs do not add `force_fused` or newer compilation options to pinned0.31.2. M4 local primitives and M3/M5 counter/Neural Accelerator observations are not M2 performance or dispatch proof. No geometry sweep, additional implementation or API upgrade was adopted.

All three recipe decisions are concrete: `attention-decode-kernel-swap=NOT_APPLICABLE` for its literal short-B1CUDA capture prohibition; its criticality caution prevents converting local timings into E2E savings. `attention-tile-quantization-not-bandwidth=NOT_APPLICABLE` for its measured B200occupancy mechanism; it prevents an unsupported M2bandwidth/occupancy diagnosis. `sdpa-layout-dispatch=HELD` for source/layout/selection discipline: the actual B1Q16/KV8M1D128strided consumer and native prefill remain explicit. This is not a transfer of its CUDA speedup. No new generalizable mechanism was established, so no recipe was added.

**Pinned workload and apparatus.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16; Apple M2 applegpu_g14g,17179869184bytes unified memory, macOS15.7.3. MLX0.31.2, torch2.12.1, transformers4.57.6, qwen-asr0.0.6. Used the prescribed venv and checkpoint under `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/`, dispatch lease `CUDA_VISIBLE_DEVICES=0`, and `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Source ancestry records the worker as gpt-6-astra/xhigh, with the active thread Goal. No package, oracle, gate, corpus, environment setting or default selector changed.

Six real clips, zh3/en3, batch1, supplied language hints, empty context, greedy max256, EOS151643/151645, frozen official teacher trajectories and fresh request KV are unchanged. Original `contract.validate_corpus`, `bench.measure_case`, `bench.summarize`, `gate.score` own validation, timing and scoring. The metric includes audio decoding/features through encoder, prefill, fixed-trajectory decode and completion synchronization. It excludes model loading, immutable input validation and prescribed warmup. No feature, encoder-output, answer or request-KV cache was added.

Original collector SHA256 **b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3**; current collector **e6bbaeac748a32ff64eef5efee7286d87e5bba9e1a85cc6e74363b43916415c1**. `collector-diff.patch` changes only B's source revision, B's four-module import list with attention before mlx_model, task namespace and descriptive metadata. The complete plan, paired analysis, observer/cache/restoration, precheck handshake and dispatch+95minute deadline are unchanged. `collector-invariants.json` and `pre-sampling-freeze.json` retain the reviewed differences and pre-sampling hashes. Source A imports stock engine/model; B imports the four exact restored files. Only byte-identical protected reference/contract modules are aliased. Constructors, forwards and generation remain owned by those exact views; there is no hot-method patch or request adapter.

**Shared backing and prechecks.** Repeated all four120-element CPU-only observer tests. Same object and independent transposes of one backing were accepted; distinct equal arrays and distinct equal transposes were rejected. Original bits remained unchanged. The retained0.31.2CPU same-itemsize View implementation and ndarray exporter support this bounded observer; no general alias guarantee is claimed.

All **707actualBF16 parameter pairs** passed.704pairs share the exact MLX object; three convolution-transpose pairs share retained CPU uint16-view pointer/shape/strides and exact bits. Each view has4076104960logical parameter bytes. Both checkpoint shards materialized once. `mx.load` was restored, temporary loader dictionaries cleared, and all six observer-export owner sets released before requests. No direct BF16 export, casting, contiguous-copy or independent-load fallback occurred. After either constructor active memory was4698463496bytes, peak5009641276; after loader release/audit active4076133640. Full parameter records remain in ownership.json and parameter-audit.jsonl.

Both views completed all six full greedy inputs. I read all **12complete original/actual pairs** before timing; full raw/decoded text, tokens and EOS were identical to frozen b63d5d6/public originals. Source-view-precheck/review retain prompt/audio binding and named case-specific reasons. The collector froze its source/plan/proofs before sampling. Both views closed in finally. MLX still reported3365648522active bytes immediately before interpreter exit; the completed collector then exited and its process was confirmed absent before report closure. Quality jobs were launched after that exit, so the final backing-release boundary is collector process/Metal-context exit, not the earlier active-memory counter. `collector-release.json` records that distinction.

**Fixed set and time budget.** Dispatch2026-10-08T14:52:09Z; cutoff16:27:09Z; hard cap16:52:09Z. Preparation and full-pair review completed14:59:23.078Z,434.079seconds after dispatch, leaving5265.922seconds (87.765minutes) to cutoff versus4500required. First arm14:59:23.085Z, last15:26:54.845Z: **27.529341minutes**. Cleanup completed15:26:58.576Z; collector exited0. The25minutequality/report reserve was preserved.

One interpreter and continuous global lock completed exactly ten quartets: even ABBA, odd BAAB; rotate cases by qmod6; positions0/1forward and2/3reverse. Every arm warmed six canonical cases once, then measured six once: **40arms,240warmup and240measured rows**. Raw predictions, phase latencies, quality, source identities and order are retained in raw.jsonl and all40arm files. Every warmup and measured arm scored134/135. There was no trimming, normalization, redraw, optional stopping, pooled historical row or partial resumption.

**Descriptive full-request comparison.** A stock/public **3098.082122313ms**; B exact0781/candidate **2957.665253474ms**; geometric B/A **0.954676195370059**. This lower point estimate is not an accepted speedup. Each quartet uses mean(log two B primaries) minus mean(log two A primaries). Across n10,df9,t1.8331129326536335: mean **-0.046383058435802**, sampleSD **0.229223803688239**, SE **0.072486931358214**. Full mean±tSE log interval **[-0.179259789756920,0.086493672885317]**; ratio interval **[0.835888715860922,1.090344468961456]**. The one-sided95percentupper log bound is **0.086493672885317**, failing the descriptive less-than-zero criterion. All ten signs are preserved below, including the large quartet3deviation.

| Quartet | Order | Log B/A | B/A |
|---|---|---:|---:|
| 0 | ABBA | +0.073017513583 | 1.075749376975 |
| 1 | BAAB | -0.128908102455 | 0.879054744807 |
| 2 | ABBA | +0.002779167866 | 1.002783033333 |
| 3 | BAAB | -0.657167366503 | 0.518317460413 |
| 4 | ABBA | -0.012183621846 | 0.987890297966 |
| 5 | BAAB | -0.002617394020 | 0.997386028369 |
| 6 | ABBA | +0.194300306282 | 1.214460938449 |
| 7 | BAAB | +0.044934233689 | 1.045959068777 |
| 8 | ABBA | -0.003328181696 | 0.996677350561 |
| 9 | BAAB | +0.025342860742 | 1.025666721099 |

All20samples per label contribute to each case median. The descriptive upper guard is B/A<=1.03.

| Case | A median ms | B median ms | B/A | Guard |
|---|---:|---:|---:|---|
| qwen-zh | 1771.636500023 | 1789.747187519 | 1.010222575283 | PASS |
| funasr-zh | 1884.107208520 | 1936.667791568 | 1.027896811185 | PASS |
| wenet-aishell-zh | 1666.091936990 | 1795.589978981 | 1.077725627930 | FAIL |
| qwen-en | 5969.828312518 | 5814.477895969 | 0.973977406314 | PASS |
| whisper-jfk-en | 4159.430916538 | 4279.351500038 | 1.028831007392 | PASS |
| wenet-librispeech-en | 4424.131124979 | 4561.852645944 | 1.031129620048 | FAIL |

wenet-aishell-zh and wenet-librispeech-en fail the descriptive guard. Even if all descriptive criteria had passed, the prior corrected A/A calibrationFAIL would still prohibit admission. That A/A had aggregate B/A0.959463894461and three failed case bands; this source set does not repair it. All phase medians are in analysis.json. The CPU artifact audit independently reconstructed full ordering/counts, scores, primaries, n10statistics, case ratios and source/function bindings: **COLLECTION AUDIT PASS513**. This is evidence consistency, not independent supervisor qualification.

Host observations were taken before/after only. Load averages changed7.389/8.101/36.451to83.5/117.523/121.531; swap used11321.06MiBto13485.38MiB. Both endpoints report AC power and no recorded thermal warning. These endpoints cannot locate interference or establish the cause of arm variability. No sample was removed or adjusted and no system intervention occurred.

**Fresh quality and completion.** On the exact committed candidate, the registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed **GATE PASS**,134/135=99.259259percent, zh27/27,en107/108. The registered `--control` printed **CONTROL PASS**, deliberately corrupted0/135 rejected. Both exit0. The same134/135score in A and B measured/warmup arms includes the unchanged qwen-en prefill mismatch. The trusted gate owns numerical acceptance; no extra unpaired benchmark was run. Source guard PASS; CPU smoke PASS before restoration, after restoration/collector adaptation, and at finish.

The trusted absolute-path semantic comparator used frozen b63d5d6/public originals, exact candidate38f89b205ec5a3755459913eee21cd57066d4387, the fixed six-clip suite, original BF16 checkpoint and qwen3-asr-mlx runtime. Its own lock was not nested. I read all six complete raw/decoded pairs with tokens, prompt/audio binding and EOS, and recorded named reasons in semantic/review.json. The Chinese transaction-stagnation statement, Damo invitation and Guangzhou association phrase are unchanged. qwen-en preserves both negations and solo-music/writing contrast including the original disfluency; JFK preserves the ask-not reversal and both requests; LibriSpeech preserves both sentences and the cotton/fantasy distinction. No added claim, omission, refusal, unreadability or truncation occurred. Frozen originals are regression references, not factual audio gold. **SEMANTIC REVIEW ACCEPTED**,exit0, validates the bound review. The pre-existing tokenizer-regex warning remains recorded; tokenizer/settings were not modified and the trusted validator accepted the exact binding.

Independent supervisor source/quality verification and archival remain supervisor-owned. The source stays isolated and defaultOFF. A future gain claim requires a separately qualified prospective anchor and fresh independent confirmation; this task does not self-dispatch. No new runtime abstraction or duplicate policy owner was introduced. The exact source mirrors and evidence scripts are archival apparatus, not maintained runtime variants. Canonical `python -m orchestrate.campaign.worker_handoff --slug asr-m2-24h-attention-source-pair` supplies the worker boundary receipt in evidence/handoff.log; the final completion audit binds the report and receipts.

TASK-DONE asr-m2-24h-attention-source-pair

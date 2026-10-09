---
slug: asr-m2-24h-msl-kv-init-vec4
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: numerical and semantic quality unchanged; descriptive failed case guards qwen-en; apparatus unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 3052.468314109225
metric_after: 3025.5411381149875
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: asr-m2-24h-msl-kv-init-vec4
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact vec4 initialization passes168state and alignment proofs,360matched helper calls,707shared weights,40source arms and fresh quality; B/A0.991178556754,upper95log0.018535060617; apparatus unqualified and no gain admitted.
direction_evidence: RESULT.md,runs/asr-m2-24h-msl-kv-init-vec4/evidence/analysis.json,runs/asr-m2-24h-msl-kv-init-vec4/evidence/preparation-audit.json,runs/asr-m2-24h-msl-kv-init-vec4/evidence/collection-audit.json,runs/asr-m2-24h-msl-kv-init-vec4/evidence/semantic-check.log
direction_reopen_trigger: A separately registered task must establish qualified measurement and independent paired confirmation; preserve this fixed draw and all old failed controls without redraw or relabeling.
summary: Correct reachable vec4 candidate completes the fixed local and full-source exploration; mandatory STOP archive_only defaultOFF.
---

Completed the bounded task as **STOP / archive_only / defaultOFF**, on **1716c9c57c1682baea5a02d8623b682f0a59aaa7**, from stock **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. The implementation is correct for the tested target. The performance apparatus remains unqualified, so this task admits no gain. Independent supervisor verification and archival remain separate. Source promotion, delivery qualification and scientific saturation are not claimed.

Only engine.py, mlx_model.py and msl_kv_init.py were committed, once, before candidate execution. The first two match scalar predecessor93d912e98c5b590623398c47f2eabbf56c460557 byte-for-byte. No source change followed binding. Public remains the default. RESULT.md and runs/** are uncommitted. Evidence references below are relative to runs/asr-m2-24h-msl-kv-init-vec4/.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the contract before TASK, philosophy/architecture, declared recipes, campaign objective/current plan, scalar/growth/initial-consumer/source-pair results and fixed artifacts, and failed shared-view A/A. Prior memory supplied protocol/handoff reminders; current source and artifacts supplied facts. The scalar source was correct but lower in only7/18historical native/scalar states; larger-S cases were slower. Original native complete-consumer medians0.785667..3.848625ms include host/evaluation/wait and are not additive request headroom. No causal hardware limiter was established. Pinned MLX Full uses scalar copy and pad_gpu fills then copies. Actual K/V have distinct strides. The proposal proves eight-byte grouping legality. The sole hypothesis was that four adjacent bit copies per thread can reduce repeated indexing/thread count while preserving all state; performance remained an empirical question. The prescribed new scalar/vector helper and complete stock/vector comparisons were completed without using old samples. Quality is judged independently; unqualified apparatus mandates STOP. evidence/decision-protocol.md, prior-inspection.json and source-preservation.json retain the boundaries.

**Skill and recipes.** Used the installed metal-kernelwiki SKILL.md, README and optimization-workflow. Observed knowledge revision3187b040f81d98873446cd7e9a8e1ea919eb802a. Executed query `MSL 地址空间 packed vector --limit 5`, then `get --follow-sources` for msl-programming,msl-optimization,mlx-custom-rms,metal-memory-threadgroups and measurement. Exact commands, full output, registered source IDs, versions and applicability are in skill-use.json and wiki-*.log. Documented apple-msl-spec and mlx-custom-metal-guide-0312 guide same-address-space alignment and full-output contracts; source-reported mlx-custom-metal-impl-0312, mlx-msl-unary-v0312 and mlx-msl-utils-v0312 guide explicit strides and per-thread grouping. apple-threadgroup-sizing and eval/synchronize documentation inform bounds and completion. Installed M2/MLX0.31.2 execution governs this trial. M4/M5 timings, MSL4.1-only features, MLX0.32.3-only API options, CUDA bandwidth, vector machine instructions and occupancy were not transferred. No knowledge/package/toolchain update occurred.

`kv-write-fusion-combined-buffer=NOT_APPLICABLE`: separate projected K/V lack adjacent combined-buffer and changed read-layout preconditions; separate original-layout outputs were retained. `native-fragment-reachability-gates-fuse=HELD` applies narrowly to proving actual metric-path calls and both-output consumption, not its CUDA timing or off-path ceiling. This bounded result does not justify a new recipe.

**Target and exact source.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16; Apple M2/applegpu_g14g,17179869184bytes unified memory,macOS15.7.3. Packages {'mlx': '0.31.2', 'torch': '2.12.1', 'transformers': '4.57.6', 'qwen-asr': '0.0.6'}. Used the prescribed enginetailor/tmp/qwen3-asr-20261007/venv and weights/Qwen3-ASR-1.7B, dispatch CUDA_VISIBLE_DEVICES=0. Worker-runtime.json records the actual Astra/xhigh process and active Goal. Device/model work used orchestrate.lock_run with /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock; semantic collection owns its lock without nesting. Six real zh3/en3 inputs retain language hints, empty context, greedy/max256, EOS151643/151645, fresh KV and frozen official trajectories.

The host None/offset0 predicate, BF16[1,8,S,128], six lengths73,74,90,132,161,214, capacity256 outputs, offsetS publication and every native fallback/append/growth remain exact93d bytes. The sole source transformation groups four adjacent D values per thread, fixed TG256/grid65536, using unique name asr_kv_init_vec4_256. Each group is within one128wide row; head=i/8192,row=(i/32)%256,dim=(i%32)*4. Actual int64 strides index both inputs; same-device-space ushort4 loads preserve four BF16 bit patterns, and row>=S writes four positive-zero patterns. Both separate complete outputs are written. ensure_row_contiguous=False is preserved; no runtime V packing, precision conversion, async, graph, attention, projection or growth mechanism was added. One cached kernel object per helper retains no request arrays. Source vector types and fewer threads do not prove vector instructions, occupancy or a speedup.

The scalar control is unchanged Git blob SHA2563fc2dcb9201a45a04e2a1febab1805bac413c9fd097c311349267d1644153f67 in evidence/scalar-control/, imported in its own module namespace without a third Engine/checkpoint. compile-receipt.json records distinct scalar/vector source and kernel identities, one factory miss per helper, fixed geometry and evaluated outputs. generated-kernel.metal is the actual candidate verbose compilation with device BF16 inputs, constant shape/stride metadata and device outputs. scalar-generated-kernel-archived.metal is explicitly the unchanged predecessor-generated source, not a new verbose invocation. Source diff and exact identities are retained. No extra helper pilot was used.

**Captured state and new helper comparison.** All168external URI/hash/size/source/producer bindings and original full-state proofs were checked;346900512bytes remain external under enginetailor/tmp/asr-m2-24h-kv-init-consumer/. tensor-manifest.json and fixture-custody.json retain reproduction/custody. V is restored outside timing through token-major backing plus transpose, preserving bits and actual strides: K[S*1024,S*128,128,1], V[S*1024,128,1024,1]. Original capture pointers and new fixture pointers remain distinct observations. All original/restored inputs and outputs have8byte-aligned bases, unit inner stride, width128 and head/row byte offsets divisible by8; offsets, accessible spans and backing aliases were checked.

All168complete cache initializer calls match captured full/live bits, every positive-zero tail, full layout, live/full alias, offsetS/capacity256 and unchanged inputs. Deterministic first-projected-row native continuation matches all four full/live states and offsetS+1. This state proof is separate from real greedy quality. local-proof-*.json retain bit hashes equal to original external tensor sections; thus complete evaluated output contents remain reproducible without duplicating binaries.

For each canonical case and layer0,13,27, the frozen local plan runs exactly SVSV warmups followed by SVVS,VSSV,SVVS,VSSV: **72warmup+288measured=360calls**. One identical wrapper calls the helper, creates both firstSrow views, evaluates both full arrays and both actual views, and synchronizes the same stream. This boundary excludes the cache predicate and offset publication and is explicitly a helper comparison. Setup/readiness, exports, proof and disposal are outside. Every call retains order,duration,source,full/live bit and alias proof, alignment and input immutability. This is not the old native complete-consumer metric; no old rows were pooled. V is lower in 16/18states. These intervals include host/evaluation/wait, not pure GPU cost or additive request savings.

| Case | Layer | S median ms | V median ms | V/S |
|---|---:|---:|---:|---:|
| qwen-zh | 0 | 0.2234590 | 0.2415000 | 1.080735168 |
| qwen-zh | 13 | 0.2554790 | 0.2349795 | 0.919760528 |
| qwen-zh | 27 | 0.2584165 | 0.2385415 | 0.923089276 |
| funasr-zh | 0 | 0.2666455 | 0.2587710 | 0.970468281 |
| funasr-zh | 13 | 0.2587505 | 0.2660420 | 1.028179656 |
| funasr-zh | 27 | 0.2621670 | 0.2436875 | 0.929512486 |
| wenet-aishell-zh | 0 | 0.2684795 | 0.2524170 | 0.940172341 |
| wenet-aishell-zh | 13 | 0.2490830 | 0.2448125 | 0.982855113 |
| wenet-aishell-zh | 27 | 0.2588965 | 0.2453540 | 0.947691452 |
| qwen-en | 0 | 0.2932295 | 0.2574375 | 0.877938611 |
| qwen-en | 13 | 0.3624165 | 0.2955625 | 0.815532681 |
| qwen-en | 27 | 0.2885830 | 0.2573330 | 0.891712263 |
| whisper-jfk-en | 0 | 0.2781460 | 0.2528125 | 0.908920135 |
| whisper-jfk-en | 13 | 0.2834585 | 0.2573960 | 0.908055324 |
| whisper-jfk-en | 27 | 0.2876670 | 0.2683125 | 0.932719081 |
| wenet-librispeech-en | 0 | 0.2830415 | 0.2744375 | 0.969601631 |
| wenet-librispeech-en | 13 | 0.2740005 | 0.2585420 | 0.943582220 |
| wenet-librispeech-en | 27 | 0.2806455 | 0.2609590 | 0.929852786 |

**Shared source views and preparation.** A is exact stock/public; B is exact committed vec4/candidate. Corrected collector b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3 is preserved in collector-original.py. collector-diff.patch and collector-preservation.json prove original plan,analyze,construct_shared and identity/host/memory helper ASTs unchanged. Only source namespaces/module closure, required preparation and prospective budget metadata changed. Original constructors, protected aliases, validate_corpus,measure_case,summarize and score remain authoritative; no timed hot method was replaced.

All four BF16 storage controls pass. Both checkpoint shards materialize exactly once; mx.load and loader dictionaries are restored/released before requests. All707name/shape/dtype pairs retain strong shared-storage/exact-bit proof:704identical MLX objects and3convolution transpose pairs with retained uint16-view/export pointer/stride/bit equality. No direct BF16 export,numeric cast or copied-storage ownership proof. Each view has4076104960logical weight bytes; after either constructor active4698463496,peak5009641276. After local fixtures/scalar outputs/proof/export owners release,active returns exactly4076133640 and cache0. Code/kernel caches are separate from payloads. No unexplained local active-byte increase remains.

Outside full timing,24fixed/greedy source-view requests prove all28initialization layers per case. Vec4 initialize executes168times in each six-case fixed/greedy pass; both full/live dependencies and valid actual input/output alignment are observed. All later cache updates use unchanged native continuation. All12complete greedy raw/decoded text,token,EOS,input/source pairs were read and match frozen originals, with substantive named review. qwen-en retains official45teacher tokens versus46frozen greedy tokens. Tracing and snapshots are released before timing. Evidence: reachability.jsonl, source-view-precheck.json, source-view-review.json, preparation-audit.json and local-release.json.

**Prospective fit and full request set.** Dispatch2026-10-09T00:08:44Z; fixed collection cutoff01:43:44Z; worker cap02:08:44Z. Preparation completed2026-10-09T00:16:01.615707+00:00,dispatch+437.617s,within25minutes. Required12greedy prechecks took25.264032s excluding review wait. Planning allowance max(3926.6531,1.5*precheck_wall*40)=3926.6531s <= remaining5262.384s,with>=4200s remaining. No pilot/retry or deadline extension. Source,collector,plan,ownership,precheck,fixture and local hashes were frozen before arm1; final audit verifies them unchanged. The freeze's scalar basename msl_kv_init.py resolves to scalar-control/msl_kv_init.py; the auditor uses that exact source path/hash.

One interpreter under one continuous global lock completed40arms from2026-10-09T00:16:01.655772+00:00 to2026-10-09T00:43:31.757385+00:00 in27.501694minutes. Ten alternating ABBA/BAAB quartets preserve qmod6rotation,forward positions0/1 and reverse2/3. Each arm warms all six once and measures all six once: **240warmup+240measured full requests**. bench.measure_case includes original audio/features,encoder,prefill,fixed official decode and completion with fresh request KV. Every prediction,phase time,score,source/selection/order is retained in raw.jsonl and arm files. No trim,normalization,redraw,resume,optional stopping,count change or old-row reuse. Both views closed and the collector exited0 before fresh quality; final active26bytes/cache0 is recorded, not hidden.

**Descriptive full-source result.** Equal-language geometric primary **A3052.468314109ms -> B3025.541138115ms**. B/A **0.991178556753637**. Across original n10/df9,t1.8331129326536335, quartet mean(log twoB)-mean(log twoA): mean-0.008860582523453,sampleSD0.047259843486554,SE0.014944874728058; mean±tSE=[-0.0362562256643455, 0.018535060617439165]; ratio interval=[0.9643931595454516, 1.0187079010714624]. Upper one-sided95percent log bound0.018535060617439. Criteria: {'one_sided_95_percent_upper_log_bound_lt_zero': False, 'every_case_median_ratio_le_1_03': False, 'every_measured_arm_numerical_pass': True, 'every_warmup_arm_numerical_pass': True}. These remain descriptive under unqualified apparatus; no positive-effect-size floor or gain admission. All signs and case medians follow.

| Quartet | Order | Log B/A | B/A | Sign |
|---|---|---:|---:|---|
| 0 | ABBA | +0.084959379915 | 1.088672844 | B higher |
| 1 | BAAB | +0.014411240217 | 1.014515583 | B higher |
| 2 | ABBA | -0.016130313372 | 0.983999083 | B lower |
| 3 | BAAB | -0.007144212149 | 0.992881247 | B lower |
| 4 | ABBA | -0.029907655942 | 0.970535153 | B lower |
| 5 | BAAB | -0.035028467364 | 0.965577928 | B lower |
| 6 | ABBA | +0.000026681183 | 1.000026682 | B higher |
| 7 | BAAB | -0.092344098891 | 0.911791349 | B lower |
| 8 | ABBA | -0.038887335833 | 0.961859070 | B lower |
| 9 | BAAB | +0.031438957001 | 1.031938381 | B higher |

Each case uses all20samples per label. Phase medians remain in analysis.json; they are not additive savings.

| Case | A median ms | B median ms | B/A | <=1.03 |
|---|---:|---:|---:|---|
| qwen-zh | 1911.664667 | 1871.936458 | 0.979218003 | PASS |
| funasr-zh | 1999.750251 | 1999.537479 | 0.999893601 | PASS |
| wenet-aishell-zh | 1799.736375 | 1847.101688 | 1.026317918 | PASS |
| qwen-en | 5869.336917 | 6172.313521 | 1.051620244 | FAIL |
| whisper-jfk-en | 4382.383646 | 4218.383542 | 0.962577420 | PASS |
| wenet-librispeech-en | 4611.087729 | 4739.776167 | 1.027908477 | PASS |

CPU COLLECTION AUDIT PASS independently reconstructs all480rows,orders,primaries,n10statistics and case ratios. PREDICTION AUDIT PASS recomputes all80arm-phase scores and12fixed preparation outputs; every phase preserves134/135with the original qwen-en step0mismatch. These validate evidence integrity, not apparatus qualification or supervisor acceptance. Host endpoint observations in provenance/terminal are retained; load/swap/thermal endpoints do not establish the cause of individual timings, and no system intervention or sample normalization occurred.

**Fresh exact-candidate quality.** After confirmed collector exit, registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed **GATE PASS**,134/135 (99.259259259 percent), zh27/27, en107/108. Stock/candidate paired quality remains134/135 ->134/135. Separate registered `--control` printed **CONTROL PASS**, rejecting0/135corrupted agreement. Quality-processes.json retains exact argv,PID,timestamps and exit0receipts. Canonical semantic_compare with qwen3-asr-mlx and frozen campaign originals collected this exact commit under its own lock. All six full raw/decoded text,token and EOS pairs were read by Codex /root; check-review printed **SEMANTIC REVIEW ACCEPTED**. Full pairs, input/corpus/source/weight binding and substantive review are under semantic/.

Semantic judgments: qwen-zh preserves 几乎 and the transaction-stagnation statement;FunASR preserves the complete DAMO invitation;AISHELL preserves the original association-analysis fragment;qwen-en preserves hesitations,negation,limited early popularity and solo-music/writing contrast including original but and;JFK preserves ask not and both reciprocal clauses;LibriSpeech preserves both sentences and cotton versus fantasy/hopes/dreams. No introduced claim,omission,contradiction,refusal,unreadability or damaging truncation. Unchanged original ASR imperfections remain regression-baseline behavior. The agent judgment does not replace the numerical gate.

Initial,post-edit and final CPU smoke pass; source guard passes with judges/oracle untouched. No new runtime/source commit, package, system setting or unapproved mechanism followed binding. The only new runtime surface is this bounded archived candidate. Completion-audit.json binds required artifacts, protocol counts, source boundary and fresh quality. Canonical worker_handoff supplies HANDOFF READY in evidence/worker-handoff.log before the visible completion marker. The supervisor owns independent verification and archival. A future performance admission requires separately registered apparatus qualification and independent paired confirmation; this worker does not self-dispatch.

TASK-DONE asr-m2-24h-msl-kv-init-vec4

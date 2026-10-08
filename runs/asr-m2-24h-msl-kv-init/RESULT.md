---
slug: asr-m2-24h-msl-kv-init
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: numerical and semantic quality unchanged; descriptive qwen-zh B/A1.055259 exceeds1.03; apparatus unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 2795.943058962184
metric_after: 2807.656368250289
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: asr-m2-24h-msl-kv-init
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Actual stride-aware dual-output MSL initialization preserves all168states and fresh quality; complete40arm B/A1.004189 and upper95log0.024261 fail descriptive stability and qwen-zh1.055259 exceeds1.03; no gain admitted.
direction_evidence: RESULT.md,runs/asr-m2-24h-msl-kv-init/evidence/analysis.json,runs/asr-m2-24h-msl-kv-init/evidence/preparation-audit.json,runs/asr-m2-24h-msl-kv-init/evidence/collection-audit.json,runs/asr-m2-24h-msl-kv-init/evidence/semantic-check.log
direction_reopen_trigger: A separately registered task with concrete apparatus qualification and fresh independent paired confirmation; preserve this complete draw and old failed controls without redraw or relabeling.
summary: Correct and reachable fixedTG256 initialization completes168state proofs,360local calls,707shared weights,40source arms and fresh quality; mandatory STOP archive_only defaultOFF.
---

Completed this bounded task as **STOP / archive_only / defaultOFF**, on candidate **93d912e98c5b590623398c47f2eabbf56c460557**, from immutable stock **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. The implementation is correct for the tested target. The complete comparison does not show a stable gain; the performance apparatus remains unqualified. Independent verification and archival remain supervisor-owned. No source promotion, target qualification or scientific saturation is claimed.

Only engine.py, mlx_model.py and the new msl_kv_init.py were committed, once, before candidate execution. No refinement or source commit followed. Engine still defaults to public. RESULT.md and runs/** remain uncommitted. Unless specified otherwise, evidence paths below are relative to runs/asr-m2-24h-msl-kv-init/.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the compiled contract and TASK, philosophy/architecture, campaign objective/plan and current initialization review, prior initialization/growth/source-pair results and collectors, failed shared-view A/A, declared recipes and pinned backend sources. Memory supplied fixed-protocol and complete-handoff reminders; current source and evidence governed decisions. The original18state native medians0.785667..3.848625ms include host/evaluation/wait and do not establish additive request headroom. All168initial states have noncontiguous V. Pinned Full selects scalar copy; native pad fills then copies. This motivated one synchronous dual-output bit-copy/zero kernel for the observed initial branch. The one trial retained the complete local/full protocols and fresh quality. Descriptive stability fails, and unqualified apparatus independently forbids admission. evidence/decision-protocol.md and source-assessment.json retain these boundaries. The old144native calls and all old failed/incomplete draws remain unchanged.

**Actual skill and recipe use.** Used metal-kernelwiki SKILL.md, knowledge README and optimization-workflow at observed revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**. Ran `python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query 'MSL noncontiguous strides dual output BF16' --limit 6`, then `get <page> --follow-sources` for msl-programming,msl-optimization,mlx-custom-rms,metal-memory-threadgroups and measurement. Exact commands/full outputs, page/source IDs and version/evidence metadata are in evidence/wiki/. Source-reported mlx-custom-metal-impl-0312 and documented mlx-custom-metal-guide-0312 informed generated shape/stride metadata, contiguity and dual-output contracts. Documented apple-threadgroup-sizing, mlx-eval-api and mlx-synchronize-api informed fixed bounds and completion. Installed M2/MLX0.31.2 execution is the local authority. M4/M5 timings, unpublished artifact_refs, MSL4.1-only features, MLX0.32.3-only APIs, vector instructions, occupancy and CUDA bandwidth were not transferred. No package/toolchain/knowledge update occurred.

`kv-write-fusion-combined-buffer=NOT_APPLICABLE`: separate projected K/V lack adjacent combined-buffer and changed read-layout preconditions, so outputs remain separate with original layout. `native-fragment-reachability-gates-fuse=HELD` applies narrowly to proving actual metric-path execution and both-output dependencies; it transfers no CUDA timing or off-path performance conclusion. This bounded correct copy and mixed timing warrant no new recipe or maintained runtime alternative on main.

**Target and implementation.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16; Apple M2/applegpu_g14g,17179869184bytes unified memory, macOS15.7.3. Packages: {'mlx': '0.31.2', 'torch': '2.12.1', 'transformers': '4.57.6', 'qwen-asr': '0.0.6'}. Used the prescribed qwen3-asr-20261007 venv and existing weights/Qwen3-ASR-1.7B, dispatch CUDA_VISIBLE_DEVICES=0. Every device/model command used orchestrate.lock_run with /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock. Canonical semantic collection owned its lock without nesting. The six real zh3/en3 clips retain language hint, empty context, greedy/max256, EOS151643/151645, fresh request KV and frozen official trajectories.

Explicit candidate selection enables only None K/V owners,offset0,BF16[1,8,S,128],S in73,74,90,132,161,214. One cached kernel object uses grid(262144,1,1),TG(256,1,1),one output index per thread,writing both separate contiguous BF16[1,8,256,128] outputs. For i<262144,head0..7,row0..255,dim0..127; row<S reads each input using its actual int64 strides, and other rows write positive-zero ushort bits. Same-address-space const-device/device ushort loads/stores preserve BF16 bits with no numeric conversion. offsetS and the actual firstSrow views are returned. Inputs remain strided with ensure_row_contiguous=False. Independent output threads require no new barrier.

Unsupported initialization,ordinary append and all growth retain the original native body. evidence/source-preservation.json proves its AST after the one conditional, plus unchanged preparation,generation,teacher forcing,scalar completion,new_caches and sinusoidal helper. No graph,attention,QK,projection,constant,growth,precision,capacity,mask,layout or async change was added. The kernel adds no persistent weight/table/request arrays, only a cached code/kernel object. Its VERDICT docstrings state archive-only/defaultOFF. evidence/generated-kernel.metal shows actual const-device BF16 inputs, constant int shape and int64 stride arguments, and both device outputs; compile-receipt.json retains source/module hashes,geometry,templates and one kernel-factory miss. This is actual compiled/evaluated MSL, not proof of a physical dispatch count or traffic saving.

**Captured-state proof and local comparison.** Before use, all168external URI/hash/size/source/producer bindings and the original capture-proof were validated against the manager's immutable review. Total external payload346900512bytes remains under enginetailor/tmp/asr-m2-24h-kv-init-consumer/. evidence/fixture-custody.json and tensor-manifest.json preserve provenance/reproduction. Captures were neither regenerated nor repaired. Safetensors represent logical values. Outside local timing only, V was restored through a token-major contiguous backing and head/token transpose. All168fixtures prove unchanged bits and exact input shapes,strides,storage offset,accessible span and backing/view pointer equality: K[S*1024,S*128,128,1],V[S*1024,128,1024,1]. This fixture construction never enters candidate forward or timed wrapper.

Every candidate complete K/V and actual live output matches captured original bits. All168offset/capacity,contiguous full layout,positive-zero tail,live/full alias at relative offset0 and input immutability checks pass. The unchanged A native method then appends the first actual captured projected row to both initialized states; all four full/live outputs and offsetS+1 match. This is explicitly a deterministic state-continuation check, separate from actual next-token quality. evidence/local-proof-*.json retain full proofs/layouts/hashes. Both evaluated outputs' complete bit content is retained by exact equality to the external original full tensors; evaluated-output-content.json maps these values without relabeling the original capture producer or duplicating binaries.

The18predetermined states use canonical case order and layers0,13,27. Each fresh cache starts with None owners/offset0 and identical ready real-layout inputs. Exactly ABAB warmups then ABBA,BAAB,ABBA,BAAB gives **72warmup+288measured=360calls**. Timing immediately precedes update_and_fetch and ends after both full/live outputs are evaluated and the default stream completes. Metadata,wrapper,allocation and kernel work stay inside; fixture setup/readiness,exports,proof and disposal stay outside. Every sample/order and proof is in local-raw.jsonl. CPU audit independently matches output hashes to all external tensor sections and reconstructs all local rows/medians.

| Case | Layer | A median ms | B median ms | B/A |
|---|---:|---:|---:|---:|
| qwen-zh | 0 | 0.2670000 | 0.2486665 | 0.9313352 |
| qwen-zh | 13 | 0.2775000 | 0.2528960 | 0.9113369 |
| qwen-zh | 27 | 0.2775210 | 0.2584170 | 0.9311620 |
| funasr-zh | 0 | 0.2599165 | 0.2624375 | 1.0096993 |
| funasr-zh | 13 | 0.2712915 | 0.2613330 | 0.9632923 |
| funasr-zh | 27 | 0.2712290 | 0.2489375 | 0.9178130 |
| wenet-aishell-zh | 0 | 0.2550205 | 0.2479795 | 0.9723905 |
| wenet-aishell-zh | 13 | 0.2866040 | 0.2655830 | 0.9266549 |
| wenet-aishell-zh | 27 | 0.2745005 | 0.2847295 | 1.0372640 |
| qwen-en | 0 | 0.3165420 | 0.3578960 | 1.1306430 |
| qwen-en | 13 | 0.2956670 | 0.3903125 | 1.3201084 |
| qwen-en | 27 | 0.3023125 | 0.3772915 | 1.2480182 |
| whisper-jfk-en | 0 | 0.2931875 | 0.3030205 | 1.0335383 |
| whisper-jfk-en | 13 | 0.3877505 | 0.4797915 | 1.2373717 |
| whisper-jfk-en | 27 | 0.6766870 | 0.7148120 | 1.0563407 |
| wenet-librispeech-en | 0 | 1.0460830 | 1.1000625 | 1.0516015 |
| wenet-librispeech-en | 13 | 1.0864375 | 1.1002710 | 1.0127329 |
| wenet-librispeech-en | 27 | 1.0837500 | 1.2645625 | 1.1668397 |

B is lower in **7/18states**. These are complete host/evaluation/wait intervals, not pure GPU cost or additive E2E savings. Local signs did not determine whether to run or stop the full draw. Original native-only timings remain a different historical context.

**Source ownership and model reachability.** A loads exact b63/public and B exact93d912e/candidate in separate asr_kv_init_a/b namespaces, with original Engine constructors. Only byte-identical protected reference/contract modules are aliased. Corrected collector b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3 was reused with the growth task's preparation pattern. collector-original.py,collector-diff.patch and preservation-audit.json preserve hashes/diffs and AST identity of plan,analyze,construct_shared and original identity/host helpers. Trusted validate_corpus,measure_case,summarize and score remain unchanged; no hot method is replaced in timing.

All four BF16 storage positive/negative controls pass. Both checkpoint shards materialize once; mx.load and temporary loader dictionaries are restored/released before requests. All707names/shapes/dtypes match with strong same-storage/exact-bit proof:704identical array objects and3convolution transpose pairs with retained uint16-view/export pointer/stride/bit equality. Original A objects are preserved. No direct BF16 export,numeric cast or copied-storage ownership proof is used. Each view has4076104960logical weight bytes; active bytes after either constructor4698463496,after loader release4076133640,peak5009641276. After all fixture/proof/export owners release,active returns exactly4076133640 and cache0. No unexplained retained local active bytes remain. Observational trace/snapshot owners are scoped and released before full timing. After both model views close,active26bytes/cache0 remain; this residual is reported and is not a retained weight/request payload.

Outside timing,all24fixed/greedy source-view requests prove28initializations per case. Candidate initialize executes168times per six-case pass,with both outputs evaluated and consumed; all later cache calls use native continuation. reachability.jsonl retains actual call lines,source hashes,layers,offsets,full/live output metadata/hashes and removed trace state. All12complete greedy text/token/EOS/audio/prompt/source pairs were read and match frozen originals; source-view-precheck.json and source-view-review.json retain that judgment. Official qwen-en45teacher tokens remain distinct from frozen46greedy tokens. No observation hook remains in timed requests.

**Prospective budget and complete full comparison.** Dispatch2026-10-08T23:04:35Z. Preparation completed at2026-10-08T23:15:10.224320+00:00,dispatch+635.224s,within25minutes. The required12greedy prechecks took40.038318s,excluding review wait. max(3926.6531,1.5*precheck_wall*40)=3926.6531s <= remaining5064.776s,with at least4200s remaining. No pilot or retry was used. Source,collector,plan,ownership,precheck,fixture and local proof/summary hashes were frozen before arm1; postcollection checks confirm them unchanged.

The single locked interpreter completed40arms from2026-10-08T23:15:10.258309+00:00 to2026-10-08T23:40:45.181938+00:00,**25.582060minutes**,then closed both views and exited0. Fixed dispatch+95minute cutoff2026-10-09T00:39:35Z and120minute cap01:04:35Z were preserved. Ten alternating ABBA/BAAB quartets use qmod6case rotation,forward positions0/1 and reverse2/3. Each arm warms six cases once and measures six once:240warmup+240measured full requests,including original audio/features,encoder,prefill,fixed official decode,required completion and fresh KV. All predictions,phase times,scores and source/order/selection identities remain in raw.jsonl and arm-*.json. No trimming,normalization,redraw,resume,optional stopping,old-row reuse or count change occurred.

**Descriptive whole-request result.** Equal-language geometric primaries are **A2795.943058962ms -> B2807.656368250ms**,B/A **1.004189394791342** (0.418939percent higher point estimate). Original n10/df9/t1.8331129326536335 gives mean logB/A0.004180643709627,sampleSD0.034639809011221,SE0.010954069418868. Mean±tSE is[-0.015899402607285874, 0.02426069002654016];exp interval[0.9842263256775516, 1.0245573749688233]. This is the two-sided90percent interval; its upper endpoint is also the required one-sided95percent bound. Upper log0.024260690026540 is positive. Four quartets favor B,six favor A. Descriptive stability fails and qwen-zh exceeds1.03. No minimum positive effect-size floor was imposed; unqualified apparatus independently forbids gain admission.

| Quartet | Order | Log B/A | B/A | Sign |
|---|---|---:|---:|---|
| 0 | ABBA | -0.060949342583 | 0.940870901 | B lower |
| 1 | BAAB | -0.041154744452 | 0.959680613 | B lower |
| 2 | ABBA | +0.021995291838 | 1.022238972 | B higher |
| 3 | BAAB | +0.045345060363 | 1.046388865 | B higher |
| 4 | ABBA | +0.017177636482 | 1.017326020 | B higher |
| 5 | BAAB | +0.021865228891 | 1.022106025 | B higher |
| 6 | ABBA | +0.036497938171 | 1.037172166 | B higher |
| 7 | BAAB | +0.025009761689 | 1.025325129 | B higher |
| 8 | ABBA | -0.013893573547 | 0.986202497 | B lower |
| 9 | BAAB | -0.010086819756 | 0.989963882 | B lower |

Each case uses all20measurements per label. Phase medians remain in analysis.json and are not additive request savings.

| Case | A median ms | B median ms | B/A | <=1.03 |
|---|---:|---:|---:|---|
| qwen-zh | 1600.602188 | 1689.049250 | 1.055258617 | FAIL |
| funasr-zh | 1888.834854 | 1883.318896 | 0.997079703 | PASS |
| wenet-aishell-zh | 1684.995979 | 1462.042187 | 0.867682894 | PASS |
| qwen-en | 5634.700958 | 5641.094438 | 1.001134662 | PASS |
| whisper-jfk-en | 3954.977063 | 4006.458083 | 1.013016768 | PASS |
| wenet-librispeech-en | 4355.110145 | 4254.055875 | 0.976796392 | PASS |

COLLECTION AUDIT PASS reconstructs exact plan/order,all480raw rows,primaries,n10statistics and case ratios. PREDICTION AUDIT PASS independently recomputes all80warmup/measured scores and12fixed preparation predictions; all arm phases preserve134/135with the original qwen-en prefill mismatch. These are worker evidence-integrity audits, not supervisor verification or apparatus qualification. Host endpoints show loadavg5.749/6.530/9.930 ->22.400/23.814/29.013 and swap11247.50 ->12398.00MiB. They do not establish a noise cause,physical GPU busy time or removable host work. No sample was excluded or normalized.

**Fresh quality and semantic judgment.** After confirmed collector exit,`python -m enginetailor.models.qwen3_asr.gate --variant=candidate` prints **GATE PASS**,134/135=99.259259percent,zh27/27,en107/108;stock-to-candidate quality remains134/135 ->134/135. Separate registered `--control` prints **CONTROL PASS**,rejecting0/135agreement. Both hold the global lock. Canonical semantic collection uses the exact candidate and this campaign's frozen b63/public originals under its own lock. Exact argv,PID,times and exit0receipts are in evidence/quality-processes.json;gate/control/semantic logs retain source/corpus/model binding. Canonical check-review prints **SEMANTIC REVIEW ACCEPTED**;its exact command/log/exit are retained.

Reviewer **Codex /root worker asr-m2-24h-msl-kv-init** read all six fresh complete raw/decoded pairs,token lists and finish records. Qwen-zh retains 几乎 and the transaction-stagnation statement;FunASR retains the DAMO invitation;AISHELL retains its original association-analysis fragment;Qwen-en preserves hesitations,limited early popularity,weaker solo reception versus successful writing and the original awkward but and;JFK preserves ask not and both reciprocal clauses;LibriSpeech preserves both sentences,negation and cotton versus fantasy/hopes/dreams. No introduced claim,omission,contradiction,refusal,unreadability or damaging truncation was found. Unchanged original ASR imperfections remain baseline behavior. semantic/ retains full pairs,review and exact-commit receipt;this judgment cannot replace the independent numerical gate.

Initial,post-edit and final smoke pass. Source guard prints PASS with judges/oracle untouched. Runtime source remains exactly the one committed candidate;no new package,system setting or source ref was altered after binding. The new runtime surface is confined to the task's archived candidate;no duplicate configuration authority or speculative path was added. The correct stride-aware initialization plus mixed local/full timings do not justify a new recipe. A future performance-admission decision needs separately registered apparatus qualification and independent paired confirmation;this worker does not self-dispatch it.

The worker completion audit binds all required evidence and the exact report. Canonical `python -m orchestrate.campaign.worker_handoff --slug asr-m2-24h-msl-kv-init` must produce HANDOFF READY before the visible final marker;its receipt is retained in evidence/worker-handoff.log. Independent supervisor verification/archive is the next lifecycle owner.

TASK-DONE asr-m2-24h-msl-kv-init

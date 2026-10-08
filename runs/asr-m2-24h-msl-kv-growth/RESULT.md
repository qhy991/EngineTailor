---
slug: asr-m2-24h-msl-kv-growth
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: numerical and semantic quality unchanged; descriptive wenet-aishell-zh B/A 1.033049 exceeds1.03; apparatus unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 2951.6066646446498
metric_after: 2847.8062076880956
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: asr-m2-24h-msl-kv-growth
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One actual dual-output MSL candidate is correct and reachable with28captured proofs,560local calls and40complete source arms; upper95log0.007956450 is positive and AISHELL1.033049 exceeds1.03; apparatus remains unqualified and no gain is admitted.
direction_evidence: RESULT.md,runs/asr-m2-24h-msl-kv-growth/evidence/analysis.json,runs/asr-m2-24h-msl-kv-growth/evidence/preparation-audit.json,runs/asr-m2-24h-msl-kv-growth/evidence/collection-audit.json,runs/asr-m2-24h-msl-kv-growth/evidence/semantic-check.log
direction_reopen_trigger: A separately registered task with concrete apparatus qualification and fresh independent paired confirmation; preserve this complete draw and all previous failed controls without redraw or relabeling.
summary: Actual fixedTG256 MSL growth preserves complete KV state and fresh quality; complete local and40arm exploration finishes mandatory STOP archive_only defaultOFF.
---

Completed the bounded task as **STOP / archive_only / defaultOFF** on source **33b249e11b22c8bcae204bac36accd9d8f606b79**, immutable dispatch base **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. The implementation is correct for the tested target. The complete exploratory set does not establish a stable gain, and the performance apparatus remains unqualified. Source integration, target delivery and scientific saturation are not claimed. Independent verification and archival remain supervisor-owned.

Only the three allowed source files were changed and committed once, before any candidate execution, local comparison or source precheck. No subsequent source refinement or commit occurred. Engine still defaults to public. RESULT.md and runs/** remain uncommitted for archival. All artifact paths below are relative to runs/asr-m2-24h-msl-kv-growth/ unless stated otherwise.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the machine contract, TASK, philosophy and architecture, campaign objective/current plan, snapshot review/RESULT/capture/analysis, corrected source-pair collector/RESULT, failed shared-view A/A result, recipe index/EXPERIENCE, both declared recipes and the repository profiling skill. Current source and artifacts governed decisions. Prior memory supplied reminders about actual MSL execution, fixed protocols and complete handoff. The existing28state native complete-consumer medians1.375458..3.840084ms include host/eval/wait; their removable request share is unknown. Pinned Full/Scalar-copy allocates/fills padding and concatenate allocates/copies; the older M4 compiled block leaves growth outside its compiled boundary. The hypothesis was that one dual-output copy/append/zero kernel could remove temporary work while preserving all state. We tried exactly one fixed candidate and judged the complete local/full evidence plus fresh quality. evidence/decision-protocol.md and source-assessment.json distinguish observations, source reasoning and unknowns. The old native224call draw and all failed/incomplete prior sets remain unchanged.

**Skill and recipe use.** Used the installed metal-kernelwiki SKILL.md, knowledge README and references/optimization-workflow.md at observed revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**. Actual command: `python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query 'MSL BF16 copy contiguous threadgroup' --limit 6`; then `get <page> --follow-sources` for msl-programming, msl-optimization, metal-memory-threadgroups and measurement. Full commands/output and registered source metadata are in evidence/wiki/. Source-reported mlx-custom-metal-impl-0312 explains generated device/constant signatures and contiguity preparation; documented apple-threadgroup-sizing, mlx-eval-api and mlx-synchronize-api support bounds and completion checks. This task uses installed0.31.2 behavior on M2. M4 local examples, unpublished artifact_refs, generic MSL4.1/M5 capability, vector instructions, occupancy and pure GPU speed were not transferred. No Wiki, package or toolchain update occurred.

`kv-write-fusion-combined-buffer=NOT_APPLICABLE`: projected K/V are separate, and its combined layout/read-stride preconditions do not hold; this candidate preserves separate original-layout outputs. `native-fragment-reachability-gates-fuse=HELD` refers to its transferable requirement to observe the actual metric path: candidate grow executed in all28 qwen-en layers on both fixed and greedy runs. It does not transfer that recipe's CUDA timing or off-path rejection. No additional recipe is warranted by this bounded correct copy and mixed exploratory timing.

**Target and source mechanism.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16; Apple M2/applegpu_g14g,17179869184bytes unified memory, macOS15.7.3; MLX0.31.2, torch2.12.1, transformers4.57.6, qwen-asr0.0.6. Used the prescribed venv under /Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv and checkpoint under enginetailor/weights/Qwen3-ASR-1.7B, dispatch CUDA_VISIBLE_DEVICES=0. All device/model jobs used orchestrate.lock_run with /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock; canonical semantic collection owned its lock without nesting.

Explicit candidate selection enables only BF16 oldK/V[1,8,256,128],offset256,newK/V[1,8,1,128]. A single cached MLX kernel object requests grid(524288,1,1),TG(256,1,1),one logical index per thread,writing both separate full[1,8,512,128] outputs. Rows0..255 copy old bits,row256 copies actual projections,rows257..511 are positive-zero bits; offset257 and original prefix views are published. Device ushort alias loads/stores preserve BF16 bits without float conversion. Head0..7,row0..511,dim0..127 and old/new index bounds are recorded. Threads are independent; no barriers, geometry sweep, async schedule or speculative work was added. Generated signature confirms four const-device BF16 inputs and two device BF16 outputs; actual evaluated output/compile receipt/source hashes are in generated-kernel.metal,compile-receipt.json,collect.log and local-proof-*.json.

Framework ensure_row_contiguous=True is explicit and inside complete-consumer timing. Captured old strides are[262144,32768,128,1],new strides[1024,128,1024,1]; singleton axes preserve row contiguity, so no packing is needed. Reloaded actual new tensors regain the captured singleton strides via reshape/transpose views; values are never reconstructed or cast. Native initial allocation/prefill,ordinary append,other shape/dtype/offset/capacity states retain the original body; its AST is identical after the single candidate conditional. Real non-qwen-en cases remain native, and offset257 continuation exercises native append. Attention,masks,precision,weights,greedy/EOS,reset and scalar completion waits are unchanged.

**Captured correctness and local contrast.** Before model work, every external tensor URI/hash/size/source/producer hash and the original all28 full-state proof was checked. No capture was regenerated or repaired. External147053116bytes remain under enginetailor/tmp/asr-m2-24h-kv-snapshot-consumer/ with the archived tensor-manifest.json URI/hash/size/producer/reproduction owner. No large tensor or binary was added to Git.

All28 candidate checks exactly match both captured full caches and live contents; pointer/stride/offset evidence proves returned views alias their complete arrays at offset0. Offset257/capacity512,zero tail and unchanged input bits pass. A separately labelled deterministic continuation re-appends the same actual captured inputs through native append and matches all four full/live outputs and offset258; this is a local state check, not manufactured next-token quality. For each layer, fresh original/candidate objects execute exactly ABAB warmups then ABBA,BAAB,ABBA,BAAB: **112warmup+448measured=560calls**. Timing starts immediately before update_and_fetch and includes wrapper,framework contiguity,allocations,all output evaluation and default-stream completion. Setup/materialization,bit/alias checks and disposal are outside. Every duration/order,source,output bit hash and input-immutability result is retained in local-raw.jsonl; local-proof-*.json retains all initial and continuation proofs.

Current A medians range0.393812500..0.558958500ms; B0.342895500..0.444541500ms. Per-layer B/A ranges0.739297669..1.031475639,27/28below1. All28ratios are in local-analysis.json and local-summary.md. These complete-consumer observations are not pure GPU time,additive request headroom or acceptance; the historical native-only medians are not contemporaneous A values. Local signs did not select or stop the full draw.

**Source views,ownership and reachability.** A loads exact b63 stock/public and B exact 33b249e11b22c8bcae204bac36accd9d8f606b79/candidate in separate asr_kv_growth_a/b namespaces; only byte-identical protected reference/contract modules are aliased. The original Engine constructors and selected forward methods remain authoritative. Corrected collector **b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3** was reused; collector-original.py,collector-diff.patch and preservation-audit.json retain all changes and AST identity of the original plan,analysis,shared loader/707parameter ownership,identity and host helpers. Trusted validate_corpus,measure_case,summarize,score and protected source bytes are unchanged. Preparation additions implement only the required proof/local contrast/reachability/prechecks and prospective budget.

All four positive/negative BF16 storage-observer checks pass. Both checkpoint shards materialize exactly once. mx.load is restored and temporary loader dictionaries released before requests. All707 names/shapes/dtypes match:704 identical array objects and3 convolution transpose pairs with retained uint16-view/export pointer/stride/bit equality. No BF16 direct export,value cast or copied-storage proof is used. Each view has4076104960logical weight bytes. Active bytes after either constructor4698463496; after loader release4076133640,peak5009641276. After local arrays/output snapshots/observer owners release,active returns exactly4076133640 and cache0. No new persistent weight/table/request tensor exists; only the kernel/code cache persists. No unexplained additional active memory was observed.

Source tracing outside timing observes all28 qwen-en growth layers for A and B in both complete official fixed trajectories and greedy outputs; B's actual grow call line and both-output evaluated dependencies are retained. The other five cases use native branches. All24 observed complete requests,including12greedy prechecks,are bound in reachability.jsonl,source-view-precheck.json and fixed-reachability-predictions.json. All12complete greedy outputs,tokenIDs,EOS,audio/prompt/source pairs were read and exactly match frozen originals. Official qwen-en45teacher tokens and frozen46greedy tokens remain distinct. All hooks are removed before sampling. Local release and final closure show request proof owners were released; after both views close,active26bytes/cache0 remain. No physical GPU dispatch count or traffic claim follows from source tracing.

**Budget and complete fixed set.** Dispatch2026-10-08T21:43:15Z; preparation completed at2026-10-08T21:50:39.883140+00:00,dispatch+444.883s,well before25minutes. Required12greedy prechecks took23.640181s,excluding review wait. max(3926.6531,1.5*precheck_wall*40)=3926.6531s <= remaining5255.117s; at least4200s remained. Source,collector,plan,ownership,precheck/local/observer hashes were frozen before the first arm. No extra pilot or precheck retry was used.

The one locked interpreter completed40arms in **26.281429minutes**,from2026-10-08T21:50:39.891774+00:00 to2026-10-08T22:16:56.777487+00:00;both views closed in finally and the process exited0 before fresh quality. Collection cutoff2026-10-08T23:18:15Z and task hard cap23:43:15Z were unchanged. Ten alternating ABBA/BAAB quartets use qmod6 rotation and forward/reverse positions. Each arm warms the six canonical cases once and measures six once:240warmup+240measured requests,all original full audio/features/encoder/prefill/fixed decode/completion with fresh request KV. Every prediction,phase duration,source/selection/order is retained in raw.jsonl and arm-*.json. No trim,normalization,redraw,resume,optional stopping or changed count occurred.

**Descriptive whole-request result.** Equal-language geometric primaries are **A2951.606664645ms -> B2847.806207688ms**,B/A **0.964832557738837** (3.516744percent lower point estimate). Across n10/df9,quartet mean(log twoB)-mean(log twoA):mean-0.035800707995214,sampleSD0.075484866302583,SE0.023870410638945,t1.8331129326536335. Mean±tSE=[-0.079557866445218,0.007956450454790],ratio interval[0.923524577337992,1.007988187121277]. The one-sided95percent upper log bound0.007956450454790 is positive. Six quartets favor B,four favor A. Descriptive stability fails;wenet-aishell-zh also exceeds1.03. Unqualified apparatus independently forbids gain admission even had both descriptive tests passed. No minimum effect-size floor was introduced.

| Quartet | Order | Log B/A | B/A | Sign |
|---|---|---:|---:|---|
| 0 | ABBA | -0.090250099476 | 0.913702640 | B lower |
| 1 | BAAB | -0.211766350371 | 0.809153734 | B lower |
| 2 | ABBA | -0.008594433107 | 0.991442393 | B lower |
| 3 | BAAB | -0.022980729986 | 0.977281316 | B lower |
| 4 | ABBA | +0.020129676687 | 1.020333645 | B higher |
| 5 | BAAB | -0.005214849591 | 0.994798724 | B lower |
| 6 | ABBA | +0.006139060471 | 1.006157943 | B higher |
| 7 | BAAB | -0.091409808279 | 0.912643625 | B lower |
| 8 | ABBA | +0.040654176691 | 1.041491871 | B higher |
| 9 | BAAB | +0.005286277008 | 1.005300274 | B higher |

Each case uses all20measurements per label. Phase medians remain in analysis.json and are not additive request savings.

| Case | A median ms | B median ms | B/A | <=1.03 |
|---|---:|---:|---:|---|
| qwen-zh | 1845.713917 | 1790.611062 | 0.970145507 | PASS |
| funasr-zh | 1843.794667 | 1896.457583 | 1.028562246 | PASS |
| wenet-aishell-zh | 1714.946729 | 1771.624000 | 1.033048998 | FAIL |
| qwen-en | 5630.629937 | 5535.778209 | 0.983154331 | PASS |
| whisper-jfk-en | 4139.417230 | 4048.945375 | 0.978143819 | PASS |
| wenet-librispeech-en | 4375.781959 | 4445.229250 | 1.015870830 | PASS |

CPU audits independently reconstruct all560local calls,28proofs,24observed requests,40arm orders,480raw rows,all80warmup/measured scores and original n10/case statistics. COLLECTION AUDIT PASS and PREDICTION AUDIT PASS validate evidence integrity;they do not replace supervisor verification or qualify the apparatus. The preliminary ad-hoc audit guessed the wrong source line for grow; source inspection located line77, and the saved audit derives the line from AST. No runtime or experimental data changed.

Host endpoint observations show loadavg4.130/5.753/9.711 ->20.039/27.780/39.558 and swap11445.50 ->12518.50MiB. These endpoints do not establish the cause or timing of noise. No samples were excluded or normalized,and no system intervention occurred.

**Fresh quality and semantic judgment.** Exact registered candidate command `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` prints **GATE PASS**,134/135=99.259259percent,zh27/27,en107/108. Every A/B warmup/measured score is also134/135;stock->candidate quality remains134/135->134/135,with unchanged qwen-en teacher prefill step0mismatch. The registered `--control` prints **CONTROL PASS**,rejecting0/135corrupted agreement. Both exit0. quality.py and quality-processes.json record serial argv/PID/start/end/exit and enforce collector exit first.

Fresh canonical semantic collection on33b249e uses the campaign's frozen b63/public originals and qwen3-asr-mlx runtime. All six complete raw/decoded texts,tokens and EOS match. Reviewer Codex /root worker asr-m2-24h-msl-kv-growth read every full pair: qwen-zh preserves 几乎;FunASR preserves the complete DAMO invitation;AISHELL preserves its original Guangzhou association fragment;qwen-en keeps both negations,the solo-versus-writing contrast,hesitations and original but and;JFK keeps both reciprocal clauses and ask not;LibriSpeech keeps both sentences and the cotton-versus-fantasy/hopes/dreams distinction. No introduced omission,contradiction,unreadability or damaging truncation was observed. Full excerpts and case-specific reasoning are in semantic/review.json. Originals are regression references,not newly asserted factual gold. Canonical `--check-review` prints **SEMANTIC REVIEW ACCEPTED**,exit0. Existing tokenizer regex and device-info deprecation warnings remain in logs;no tokenizer option or setting changed,and trusted input/source validation passed.

CPU smoke passed before edits,after edits and at finish. Source guard reports PASS. Source-assessment,preservation-audit,preparation-audit,collection-audit,prediction-audit and completion-audit bind the respective requirements. The complete local/full sets and fresh quality establish this bounded correct MSL mechanism,not an admitted performance win. Reopening needs a separately registered concrete apparatus qualification and independent confirmation;this worker does not self-dispatch. No generalizable new recipe or extra runtime surface was added beyond the one archived candidate.

The canonical worker_handoff receipt is retained in evidence/worker-handoff.log. RESULT.md and runs/** remain uncommitted; only worker-owned source is committed. Supervisor verification/archive and any later campaign decisions remain separate from this worker completion.

TASK-DONE asr-m2-24h-msl-kv-growth

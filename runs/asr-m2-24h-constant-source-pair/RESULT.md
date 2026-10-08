---
slug: asr-m2-24h-constant-source-pair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: numerical and semantic quality unchanged; descriptive funasr-zh median B/A 1.038954739 exceeds 1.03; apparatus unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 2868.6231774477396
metric_after: 2845.1493225205018
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: host-constant-hoist-unblocks-denoise-capture=HELD
direction_id: asr-m2-24h-constant-preparation
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Original-callable constant preparation preserves all prefixes, real additions, shared707parameters and complete outputs; fixed40arm upper95log0.010442753 and funasr ratio1.038954739 fail descriptive stability; no gain admission.
direction_evidence: RESULT.md,runs/asr-m2-24h-constant-source-pair/evidence/native.json,runs/asr-m2-24h-constant-source-pair/evidence/constant-proof.json,runs/asr-m2-24h-constant-source-pair/evidence/ownership.json,runs/asr-m2-24h-constant-source-pair/evidence/analysis.json,runs/asr-m2-24h-constant-source-pair/evidence/collection-audit.json,runs/asr-m2-24h-constant-source-pair/semantic/receipt.json
direction_reopen_trigger: Separately registered evidence-backed apparatus change and qualified source-bound performance comparison with independent confirmation; retain this complete set and all failed controls without unchanged redraw or relabeling.
summary: One correct original-callable position-table candidate and complete fixed40arm exploration; fresh numerical/control/semantic PASS; mandatory STOP archive_only defaultOFF, no admitted performance gain.
---

Completed the bounded task as **STOP / TESTED_STOP / archive_only / defaultOFF** on candidate **a18783c896611deea0cf642fa70a6f90009cdd2a**, immutable stock base **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. The implementation is correct for the tested target and constant-length contract. The complete source comparison does not establish stable gain: the upper one-sided95percent log bound is positive and one case exceeds the3percent guard. The apparatus remains unqualified independently of these signs. No performance admission, integration, target delivery or scientific saturation is claimed.

The one local commit changes only `enginetailor/models/qwen3_asr/engine.py` and `mlx_model.py`. `Engine` still defaults to public. Explicit candidate selection prepares and evaluates one original-callable13x1024 BF16 position table after strict checkpoint loading. The audio encoder owns it privately for its lifetime and uses its row prefix in the original addition. Both candidate entry points have VERDICT docstrings stating archive-only/default-OFF exploration. No source commit followed binding, prechecks, timing or quality collection. Root RESULT.md and runs/** stay uncommitted for supervisor custody.

All evidence references below are relative to `runs/asr-m2-24h-constant-source-pair/`. The supervisor owns independent verification and archival; worker checks do not claim that later result.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the compiled contract before TASK, then philosophy/architecture, trusted campaign OBJECTIVE/current PLAN, constant-preparation review, path-profile RESULT/diagnostic source/raw JSON, corrected shared-source RESULT/collector, failed shared-view A/A, host-envelope RESULT/source assessment, recipe INDEX/EXPERIENCE and the named recipe. `evidence/prior-inspection.json` records exact paths/hashes; `decision-protocol.md` records the five-step decision. Prior ASR memory guided fixed-set preservation and canonical handoff, while current files and measurements supplied conclusions. Historical failed/incomplete sets were neither edited nor imported.

Evidence identified repeated shape-only sinusoidal work in the real audio-position addition. The falsifiable hypothesis was that retaining values from the original callable/cast would preserve all values, ownership and outputs while removing repeat construction. The native diagnostic below was completed before source editing. One candidate was implemented, smoked and committed before source-pair proofs. The full fixed comparison and fresh quality then judged it. There was no second source candidate, extra pilot, formula replacement or source refinement after binding.

**Actual skill use and recipe scope.** Read installed `/Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/SKILL.md`, knowledge README and optimization-workflow, plus repository `skills/enginetailor-profiling/SKILL.md`. Observed Wiki revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**. Executed `python /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query '惰性 常量 求值 编译' --limit 5`, then `get mlx-execution --follow-sources` and `get measurement --follow-sources`. Exact argv/full outputs are `wiki-use.json`, `wiki-query.txt`, `wiki-execution.txt`, `wiki-measurement.txt`.

Pages mlx-execution/measurement and documented sources mlx-lazy-evaluation, mlx-eval-api and mlx-synchronize-api require completed outputs, correct stream boundaries and separate startup accounting. Their live0.32.3 documentation does not certify installed0.31.2 behavior; current M2/MLX0.31.2 source and actual consumer were checked. Registered M4 primitive records are locally-measured within their own scope, not M2 speed evidence; M5 capabilities and unrelated CUDA profiling were not adopted. No package or knowledge repository changed.

`host-constant-hoist-unblocks-denoise-capture=HELD` narrowly means the shape-only/original-callable memoization preconditions and exact-value/lifetime discipline hold here. Its B200 CUDA-capture and removed-scalar-drain claims do not transfer. This candidate preserves every required scalar drain and adds no graph/MSL path. The trial verifies an existing mechanism on this target, without a new portable performance lesson; no padded recipe or extra runtime variant was added.

**Target and unchanged request boundary.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec; original BF16; Apple M2/appgpu_g14g, one Metal GPU,17179869184 unified-memory bytes, macOS15.7.3. Installed packages MLX0.31.2, torch2.12.1, transformers4.57.6, qwen-asr0.0.6 are recorded in provenance. Used venv `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv` and model directory `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`, with only dispatch `CUDA_VISIBLE_DEVICES=0`. Launch metadata confirms gpt-6-astra/xhigh and the active tracked Goal. No system settings or unrelated processes changed.

Six real clips, zh3/en3, batch1, supplied language hint, empty context, greedy max256, EOS151643/151645 and fresh request KV remain fixed. Unchanged `bench.measure_case` measures audio/features through encoder, prefill, fixed official-trajectory decode and completion synchronization. Original `validate_corpus`, `summarize`, `score`, generation, Session methods, sinusoidal formula and cast seam remain intact. Protected reference/contract aliases are byte-checked. `source-audit.json`, source mirrors/provenance and guard.log bind this scope. No input-dependent features, answers, encoder outputs or request KV are cached.

Every model/device command held `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Native diagnosis, collector, gate and control used `orchestrate.lock_run`; the canonical semantic collector owned its lock without nesting. `execution-custody.json` and `quality-receipt.json` record serial processes/commands and exits. All model processes exited before handoff.

**Native complete consumer before source edits.** `evidence/native.py` ran exactly one unchanged stock/public six-case complete fixed-trajectory pass. Python source-line observation retained the actual x just before original line199 and the actual resulting addition tensor; it copied no forward implementation and used no regenerated or synthetic audio. The pass retains every complete prediction and unchanged score134/135. Actual config n_window50 gives maximum chunk100; original three kernel3/stride2/padding1 convolutions give reachable conv_frames1..13, width1024. All six actual captures use length13.

Every captured x is BF16 with element strides[13312,1024,1]. The complete expression calls the original sinusoidal function, applies the original BF16 cast/broadcast and addition, then evaluates the output and synchronizes the default stream. Exactly3warmups+5measured invocations per input were retained; all48output checks are bit-identical to the actual original consumer. Input materialization/synchronization occurs before these diagnostic intervals. The following medians are local completed-expression costs, **not removable E2E fractions, additive nested headroom or pure GPU time**.

| Case | Actual x shape | Median of5 ms |
|---|---|---:|
| qwen-zh | [5, 13, 1024] | 0.560667017 |
| funasr-zh | [6, 13, 1024] | 0.305082998 |
| wenet-aishell-zh | [5, 13, 1024] | 0.278083957 |
| qwen-en | [16, 13, 1024] | 0.246874988 |
| whisper-jfk-en | [11, 13, 1024] | 0.301250024 |
| wenet-librispeech-en | [9, 13, 1024] | 0.220417045 |

All raw durations, output checks, callable/forward hashes, actual layout, config and complete predictions are in native.json. Six x/y safetensor objects remain outside the worktree at `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/asr-m2-24h-constant-source-pair/`; native-manifest.json records URI, SHA256, bytes, producer, source and reproduction. The diagnostic Engine closed and PID91256 exited0 before editing or constructing source-pair engines. The final small captured arrays lived until process exit; no diagnostic model/process overlapped the source pair.

**Exact constant and checkpoint ownership.** The original helper body and operation/cast order are preserved. After strict BF16 weight loading, the candidate calls `sinusoidal_positions(13,1024).astype(mx.bfloat16)` once and explicitly evaluates it. Installed Module parameter filtering omits names starting with underscore. Full raw module/private-array enumeration found no A table and exactly one B owner, `model.audio_tower._positions`, logical26624bytes. All13reachable prefixes have expected shape/dtype and bit equality to a fresh original per-length callable/cast. Same-itemsize CPU-view observations prove prefix pointer/stride/offset aliasing for this installed runtime. All six captured real additions match the original actual y bit-for-bit on both complete paths. No formula or tolerance was changed.

The table's preparation call took4.579834ms under the preparation tracer, reported separately as a single observed construction cost, not a steady-state estimate or zero-cost operation. Source-line proof during the12greedy prechecks shows A reaching the original helper on every case and B reaching the same prepared-table object on every case. These observation hooks were removed before timing. `constant-proof.json`, `constant-preparation.json`, `consumer-proof.json` and `constant-lifetime.json` retain the proofs. Table object5441369792 and bits SHA256e7cd5a8fa6fa4978f74de7ee3e8d35bcda30b34ca859983469a37a97c69499a3 persisted unchanged through the full set; final private enumeration still has only that owner.

Both original constructors share a construction-scoped exact-shard mx.load cache. Each checkpoint shard materialized once; original mx.load was restored and loader dictionaries released before requests. All707public parameter names/shapes/dtypes remain strict and equal, total4076104960logical bytes per view. All original A objects are preserved.704pairs have identical MLX objects; the three convolution-transpose pairs have equal retained CPU uint16-view export pointers/shapes/strides and exact bits. No BF16 direct export, value cast, copied-storage fallback or parameter rebind was used. Four original model-free CPU observer controls passed: same object and independent transposes accepted, distinct equal backing and distinct equal transposes rejected, original bits unchanged. Pinned View::eval_cpu source and its narrower same-itemsize sharing rule are inspected/hash-bound in bf16-observer/source-custody.json; this is not a universal view-alias promise.

| Lifecycle point | Active bytes | Cache bytes | Peak bytes |
|---|---:|---:|---:|
| before A | 0 | 0 | 0 |
| after A / before B | 4698463496 | 311177780 | 5009641276 |
| after B | 4698496264 | 311343720 | 5009641276 |
| after loader release | 4076166408 | 933673576 | 5009641276 |
| after parameter audit | 4076166408 | 933673576 | 5009641276 |
| after constant proof | 4076166408 | 939636536 | 5009641276 |
| after both close | 26 | 0 | 5009641276 |

B's constructor adds32768allocator-accounted active bytes versus26624logical table bytes; allocator counters are a different granularity from logical payload and do not prove a second owner. The preparation-return trace transiently observes4698662208active bytes before constructor completion; it settles to4698496264after B. Releasing temporary loader ownership removes622329856active bytes from both-view construction state. Constant length/addition checks increase cache while leaving active bytes unchanged after their temporary captures/exports are released. All observer export owners are released before requests. The full active/cache/peak boundary records are retained, including before/after each close. Closing A leaves shared weights live for B; closing B reduces active to26bytes/cache0, and the collector exits0. These counters do not claim physical page attribution or apparatus qualification.

**Complete prechecks, fixed budget and collector.** All12full greedy original/source-view pairs were saved and read before timing. Exact raw/decoded text, token IDs, EOS and audio/prompt binding match this campaign's frozen originals. The qwen-en official45-token trajectory and frozen46-token greedy output remain distinct. Named per-case review is source-view-review.json; it is separate from the later canonical semantic check.

Reused corrected collector SHA256b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3. Complete collector-diff.patch records only this task/candidate metadata, explicit constant/ownership/execution proofs and prospective budget timers. Original source namespaces, constructors, protected aliases, shard cache, parameter predicates, bench/scorer, fixed plan and estimator are preserved. plan/analyze/identity/host/memory/command/write/utc ASTs are unchanged. No host-envelope observer or per-row subprocess observer was introduced. Frozen collector SHA256 **cb1ee206ffedd9cf78a2ab8e81f305291aceb7dd4fe3f3fd160460c79daf7d18**. Source/collector/plan/ownership/precheck/review/consumer/native hashes were bound before the first arm; plan and collector were made read-only.

Dispatch2026-10-08T20:10:02Z. Preparation/review completed20:16:51.187Z,409.187seconds after dispatch, well before25minutes. The required12greedy prechecks took19.390939875seconds excluding review wait. Remaining to fixed21:45:02Z collection cutoff was5290.813981seconds, above4200. Conservative planning allowance max(3926.6531,1.5*19.390939875*40)=3926.6531seconds fits that remainder. No extra pilot or repeated precheck was used to fit. Hard task cap22:10:02Z remains fixed.

One process/continuous global lock completed exactly10quartets: evenABBA, oddBAAB, case rotationqmod6, forward atpositions0/1 and reverse at2/3. Every arm warms the six canonical cases once and measures all six once: **40arms,240warmup+240measured requests**. First arm20:16:51.191Z; last arm20:43:08.961Z; set duration1577.769818seconds (**26.296164minutes**). Collector cleanup/terminal20:43:12.142Z, exit0, preserving the25minute finishing reserve. All80warmup/measured arm scores are134/135. Complete predictions, phases, source selections, orders and IDs are in raw.jsonl and40arm files. No rows were trimmed, normalized, resumed, redrawn, pooled or selected after seeing results.

**Full exploratory comparison, descriptive only.** Equal-language aggregate primary **A2868.623177448ms -> B2845.149322521ms**; B/A **0.9918170308628252**, point estimate0.818296914percent lower. For each quartet, d=mean(log twoB primaries)-mean(log twoA primaries). Across n10, sampleSD0.0321890489302903, SE0.010179071033432388, df9, t1.8331129326536335: mean **-0.008216633404011464** and mean±tSE **[-0.026876020157796363,+0.010442753349773435]**. Exponentiated interval **[0.9734819261785457,1.0104974691940305]**. This is the two-sided90percent interval; its upper endpoint is also the registered one-sided95percent upper bound. Upperlog<0 fails. Five quartets favor B and five favor A.

| Quartet | Order | Log B/A | B/A | Sign |
|---|---|---:|---:|---|
| 0 | ABBA | -0.030015110109 | 0.970430870122 | negative |
| 1 | BAAB | -0.048140192977 | 0.953000173780 | negative |
| 2 | ABBA | -0.055361638826 | 0.946142924060 | negative |
| 3 | BAAB | +0.003234758360 | 1.003239995837 | positive |
| 4 | ABBA | +0.004433576211 | 1.004443419051 | positive |
| 5 | BAAB | +0.023156889139 | 1.023427091548 | positive |
| 6 | ABBA | -0.030733331384 | 0.969734136259 | negative |
| 7 | BAAB | +0.027090252721 | 1.027460529688 | positive |
| 8 | ABBA | +0.036376307215 | 1.037046020974 | positive |
| 9 | BAAB | -0.012207844390 | 0.987866369040 | negative |

Each case below uses median20B/median20A with the unchanged descriptive<=1.03guard. Phase medians remain in analysis.json and are not additive causal explanations.

| Case | A median ms | B median ms | B/A | Guard |
|---|---:|---:|---:|---|
| qwen-zh | 1769.502667012 | 1586.803416547 | 0.896751073694 | PASS |
| funasr-zh | 1855.788333458 | 1928.080083511 | 1.038954738938 | FAIL |
| wenet-aishell-zh | 1664.467562456 | 1685.183875030 | 1.012446209852 | PASS |
| qwen-en | 5596.619561955 | 5634.310542024 | 1.006734597493 | PASS |
| whisper-jfk-en | 4045.418187510 | 4024.751500052 | 0.994891334715 | PASS |
| wenet-librispeech-en | 4373.763770505 | 4325.548708439 | 0.988976299454 | PASS |

funasr-zh fails at1.0389547389376612. Both descriptive stability conjuncts therefore fail, without introducing any minimum positive effect floor. Even a descriptive pass would not admit this unqualified arrangement. The old all-shared A/A remainsFAIL; extra constant residency does not qualify a new arrangement. No second A/A was run. CPU collection-audit.json independently recomputes every arm's order/count/score/primary, complete n10 statistics, case ratios, frozen source/hash/budget bindings and native/constant/ownership/lifetime proofs: **COLLECTION AUDIT PASS**. This is artifact validation, not independent supervisor or apparatus qualification. Host endpoint observations remain in provenance/terminal; no thermal, scheduler, interpreter or memory cause is inferred.

**Fresh source-bound quality and semantic review.** Registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed **GATE PASS**,134/135=99.259259percent, zh27/27 and en107/108. Before-to-after numerical quality is134/135->134/135; all stock/candidate measured arms retain the same score. The known qwen-en prefill-step mismatch is unchanged. The separate exact `--control` printed **CONTROL PASS**, rejecting corrupted0/135predictions. Gate/control source and suite/reference/model-manifest hashes match candidate/provenance. Commands, sequential PIDs, times and exit0 are in quality.py and quality-receipt.json; complete logs and parsed JSON are retained.

Trusted-main semantic_compare.py used runtimeqwen3-asr-mlx, configured suite/snapshot and frozen b63/public originals versus exacta18783c/candidate. It collected fresh full candidate outputs without regenerating originals. I read all six complete canonical pairs, raw and decoded texts, token IDs/EOS and input bindings, then completed named review.json. The exact --check-review command and exit0 are retained; it printed **SEMANTIC REVIEW ACCEPTED**. This validates evidence and the recorded judgment, not an independent semantic oracle. The existing tokenizer-regex warning is retained in logs; no tokenizer setting changed, and trusted input/token decoding validation passed.

| Case | Full-pair judgment |
|---|---|
| qwen-zh | Identical near-stagnation qualifier and trading statement, punctuation and EOS; no changed claim or omission. |
| funasr-zh | Identical invitation to experience Damo Academy speech recognition; organization and model are preserved with no entity change or truncation. |
| wenet-aishell-zh | Identical Guangzhou real-estate intermediary association analysis fragment; existing fragmentary wording is unchanged without added/lost material. |
| qwen-en | Identical hesitations, initial-popularity negation, solo-music lack of success and success writing for others; original but-and disfluency and all46greedy tokens/EOS preserved. |
| whisper-jfk-en | Identical address to Americans and both complementary country/citizen clauses; ask-not negation remains, with no reversal or dropped clause. |
| wenet-librispeech-en | Both identical sentences preserve first great sorrow and the contrast between cotton loss and fantasy/hopes/dreams; no changed negation or omission. |

Full excerpts and assessments are in semantic/review.json. Frozen originals are regression references, not asserted factual/audio gold. CPU smoke passed before source edits, after source edits, after collector authoring and at finish. Source guard PASS. No correctness threshold, oracle, benchmark, original corpus or task boundary changed.

**Terminal custody and limits.** Every preparation prerequisite completed; there is no incomplete arm or missing quality phase. Failed conditions are explicitly the descriptive confidence and funasr guard plus the pre-existing unqualified apparatus. Local native costs, preserved source correctness and full exploratory timing remain distinct. No calibrated gain, causal removable share, device saturation or runtime promotion follows. A future admission needs separately registered evidence and independent confirmation, not an unchanged redraw of this result. The worker does not self-dispatch.

Source is committed; RESULT and runs remain uncommitted. Exact final source/evidence completion checks are in evidence/completion-audit.json; canonical `python -m orchestrate.campaign.worker_handoff --slug asr-m2-24h-constant-source-pair` supplies evidence/handoff.log. The TUI completion marker is emitted only after HANDOFF READY. Independent supervisor verification/archive remain supervisor-owned.

TASK-DONE asr-m2-24h-constant-source-pair

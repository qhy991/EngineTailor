---
slug: asr-m2-24h-gateup-source-pair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: numerical and semantic quality unchanged; descriptive upper confidence condition and whisper-jfk-en case guard fail; apparatus unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 2843.168627391469
metric_after: 2877.4349016815354
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=HELD;vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: asr-m2-24h-native-projections
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact stock versus649 source comparison completed40arms with full707public and28private ownership proof and fresh quality PASS; B/A1.012052143,upper95log0.041059073 and whisper-jfk-en1.032156446 do not meet descriptive criteria; no apparatus qualification or gain admission.
direction_evidence: RESULT.md,runs/asr-m2-24h-gateup-source-pair/evidence/analysis.json,runs/asr-m2-24h-gateup-source-pair/evidence/ownership.json,runs/asr-m2-24h-gateup-source-pair/evidence/collection-audit.json,runs/asr-m2-24h-gateup-source-pair/evidence/semantic-check.log
direction_reopen_trigger: A separately registered and qualified prospective apparatus accounting for mixed original/prepared residency, then fresh source-bound paired evidence and independent confirmation; preserve this fixed completed draw and all earlier controls without redraw or relabeling.
summary: Exact649 restored once; complete40arm original/prepared-source comparison, ownership and quality pass; descriptive performance conditions fail and mandatory STOP archive_only defaultOFF remains.
---

Completed the bounded task on **e8f8e80875fad038881e7bc6a8a78993d371a473**, one source commit after immutable stock dispatch **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. Exactly `engine.py`, `mlx_model.py` and `msl_residual_rms.py` match the Git blobs at **649e8f57522d62bbca7adfb69a7386aad815c14b**. The implementation is correct for the tested contract. The mandatory result is **STOP / archive_only / defaultOFF**. Public remains the default; explicit candidate selects the restored gate/up preparation, whole-step graph and TG256 authored residual MSL. No calibrated gain, runtime admission, source promotion, target delivery qualification or scientific saturation is claimed.

All evidence references below are relative to `runs/asr-m2-24h-gateup-source-pair/`. Only the three authorized runtime files are committed. RESULT.md and all runs/** remain uncommitted for supervisor archival. Independent supervisor verification and archival remain the supervisor's lifecycle actions, separate from this completed worker task.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the compiled contract first, TASK, philosophy, architecture, recipe INDEX and all three specified recipes. Memory supplied fixed-protocol and handoff cautions; current files supplied the facts. Read trusted-main GATEUP-OWNERSHIP-PROTOCOL, REPLAN-SECOND-THREE and manager ownership review, plus the exact local-consumer, shared-source-pair and shared-view-AA artifacts. `decision-protocol.txt`, `reused-capability.json` and `prior-preservation-audit.json` record these decisions and unchanged historical artifacts.

The archived exact649 draw has18real states,720measured plus108warmup outputs, all exact, with9/18lower medians. All11 source files in its comparison and execution metadata match this restored worktree. Reused reachability covers129decode calls,168separate-prefill calls,28fused MLP layers at capacities256/512 and both MSL outputs reaching the evaluated prediction. The archived graph files were hash-checked. Their169versus197Matmul nodes are graph structure, not physical launches, GPU-busy share or recoverable E2E headroom. The old local draw was not repeated.

Hypothesis: the exact restored source could retain A's original storage, share651unchanged entries, create its original28private tables, reproduce all12complete precheck outputs and finish the fixed40arm request comparison under the prospective budget. The experiment compares the **whole stock/source closure**, including inherited MSL/whole-step behavior and real prepared weights; it does not isolate gate/up causality. One restoration and one fixed draw were used. No source refinement, geometry sweep, pilot, new A/A draw, unpaired benchmark or profiler was added.

**Actual skill and recipe use.** Applied metal-kernelwiki at observed revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**, matching the reviewed revision. Read SKILL.md, knowledge/README.md and optimization-workflow.md. Ran query `MLX gate up GEMM decode shared input memory BF16 --limit 5`, then `get --follow-sources` for gemm-moe, metal-memory-threadgroups, measurement, msl-programming, msl-optimization and mlx-execution. `wiki-retrieval.json` retains exact argv/output hashes; `wiki-0.txt` through `wiki-6.txt` retain full outputs, source IDs, versions and evidence classes.

Used the source-reported small-M shape/reduction warning, documented memory lifetime/synchronization rules, inferred completed-request measurement discipline, and pinned MLX0.31.2 custom-kernel/compile contracts. Sources include mlx-custom-metal-impl-0312, mlx-custom-metal-guide-0312, mlx-rms-metal-0312, mlx-normalization-0312, mlx-compile-fusion-0312 and mlx-compilation. Retained both MSL output consumers and existing address/stride/BF16/TG256 behavior. MSL4.1 language additions, M5 NAX/SplitK, newer0.32.3 API options, MoE transforms and M4 timing transfers were rejected as evidence for this M2 trial. No new dependency or feature was adopted. Also read enginetailor-profiling: its target-specific evidence distinctions apply; TASK forbids a new profiler/local draw and the CUDA vendor probe is inapplicable.

- **projection-weight-fusion — HELD** narrowly for its conditional same-input mechanism and correctness warning. Wider N can change BF16 reduction or downstream layout. Exact bits and fresh complete quality passed here; this is not a speed transfer. The recorded M4 negative result remains valid.
- **vendor-gemm-reshape-problem-not-substitute-kernel — NOT_APPLICABLE** to its CUDA instruction/bytes-per-launch performance explanation. Existing MLX matmul is reused, but no B200-like bandwidth attribution is available for M2.
- **single-launch-bytes-set-the-bandwidth-roofline — NOT_APPLICABLE** to quantitative M2 headroom. No measured transfer-size roofline exists in this task. CUDA bandwidth or advertised peak cannot predict M2 speed.

This outcome adds no new general speed lesson beyond the consulted conditional recipes and the manager's already-authored ownership protocol. No duplicate recipe or maintained runtime variant was added.

**Fixed target and execution boundary.** Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec; original BF16; Apple M2 applegpu_g14g with17179869184unified-memory bytes, macOS15.7.3. Packages recorded by the running collector: {'mlx': '0.31.2', 'torch': '2.12.1', 'transformers': '4.57.6', 'qwen-asr': '0.0.6'}. Used the prescribed venv `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`, snapshot `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B` and dispatch lease CUDA_VISIBLE_DEVICES=0. Active worker ancestry confirms codex/gpt-6-astra/xhigh; dispatched fast0 settings and active tracked Goal were retained. No package, system, oracle, gate, corpus, precision or default-selector change occurred.

Six real zh3/en3 clips, B1, supplied language hint, empty context, greedy max256, checkpoint EOS151643/151645 and fresh Session/KV remain fixed. `bench.measure_case` includes audio decode/features, encoder, prefill, complete frozen official-trajectory decode and synchronization. Load, immutable corpus validation and prescribed warmup are outside timing. No features, encoder work, answers or request KV were cached across requests.

**Collector and source custody.** Started from corrected collector SHA256 **b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3**; retained `collect-original.py` and complete `collector.patch`. Final collector SHA256 **3893be37c5282dc5524ec6745e70e83f5d37738b9490650dddf6ca57c450e698**. Only exact-source metadata, prescribed ownership proof and existing precheck wall fit were changed. `collector-invariants.json` verifies unchanged plan, analyze, source namespaces/loader, identity and observer helpers, plus byte-identical timed loop, analysis tail and cleanup. The original constructors and hot methods were not replaced. Protected reference/contract aliases are byte-identical. Canonical validate_corpus, measure_case, summarize and score retain their exact source hashes.

All device work ran serially under `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. `run_locked.py` records lock acquisition, exact argv, PID and exit for collection/gate/control. Canonical semantic collection owns its lock without nesting. CollectorPID52325 exited0 at19:18:43.527235Z, before gate began19:19:05.148556Z. No source commit followed collection or semantic binding.

**Complete ownership proof.** Repeated all four small CPU observer checks: same object and independent transposes of one backing accepted; equal but distinct arrays/transposes rejected; original bits unchanged. The retained original/CPU uint16-view/DLPack owners use the pinned same-itemsize CPU View behavior. No direct BF16 export, value cast, contiguous-copy observer or fallback was used on model parameters.

Constructed exact stock/public A first and retained all707original parameter objects. Exact649/candidate B ran its original28concatenations without interception. The707public names/shapes/BF16 types match; all A object identities remain unchanged. **651entries share backing**:648identical MLX objects and three retained convolution transpose metadata/bit proofs. Exactly**56gate/up views** have different backing but every element matches A bit-for-bit, shape6144x2048 and element strides[2048,1]. `all_parameters_share_storage` is honestly **false**.

Explicit recursive inspection found precisely**28private _decode_gate_up arrays**, omitted by parameters(). Each is12288x2048BF16 with element strides[2048,1]. The actual gate view starts at parent+0 and up at parent+25165824bytes; together they cover the complete50331648byte parent. All parent spans are distinct and disjoint from A's original gate/up regions. Thus every parent element is checked through the two public views and every actual private decode consumer is enumerated. No unexpected private arrays or copied checkpoint appeared. Both checkpoint shards materialized exactly once; mx.load was restored and loader dictionaries released before requests. All146observer owner sets were released before requests.

Added logical pair payload is exactly**1409286144bytes (1.3125GiB)**: original A payload plus28Bparents, without double-counting their public row views. This is pair residency, not a measured standalone candidate steady-memory increase. Actual B-constructor active-memory delta equals exactly that payload; observer audit adds no active allocation. Logical original payload4076104960 plus extra1409286144 equals5485391104bytes; post-loader active5485419784 leaves28680bytes of existing runtime allocation overhead. `ownership.json`, incremental ownership/parameter records and `memory-accounting-audit.json` retain the proof.

| Observed stage | Active bytes | Cache bytes | Peak bytes |
|---|---:|---:|---:|
| After A constructor/preparation | 4698463496 | 311177780 | 5009641276 |
| After B constructor/preparation | 6107749640 | 311177780 | 6107749640 |
| After loader release | 5485419784 | 933507636 | 6107749640 |
| After public/private audit | 5485419784 | 933507636 | 6107749640 |
| After both closes/cache clear, before process exit | 1754961946 | 0 | 6107749640 |

Close/cache clearing did **not** establish zero residency:1754961946active bytes remained at that observation. Both views' model fields were closed and the collector process subsequently exited before any quality load. No physical-page, allocator-retention cause, thermal effect or zero-residency claim is inferred.

**Prechecks and budget.** Both exact source views completed all six full greedy inputs. Read all12original/actual raw and decoded transcripts, token sequences and EOS records with source/audio/prompt bindings. All matched the frozen b63d5d6/public originals. Named per-case reasons are in `source-view-review.json`; later canonical semantic collection is separate. The12required prechecks took**37.322631584seconds**, excluding review wait. No extra pilot or favorable repeat was run.

Dispatch18:46:33Z; preparation/review finished18:51:57.320447Z, **324.320925seconds** after dispatch, within20minutes. Remaining collection window**5375.681659seconds**, above4500. Prospective allowance=max(3926.6531,1.5*37.322631584*40)=**3926.6531seconds**, which fits. `preparation.json` freezes source/provenance, ownership, collector, plan and precheck/review hashes. The arithmetic estimate is not a guaranteed runtime or neutrality proof; extra-residency uncertainty is explicit. Fixed cutoff20:21:33Z and120minute cap20:46:33Z were unchanged.

**One complete fixed set.** Ten quartets alternate ABBA/BAAB. Cases rotate qmod6; positions0/1forward and2/3reverse. Each arm warms six canonical cases once, then measures six once. Completed**40arms,240warmup and240measured requests** in**1600.786553seconds (26.679776minutes)**,18:51:57.334236Z through19:18:38.120789Z. Every arm/prediction/phase latency/source/order identity is retained in40arm files and480raw rows. All warmup and measured scorers passed134/135. No trimming, normalization, old-row import, optional stopping, redraw, sample-count change or continuation occurred.

`collection-audit.json` independently recomputes counts/order, full scores, phase arithmetic, per-arm primaries, n10statistics, per-case20sample ratios and frozen source/ownership hashes from the raw record. It also checks the actual collector exit. No partial set or missing statistic remains.

**Descriptive statistics only.** Equal-language primary aggregate of20arm primaries per label: **A2843.168627391ms -> B2877.434901682ms**, **B/A1.012052142795872**, an observed1.205214percent higher B point estimate. This is not an admitted speed effect or a source ranking.

Each quartet d=mean(log two B primaries)-mean(log two A primaries). Across n10,df9,t1.8331129326536335: mean**0.011980094039783**, unbiased SD**0.050163742175195**, SE**0.015863168123106**. Mean±tSE log interval**[-0.017098884599543,0.041059072679108]**; ratio interval**[0.983046471671873,1.041913652358438]**. One-sided95percent upper log bound**0.041059072679108** is positive, failing the descriptive <0 condition. Six quartets favor B and four favor A; all signs remain.

| Quartet | Order | Log B/A | B/A |
|---|---|---:|---:|
| 0 | ABBA | -0.061371865476 | 0.940473445136 |
| 1 | BAAB | -0.002876939911 | 0.997127194515 |
| 2 | ABBA | -0.052948915443 | 0.948428461293 |
| 3 | BAAB | -0.001520902911 | 0.998480253075 |
| 4 | ABBA | +0.049068686105 | 1.050292488763 |
| 5 | BAAB | +0.033924875927 | 1.034506887438 |
| 6 | ABBA | +0.080343201181 | 1.083658916882 |
| 7 | BAAB | -0.008816425218 | 0.991222325495 |
| 8 | ABBA | -0.002061848871 | 0.997940275280 |
| 9 | BAAB | +0.086061075014 | 1.089872890274 |

Every case uses20measured samples per label; the descriptive guard is B/A<=1.03. There is no new positive effect-size floor.

| Case | A median ms | B median ms | B/A | Guard |
|---|---:|---:|---:|---|
| qwen-zh | 1704.708791978 | 1736.062313023 | 1.018392303244 | PASS |
| funasr-zh | 1964.715645940 | 1896.785416990 | 0.965424905589 | PASS |
| wenet-aishell-zh | 1612.824562530 | 1578.537896508 | 0.978741230250 | PASS |
| qwen-en | 5669.969521055 | 5675.205916981 | 1.000923531583 | PASS |
| whisper-jfk-en | 3952.967124933 | 4080.080499989 | 1.032156446294 | FAIL |
| wenet-librispeech-en | 4520.313687506 | 4382.219583029 | 0.969450327118 | PASS |

whisper-jfk-en fails at1.032156446294; the other five satisfy their descriptive guard. Phase medians are in analysis.json and individual phase latencies in the raw rows. The prior all-shared A/A remains**FAIL**. Neutrality of this changed mixed-ownership apparatus remains**unknown/unqualified**, not a newly testedFAIL and not automaticallyPASS. Even favorable descriptive signs could not authorize admission under this TASK.

**Fresh quality and semantic judgment.** Registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed **GATE PASS134/135 =99.259259percent**, zh27/27 and en107/108. The stock and candidate arm scorers are both134/135; the same qwen-en prefill step0 mismatch remains. `--control` printed **CONTROL PASS**, corrupt0/135rejected. Root source guard passed against exact .task-base. Smoke passed before restoration, after restoration and at finish. An exploratory `guard --help` invocation was interpreted by that positional CLI as a branch name and failed to resolve; the subsequent proper branch/worktree command produced the valid guard PASS. No acceptance tool was edited.

Canonical trusted-main semantic collection used frozen b63d5d6/public originals and this exact candidate/candidate commit. Original answers were validated and copied, not regenerated. Reviewer **Codex /root worker asr-m2-24h-gateup-source-pair** read all six fresh complete pairs; all raw/decoded texts, token sequences, prompts/audio and EOS match. `semantic/review.json` contains named substantive judgments, full excerpts and baseline/candidate assessments. Canonical `--check-review` printed **SEMANTIC REVIEW ACCEPTED**. The frozen tokenizer emitted its existing regex advisory during the CPU check; no tokenizer/settings change was made, and the canonical checker accepted the pinned evidence.

- **qwen-zh — identical.** Original and candidate: 甚至出现交易几乎停滞的情况。
  Review: Complete utterance preserves 甚至 and 几乎 with trading near stagnation; no absolute halt or omission added.

- **funasr-zh — identical.** Original and candidate: 欢迎大家来体验达摩院推出的语音识别模型。
  Review: Complete invitation, 达摩院 producer and speech recognition model remain unchanged; no entity substitution or omission.

- **wenet-aishell-zh — identical.** Original and candidate: 广州市房地产中介协会分析。
  Review: Complete Guangzhou real-estate intermediary association attribution and 分析 remain; identical EOS means the existing short utterance is not newly truncated.

- **qwen-en — identical.** Original and candidate: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.
  Review: Both full versions preserve fillers, not-yet-big timing, solo-music negation and success writing for other people; awkward but and wording is original, with no added or lost clause.

- **whisper-jfk-en — identical.** Original and candidate: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.
  Review: Both full clauses preserve ask not, country-to-you and you-to-country roles and address to fellow Americans; no reversed role or omitted clause.

- **wenet-librispeech-en — identical.** Original and candidate: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.
  Review: Both sentences retain first great sorrow and not so much cotton itself versus fantasy, hopes and dreams; full final clause and same EOS, no new loss.

The free-running qwen-en output has46tokens, while the official teacher trajectory has45; both protocols are preserved. Unchanged original ASR errors are not newly introduced regressions. No new omission, changed entity/negation, contradiction, unreadable text or truncation was observed.

**Custody and disposition.** Existing36external tensor objects/376236bytes remain outside Git. `external-evidence-reference.json` points to the canonical URI/hash/size/producer/reproduction manifest; `external-evidence-audit.json` verifies every object and producer hash. No new tensor/binary dump, source export, dependency install or external publication occurred. Prior failed and incomplete evidence remains unchanged. The whole-request comparison and quality chain are complete, but both descriptive performance conditions fail and this apparatus has no qualification anchor. The correct result remains tested STOP/defaultOFF/archive_only, with the concrete reopen trigger in front matter. A new manager-registered qualified arrangement and independent confirmation are required for any future admission; this worker does not self-dispatch.

The final current-state evidence and report-boundary audit is `evidence/completion-audit.json`; canonical handoff output is retained in `evidence/handoff.log`. RESULT.md and runs/** remain uncommitted. No required worker experiment stage remains incomplete.

TASK-DONE asr-m2-24h-gateup-source-pair

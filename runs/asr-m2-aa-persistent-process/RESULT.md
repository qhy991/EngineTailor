---
slug: asr-m2-aa-persistent-process
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1681.2046256368274
metric_after: 1734.5203006376896
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: asr-m2-aa-persistent-process
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete unchanged-source persistent-process A/A has calibration FAIL; no source optimization tested or integrated.
direction_evidence: RESULT.md,runs/asr-m2-aa-persistent-process/evidence/analysis.json,runs/asr-m2-aa-persistent-process/semantic/receipt.json
calibration_status: FAIL
summary: Forty valid unchanged-source arms retained in one interpreter; calibration FAIL; gate/control/smoke and six frozen-original reviews PASS; unchanged dispatch HEAD.
---

# Persistent-process A/A calibration

Completed valid ten-quartet control. Calibration **FAIL**; terminal task verdict **STOP** as required for this measurement task. Labels A and B both select the same unchanged candidate implementation. The metric fields are A/B label aggregates, not an optimization before/after or a speedup. No source, recipe, oracle, gate, benchmark, environment, suite or original corpus was changed; no source commit was created.

## Memory → evidence → hypothesis → try → judge

Memory: read recipes/INDEX.md, EXPERIENCE.md, growing-window-ramp-cost-is-first-touch and the archived failed asr-m2-aa-calibration RESULT/analysis. The recipe warns against interpreting shape first-touch as algorithmic cost. Its B200 growing-window mechanism was not isolated on this ASR/M2 workload, so NOT_APPLICABLE is the evidence classification. It motivated preserving the existing full-suite warmup and not claiming a ramp/kernel bottleneck from the old drift. No recipe edit or draft is warranted.

Evidence: the prior immutable control reported B/A=1.0458302797155936, 90% log interval [0.018185280439279427,0.07143691154407117], and three failing case ratios. Its qwen-zh A/B TTFT medians 448.045/716.305 ms differed more than its decode medians. These are observations, not causal attribution. Read the profiling skill; this task authorizes zero source candidates and no additional profiling campaign. Actual shader names, GPU-busy shares and recoverable optimization headroom remain unknown; no Qwen3-4B/CUDA profiler was substituted.

Hypothesis, prospectively fixed in AA-PERSISTENT-PROTOCOL-20261007.md: preserving interpreter/library initialization while retaining a fresh Engine and identical benchmark semantics for every call may eliminate A/A label drift. Falsification is any failure of the unchanged interval, aggregate deviation or case-ratio criterion. This does not assert that process lifetime explains the prior failure.

Try: one bounded process PID 37021, stock --repeats=5 followed by exactly forty --repeats=1 calls to unchanged bench.main(). Each call used sys.argv with --variant=candidate and its exact repeat count, no custom scoring/timing loop, output option, warmup, monkeypatch, compile flag, thread/hash/power variable or resident model across calls. Orders were ABBA for quartets 0,2,4,6,8 and BAAB for 1,3,5,7,9. All labels, samples and failures would have been retained; all forty calls succeeded. Collection helper is create-only and remains unchanged from its environment/terminal receipt hash.

Judge: calibration FAIL; numerical and semantic quality remain accepted, and unchanged-source custody is maintained. No source gain, ENABLE, WIN, integration or saturation is claimed. Interpreter persistence alone did not establish the registered noise anchor. A further control requires a new causal observation and separately prospectively registered protocol; this worker does not redraw or self-dispatch.

## Source, environment and execution boundary

- Branch task/asr-m2-aa-persistent-process; HEAD and dispatch base `67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`; zero source commits and clean tracked/index state.
- Contract SHA256 `9b393629af04192b4df2809a14de2fb3c130cce6c8de6be8a6e02f9b99c744c1`. Entry and runtime hashes/source tree are in environment.json and each arm receipt, checked unchanged before/after each call.
- Python `3.12.14 (main, Aug 25 2026, 13:50:33) [Clang 22.1.3 ]`; executable `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv/bin/python`. Packages: mlx=0.31.2, mlx-metal=0.31.2, torch=2.12.1, transformers=4.57.6, qwen-asr=0.0.6, numpy=2.4.3, soundfile=0.14.0.
- Apple M2 / applegpu_g14g, 17179869184 bytes unified memory, macOS 15.7.3. Metal availability and actual device info are in installed-applicability.json. Dispatch CUDA_VISIBLE_DEVICES=0 was preserved; no CUDA target/probe or other device selection was used.
- Model path /Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B; revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16. Six fixed real clips, batch one, supplied language, empty context, greedy up to 256 tokens, checkpoint EOS151643/151645, fresh request KV and frozen official trajectories.
- One orchestrate.lock_run holds /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock across stock and all forty serial calls. Gate/control each acquired this same lock separately. Canonical trusted-main semantic_compare.py owned its lock without nesting. Exact argv/UTC starts/elapsed/exit codes are in receipts and run_checks.py.
- Benchmark timing includes audio decode/features, encoder, prefill and fixed-trajectory decode; excludes validation/load and its existing full-suite warmup. Token .item() and request-boundary synchronization remain unchanged. Engine close synchronizes, drops its model, runs its existing gc.collect and clears the allocator cache. Every completed call has zero live Engine objects and zero allocator-cache bytes in post-call observations. A tiny persistent MLX active allocation is reported without pretending all process/library state was reset.

## Fixed-set statistics

Stock five-repeat primary: 1188.185617250488 ms (30 measured case rows, separate from the forty-arm estimator). Collection elapsed 1333.8673075420083 s. A geometric mean over twenty arm primaries: 1681.2046256368274 ms; B: 1734.5203006376896 ms.

For each quartet, log B/A is mean(log of its two B primaries) minus mean(log of its two A primaries). Across ten quartet log ratios: arithmetic mean, sample SD (ddof1), SE=SD/sqrt(10); two-sided90% df9 critical value 1.8331129326536335. Case ratio is median(all twenty B latency samples) / median(all twenty A samples). No trimming, optional stopping or redraw.

Mean log B/A 0.031220315852807712; SD 0.05820326011390071; SE 0.01840548692071575; B/A 1.031712781530485; absolute deviation 3.1712781530484957%. Log interval [-0.0025190202533436276, 0.06495965195895906]; ratio interval [0.9974841498157933, 1.0671159674767163].

| Criterion | Observed result |
|---|---|
| ninety_percent_two_sided_log_interval_contains_zero | PASS |
| absolute_geomean_ratio_deviation_le_0_03 | FAIL |
| all_case_median_ratios_in_bounds | FAIL |

| Case | Median A ms | Median B ms | B/A | Bound result |
|---|---:|---:|---:|---|
| qwen-zh | 967.450812458992 | 970.1172079658136 | 1.0027561044680342 | PASS |
| funasr-zh | 1095.96408350626 | 1125.5505420267582 | 1.0269958285729983 | PASS |
| wenet-aishell-zh | 753.3825834980235 | 772.9665624792688 | 1.025994732835892 | PASS |
| qwen-en | 3736.009833519347 | 3550.286584009882 | 0.950288340292051 | FAIL |
| whisper-jfk-en | 2586.8694789824076 | 2554.151271469891 | 0.9873522001096914 | PASS |
| wenet-librispeech-en | 2800.293479464017 | 2928.6199379712343 | 1.0458260748197648 | FAIL |

Bounds [1/1.03,1.03]. Every raw latency/prepare/TTFT/decode/prediction sample and all twenty observations per label/case are preserved in arm JSONs and analysis.json. Physical order and all scalar primaries follow.

| Quartet | Order | Position0 ms | Position1 ms | Position2 ms | Position3 ms | Log B/A | B/A |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ABBA | 1213.9680135006229 | 1481.443638317159 | 1784.792450472859 | 1763.4878057474302 | 0.10556563886881598 | 1.1113390491668822 |
| 1 | BAAB | 1655.0521877801518 | 1669.9982995837918 | 1590.3053641787783 | 1793.023272622556 | 0.05549352851706146 | 1.057062176290449 |
| 2 | ABBA | 1581.7986076043899 | 1706.5015068856405 | 1544.4679017796875 | 1825.4683461318918 | -0.045637158846067116 | 0.95538855359334 |
| 3 | BAAB | 1723.9898887063669 | 1711.152169513099 | 2220.418603141279 | 2011.394738392184 | -0.045696488355859266 | 0.9553318725402404 |
| 4 | ABBA | 1637.0908944154767 | 1766.7711953140424 | 1595.6071317844192 | 1622.040272728339 | 0.02990120085604442 | 1.0303527309567844 |
| 5 | BAAB | 1647.839237713223 | 1608.464011774134 | 1757.2463680277642 | 1677.5304728915105 | -0.01112004086668783 | 0.988941558248098 |
| 6 | ABBA | 1688.2851914821085 | 2135.2938897403023 | 1706.6018359405332 | 1674.3387709366834 | 0.12698839773467974 | 1.1354038444484174 |
| 7 | BAAB | 1670.2152770736463 | 1667.2775179826792 | 1669.3158744177833 | 1887.830924627519 | 0.062387541880573494 | 1.0643747546038567 |
| 8 | ABBA | 1704.0104647649277 | 1668.6553258775714 | 1791.117971235228 | 1730.3870457143807 | 0.0067642094070237135 | 1.0067871383410236 |
| 9 | BAAB | 1750.3619265830355 | 1833.140818609562 | 1634.409773865569 | 1808.6896115154555 | 0.027556329332492524 | 1.0279395166232745 |

## Numerical and complete-answer review

Registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate`: GATE PASS, 134/135=0.9925925925925926. Languages: {"en": {"agreement": 0.9907407407407407, "matched": 107, "total": 108}, "zh": {"agreement": 1.0, "matched": 27, "total": 27}}. The >=98% aggregate AND per-language conditions held. The gate also rejected its internal corrupt control.
Registered separate `--control`: CONTROL PASS; actual corrupted agreement 0/135; scorer rejected corrupt model outputs. Both preserve the frozen corpus/suite/snapshot identities.
Initial and final CPU smoke PASS. Trusted-main semantic_compare.py used runtime qwen3-asr-mlx, original67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b/public, unchanged candidate, configured suite/snapshot and the exact original-output frozen reference. No original was regenerated. All complete paired transcripts, tokens/raw text, finish reasons and receipt hashes remain in semantic/. Named agent review followed by --check-review produced SEMANTIC REVIEW ACCEPTED. Reviewer: Codex worker / asr-m2-aa-persistent-process. Method: Read every complete original/candidate transcript, raw text, token IDs and EOS finish record; compare changed claims, words, negation, entities, additions, omissions, readability and truncation relative to the frozen original behavior..

| Case | Verdict | Reason |
|---|---|---|
| qwen-zh | identical | Read both complete transcripts: the claim that trading almost stopped is unchanged, with the same punctuation, token IDs and EOS. No omitted or added wording, changed meaning, unreadable output or new truncation. |
| funasr-zh | identical | Read both complete transcripts: the welcome and Damo Academy speech-recognition model entity are preserved exactly, including every token and EOS. No new entity change, omission, insertion or truncation. |
| wenet-aishell-zh | identical | Read both complete transcripts: the Guangzhou real-estate intermediary association and analysis fragment are identical. Any fragmentary original wording is preserved rather than newly shortened; same tokens and EOS, with no added material. |
| qwen-en | identical | Read both complete transcripts: the opening interjections, negative statement about initial popularity, solo-music contrast and success writing for others are identical. The original awkward phrase but and is unchanged. All tokens and EOS agree, with no new omission, contradiction or truncation. |
| whisper-jfk-en | identical | Read both complete transcripts: both country/citizen clauses and the ask not negation are preserved exactly. Same complete wording, punctuation, token IDs and EOS, with no reversal, omission or inserted statement. |
| wenet-librispeech-en | identical | Read both complete transcripts: the first sorrow, cotton loss and contrast with fantasy, hopes and dreams all remain unchanged. Both complete sentences, all token IDs and EOS are identical; no altered negation, omitted clause or new truncation. |

## Actual Metal KernelWiki application

Read installed SKILL.md, OWNER-METAL-KERNELWIKI-20261007.md, knowledge README, workflow and measurement guidance; executed installed scripts/wiki.py query and three get --follow-sources calls. Exact commands/outputs are in metal-kernelwiki/. Installed repository revision3187b040f81d98873446cd7e9a8e1ea919eb802a verified. No library/knowledge maintenance.

| Page/source IDs | Revision, scope and evidence class | Applied decision |
|---|---|---|
| measurement; mlx-execution; mlx-lazy-evaluation; mlx-compilation; mlx-eval-api; mlx-synchronize-api | Documented official mechanisms, live MLX0.32.3 documentation metadata, not this installed0.31.2 binary | Separate process/load initialization from warmed request completion; preserve scalar and default-stream completion timing; do not count graph construction/submission as completed inference |
| mlx-execution / mlx-compile-fusion-0312 | Source-reported v0.31.2 tag compile.cpp; no proof of installed binary dispatch/compile events | Compilation/lazy initialization is a plausible persistent-process factor, not a measured root cause; rejected any source/compile-flag intervention in this zero-candidate task |
| mlx-async-evaluation / mlx-eval-implementation-0312 | Source-reported v0.31.2 transforms.cpp; binary correspondence not independently verified | Kept actual installed eval/synchronize interfaces and unchanged bench completion boundary, without async substitutions or monkeypatches |
| mlx-async-evaluation / local-mlx-boundaries-20261007 | Locally-measured model-free M4/MLX0.31.2/macOS27.0 three-process probes; external unpublished artifact_ref | Motivation to inspect waits only; no M4/M5 timing, model gain or external artifact replay transferred to M2 |

M2 applicability is established separately by installed versions, actual Metal device info, installed compile/eval/synchronize docstrings and protected Engine/benchmark source in installed-applicability.json. This confirms available interfaces and retained completion behavior. It does not prove shader fusion, compile/pipeline reuse or binary/source correspondence.

## Host, counter limitations and custody

Max reported MLX measured-pass peak 4307249672 bytes. Persistent-process cumulative OS maximum RSS 2593538048 bytes; this is never labelled a per-arm peak. Individual MLX peak resets and all CPU/MLX counters, raw phases and power/thermal/load observations are retained unchanged. pmset AC/thermal-warning reports do not prove GPU temperature, frequency, quiescence or absence of throttling. GPU-busy/kernel/pipeline counters and non-cooperating application interference are unknown.

Observed arm-boundary 1/5/15-minute load-average ranges respectively: [[8.58251953125, 55.830078125], [5.93115234375, 30.72509765625], [6.64990234375, 22.2763671875]]. High load is an observed host condition, not attribution of the label drift to a particular process or accelerator effect. No host application was stopped and no power, thermal or scheduling setting was changed.

RESULT.md and every runs/** artifact remain untracked/ignored. No runtime variant was created, so there is no new VERDICT docstring or worker-owned source to commit. This obeys the task-specific no-commit/unchanged-HEAD constraint. The supervisor still owns independent verification, archive and campaign decisions. No further control set or autonomous dispatch was started.

TASK-DONE asr-m2-aa-persistent-process

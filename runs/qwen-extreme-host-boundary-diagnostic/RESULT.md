---
slug: qwen-extreme-host-boundary-diagnostic
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none introduced; observer order effects retained
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 215.64924479672615
metric_after: 216.06661891432336
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-retirement-overlap-device-feedback=NOT_APPLICABLE;prestage-across-the-guard-drain=NOT_APPLICABLE;feedback-rollout-gate-length-must-match-production=HELD
direction_id: qwen-extreme-host-boundary-diagnostic
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete lightweight observer preserves all160 payloads and exposes serial API boundaries, but order-dependent paired timings do not establish removable host work or support source admission.
direction_evidence: RESULT.md,runs/qwen-extreme-host-boundary-diagnostic/evidence/analysis.json,runs/qwen-extreme-host-boundary-diagnostic/evidence/observer-analysis.json,runs/qwen-extreme-host-boundary-diagnostic/evidence/serial-boundary-order.json,runs/qwen-extreme-host-boundary-diagnostic/evidence/custody-comparison.json
direction_reopen_trigger: A separately registered selected-consumer timeline or bounded scheduling experiment must establish useful overlap with unchanged full evaluation roots, KV/EOS semantics and timed cleanup; preserve all fixed acceptance sets.
summary: Read-only STOP/archive-only; full40 GATE PASS, CONTROL PASS, all16 answer reviews and all160 observer joins pass at unchanged df22; source nomination inconclusive and independent supervisor verification pending.
---

**STOP / TESTED_STOP, archive only, default OFF.** The complete registered worker qualification and fixed supplemental diagnostic finished. No runtime, oracle, harness, installed package, frozen corpus, recipe, control state or selected default changed. HEAD and `.task-base` remain `df22b0b8cf10bd820643a0b5325a33b53b99b32b`; zero source commits. The measurement contract forbids a source/no-op commit. All scripts and measurements are under `runs/qwen-extreme-host-boundary-diagnostic/`; this report and those artifacts remain uncommitted for supervisor archival.

**Supervisor independent full40/quality/control and archival are pending at handoff.** The worker gate's `independent_measured_answer_review` field refers to this draw's 1,920 joined occurrences, not a second performance draw. This result does not admit source, close the host-scheduling frontier, declare saturation, or qualify a target delivery.

## Contract, hypothesis and clock

Read `.task-contract.json` before TASK rationale, PHILOSOPHY/ARCHITECTURE, named recipes, INDEX/EXPERIENCE, the repository profiling skill and Metal KernelWiki measurement/execution/async-evaluation guidance. `evidence/contract-audit.log` strictly recompiles TASK and matches every machine target, argv/environment, metric, direction, repeats10, acceptance, policy and full noise/budget field. There are no legacy-contract warnings or unresolved workload ambiguities.

Target: Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`; Apple M4/16GiB, macOS27.0.1, BF16 fusion, MLX0.31.2/MLX-LM0.31.3, Python3.14.3. All16 bilingual real questions/four equal categories, B1/concurrency1, ctx2048/max160, exact native no-thinking template, greedy normal checkpoint EOS and fresh request KV remain pinned.

The earlier TASK manager deadline **03:57:07Z** governs, ahead of dispatch **03:57:35Z**. Semantic collection started **03:14:27Z**, before the latest **03:22:07Z** admission. The process owner enforces a **03:47:07Z** model-work cutoff to reserve the last ten minutes. All model jobs completed by **03:31:08Z**, leaving over25minutes for review, report and supervisor polling. No clock was extended, acceptance set shortened, failed draw restarted, or favorable stopping used.

Falsifiable diagnostic hypothesis: two selected Session boundaries can expose construction/retirement API walls while preserving complete outputs; fixed plain/instrumented request pairs quantify net observer perturbation. If temporal/order effects prevent an inference about useful overlap, report an inconclusive source nomination. The prior heavier observer's construction2.755291ms/eval14.626625ms and school-en113.557/149.757ms were perturbed historical observations, not recoverable shares. No source speedup was coded. `evidence/hypothesis-and-memory.json` records scope and exclusions.

## Custody and invocation

`evidence/bindings-audit-before.json` and `bindings-audit.json` rehash checkpoint files, original artifacts, all prompt/EOS IDs, suite/intake/producer bindings and647 MLX/MLX-LM/MLX-Metal installed files with applicable RECORD validation; they also compare41 package versions, Python, platform and sw_vers to the frozen environment epoch. `runtime-inventory-before.json` and `runtime-inventory.json` verify all280 runtime blobs against the exact source commit. `custody-comparison.json` confirms equality of every stable pre/post field. These current package hashes do not prove historical binary identity merely from version labels.

Frozen original file SHA256: `2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144`. Suite SHA256: `502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`. Semantic candidate SHA256: `541272e69b13b93e25135835b1c798768540f371adf63c0998f1aaa287b4f7b0`; review SHA256: `6b4d3f39c7870d0eab134eceabc5b04179bbf2477dd4bc59cee383d42e5d6df0`. Full checkpoint/runtime/producer hashes remain in the custody artifacts. Originals were never regenerated.

Every child inherited `PYTHONSAFEPATH=1`, `PYTHONNOUSERSITE=1`, SDK15.4 and task-pinned venv/checkpoint/TMPDIR. Caches and TMPDIR stayed outside Git. No installs, downloads, CUDA probe, device reselection, competing scheduler or unrelated process termination. The semantic collector checked actual nonblocking flock availability immediately before its self-locking invocation. Qualifier/control each use the exact external lock wrapper; the observer holds the lock once for its one model lifetime. The lock is released and all owned processes exited normally. No resident model remains between jobs.

Initial CPU smoke could not resolve the repository package because safe-path mode excludes the current directory. An explicit task-root PYTHONPATH for repository module commands corrected that invocation; smoke then passed before the first model load. No dependency was missing or changed. A KerSor static command hook also rejected CPU-only here-document writes it could not resolve; explicit `apply_patch` targets succeeded. Those were preparation-tool failures, not model exits or discarded observations. No model collection was retried.

## Exact registered qualification

One benchmark invocation, **03:16:37–03:29:50Z**, exit0:

```sh
PYTHONSAFEPATH=1 python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_realqa.py --runtime-worktree . --mode=qualify
```

One guardrail invocation of that exact command plus `--negative-control`, **03:29:55–03:30:18Z**, exit0. `evidence/gate.log` ends GATE PASS; `control.log` ends CONTROL PASS. Invocation argv, process IDs, caps, start/end and exit records are in `*-execution.json`. No calibration or gain claim follows from this unchanged-source qualification.

| Check | Worker result |
|---|---|
| Teacher-forced overall, both Session and selected stream |220/222 =99.099%, PASS|
| English, both paths |112/113 =99.115%, PASS|
| Chinese, both paths |108/109 =99.083%, PASS|
| Corrupt control, both paths |0/222; EN0/113, ZH0/109; CONTROL PASS|
| Registered primary A-label → B-label |215.649244797 → 216.066618914 ms|
| Same-source B/A |1.001935430463|
| Retained df9 interval, descriptive only |0.996771010589–1.007126607968|
| Largest case median quartet ratio |1.015991836465|
| Aggregate TTFT |48.535395504 → 48.803641126 ms; ratio1.005526804087|
| Aggregate TPOT |15.506737092 → 15.544424869 ms; ratio1.002430413051|
| Primary coverage |40/40 arms; ten fixed ABBA/BAAB quartets|
| Full output coverage |640 warmup HTTP +640 measured HTTP +640 native =1,920|

The primary is the registered equal-category geometric mean of complete-answer HTTP client walls. Both source labels execute the same commit; the0.193543% difference is not a source effect. All raw arms remain at `realqa/qualify-1791515836447435000-9619/`; receipt SHA256 `c7ec1e4ef41f203fb41c7b430dbd55d7e77e05194b9c6b8cc4c90f23c59799b8`. No HTTP/native wall subtraction is made.

| Quartet | Order | B/A |
|---|---|---:|
| 0 | ABBA | 0.994668973 |
| 1 | BAAB | 0.999177201 |
| 2 | ABBA | 0.993176928 |
| 3 | BAAB | 1.003082282 |
| 4 | ABBA | 1.002257053 |
| 5 | BAAB | 1.007946194 |
| 6 | ABBA | 0.989869908 |
| 7 | BAAB | 1.005988635 |
| 8 | ABBA | 1.001957859 |
| 9 | BAAB | 1.021588399 |

`evidence/analysis.json`, `occurrence-review.json`, `lifecycle-analysis.json`, `gate-measurement.json` and `control-measurement.json` preserve the complete audit and numerical predictions/languages. Every receipt artifact hash, prompt/token/raw-text/text/finish join, arm source/environment, memory/swap record and all40 clean server exits were checked. Term-to-reap min/median/max: 389.794/422.326/461.408ms. Max primary allocator1,348,834,536bytes; quality including its registered fixed-shape diagnostic1,798,520,964bytes. Host-wide swap counters are valid and nondecreasing; they do not attribute swapping to this process.

## Full answer review

I read every complete original/candidate question, rubric and answer in `semantic/pairs.md` and recorded case-specific explanations, full excerpts and reviewer identity in `review.json`. All16 token/raw-text/text/EOS payloads are identical. Trusted `--check-review` prints SEMANTIC REVIEW ACCEPTED. No newly introduced claim, contradiction, omission, refusal, unreadable output or damaging truncation was found.

Original errors remain visible: Chinese house says 魔法部; Chinese platform names 伦敦站 and omits a platform; English platform says London Eye/platform1; both Voldemort identities are wrong; both false-premise answers affirm Slytherin; Chinese Ron reasoning is wrong; the English breakfast answer makes an unsupported assertion and omits Draco and uncertainty. Correct school/context retrieval, English reasoning and Chinese uncertainty are unchanged. These are regression references, not factual gold. All1,920 qualification outputs and all160 supplemental outputs match these exact freshly reviewed complete payloads; no distinct answer was left unreviewed.

## Fixed lightweight observation

`evidence/host_observer.py` was reviewed before execution in `observer-preexecution-review.json` and syntax-audited. Observer SHA256 `31cea351458f471bbf969237ed54c2ad5bf9edf2c5534693cea8e806d30506cc`; trusted consumer SHA256 `0bdc5fd84557341670deacdf7532d9da145fddf6d763963230f10b5758370be3`. It reuses the selected `bench_realqa.selected_stream`, `MlxRunner` and `super().new_session()`. The selected API was exactly `Session.prefill_top1/decode_top1`; no bypassed stream or model-class replacement. Instrumented sessions only wrap `_call` and `top1`, call super, and save scalar timestamps/spans outside tensors. Model arithmetic, evaluation roots and cache semantics are unchanged. No sys.setprofile, per-array inspection, inserted per-op synchronization, tracing tensor retention or stale historical failure text.

One bounded process/model lifetime **03:30:25–03:31:08Z**, **43.446seconds** including load and cleanup, well below300seconds. SIGTERM cleanup and a bounded process-group fallback were installed; neither was needed. Two complete plain warmup suites retained32 outputs, followed by four full paired rounds P/I,I/P,P/I,I/P retained128 outputs. Odd paired rounds reverse the16-case order. Every request uses fresh state. No trimming, rerun, shortened output or random probes.

Request timing begins before selected-stream/fresh-session construction and ends after generator close and final synchronization. Token decoding and report serialization occur outside both variants' timers. Raw IDs, raw/decoded complete text, EOS, per-token arrival, TTFT, full completion, TPOT with and without terminal EOS, wall timestamps, scalar spans, source/script hashes, memory and swap remain in `host-observer.json`. Normal cleanup ended at active376bytes/cache0; observed peak1,348,834,536bytes. The plain path has zero instrumentation spans. All160 outputs join exactly to reviewed semantic answers.

| Round | Suite order | Plain equal-category ms | Instrumented equal-category ms | I/P |
|---|---|---:|---:|---:|
| 0 | plain/instrumented | 214.419089 | 214.728348 | 1.001442312 |
| 1 | instrumented/plain | 213.147872 | 211.100689 | 0.990395478 |
| 2 | plain/instrumented | 211.797222 | 212.793705 | 1.004704891 |
| 3 | instrumented/plain | 215.534219 | 210.171258 | 0.975117825 |

The geometric mean of the four round ratios is **0.992847506**; all64 per-case pair ratios have median **0.998647157**, range **0.879198337–1.069430139**. This is descriptive observer perturbation, not a performance benefit. Both P/I rounds have I/P>1; both I/P rounds have I/P<1. The second suite is slower in each round, with order-associated drift reaching2.49% at the round aggregate. Four rounds cannot separate instrumentation from temporal effects; a pooled near-one ratio does not prove zero bias. No causal thermal, scheduling or hardware explanation was measured.

Every per-case pair is retained below; medians summarize without discarding samples. Full request times, TTFT/TPOT ratios and all rounds are in `observer-analysis.json`.

| Case | Plain median ms | Instrumented median ms | I/P round 0 | round 1 | round 2 | round 3 | Median paired I/P |
|---|---:|---:|---:|---:|---:|---:|---:|
| school | 387.494730 | 373.008979 | 1.016681 | 0.969889 | 0.928948 | 0.951985 | 0.960937 |
| house | 191.781272 | 193.308146 | 1.043341 | 1.017551 | 0.967113 | 0.973005 | 0.995278 |
| platform | 287.983313 | 285.267291 | 1.025209 | 1.008281 | 0.998270 | 0.940400 | 1.003275 |
| voldemort | 86.997375 | 87.404271 | 1.069430 | 0.999024 | 1.017501 | 0.956196 | 1.008263 |
| false-premise | 245.569355 | 246.215563 | 0.994099 | 0.994556 | 1.011467 | 0.948332 | 0.994328 |
| context-retrieval | 288.981813 | 283.291187 | 0.959125 | 0.948001 | 1.016994 | 0.964862 | 0.961993 |
| context-reasoning | 197.350167 | 194.651938 | 0.988441 | 0.964340 | 1.029027 | 0.973132 | 0.980787 |
| context-unknown | 101.488063 | 100.291479 | 0.948228 | 1.008689 | 0.988536 | 0.945029 | 0.968382 |
| school-en | 112.530833 | 113.178312 | 0.928322 | 1.037365 | 1.000269 | 1.035730 | 1.018000 |
| house-en | 303.902396 | 303.988667 | 0.969743 | 1.035201 | 0.995058 | 1.005508 | 1.000283 |
| platform-en | 250.239750 | 256.251542 | 1.042657 | 0.997998 | 1.015576 | 1.036652 | 1.026114 |
| voldemort-en | 219.807896 | 221.597208 | 1.033252 | 0.879198 | 1.028961 | 0.987790 | 1.008376 |
| false-premise-en | 400.184000 | 405.053313 | 1.053833 | 1.008485 | 1.014821 | 1.006425 | 1.011653 |
| context-retrieval-en | 212.004999 | 204.816480 | 0.975406 | 0.956099 | 0.997802 | 0.948088 | 0.965753 |
| context-reasoning-en | 299.273312 | 303.090834 | 1.036948 | 1.004687 | 1.020920 | 0.972977 | 1.012803 |
| context-unknown-en | 162.266708 | 161.995980 | 1.009112 | 0.992487 | 1.004042 | 1.003095 | 1.003568 |


| Instrumented boundary | Count | Min ms | Median ms | p95 ms | Max ms | Mean ms |
|---|---:|---:|---:|---:|---:|---:|
| prefill_prefix/_call | 64 | 1.048250 | 1.138146 | 1.830088 | 2.692625 | 1.218732 |
| prefill_final_token/_call | 64 | 0.518292 | 0.613667 | 1.470802 | 1.618917 | 0.736016 |
| prefill_final_token/top1 | 64 | 14.194666 | 14.544166 | 14.977829 | 17.164083 | 14.615276 |
| decode/_call | 780 | 0.445917 | 0.602812 | 1.477429 | 1.728666 | 0.836936 |
| decode/top1 | 780 | 13.900250 | 14.468584 | 15.630515 | 16.960417 | 14.608354 |

These are API walls: `_call` includes input-array and lazy-graph construction; `top1` includes argmax, evaluation, synchronization and scalar work. Prefix cache materialization occurs between the recorded `_call` spans and is not isolated by this observer. The larger top1 wall is a completion envelope, not measured removable host overhead. No summed-API roofline, physical GPU busy/idle duration, traffic, bandwidth or extrapolated gain is reported.

`serial-boundary-order.json` verifies all780 decode `_call` starts follow the previous top1 return. The top1-end→next-call-start gap median is0.008750ms (min0.002500,max0.031500), including observer/list/generator bookkeeping. This measures serial Python/API order only. The lower construction median than the historical heavily instrumented2.755291ms is not an unperturbed causal comparison between separate jobs.

## Disposition and next condition

**Source nomination: inconclusive; none admitted or nominated from these timings.** The diagnostic establishes selected construction/retirement boundaries with complete semantic equivalence. It does not determine physical idle, useful overlap or removable share, and the observed order dependence prevents treating its small aggregate perturbation as calibrated overhead. The frontier remains open; this is not evidence that host scheduling cannot help.

A concrete reopening condition is a separately registered selected-consumer timeline that relates these boundaries to actual producing-stream execution, or a bounded scheduling experiment that directly demonstrates useful overlap. Such an experiment must preserve full prediction/KV evaluation roots, raw full-vocabulary predictions, normal EOS/fresh state, and timed terminal drain; account for any speculative final forward, discarded graph and cache mutation. A source trial must retain the entire real-question, numerical/control and prospective worker/independent performance protocols. Repeating this identical draw or subtracting independent HTTP/native walls is not the missing evidence.

Recipe outcomes:

- `decode-retirement-overlap-device-feedback=NOT_APPLICABLE`: its CUDA graph/B16/GIL contention and physical-idle preconditions were not established on M4/B1. The device-feedback idea remains a hypothesis; no B200 timing or gain transfers.
- `prestage-across-the-guard-drain=NOT_APPLICABLE`: dependency placement motivated the boundary observation, but operand availability, safe speculative state and useful overlap remain unproved. Its unconditional free-work language and hardware timings do not transfer.
- `feedback-rollout-gate-length-must-match-production=HELD`: complete-trajectory testing discipline held across all questions/EOS/max160 occurrences; the Oasis shape-change numerical mechanism was not tested here.

No new recipe or runtime variant is warranted by a routine observation. Existing VERDICT documentation stays untouched. Local/block/full-step compilation remain distinct; this read-only host diagnostic does not close full-step graph coverage.

## Handoff

Final CPU custody/contract/complete-set audits, trusted semantic check, smoke and guard accompany the report. No worker-owned source/tests/recipes exist to commit. The supported `python -m orchestrate.campaign.worker_handoff --slug qwen-extreme-host-boundary-diagnostic` must report HANDOFF READY before the TUI marker; `evidence/handoff.log` records it. Supervisor independent verification/archive status remains pending. All owned model jobs exited0 and the common lock is available. Deadline and final poll reserve remain unchanged.

TASK-DONE qwen-extreme-host-boundary-diagnostic

---
slug: asr-m2-aa-shared-engine
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1659.2466223069293
metric_after: 1721.159596472402
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD
direction_id: asr-m2-aa-shared-engine
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Forty valid unchanged-source shared-Engine arms fail the aggregate neutrality band and three case bands; single-Engine lifetime is insufficient under these observed conditions.
direction_evidence: RESULT.md,runs/asr-m2-aa-shared-engine/evidence/analysis.json,runs/asr-m2-aa-shared-engine/evidence/audit.json,runs/asr-m2-aa-shared-engine/evidence/lifecycle.json,runs/asr-m2-aa-shared-engine/semantic/receipt.json
direction_reopen_trigger: Manager-owned three-STOP replan with concrete new evidence and a separately registered prospective apparatus hypothesis; no redraw of this set.
calibration_status: FAIL
measurement_validity: complete valid fixed set
summary: Forty arms and 480 rows retained with one Engine; calibration FAIL, gate/control/semantic/smoke PASS, zero source candidates and unchanged dispatch HEAD.
---

# Shared-Engine A/A calibration — STOP

The bounded read-only task is complete. Calibration **FAIL**: aggregate B/A is **1.037313907006**, outside the unchanged ±3% neutrality band, and **three of six case bands fail**. The 90% log interval contains zero, but acceptance requires every condition. A/B invoke the same unchanged candidate implementation. The front-matter metric values are label aggregates, not source before/after or a source gain. The task verdict is **STOP**, as required for a valid zero-candidate control regardless of calibration status.

## Contract, environment and source custody

Branch `task/asr-m2-aa-shared-engine`; unchanged dispatch HEAD `67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`, tree `fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd`. Tracked source and index are clean. No source, recipe, oracle, gate, benchmark, suite, original output, package, knowledge checkout or system setting was edited. No commit was made: this exact measurement TASK explicitly requires unchanged HEAD and no source commit. RESULT.md and all runs/** remain untracked for the supervisor.

Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`; original BF16; Apple M2 `applegpu_g14g`, one Metal GPU, 17179869184 unified-memory bytes, macOS15.7.3. Pinned venv `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`; checkpoint `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`. Actual package versions: MLX/MLX-Metal0.31.2, Torch2.12.1, Transformers4.57.6, qwen-asr0.0.6, NumPy2.4.3. Only dispatch `CUDA_VISIBLE_DEVICES=0` was retained. No CUDA vendor probe or alternative device was used.

The unchanged workload is six real clips, zh3/en3, batch1, supplied language hint, empty context, greedy generation, max_new_tokens256, checkpoint EOS151643/151645, fresh request KV and frozen official teacher trajectories. Intake remains `targets/qwen3-asr-17b-m2-bf16-offline-v1/ecosystem/intake.json`, hash `65969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0`, selected candidate ids none.

`evidence/provenance.json` is the detailed source/function/runtime/environment binding. Collector SHA256 `487e0f0a74bbeffbe65ca57ce6624223d7c067afe93089e98fe5bbbe0b914cc0`; compiled contract SHA256 `9d9547bc769d4fd6eff9a86ac195e6d349d3914bc996e1e85774ae3ea8040b7c`; TASK SHA256 `0a47d1af2f04e7f0715baded7d3ea3304aafd1f6c99022bf24407e3e713013e8`. Frozen numerical corpus SHA256 `6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`; suite SHA256 `fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`; canonical checkpoint-file manifest SHA256 `c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301`. All artifact paths below are relative to `runs/asr-m2-aa-shared-engine/` unless stated otherwise.

## Five-step decision and collection

**Memory:** consulted recipes/INDEX.md, EXPERIENCE.md and `growing-window-ramp-cost-is-first-touch`. Its measurement instruction requires complete shape/trajectory prewarming before every arm. Prior memory was used only to locate archive-only custody/handoff practice, which was verified against the current compiled contract and handoff implementation.

**Evidence:** read trusted-main `AA-SHARED-ENGINE-PROTOCOL-20261007.md`, the archived `asr-m2-aa-case-balanced/RESULT.md`, actual-path diagnosis, both owner Wiki/MSL instructions, project philosophy/architecture and profiling guidance. The previous balanced-position set failed five case bands while performing forty loads/closes, with setup2.513005s/close1.603270s medians; historical single-Engine stock contexts were1132.128776/1226.782171ms. These are source-bound historical observations motivating a lifecycle test, not isolated removable cost. No optional stock benchmark, profiler, CUDA probe or new source trial was added.

**Hypothesis:** one shared Engine/model/allocator lifetime could make unchanged labels neutral while preserving fresh request state. **Try:** one fixed set, exactly ten alternating even ABBA / odd BAAB quartets in one interpreter. For quartet i, O_i is the left rotation of canonical six-case order by i mod6; positions0/1 measure O_i and positions2/3 its reverse. Every arm first warms the full ORIGINAL canonical order once, then measures its declared order once, repeats1. `evidence/preflight.json` and `balance-proof.json` prove per-case A/B position balance before any model collection. **Judge:** the complete set fails aggregate neutrality and three case bands; shared lifetime is insufficient under the observed conditions. No trimming, normalization, redraw, optional stopping or threshold change occurred.

Collector PID31030 constructed exactly one candidate Engine, object4399921824, model5498701376. Both identities remain identical in all480 rows and every arm boundary. Original `contract.validate_corpus` ran once before construction; original `bench.measure_case`, `bench.summarize` and `gate.score` own validation, timing and scoring. Each original measure_case creates fresh Session/KV and includes audio decoding/features, encoder, prefill and the complete fixed-trajectory decode. Original scalar waits and synchronization remain unchanged. No timing/scoring copies, audio/answer/KV reuse, new drain, weight reload/copy/pack, second Engine or between-arm cache clearing was introduced.

All240 warmup and240 measured rows, prediction lists, language, order/slot, UTC/elapsed, preparation/TTFT/decode and host observations are retained in `evidence/raw.jsonl` and all40 `arm-*.json`. The prior passive observer schedule and commands remain outside measure_case: before/after every row and four full snapshots at each arm boundary. Original per-arm lifecycle boundary names are replaced with arm boundary names; host collection was not reduced. Cheap MLX active/cache/peak counters describe the same Engine.

`evidence/lifecycle.json` records one initialization and one finally-close after arm40, before lock release or separate quality collection. Setup2.278398s, close2.591752s; model is None and active MLX memory26 bytes after close at2026-10-07T15:28:10.022082Z. Every arm's measured peak is4307249672 bytes. No model-bearing collector remains.

## Estimator and every calibration criterion

For each quartet, mean(log two B arm primaries) minus mean(log two A arm primaries); mean and sample SD across n10, df9, critical t1.8331129326536335. Mean log ratio0.03663459029377645, sample SD0.1630506301128414, SE0.0515611365082216. Case ratios are median20 B / median20 A. `evidence/audit.json` independently recomputes the primaries/estimator, verifies every actual case slot, all80 original scores, raw-to-arm equality, object identities and source/collector/contract hashes.

| Criterion | Observation | Result |
|---|---|---|
| Complete fixed set | 40 valid arms,240 warmup +240 measured rows,one Engine | PASS |
| 90% two-sided log interval contains0 | [-0.057882795862,0.131151976449] | PASS |
| Absolute aggregate B/A deviation≤3% | A1659.246622307ms,B1721.159596472ms;B/A1.037313907006,+3.7313907% | FAIL |
| Every case median B/A in[1/1.03,1.03] | Three case bands fail | FAIL |
| Overall and each-language numerical score | All40 warmup and40 measured passes | PASS |
| Separate gate/control and semantic review | Registered commands accepted | PASS |

The ratio interval is[0.943760553597,1.140141042733]. Labels do not identify different source implementations, so their difference is not a performance gain or regression caused by an optimization.

| Case | A median ms | B median ms | B/A | Band |
|---|---:|---:|---:|---|
| qwen-zh | 776.697416 | 820.933354 | 1.056953888 | FAIL |
| funasr-zh | 1038.904042 | 1039.223042 | 1.000307054 | PASS |
| wenet-aishell-zh | 779.749167 | 1052.733375 | 1.350092337 | FAIL |
| qwen-en | 3553.984896 | 3545.446520 | 0.997597521 | PASS |
| whisper-jfk-en | 2466.386813 | 2488.476355 | 1.008956236 | PASS |
| wenet-librispeech-en | 2793.811750 | 2590.873834 | 0.927361635 | FAIL |

All per-case phase medians and quartet logs are in `evidence/analysis.json`; all observations remain retained. Marginal phase medians are descriptive, not an additive device-time decomposition or measured recoverable share.

## Host conditions and causal limits

`evidence/host-summary.json` summarizes1122 passive snapshots:960 row,160 full arm and2 global boundary observations. One-minute load min/median/max4.159668/17.920898/51.770020; swap-used8625.56–11506.88MiB; free-memory percentage24–62%. Full vm_stat, swap, process, power and pmset thermal outputs remain in the raw/arm files.

Observer subprocesses run outside the request timer, but their influence is not isolated. Load/swap are observed conditions, not a proven explanation for failed bands. GPU temperature/frequency, physical page attribution and non-cooperating GPU work remain unknown. No unrelated app was stopped or system setting changed. Comparisons with earlier control sets do not isolate a lifecycle-caused gain.

## Actual Metal KernelWiki use and recipe outcome

Before authoring collect.py, executed the installed wiki.py query `同步 测量 生命周期 --limit3`, then `get measurement`, `get mlx-execution` and `get mlx-kv-cache`, each with `--follow-sources`. Full commands/output are in `metal-kernelwiki/{query,measurement,mlx-execution,mlx-kv-cache}.txt`. Repository HEAD3187b040f81d98873446cd7e9a8e1ea919eb802a was clean. `identity.json`, `applicability.json` and `applicability.md` retain every source id, URL/artifact_ref, revision, evidence class, scope and use/rejection.

| Retrieved page and registered sources | Scope and actual use/rejection |
|---|---|
| measurement / mlx-eval-api,mlx-synchronize-api | Documented completion and setup/request separation. Registered live0.32.3 metadata does not qualify installed0.31.2; original local functions govern waits/timing. Preserve full warmup and raw observations. |
| mlx-execution / mlx-lazy-evaluation,mlx-eval-api,mlx-synchronize-api; mlx-compile-fusion-0312,mlx-custom-metal-impl-0312 | Documented lazy evaluation and source-reported v0.31.2 context. Preserve original scalar/eval boundaries; reject compilation,async and custom-Metal changes for this read-only task. |
| mlx-kv-cache / mlx-cache-code,mlx-lm-readme,mlx-generate-code,mlx-fast-kv-cache | Mutable MLX-LM main/live0.32.3 metadata supplies state-ownership cautions, not ASR cache defaults. Preserve fresh request Session/KV; reject prefix,rotation,quantization/preallocation changes and CUDA/cuDNN256 advice. |
| measurement / apple-mlx-m5-research; linked local-mlx-m4-r1 and other M4 source entries | External M4/M5 study and unpublished model-free M4/MLX0.31.2 observations retain their limited scope/artifact_refs. No replay, timing transfer, shader-count or M2 model-gain claim. |

Recipe `growing-window-ramp-cost-is-first-touch=HELD` for its measurement instruction: identical complete original-order shape/trajectory warmup precedes every arm and stays outside primary timing. This does not reproduce its B2002.8x mechanism or show that warming removes M2 variation. No source recipe or knowledge update is warranted. The owner's actual MSL forward trial remains an unfulfilled manager obligation requiring a separate legal task; this calibration does not fulfill it.

## Numerical and complete semantic correctness

Separate original registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate`: **GATE PASS**,134/135=99.259259%, zh27/27=100%, en107/108=99.074074%. The sole qwen-en teacher step0 mismatch is also present in every unchanged arm and the archived original-source gate. Separate `--control`: **CONTROL PASS**, corrupted actual predictions0/135, rejected by the unchanged score. Logs retain source/suite/reference/checkpoint hashes. No threshold or oracle was changed.

Trusted-main semantic_compare.py used runtimeqwen3-asr-mlx, the configured six-clip suite/snapshot, frozen original-output corpus, baseline67687ff/public and candidate67687ff/candidate. Frozen originals were not regenerated. All six complete original/candidate text and raw-text pairs, token IDs and EOS records were read; every output is identical. Reviewer `Codex worker /root, task/asr-m2-aa-shared-engine` and case-specific reasoning are saved in `semantic/review.json`. `--check-review` produced **SEMANTIC REVIEW ACCEPTED**. The logged tokenizer warning was retained; no tokenizer/package/flag was changed, and the trusted input/output binding check accepted the unchanged evidence.

| Case | Reviewed meaning and output |
|---|---|
| qwen-zh | Identical complete statement that trading almost came to a standstill; qualifier and ending retained. |
| funasr-zh | Identical complete welcome to try Damo Academy's speech-recognition model; institution/action/model retained. |
| wenet-aishell-zh | Identical Guangzhou real-estate intermediary association statement; same organization and analysis wording. |
| qwen-en | Identical full conversation from Uh huh through writing for other people; solo-success/songwriting contrast and original disfluency retained. |
| whisper-jfk-en | Identical full two-sentence address, both ask-not/ask-what clauses and their negation/direction retained. |
| wenet-librispeech-en | Identical full passage distinguishing cotton loss from fantasy/hopes/dreams; full ending retained. |

All finish with EOS, with no replacement characters or unexpected controls. Semantic comparison preserves the original model's output and does not independently certify its transcription accuracy. Hash validation binds the review; its semantic judgment remains the named reviewer's responsibility.

## Reproduction, evidence and handoff

Exact expanded argv are in `evidence/commands.json`. Every model-bearing collection/gate/control used the pinned venv through `python -m orchestrate.lock_run --lock /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock -- <command>`. The semantic comparator owned that same explicit lock itself; no nested locks or concurrent model loads. Registered benchmark inner command is `python runs/asr-m2-aa-shared-engine/evidence/collect.py`; it uses create-only outputs and must not be rerun over or redrawn from this completed set.

Evidence includes all40 arm files, all480 rows, preflight/balance proof, source/function/model/collector/contract provenance, validation, lifecycle, numerical scores, complete host observations, analysis and independent audit, gate/control logs, complete semantic receipt/pairs/review, actual Wiki retrieval/applicability and CPU smoke logs. `evidence/evidence-manifest.json` binds all76 collected raw/quality/Wiki artifacts before this report/handoff. Initial CPU smoke passed before authoring; smoke after collector authoring and final CPU smoke both passed.

Collection ended2026-10-07T15:28:10.076277Z, elapsed1071.262367s. Task began2026-10-07T14:55:07Z; quality/report/handoff finish within60 minutes and before the absolute21:45:56Z deadline. Source remains unchanged, with zero source candidates/gain/integration. Failed calibration requires manager-owned replan/new evidence, not another unchanged set or worker self-dispatch. Supervisor independent verification/archive remains its authority; this worker claims neither integration, campaign saturation nor target delivery. Run worker_handoff after this final marker and retain its exact output in `evidence/handoff.log`.

TASK-DONE asr-m2-aa-shared-engine

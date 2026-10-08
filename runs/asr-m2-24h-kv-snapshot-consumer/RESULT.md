---
slug: asr-m2-24h-kv-snapshot-consumer
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 2898.2783432896817
metric_after: 2898.2783432896817
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prestage-across-the-guard-drain=NOT_APPLICABLE
direction_id: asr-m2-24h-kv-growth-prestage
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Four snapshot pairs,12complete requests,28exact growth snapshots and224original-consumer calls pass; complete consumer layer medians1.375458..3.840084ms are diagnostic only; safe overlap and source gain remain untested.
direction_evidence: RESULT.md,runs/asr-m2-24h-kv-snapshot-consumer/evidence/snapshot-controls.json,runs/asr-m2-24h-kv-snapshot-consumer/evidence/capture-proof.json,runs/asr-m2-24h-kv-snapshot-consumer/evidence/replay-status.json,runs/asr-m2-24h-kv-snapshot-consumer/evidence/analysis.json,runs/asr-m2-24h-kv-snapshot-consumer/evidence/source-assessment.json
direction_reopen_trigger: Manager must separately register any source prestaging trial with explicit submission/completion,original greedy EOS,ownership and harmless unused-buffer proofs plus a qualified source-bound performance protocol; this complete fixed diagnostic set must not be redrawn.
summary: Complete immutable-descriptor diagnosis with all224original-consumer replay calls and fresh gate/control/semantic PASS; mandatory STOP archive_only defaultOFF,unchanged stock source and no gain claim.
---

Completed the bounded diagnostic as **STOP / TESTED_STOP / archive_only / defaultOFF**. The new snapshot observer preserved every required original growth-return value and actual live-view alias through later original appends. All **224 original-consumer replay calls** completed and passed their online output/input proofs. This closes the missing observation in this task; it does not establish an optimization, safe asynchronous overlap, calibrated performance, general apparatus qualification or scientific saturation.

HEAD remains **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**, exactly the immutable dispatch base. No tracked file changed and no source or empty commit was created, as TASK explicitly requires. Diagnostic helpers and bounded evidence reside only under runs/asr-m2-24h-kv-snapshot-consumer/. RESULT.md and runs/** remain uncommitted for supervisor custody. No runtime variant or recipe was added; new VERDICT docstrings are therefore inapplicable. Independent supervisor verification and archival remain the supervisor's work.

All evidence paths below are relative to runs/asr-m2-24h-kv-snapshot-consumer/. Exact command arguments and environment are in evidence/execution-custody.json and evidence/quality-receipt.json; raw captured tensors are external URIs in evidence/tensor-manifest.json.

**Memory -> evidence -> hypothesis -> try -> judge.** Read the compiled task first, then TASK, philosophy/architecture, trusted third-three replan, snapshot-observer and growth-prestage reviews, pinned upstream files, predecessor capture/proof/analysis, path-profile evidence, host-envelope evidence, constant original-consumer helper and named recipe. Prior ASR memory guided fixed-set preservation and mandatory canonical handoff; current source and observations determine this result. evidence/prior-inspection.json binds the historical inputs, and evidence/decision-protocol.md records the decision.

The earlier profile placed decode at71.954..76.216percent of raw request wall time in two unchanged-source contexts, not GPU-busy share. Its original KV construction medians0.078125..0.080438ms did not include completed device work. The predecessor retained28growth states but ordinary wrappers followed the later row257update, invalidating56full-tail/alias checks and permitting zero replay calls. The one live hypothesis here was that shallow descriptor snapshots taken at original source boundaries retain the full growth state and actual live aliases without evaluated value copies. The four control pairs and real full-request captures support that hypothesis for this exact M2/MLX0.31.2 context. No alternate mechanism, second matrix run, second C draw or U process was used. The predecessor U/C set and all its failed evidence remain unchanged.

**Skills and source basis.** Used the installed Metal KernelWiki skill and its README/workflow; Wiki revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**. Exact query: `python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query 'MLX KV cache lazy evaluation memory' --limit 5`. Retrieved `mlx-kv-cache`, `mlx-execution`, `measurement` and `mlx-async-evaluation`, each with `get <page> --follow-sources`; evidence/wiki-use.json records every argv and evidence/wiki-*.txt retains full output. Source IDs include mlx-cache-code, mlx-fast-kv-cache, mlx-lazy-evaluation, mlx-eval-api, mlx-synchronize-api, mlx-async-eval-api and mlx-eval-implementation-0312. These are documented/source-reported mechanisms, with mutable newer documentation explicitly separated from installed behavior. The registered M4 measurements and CUDA-specific cache conditions were not transferred to M2. Also read and followed the repository profiling skill's target-specific and complete-consumer measurement boundaries; no CUDA profiler/vendor probe was appropriate or run.

Pinned MLX revision68cf2fddd8de5edd8ab3d926391772b2e2cedad8 has Python `__copy__` returning a separate `mx::array(self)` wrapper; default C++ copy construction retains the shared descriptor, whereas original slice `__setitem__` calls `overwrite_descriptor` on the original wrapper. The installed array.h exactly matches the pinned SHA256 **2afde69d4e1a00d6526b2127620e28f04b1a52e61873b9a708ac836ff8a1a57c**. Pinned Full/Scalar-copy and concatenation sources support allocation/copy reasoning, but source alone is not installed execution proof. evidence/pinned-source/, evidence/source-binding.json and the runtime controls preserve the boundary. No package, knowledge or system setting changed.

**Target, controls and fixed collection.** Qwen/Qwen3-ASR-1.7B revisiond69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2/applegpu_g14g,17179869184 unified-memory bytes, macOS15.7.3, MLX0.31.2, torch2.12.1, transformers4.57.6 and qwen-asr0.0.6. Used the prescribed venv and model directory with dispatch-only CUDA_VISIBLE_DEVICES=0. Every MLX/device/model command held /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock through lock_run; trusted semantic collection owned the same lock without nesting.

CPU smoke passed before controls. The existing four same-itemsize uint16 CPU-view storage-observer controls passed once in preparation. The one new BF16 matrix used actual full[1,8,512,128]/live[1,8,257,128] geometry, deterministic head-wise nonzero prefix, row256=16, zero remaining tail, then the original slice-assignment form writing row257=32. CPU-evaluated, CPU-lazy, GPU-evaluated and GPU-lazy pairs all passed: ordinary references followed the later state and were rejected as snapshots; copy.copy gave a distinct wrapper retaining every old full bit; the actual original live view matched first257rows and aliased the snapshot with matching pointer/strides/offset. No replacement live view or value-copy snapshot was used. Full control code, inputs, metadata, outcomes and memory are in snapshot-controls.py/json and bf16-observer/.

Helpers, plan, protected source, target files and controls were frozen before collection. Preparation/model start was dispatch+290.419seconds, within20minutes and with3609.581seconds remaining to the65minute collection cutoff. The sole C child completed123.124seconds later and exited0. Original public Engine warmed the six canonical cases once, then measured the six once in forward order: **6warmup+6measured=12complete requests**, each with fresh KV. Original validate_corpus, measure_case, summarize and score remained unchanged. Source tracing ran only during the measured pass and made shallow wrapper copies at original call/return boundaries; no evaluation, GPU copy or synchronization was inserted into the forward. No host-envelope library or profiler was loaded.

The six real clips, language hints, empty context, original trajectory, greedy production policy, max256 and EOS151643/151645 remain fixed. C is instrumented diagnostic timing. Its primary is **2898.278343290ms**. RESULT before/after both equal that one C value because source is unchanged and no gain was measured. The historical U value is not paired or combined with C.

| Case | Official teacher tokens | C request ms | C TTFT ms | C decode ms |
|---|---:|---:|---:|---:|
| qwen-zh | 8 | 1930.787167 | 1374.603167 | 556.184000 |
| funasr-zh | 12 | 1790.966541 | 953.223750 | 837.742791 |
| wenet-aishell-zh | 7 | 1350.494209 | 851.654834 | 498.839375 |
| qwen-en | 45 | 5798.879083 | 2011.142333 | 3787.736750 |
| whisper-jfk-en | 27 | 4767.447750 | 1773.852250 | 2993.595500 |
| wenet-librispeech-en | 36 | 4590.880125 | 1151.468792 | 3439.411333 |

Every prediction and phase time, including preparation, remains in evidence/C.json. Both warmup and measured passes score134/135. The qwen-en official trajectory has45tokens, while fresh original/candidate greedy output has46; these are distinct protocols and neither was altered.

**Actual values, storage and original consumer.** All28unique qwen-en layers were captured at decode43, offset256->257, capacity256->512, with actual new K/V[1,8,1,128]. The complete requests continued through the later original append. evidence/capture-coverage.json records wrapper identities, exact boundaries, source lines and shapes for all280snapshots. evidence/capture-proof.json verifies every element of56full arrays: old256rows unchanged, row256equal to the actual new projection, all255tail rows zero, and actual returned257row views matching the full prefix and aliasing at relative byte offset0 with matching strides. All56padding arrays have shape[1,8,256,128], BF16, zero bits and physically accessible backing distinct from the old-prefix and final-full owners in this observed context.

The same-itemsize BF16-to-uint16 CPU view and retained DLPack export owners provide pointer/stride/offset/span evidence after original completion. No direct BF16 export, numeric cast or contiguous value copy supplies storage proof. Observer owners were released after audit. CPU parsing of the external safetensors independently verifies every saved value; serialization does not establish aliasing. The28external files total147053116bytes and have URI/hash/size/producer/reproduction records. No tensor payload was placed in Git.

For each layer0..27, a fresh original cache object received the captured ready prefix and actual ready projected K/V. The unchanged original bound update_and_fetch was timed through evaluation of both full arrays and original returned views plus synchronization of its default GPU stream. Setup, input materialization, export, proof and disposal stayed outside that interval. Zeros and concatenation remained inside the original consumer. **3warmup+5measured per layer =84warmup+140measured=224calls**; all full-output/live-alias checks and input-bit immutability checks passed. evidence/replay-completions.jsonl preserves immediate completed intervals, evidence/replay.jsonl every online proof, and evidence/analysis.json all layer statistics and raw five-sample lists.

Layer medians range **1.375457970..3.840084071ms**; all140measured samples range **1.089249970..31.713083968ms**, without trimming or selection. These intervals include host construction, evaluation and waiting. They are not pure GPU time, padding-only cost, additive request headroom or a prediction of E2E savings. Retained actual inputs and snapshot ownership can alter donation/lifetimes relative to an unobserved request.

Logical retained payload, computed by exact address/stride element-interval union without double-counting live/full aliases, is **117555200bytes**. MLX active bytes: after load4076133640; after requests/audit/before and after replay4194393370; before engine close4076133658; after close26 with cache0. Peak4698463496bytes. Per-capture entry/return counters and full allocator records are retained. Logical payload, allocator counters, accessible storage and physical traffic are different quantities; no shader count or unobserved allocation schedule follows from them. The diagnostic child exited before quality.

**Dependency judgment and recipe.** Batch/head/dimension/dtype, append count and growth capacity determine shape-only padding before the next token value. The old-prefix descriptor already exists, but its lazy device production may still await evaluation. New embedding and projected K/V depend on the actual prediction and EOS decision. Original item() triggers lazy evaluation and waits; there is no demonstrated existing active-overlap interval. Materialized zero arrays and completed original-consumer timing do not establish useful overlap or harmless unused-EOS work. Thus **prestage-across-the-guard-drain=NOT_APPLICABLE** to adopting a prestaging optimization here. The recipe changed the decision by requiring these unproved conditions, rather than inferring benefit from zero materialization. The direction is not abandoned.

One manager-owned possibility is a separately registered shape-only padding prestage feasibility trial preserving the original growth consumer/capacity and real greedy/EOS decision, with explicit submission/completion, ownership and harmless unused-buffer disposal proofs before any performance comparison. No such schedule was implemented or dispatched here. Detailed observed/source/inferred/unknown separation is in evidence/source-assessment.json. No new portable recipe is justified by this diagnostic alone.

**Fresh quality and handoff.** After the C child exited, the exact registered candidate command printed **GATE PASS**,134/135=99.259259percent, zh27/27,en107/108; warmup->measured->fresh gate remains134/135. The unchanged known qwen-en teacher step0mismatch is retained. The separate registered corrupt control printed **CONTROL PASS**, rejecting0/135agreement. Gate/control logs and sequential argv/PID/start/end/exit receipts are retained.

Trusted semantic collection compared this exact unchanged HEAD against the campaign frozen originals. Reviewer **Codex worker asr-m2-24h-kv-snapshot-consumer** read all six complete decoded/raw pairs and recorded substantive reasons and full excerpts. All text, token IDs and EOS match: qwen-zh preserves 几乎; FunASR preserves 达摩院 and the full invitation; AISHELL preserves the original fragment; qwen-en preserves weak solo reception versus successful writing for others and original awkward but and; JFK preserves ask not and the citizen/country reversal; LibriSpeech preserves cotton versus fantasy/hopes/dreams and the complete ending. No original ASR error was reclassified as a new regression. semantic/ retains full pairs, outputs, review and receipt. Canonical check-review printed **SEMANTIC REVIEW ACCEPTED**; its command/receipt/log are in evidence/semantic-check-*.

Initial, controls, precollection and final smoke all passed. Source guard passed, with protected oracle/judges untouched. evidence/completion-audit.json binds the requirement-by-requirement completion checks; evidence/worker-handoff.log records the canonical handoff outcome. The worker completion marker is emitted only after HANDOFF READY. All requested collection is complete; no source performance admission or target delivery is claimed.

TASK-DONE asr-m2-24h-kv-snapshot-consumer

---
slug: asr-m2-24h-shared-source-pair
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: numerical and semantic quality unchanged; descriptive qwen-zh median B/A 1.059509528 exceeds 1.03; apparatus unqualified
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 3125.1346658856082
metric_after: 3094.177168730007
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=NOT_APPLICABLE
direction_id: asr-m2-24h-shared-source-pair
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact source comparison completed all40arms with shared707parameter backing and full quality PASS; upper95percent log bound0.004544723 is positive and qwen-zh ratio1.059509528 exceeds1.03; no stable gain or apparatus qualification.
direction_evidence: RESULT.md,runs/asr-m2-24h-shared-source-pair/evidence/analysis.json,runs/asr-m2-24h-shared-source-pair/evidence/ownership.json,runs/asr-m2-24h-shared-source-pair/evidence/collection-audit.json,runs/asr-m2-24h-shared-source-pair/evidence/semantic-check.log
direction_reopen_trigger: A separately qualified prospective apparatus anchor and a separately registered source-bound comparison with fresh independent confirmation; preserve this complete set without redraw or relabeling.
summary: Completed fixed40arm exploratory stock versus exact19b7 comparison and quality chain; mandatory STOP defaultOFF archive_only with no gain admission.
---

Completed the bounded task on candidate **d21677f55375e11e3fc1ca44804bac1421a8ceb8**, stock dispatch base **b63d5d6f236303834d81efe21fad8ef46ecc9a3a**. Exactly `engine.py`, `mlx_model.py` and `msl_residual_rms.py` were restored byte-for-byte from **19b7f552c76ea465ba1e08e8a251bbaa76cb487c** and committed once. No source commit followed measurement or semantic collection. The implementation is correct for the tested target. The disposition is **STOP / archive_only / defaultOFF**: `Engine` still defaults to `public`; explicit `candidate` selects the restored prototype. No accepted speedup, source integration, delivery qualification or scientific saturation is claimed.

All evidence links below are under `runs/asr-m2-24h-shared-source-pair/`. `RESULT.md` and every `runs/**` artifact remain uncommitted for the supervisor. Independent verification and archival belong to the supervisor and are not claimed as worker results.

**Memory → evidence → hypothesis → try → judge.** Read the compiled contract first, TASK, philosophy and architecture, recipe index, EXPERIENCE, profiling skill and all four task recipes. Prior memory located calibration and handoff pitfalls; current source and preserved artifacts were then inspected. `evidence/decision-protocol.md` records the five steps before timing. The tested hypothesis was that the corrected shared-weight observer and a prospectively enlarged allocation could complete the unchanged40arm comparison. No new kernel geometry, precision, workload or runtime refinement was attempted.

The prior source-pair archive at `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/runs/asr-m2-10h-shared-weights-source-pair/` was read, including RESULT and `evidence/evidence/{collect.py,plan.json,ownership.json,source-view-precheck.json,terminal.json}`. `evidence/prior-inspection.json` records the exact hashes and29/40 incomplete state. The old12/40 comparison,29/40 comparison, eight historical failed controls and later zero-sample observer STOP remain unchanged. No old sample was imported. A zero-sample preparation failure is not called a neutrality failure.

The phase0 review and `source-pair-budget-diagnosis.json` supply budget evidence only:38.297581minute arithmetic projection and65.444218minute slowest-quartet envelope. Prior full-step host-construction fractions1.387–4.278percent and graph/MSL reachability are diagnostics, not calibrated recoverable E2E wall share. No profiler-derived GPU-busy share, physical launch count or causal thermal/interpreter explanation is available. The task expressly reuses prior capability by exact source identity instead of another expensive capture.

**Source and environment.** Target: Qwen/Qwen3-ASR-1.7B revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, original BF16; Apple M2 `applegpu_g14g`,17179869184 unified-memory bytes, macOS15.7.3. Recorded packages: MLX0.31.2, torch2.12.1, transformers4.57.6, qwen-asr0.0.6. Used the prescribed venv `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv`, model directory `/Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B`, dispatch lease `CUDA_VISIBLE_DEVICES=0` and global lock `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. No packages, system settings, judges, frozen originals or suite were changed.

Six real clips remain language-hinted, empty-context, batch1, greedy max256, checkpoint EOS151643/151645, fresh request KV and frozen official teacher trajectories. Full request timing is unchanged `bench.measure_case`: audio/features through encoder, prefill, fixed-trajectory decode and completion synchronization. Model load, immutable corpus validation and original warmup stay outside request timing. No cached request/audio/features/encoder outputs/answers or reused KV were introduced.

`evidence/reused-capability.json` and `capability-summary.json` verify exact source hashes against archived primitive/full-step/growth/actual-MSL evidence. Reused evidence includes23/23 TG256 primitive checks and production/lifted passes with129 complete decode calls,168 prefill consumer calls and six fresh28-layer cache resets; all56 KV arrays and native capacity growth are covered by those archived proofs. They establish source capability and correctness, not current latency or one physical GPU kernel. External tensor/binary objects remain outside Git; their existing `external-objects.json` manifest is hash-bound in the reuse record. No new large tensor artifacts were created.

**Corrected observer and full source prechecks.** Read the manager's BF16 observer review, probe and pinned sources at MLX commit `68cf2fddd8de5edd8ab3d926391772b2e2cedad8`. The pinned CPU `View::eval_cpu` same-itemsize branch preserves strides and shares its buffer; the ndarray exporter uses evaluated data and strides. BF16 direct export remains unsupported. Public view docs do not guarantee general aliasing, so no general view claim is made. Source copies, URLs and hashes are retained under `evidence/bf16-observer/`.

Repeated all four model-free CPU checks: same object and independent transposes of one backing accepted; distinct equal arrays and distinct equal transposes rejected; original bits unchanged. Then audited **every actual707BF16 parameter**, including three independent convolution transpose pairs. Each view has4076104960 logical parameter bytes. All names, shapes, dtype, logical indexing, storage and values match.704 pairs use exact array-object identity; three use retained original/CPU uint16-view/export owners with equal pointer, shape and strides and bit equality. Both checkpoint shards materialized exactly once through the original construction-scoped load cache; `mx.load` was restored and cache references released before requests. No second checkpoint payload, cast, contiguous-copy or independent-load fallback was used.

After constructor A and B, active MLX bytes were identically4698463496 and peak5009641276. After loader release and observer audit, active4076133640, cache933507636, peak5009641276. Six export-owner sets were released before requests. `ownership-progress.json`, `parameter-audit.jsonl` and `ownership.json` retain the full audit. Both model views closed in `finally`; after close active114714bytes/cache0. Model weight backing was released before the separate quality jobs.

A executes stock/public in `asr_source_pair_a`; B executes exact19b7/candidate in `asr_source_pair_b`, including original relative MSL imports. Only byte-identical protected reference/contract dependencies are aliased. `source-selection.json` records actual classes and selections; its legacy source-binding loader string is retained verbatim while the actual namespace/source mappings are proved separately. No hot-method rewrite occurs.

All twelve complete greedy original/source-view pairs were saved and read before timing. Tokens, full raw/decoded text and EOS match the campaign originals exactly. `source-view-review.json` has a named reviewer and case-specific reasoning. This is apparatus source-selection evidence; the separate canonical semantic collection also completed.

**Frozen collector and budget.** `evidence/collector-diff.patch` records the changes from the corrected archived collector: BASE changed to this dispatch pin, deadline35→95minutes, and the TASK-required complete-pair review plus remaining75minute prerequisite before `timed_set`. Output paths already derive from the copied collector location. Source namespaces, construction cache, observer, plan, scoring and analysis formulas are unchanged; `collector-invariants.json` verifies their AST identity. The pre-timing review wait occurs only in preparation. Collector SHA256: `b0e9920a9399844ad0439da5e5f285a2584aebd625289a80e3c3ee318ed0cbd3`; plan and collector were frozen read-only before timing.

Dispatch:2026-10-08T12:36:27Z. All preparation/review completed at12:45:00.237Z,513.249seconds after dispatch, with5186.763seconds remaining to the14:11:27Z collection cutoff; required minimum4500seconds passed. First arm started12:45:00.256Z; last arm ended13:14:40.034Z; fixed draw took **29.662954minutes**. Terminal cleanup completed13:14:44.527Z with exit0,38.292minutes after dispatch, before the95minute cutoff. The120minute hard limit is14:36:27Z; no quality reserve was consumed by extra exploration. Canonical quality, review and report follow collection; no extra unpaired benchmark or A/A draw was run.

The one locked interpreter completed10position-balanced quartets: even ABBA, odd BAAB; rotate cases by qmod6, forward at positions0/1 and reverse at2/3. Each arm warms all six canonical cases once and measures all six once: **40arms,240warmup rows,240measured rows**. Every measured and warmup arm passed the unchanged scorer134/135. Raw predictions, orders, phase latencies, selections and identities are retained in `raw.jsonl` and forty `arm-*.json` files. Host observations occur before/after only. No trimming, normalization, redraw, optional stopping, old-sample reuse or partial-set continuation occurred.

**Comparative result, descriptive only.** Label aggregate primaries are **A3125.134665885608ms → B3094.177168730007ms**, B/A **0.9900940277890941** (point estimate0.990597percent lower). For each quartet, d=mean(logB)−mean(logA). Across n10: mean **−0.009955362798843303**, unbiased sampleSD **0.025013896631680594**, SE **0.007910088651212462**, df9, t **1.8331129326536335**. Mean±tSE is **[−0.024455448603817605,+0.004544723006130997]**; exponentiated interval **[0.9758411630362493,1.0045550659223594]**. This is the two-sided90percent interval, with its upper endpoint also the required one-sided95percent upper bound. The upper log bound is positive, so the descriptive stable-gain condition fails. Six quartets favor B and four favor A.

| Quartet | Order | Log B/A | B/A | Sign |
|---|---|---:|---:|---|
| 0 | ABBA | -0.001183800339 | 0.998816900 | B lower |
| 1 | BAAB | -0.046839165467 | 0.954240860 | B lower |
| 2 | ABBA | -0.033251669642 | 0.967295090 | B lower |
| 3 | BAAB | +0.010709527454 | 1.010767080 | B higher |
| 4 | ABBA | -0.010530021128 | 0.989525225 | B lower |
| 5 | BAAB | +0.006834835710 | 1.006858247 | B higher |
| 6 | ABBA | +0.009302587651 | 1.009345991 | B higher |
| 7 | BAAB | +0.029548101612 | 1.029988978 | B higher |
| 8 | ABBA | -0.036085658802 | 0.964557667 | B lower |
| 9 | BAAB | -0.028058365037 | 0.972331615 | B lower |

Per-case values are each label's20-sample medians, with the unchanged descriptive3percent regression guard:

| Case | A ms | B ms | B/A | ≤1.03 |
|---|---:|---:|---:|---|
| qwen-zh | 1838.934166 | 1948.368271 | 1.059509528 | FAIL |
| funasr-zh | 2001.599125 | 2021.957875 | 1.010171243 | PASS |
| wenet-aishell-zh | 1927.750896 | 1896.583563 | 0.983832282 | PASS |
| qwen-en | 6139.732021 | 6201.379354 | 1.010040720 | PASS |
| whisper-jfk-en | 4377.910833 | 4399.661354 | 1.004968242 | PASS |
| wenet-librispeech-en | 4838.842083 | 4799.161229 | 0.991799514 | PASS |

`qwen-zh` exceeds the guard at1.059509528. Phase medians remain in `analysis.json`; they are not additive whole-request explanations. Even if both descriptive criteria had passed, the unqualified apparatus and mandatory task disposition would prohibit admission. No positive effect-size floor was introduced. `audit_collection.py` independently recomputed all arm scores/primaries, n10 statistics, per-case ratios, counts, orders, source/collector binding and lifetimes from saved data: **COLLECTION AUDIT PASS307**. This CPU audit is not independent supervisor verification or apparatus qualification.

**Fresh exact-commit quality.**

| Check | Current evidence |
|---|---|
| Numerical gate | `GATE PASS`,134/135=99.259259percent; zh27/27,en107/108; qwen-en prefill step0 is the same baseline mismatch |
| Prior stock → candidate numerical quality |134/135→134/135; fresh measured A and B arms also each134/135 |
| Corrupt control | `CONTROL PASS`, corrupted0/135 rejected |
| Canonical semantic collection | All six complete outputs/tokens/EOS identical against this campaign's frozen b63d5d6 originals |
| Agent review | Named full-pair review; `SEMANTIC REVIEW ACCEPTED` |
| Source guard | `guard: PASS`, judges/oracle unchanged from exact dispatch base |
| Smoke | PASS before restoration, after restoration, collector preparation and final source |

Exact quality commands are in `evidence/quality.sh`: registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` and `--control`, each under `orchestrate.lock_run`. Trusted-main `orchestrate/semantic_compare.py` uses runtime `qwen3-asr-mlx`, frozen reference `$ENGINETAILOR_SEMANTIC_REFERENCE`, baseline b63d5d6/public, candidate d21677f55375e11e3fc1ca44804bac1421a8ceb8/candidate, pinned suite and snapshot, then `--check-review`. The semantic collector owns its lock; no nested lock was used. Exit files are0. The installed tokenizer regex warning and Metal device-info deprecation are retained in logs; no option or tokenizer was changed, and pinned prompt/token evidence validates successfully.

Reviewer **Codex /root worker asr-m2-24h-shared-source-pair** read all complete canonical pairs: near-stagnation qualifier, DAMO invitation and Guangzhou association phrase preserved in Chinese; hesitations, negations, solo-success versus writing-for-others contrast, both reciprocal JFK clauses, and sorrow/cotton/fantasy/hopes/dreams contrast preserved in English. No added claim, omission, contradiction, unreadability or damaging truncation was introduced. Full excerpts and case-specific assessments are in `semantic/review.json`; originals are regression references, not newly asserted factual gold.

**Skill and recipe dispositions.** Consumed the required `metal-kernelwiki` SKILL.md, knowledge/README.md and optimization-workflow.md. Observed knowledge Git revision **3187b040f81d98873446cd7e9a8e1ea919eb802a**, matching reviewed3187b040. Actual command: `python3 /Users/haiyan-infiniai/.codex/skills/metal-kernelwiki/scripts/wiki.py query 'MLX compile residual RMSNorm measurement' --limit 8`; then `get <page> --follow-sources` for all five required pages: msl-programming,msl-optimization,mlx-custom-rms,mlx-execution,measurement. Commands/results and applicability are in `evidence/wiki/` and `decision-protocol.md`.

Used documented/source-reported completion and stable-state principles from mlx-eval-api,mlx-synchronize-api,mlx-compilation; generated signatures/layout/BF16 lifetime from mlx-custom-metal-impl-0312,mlx-custom-metal-guide-0312,mlx-rms-metal-0312,mlx-normalization-0312. Installed0.31.2 and exact M2 source were checked. Rejected extrapolating MLX0.32.3-only options, generic MSL4.1/M5 capability, vector instructions/register residency or physical single-kernel execution. The local-msl-usage-20261007/local-mlx-custom-rms-20261007 sources are bounded M4 measurements with unpublished raw artifacts: their validation cautions apply; their speed does not transfer to M2.

All four recipe outcomes are **NOT_APPLICABLE to a new transfer/admission verdict**. `compile-fusion-of-parity-mandated-seams`: reuse immutable graph capability without importing M1/M4 gains. `residual-add-norm-fusion`: preserve dual outputs and the warning that launch cuts are not proportional E2E gains. `native-fragment-reachability-gates-fuse`: reuse actual MSL execution/dependency evidence, not flag state. `cross-backend-norm-rope-cast-parity`: preserve exact BF16 order and require the fresh independent numerical gate. No new mechanism was authored, so no new recipe or runtime alternative was added.

**Handoff and remaining limit.** Candidate source is committed and clean; RESULT/runs remain uncommitted. The completion audit binds the required artifacts; canonical `worker_handoff` must report HANDOFF READY before the TUI marker. See `evidence/completion-audit.json` and `evidence/handoff.log`. Calibration remains unqualified and no gain is admitted. A fresh prospective apparatus qualification and independent confirmation are required before any gain decision; this worker does not self-dispatch that work.

TASK-DONE asr-m2-24h-shared-source-pair

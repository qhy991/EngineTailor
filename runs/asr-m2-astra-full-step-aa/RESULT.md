---
slug: asr-m2-astra-full-step-aa
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none observed in numerical and semantic quality; A/A calibration FAIL
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1626.482899847578
metric_after: 1626.9624620725415
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_ids: none
recipe_outcomes:
direction_id: asr-m2-full-step-aa
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The complete-step source fails at least one unchanged A/A neutrality criterion; this apparatus remains unqualified for gain admission.
direction_evidence: RESULT.md,runs/asr-m2-astra-full-step-aa/evidence/analysis.json,runs/asr-m2-astra-full-step-aa/evidence/terminal.json,runs/asr-m2-astra-full-step-aa/semantic/review.json
direction_reopen_trigger: A separately registered source comparison with prospective noise criteria and fresh independent paired confirmation; if neutrality fails, first qualify a separately registered control without editing this set.
summary: Forty-arm exact-source A/A calibration FAIL; numerical gate corrupt control and six frozen-original reviews pass; mandatory STOP archive-only default-off with no gain claim.
---

Completed the single bounded complete-step A/A set on **19b7f552c76ea465ba1e08e8a251bbaa76cb487c**, restored by `git cherry-pick --ff` from dispatch base **ddc2f47903777c0898971b9ce48b2e0bce3855f1**. Calibration is **FAIL** and model correctness is **PASS**. The task mandates **STOP / archive_only / default OFF** in either calibration outcome. The implementation is correct for the tested quality contract. No speedup, source integration, deployment qualification, or search saturation is claimed.

Only the three registered runtime files are committed. Their bytes exactly match the previously verified candidate; no implementation was changed after restoration. `Engine` defaults to `public`; `candidate` explicitly selects the compiled complete-step path. `RESULT.md` and every `runs/**` artifact remain uncommitted for the supervisor. Evidence paths below are relative to `runs/asr-m2-astra-full-step-aa/`.

**Memory → fixed contract and reuse.** Read `.task-contract.json` first, then TASK, philosophy, architecture and the prospective full-step protocol. Consulted `recipes/INDEX.md` and `EXPERIENCE.md`, including the seven failed ASR controls and compiled-state experience. The task registers `recipe_ids:none`; no new mechanism or transferable mechanism result warrants a recipe. Prior memory supplied calibration and handoff cautions, verified against current sources. No historical result was relabeled.

Read the required Metal KernelWiki skill, README and workflow and retrieved `measurement` and `mlx-execution` with `--follow-sources`. `evidence/wiki-retrieval.json` records commands, output hashes and M2 applicability; the complete source IDs, URLs, versions and text remain in `wiki-*.txt`. Lazy completion, explicit state and stable compiled-callable guidance informed the checks. MLX0.32.3 documentation and M4 probes establish no M2/0.31.2 speed or physical-dispatch claim. The profiling skill was consulted; this task expressly reuses prior capability evidence and forbids another profile or source trial.

**Evidence → exact-source capability and apparatus.** The target is Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, one Apple M2 applegpu_g14g GPU with17179869184 unified-memory bytes, macOS15.7.3, MLX0.31.2, torch2.12.1, transformers4.57.6 and qwen-asr0.0.6. Used the specified immutable venv and checkpoint, dispatch-leased `CUDA_VISIBLE_DEVICES=0`, and `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`. Package, hardware and source bindings are in `evidence/provenance.json`. No package, system setting or unrelated process was changed.

Reused full-step primitive/graph/full-state evidence through immutable main commit **14bef17186d813b1907ee8673aa45cede0594477**, paths and hashes in `evidence/reused-capability-evidence.json`, with independent verify/archive events123/124 in `evidence/decision.json`. The same candidate's prior proof records one stable complete-step callable,129 real decode calls, two capacity traces, complete logits/KV/offset comparisons, all six fresh request resets and23/23 primitive checks. Those are prior same-source capability evidence, not new measurements. Physical GPU-busy share, dispatch count, traffic and occupancy remain unknown. The earlier construction envelopes do not imply a calibrated end-to-end saving.

The prospective protocol was read at its dispatched path in trusted main's working tree; it was not present in the main Git ref at preparation. Its exact copy and SHA256 **c862e4d35525037d534699c077bb765fe706583f4b9981209374ce0fbf233973** are preserved as `evidence/prospective-protocol.md` and in `decision.json`; the compiled task independently pins all criteria.

Copied the trusted shared-Engine collector. Original SHA256 **487e0f0a74bbeffbe65ca57ce6624223d7c067afe93089e98fe5bbbe0b914cc0**; task collector SHA256 **a5830ba147a67bf6799ed4aab841f7e269b6c238c4b99df812f98c28ef4e1eb2**. Only BASE and final explanatory text changed; `evidence/collector.diff` retains the exact diff. ASTs of `plan`, `analyze`, `host`, `memory` and the collection loop are identical. The unchanged analysis field `source_candidates:0` means **zero new runtime mechanisms** here: one existing candidate was restored. `evidence/callable-source-identity.json` binds the selected functions; per-arm records bind the one Engine/model and runtime source. Prior exact-source execution proves its stable compiled callable, without new instrumentation.

**Hypothesis.** The restored complete-step source may satisfy the unchanged shared-Engine A/A neutrality criteria. The current source changes the historical runtime precondition; this single set cannot establish the cause of a difference from earlier controls. There is no A/B source comparison in this task.

**Try → exactly one frozen set.** CPU smoke passed before and after restoration; the trusted source guard passes. Collection acquired the Metal lock at **2026-10-07T23:53:47.526920+00:00**,125.527 seconds after dispatch, within three minutes. It completed at **2026-10-08T00:10:54.717415+00:00**, with collector elapsed **1027.131676s**. All ten alternating ABBA/BAAB quartets,40 serial arms,240 original-order warmup rows and240 measured rows are retained. Every arm warms the full six-clip suite once, then measures once. Measured case order rotates by quartet modulo six and reverses for positions2/3, preserving identical A/B case slots.

Both labels use `variant=candidate` and the same source, interpreter and Engine. The unchanged contract validator, `bench.measure_case`, `bench.summarize` and `gate.score` own validation, timing and scoring. Each request constructs fresh Session/KV and performs its own audio preparation. No audio, answer or request-state cache was introduced. Full request timing includes audio/features, encoder, prefill, frozen-trajectory decode and completion synchronization; validation, model load, warmup and observers stay outside. All raw predictions, request phases, before/after row observations and full arm snapshots remain in `raw.jsonl` and `arm-*.json`.

No samples were trimmed, normalized, redrawn or optionally stopped. Every warmup and measured arm passed numerical scoring. The lifecycle records exactly one init and one `finally` close; model is None after close, before separate quality commands. Registered commands and lock/timestamp/returncode records are retained in `collection-command.json`, `gate-command.json`, `control-command.json` and `quality-commands.json`.

**Judge → calibration.** Aggregate label A is **1626.482899848ms**, B is **1626.962462073ms**. These are two labels of the same candidate, not before/after optimization numbers. **B/A=1.000294846152**, signed deviation **0.029484615%**. The ten paired log ratios have mean **0.000294802694**, sample SD **0.076801858878**, and SE **0.024286880259**. With df9 and fixed t1.8331129326536335,90% log interval is **[-0.044225791602743154, 0.04481539699037251]**; ratio interval is **[0.9567379096970421, 1.0458347778399375]**. Aggregate criteria cannot override a case-band failure.

| Criterion | Result |
|---|---|
| ninety_percent_two_sided_log_interval_contains_zero | PASS |
| absolute_geomean_ratio_deviation_le_0_03 | PASS |
| every_case_median_ratio_in_band | FAIL |
| every_measured_arm_numerical_pass | PASS |

Every case has20 measured samples per label. Bounds remain[1/1.03,1.03].

| Case | A median ms | B median ms | B/A | Band |
|---|---:|---:|---:|---|
| qwen-zh | 819.829979 | 812.457104 | 0.991006824 | PASS |
| funasr-zh | 1088.963229 | 1046.635083 | 0.961129867 | FAIL |
| wenet-aishell-zh | 767.708208 | 950.728479 | 1.238398220 | FAIL |
| qwen-en | 3523.735834 | 3568.264396 | 1.012636748 | PASS |
| whisper-jfk-en | 2344.294666 | 2308.987417 | 0.984939074 | PASS |
| wenet-librispeech-en | 2567.410126 | 2577.674709 | 1.003998030 | PASS |

| Quartet | Order | A primary ms | B primary ms | B/A |
|---|---|---:|---:|---:|
| 0 | ABBA | 1469.447924 | 1306.447993 | 0.889074034 |
| 1 | BAAB | 1643.501204 | 1870.733309 | 1.138260991 |
| 2 | ABBA | 1710.663465 | 1713.929619 | 1.001909291 |
| 3 | BAAB | 1536.581018 | 1644.176670 | 1.070022766 |
| 4 | ABBA | 1576.938075 | 1593.273087 | 1.010358689 |
| 5 | BAAB | 1561.353158 | 1556.612709 | 0.996963884 |
| 6 | ABBA | 1668.628631 | 1652.795572 | 0.990511334 |
| 7 | BAAB | 1585.630984 | 1629.909977 | 1.027925156 |
| 8 | ABBA | 1566.656337 | 1604.843324 | 1.024374833 |
| 9 | BAAB | 1999.859138 | 1759.720394 | 0.879922171 |

The complete exact analysis is `evidence/analysis.json`. Calibration **FAIL** does not establish an optimization gain or explain historical drift. All seven prior failed controls remain unchanged, bound by `evidence/preserved-controls.json`; this is the eighth preserved control set.

**Judge → fresh correctness and delivery.** The registered gate prints **GATE PASS**, **134/135=99.259259%**, with each language above98%. Prior same-source verified gate134/135 → current134/135. Corrupt control prints **CONTROL PASS**, with0/135 corrupted outputs matching and rejection by the unchanged threshold. Full per-language and mismatch rows remain in `gate.log` and `control.log`.

The trusted semantic collector used `qwen3-asr-mlx`, original ddc2f479/public, exact candidate 19b7f552c76ea465ba1e08e8a251bbaa76cb487c/candidate, the pinned suite/snapshot and the campaign's frozen `original-output` directory. It acquired the Metal lock itself without nesting. Original answers were reused, never regenerated. Reviewer **Codex /root worker asr-m2-astra-full-step-aa** read all six complete raw/decoded pairs, tokens and finish metadata; case-specific reasoning and substantive original/candidate excerpts are in `semantic/review.json`. All six outputs are identical and no new semantic regression was observed. **SEMANTIC REVIEW ACCEPTED** confirms the evidence binding and completed review; ASR truth was not independently rescored.

`evidence/completion-audit.json` reconciles raw rows, arm/order counts, source/runtime boundaries, quality receipts, unchanged history and deadline; `evidence/handoff.log` captures canonical worker handoff. Final CPU smoke passes. No new tensor/device binary was created; prior binary evidence remains outside Git under its immutable archived object manifest. The supervisor owns independent verification and archiving. The routine rejected source is retained only on this isolated task branch for that archive, not promoted to a live integration lane.

The mandatory disposition remains **STOP**, `default_on:false`, `strategic_merge:false`, `archive_only`. A future speedup needs a separately registered source comparison, its prospective stability rule and fresh independent paired confirmation. This worker does not dispatch it.

TASK-DONE asr-m2-astra-full-step-aa

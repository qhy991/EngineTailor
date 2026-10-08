---
slug: minicpm-astra-target-eval-roots-prepared
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_gain
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-astra-renewal-target-eval-roots
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete audited20-arm consumer screen failed R and U below1 and exact-capacity median guard; no runtime candidate nominated.
direction_evidence: RESULT.md,runs/minicpm-astra-target-eval-roots-prepared/final-audit.json,runs/minicpm-astra-target-eval-roots-prepared/eval-root-screen.json,runs/minicpm-astra-target-eval-roots-prepared/terminal-binding.json
direction_reopen_trigger: Separate manager-reviewed source or workload evidence that materially changes measured full-consumer headroom; never redraw this unchanged study for a favorable result.
summary: Complete fresh screen preserved all state but did not nominate the root change; unchanged runtime retained with one empty bookkeeping commit.
---

# Result

**STOP: complete measured nomination rejection, not an incomplete screen.** The pinned finalizer returned `complete_screen_audited`, `nomination=false`, `source_admission=false` at **2026-10-08T15:01:01.373536+00:00**, before the fixed screen cutoff **2026-10-08T15:14:16Z**. All twenty arms, every142-member warmup and measured sweep, all12 fresh support fixtures, all86 full content roots, all76 paging observations and cleanup completed. No second draw, timing-selected subset, old-study pooling, alternative roots or runtime source edit occurred.

The full consumer geometric B/A ratio is **1.006274516712** (point estimate **0.627451671195% slower**), with one-sided95% Student-t upper **1.019664448618**, df4. Both required values below1. Exact-capacity median quartet ratio **1.032968864371** also exceeds the unchanged1.03 guard. All16 case median guards and the other two capacity-stratum guards pass. This does not demonstrate architectural impossibility; it rejects this unchanged source-root hypothesis under its fixed nomination rule.

# Scope, source and preservation

- Dispatch/source baseline: `df22b0b8cf10bd820643a0b5325a33b53b99b32b`.
- Terminal bookkeeping commit: `e06ce45a39a455f088c3268321758da4f4e16b2e`. Exactly one **empty** commit; no candidate runtime was committed.
- Base and terminal Git tree: `d71b0071da63053eee098a89e86465a2690148e3`. Exact equality proves every tracked source/oracle byte remains unchanged; committed diff is empty.
- `engine.py` SHA256: `3b6d55cca433dc4a03e45c3be6be3b5153e7f57e4a65d379ca169d38e7a17b13`.
- `candidate.py` SHA256: `d484caa5ddabd95a267d655eecdb6654435b4b12d80c7f6688feb4d4faf93ee2`.
- `dspark.py` SHA256: `7ae5b34d631a8ccef1df757943bca583f3b87d5ba6f691ce4389a9481c82136b`.
- Helper preparation commit `f29ef82e51d8326ab18509ab4c3431ce385655c9`; manifest SHA256 `ba65e2c2371abfd29711efe86a5fefc328ed064d70555d9ddfbea42748f9f874`; independent review SHA256 `d33664cf109618441dda3a83f187d84196ebe6634a0ec71fb3ef162ec4ad1296`. All four executed helper files match exact pins and committed blobs; copies stay under this run.
- Frozen originals remain `118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`. Historical calibration remains `c7ad6a004ff530a1a0f12e1af6ca0d2af78eda2e359101f375d1c8ff997ed1f5`; source, OS and Python binding revalidated without calibration rerun.
- Pinned target `openbmb/MiniCPM5-2B` revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, official BF16 drafter revision `114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, Apple M4/16GiB, MLX0.31.2 and MLX-LM0.31.3 preserved. Preflight verified complete41-package inventory, RECORD/binary pins and library hashes. No downloads, installs, upgrades or site-packages writes.
- Default DSpark remains OFF. The prepared in-memory B prototype was confined to its own sessions. No new maintained variant, test, recipe or helper source is committed. Existing VERDICT-bearing runtime is unchanged.

`RESULT.md` and all `runs/**` are uncommitted orchestrator-owned artifacts. Original old partial study was never consumed in this draw or inspected for a repeat decision; all old samples remain wholly excluded. Only the exact permitted immutable142-state census was reused after fresh complete binding/content checks.

# Memory, evidence and hypothesis

Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, `recipes/native-fragment-reachability-gates-fuse.md`, `skills/enginetailor-profiling/SKILL.md`, and trusted preparation `after-ffn-options/REVIEW.md`, `eval-root-budget-review/REVIEW.md`, `OUTCOME-BLIND-OBSERVATION.md`, and ready-helper audit/manifest/argv. The registered recipe **HELD as source/consumer reachability discipline**: logical source operations are not physical GPU savings, and a complete consumer must nominate before source qualification. CUDA percentages or an effect-size floor were not transferred. Historical MSL, row-grid, norm-padding, tap-reuse, whole-draft, Markov and packing rejects remain preserved.

Bottleneck hypothesis: tapped non-prefill `Session.verify_top1` constructs84 native cache.state roots after the selected compiled target already publishes84 full K/V arrays. Of142 real width8 calls across16 requests,141 take the native prefix-slice branch, nominating11,844 source-level view constructions. These are **not measured dispatches, physical copy bytes, additive wall share or established savings**. Positive production headroom and unperturbed GPU-busy share remain unknown, lower bound0. Existing observer/line residence cannot establish an additive removable cost. No unrelated Qwen/CUDA profile, vendor probe, new observer or pilot was run.

The one falsifiable lever reused public installed MLX/native cache arrays: change only the eval-root expression to full `(c.keys,c.values)` for tapped non-prefill, keeping fresh prefill's original roots and the same single mx.eval position, all compute/top1/logits/taps/cache writes, publication/trim and list readback. `hypothesis.md` records the prospective test before source edits. The prepared screen rejected nomination, so this expression was never applied to tracked runtime. No new recipe is justified by an outcome without a demonstrated transferable physical mechanism.

# Complete screen measurements

Screen metric is the sum of all142 complete `Session.verify_top1` calls in each arm, through Python-list return. Restoration, full-value checks and paging samples are outside individual timing but inside the screen clock. Both roles retain the same actual target and official drafter. Arm scalar geometric means are **9485.992015777007ms A →9545.512031209424ms B**. This is a nomination consumer metric, **not** the registered complete-request E2E metric.

| Arm | Role | Full142 scalar ms | Warmup calls | Measured calls |
|---|---|---:|---:|---:|
| 00 | A | 9482.430958000 | 142 | 142 |
| 01 | B | 9762.492955000 | 142 | 142 |
| 02 | B | 9833.744497000 | 142 | 142 |
| 03 | A | 9593.579836000 | 142 | 142 |
| 04 | B | 9463.774592000 | 142 | 142 |
| 05 | A | 9454.247667000 | 142 | 142 |
| 06 | A | 9469.448287000 | 142 | 142 |
| 07 | B | 9578.037535000 | 142 | 142 |
| 08 | A | 9308.837073000 | 142 | 142 |
| 09 | B | 9423.651248000 | 142 | 142 |
| 10 | B | 9326.049960000 | 142 | 142 |
| 11 | A | 9668.636162000 | 142 | 142 |
| 12 | B | 9468.387876000 | 142 | 142 |
| 13 | A | 9453.889707000 | 142 | 142 |
| 14 | A | 9438.330534000 | 142 | 142 |
| 15 | B | 9478.579464000 | 142 | 142 |
| 16 | A | 9479.397995000 | 142 | 142 |
| 17 | B | 9401.052043000 | 142 | 142 |
| 18 | B | 9733.275624000 | 142 | 142 |
| 19 | A | 9515.429468000 | 142 | 142 |

| Quartet | Fixed log ratio q | exp(q) |
|---|---:|---:|
| 1 | 0.026916379677631 | 1.027281897528 |
| 2 | 0.006204627104356 | 1.006223915675 |
| 3 | -0.011908629238832 | 0.988161997851 |
| 4 | 0.002893868499488 | 1.002898059779 |
| 5 | 0.007168323397671 | 1.007194077329 |

Reducer unchanged: `q=(logB1+logB2-logA1-logA2)/2`; `R=exp(mean(q))`; `U=exp(mean(q)+2.131846786326649*sample_std(q)/sqrt(5))`. Fixed order ABBA/BAAB/ABBA/BAAB/ABBA, no trimming or weighting changes. Every negative arm and all raw timing/setup/counter records remain retained.

| Capacity stratum | R | U95 | Median quartet ratio | <=1.03 guard |
|---|---:|---:|---:|---|
| exact-capacity | 1.047391892734 | 1.118427823857 | 1.032968864371 | FAIL |
| growth | 1.029398394933 | 1.067554907780 | 1.010462192186 | PASS |
| non-growth-with-slack | 1.005424825701 | 1.018990943898 | 1.006038918726 | PASS |

| Case | R | U95 | Median quartet ratio |
|---|---:|---:|---:|
| code-en-fix | 0.992571287751 | 1.021423586069 | 0.998732569380 |
| code-en-test | 1.005104318883 | 1.022815655358 | 0.999831830337 |
| code-zh-fix | 0.999224505273 | 1.033653702118 | 1.003381500324 |
| code-zh-review | 1.004438965995 | 1.024898489931 | 1.010401427532 |
| history-en-correction | 0.993119616478 | 1.026165731771 | 1.007410774916 |
| history-en-plan | 0.994966629281 | 1.002623306544 | 0.992868550080 |
| history-zh-correction | 1.024084762730 | 1.085012359065 | 1.002468003639 |
| history-zh-plan | 1.001682400878 | 1.011834058052 | 0.999130913921 |
| retrieve-en-exception | 1.015338223007 | 1.052484449381 | 1.026328382787 |
| retrieve-en-summary | 1.005943356085 | 1.040701109123 | 0.997620214934 |
| retrieve-zh-exception | 1.025202726988 | 1.031972662134 | 1.024233764702 |
| retrieve-zh-table | 1.004547850914 | 1.027228579571 | 1.006710908850 |
| tool-en-read | 1.003934618854 | 1.026231173314 | 0.997364850464 |
| tool-en-route | 1.001104835520 | 1.014355489359 | 1.002360654535 |
| tool-zh-json | 0.975613605148 | 1.022813161319 | 0.995384044457 |
| tool-zh-search | 1.005051991148 | 1.019536456753 | 1.005012605805 |

# Correctness, ownership, paging and cleanup

Fresh preflight passed **14,177 checks**, including all142 external state SHA256/size/canonical URI/tensor inventory bindings,4,555,256,366 total external bytes, complete source/library/corpus/environment identities. Screen rechecked full input values/nonfinites before execution. All12 paired fixtures passed: widths1–7, exact capacity, both actual growth calls68/77, fresh prefill, and valid4096/overflow4096. Overflow rejection preserved state.

The final audit validates **5,680** real-census invocations (2,840 warm and2,840 measured), each with returned tokens and86 complete logits/tap/full K/V hashes, runtime shape/dtype/nonfinite descriptors, all42 offsets/capacities/native steps, independent restoration, prefix preservation, owned host observations and selected-path/retrace/fallback counters. Full content equals the immutable census outputs. This is consumer-state correctness evidence only; it is **not** full real-answer semantic review or a numerical model gate.

Actual owner retained one target and official drafter/network with all62 materialized BF16 tensors. Peak allocator memory was **6,627,585,254 bytes**, below16GiB (17,179,869,184). Before cleanup active5,683,162,358 and cached2,500,188,666 bytes; after cleanup active8 and cached0 bytes. Pinned helper records owner release; finalizer confirms process exit and common Metal lock availability. No resident model or overlapping model job remains.

All76 paging observations have the exact chronology/schema and monotonic cumulative counters. Nonzero increases are retained telemetry, not a veto:

| Counter | First | Last | Delta |
|---|---:|---:|---:|
| Pageins | 115806767 | 124002502 | 8195735 |
| Pageouts | 89402 | 105792 | 16390 |
| Swapins | 2213609 | 2351825 | 138216 |
| Swapouts | 3780820 | 4154072 | 373252 |
| Compressions | 113000396 | 130539368 | 17538972 |
| Decompressions | 95806261 | 112417441 | 16611180 |

Raw vm_stat/swap strings remain in reuse audit, fixtures, arms and screen summary; final-audit.json retains every parsed record. No row or slow interval was excluded.

# Registered acceptance and honest limits

The compiled v2 contract has no legacy warnings. Its exact gate is `python -m enginetailor.models.minicpm.gate_performance_gain --selection=on`; registered metric `equal_category_geomean_request_latency_ms`, lower is better,40 arms/ten ABBA/BAAB quartets. The one-sided95% df9 rule, all16 full warm+16 full measured requests per arm, case/TTFT/TPOT/resource guards, >=98% overall/EN/ZH OFF/T1/block quality,22 edges, separate corrupt control,32 canonical OFF/ON pairs and1280 actual occurrence reviews remain **unchanged**.

**E2E before→after: n/a; gate: n/a; control: not run; canonical/actual full-answer review: not collected.** The task explicitly requires pre-edit STOP when the complete screen fails nomination. Running the admission chain or inventing PASS receipts would not be authorized. No `MEASUREMENT_JSON`, model GATE PASS, canonical meaning verdict, performance-source-review or independent40 PASS is claimed. No request-level speedup or source admission is claimed. Separate independent qualification remains the manager's authority for any future eligible source, not evidence produced by this STOP.

Initial CPU smoke passed before model work; final same-source CPU smoke passed with full raw stdout/stderr retained. Trusted MAIN oracle guard passed. Trusted MAIN contract check passed(v2). An initial local-registry contract check correctly refused the newer MAIN-only performance gate; its raw output is retained as an invocation-scope mistake, and the unchanged trusted MAIN checker then verified the exact compiled task. No judge or registry was modified.

Command-scoped `PYTHONSAFEPATH=1` and pinned trusted `gate_semantic_performance.py --check-review` returned1 with **SEMANTIC EVIDENCE REJECTED: missing semantic/receipt.json**, the expected honest CPU refusal for this pre-edit STOP. Semantic-review requirement remained1; no copied or fabricated reviews. Its raw stdout/stderr is retained. This refusal does not convert the complete consumer screen into a model-quality claim.

# Clock, retention and handoff

Controller dispatch start **2026-10-08T14:39:16Z**; fixed screen cutoff **15:14:16Z**; fixed worker deadline **16:39:16Z**. No clock was reset or extended. Model screen ran `2026-10-08T14:43:04.181447+00:00` through `2026-10-08T15:00:10.892008+00:00`; final audit completed at `2026-10-08T15:01:01.373536+00:00` (about21m45s after dispatch). Report/handoff occurs with the last10-minute reserve and a supervisor poll preserved.

`invocation.json` retains literal ordered CPU-preflight/once-locked-screen/CPU-finalizer argv, pinned operational environment and controller clock. Caches/TMPDIR were outside the worktree and evidence. All model/Metal screen work used `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock` exactly once; finalizer only checked the released lock. Finalizer stdout/stderr were captured externally until process exit, then copied into this run. No helper mutation, archive schema change or cap override occurred.

Complete evidence is about97.6MB, with no file over50MiB, below the unchanged128MiB cap and the required20MiB screen reserve. Full raw artifacts are retained without filtering, deleting, moving, pooling or rerunning samples. `final-audit.json` binds the complete screen artifacts. `terminal-binding.json` binds exits and the identical base/terminal tree. Ordered `arm-00.json` through `arm-19.json`, full support fixtures, screen/reuse/input audits, helper copies, invocation/hypothesis, all stdout/stderr and source hashes remain under `runs/minicpm-astra-target-eval-roots-prepared/`.

Supported handoff command: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -m orchestrate.campaign.worker_handoff --slug minicpm-astra-target-eval-roots-prepared`. Its retained `worker-handoff.stdout.log`/`worker-handoff.stderr.log` are the final handoff authority. No self-dispatch or lifecycle mutation.

TASK-DONE minicpm-astra-target-eval-roots-prepared

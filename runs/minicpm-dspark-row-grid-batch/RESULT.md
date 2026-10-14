---
slug: minicpm-dspark-row-grid-batch
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 3715.523645827978
metric_after: 3662.0665699275055
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_dspark_gain
precision: bf16
fp8_baseline_attr:
recipe_outcomes: batch-independent-rows-to-fill-the-grid=DID_NOT_HOLD;minicpm-packed-residual-ownership=HELD;cross-backend-norm-rope-cast-parity=HELD;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE
direction_id: minicpm-dspark-row-grid-batch
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Arithmetic-preserving row-grid batching passed quality but the fifth preserved source pair was negative, failing the registered every-pair-positive stability anchor.
direction_evidence: RESULT.md,runs/minicpm-dspark-row-grid-batch/source-pair.json,runs/minicpm-dspark-row-grid-batch/source-pair-review.json,runs/minicpm-dspark-row-grid-batch/evidence/completion-audit.json
direction_reopen_trigger: Calibrated actual compiled verification scheduling overhead plus a distinct row/group layout that targets it, followed by a new registered complete stable paired protocol; never redraw this failed same-source set.
summary: One exact-source row-grid candidate preserves answers and state but fails stable source-gain admission; archive only, default OFF retained.
---

STOP. The registered aggregate gate exits1 and prints GATE FAIL: numerical quality passes, but the first fixed five-pair performance set has four positive gains and one negative gain. Median paired gain is 0.521020444%. The descriptive aggregate case-median metric moves 3715.523646 → 3662.066570ms; this is not an accepted speedup. All16 fresh semantic pairs,320 source-pair observations and640 comparison observations are retained and reviewed. No source integration, support-only ENABLE, default-ON selection, promotion, delivery qualification or scientific saturation is claimed.

Exact source and scope

Dispatch base `95f60191620ffd26b8a88910134f564229c8e60f`; selected candidate `ab743d9873a34998a668984d8a73090a38685d49`. One committed runtime version of the maximum two. The only worker-owned changed path is `enginetailor/models/minicpm/candidate.py`; commit “Batch independent tapped residual norm rows on a Metal grid.” Source is committed; RESULT.md and every runs/** file remain untracked. The immutable contract SHA is `0d60955bb48b45cff2b9e901e2db6eb965186c3aa93ae26fdd3060585aff2ec3`. Contract v2 has no legacy warnings. The task-specific source-gain policy overrides the generic strategic-ENABLE addendum; the reviewed MAIN SOURCE-GAIN-INTEGRATION-POLICY.md was read and its schema1 bindings are validated. No contract, candidate cap, raw timing draw, acceptance set or deadline changed.

User-notified reviewed controller commit `bb0696b77486d058d5eab946ae0e16812d919432` changes MAIN gate_registry.py only by adding the trusted incremental_source_gain capability. Its current bytes equal that exact committed blob; the gate/benchmark/oracle/semantic producers and dispatch bytes remain their pre-collection reviewed hashes. trusted-authority-after.json records this approved controller change separately. It does not alter the failed worker draw, its acceptance rule or source binding.

Target: openbmb/MiniCPM5-2B revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, official BF16 weights, Apple M4 GPU/16GiB, B1/context4096/normal EOS max256, sixteen real bilingual requests, four equally weighted categories, native checkpoint template, greedy non-thinking and fresh KV. Official BF16 DSpark revision `114a20fdbf53220712c7fbdd7dccddbf1dedebb4`, seven proposals/eight target verification rows, lookup OFF. Target manifest SHA `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`; draft weights SHA `ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97`. Ecosystem intake SHA `782fbb07692457c2d5a11e0eacc98b6ba47da6dd25f3051fd2dcc7eb43612df9`; no unregistered dependency or download.

Pinned portable venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`: MLX0.31.2, MLX-LM0.31.3, Torch2.12.1, Transformers5.4.0. SDKROOT `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; task TMPDIR and model paths are recorded in inventory-before. Before/after41 package version and dist-info RECORD bindings are identical. No install/uninstall/upgrade or stock site-packages mutation. `.gpu-lease` remains CUDA_VISIBLE_DEVICES=0, never overridden; target is Metal and no CUDA vendor probe ran. Every model/Metal command used the one common `metal-measure.lock` via trusted MAIN lock_run.py, except the semantic adapter which owns that same lock internally.

Memory, reuse and measured hypothesis

Read recipes/INDEX.md, EXPERIENCE.md, all four named recipes and the profiling skill before editing. Reused the accepted single-output packed residual/norm source through public `mx.fast.metal_kernel`; retained the existing complete MLX compiled verification consumer. No new per-op abstraction, custom GEMM, quantization or SDPA substitute. Prior ANTI/rejected projection batching remains skipped because its arithmetic preconditions did not flip: M1 projections are unchanged.

Per TASK, reused the immutable dispatch-base archived residual profile instead of collecting an expensive duplicate baseline. Its normal-ON metric is3724.818364ms, verification82.241130% of wall; fixed64-ON13074.724121ms, verification89.872349%. Actual compiled-region cuts nominate SwiGLU314.554585/291.085045ms, QKV48.256541/45.384755ms and output projection42.490332/40.908663ms on two real requests. These perturbation cuts and about89 logical packed-helper uses across eight rows do not establish physical kernel counts or removable production latency. One-layer SDPA remains opaque; no fabricated physical ceiling. Full archived diagnostics were read, SHA `30977fdce19eda77356eb24e3085f4f8fff9a5fe0c9fed77c20c782ba6683732`.

Falsifiable claim fixed before edit in HYPOTHESIS.md: one independent TG256 per row, in a two-dimensional grid, removes serial row dispatch/concatenation scheduling while preserving each row’s exact reduction/cast order, and yields complete positive paired manual-ON gain under the registered rule. This candidate passes the arithmetic premise but falsifies the stable-gain prediction in the allotted first draw.

The implementation changes only addresses/grid geometry for tapped widths2..8: row_offset=y×2048, output shape(2,rows,2048), grid(256,rows,1), group(256,1,1). Each group retains the eight-values-per-lane float reduction, exact EPS, BF16 residual round, BF16 normalized round and weight multiply round, with FP contraction disabled. The original single-row source/construction and all M1 projection arithmetic are unchanged. Only tap-capturing ownership constructs the row helper; close releases its binding. All five existing OFF mechanisms, untapped rollback, genuine multirow causal attention, complete logits/taps/KV and proposal scheduling remain selected as before.

TRY and quality verification

Initial smoke and smoke after every edit PASS; final smoke/guard logs are retained. The non-admitting screen compares real BF16 seams at every width1..8 and the complete uncut consumer on two real prefills at every width:16 consumer calls ×86 arrays =1376 exact array comparisons, all logits,84 KV arrays and taps. Single-row Metal constructor source is byte-identical to dispatch base and project_rows AST is unchanged. Screen retained diagnostic RoPE variables account for2MiB active at its end; this is not a public allocator-release qualification. Full registered lifecycle memory is independently recorded below.

Trusted numerical gate on `ab743d9873a34998a668984d8a73090a38685d49`: actual untappedOFF, tappedT1 and block7 teacher-forced quality each430/433 (99.307159%), English262/262 (100%), Chinese168/171 (98.245614%). All exceed98% overall and per language. Historical joint/state22 edges PASS, including real official proposals, accepted/rejected rollback, partial budget1..9/EOS behavior and fresh4096 context isolation. Separate unchanged corrupt control returns0/433 in all three actual paths and CONTROL PASS; it cannot run source-pair timing. Gate quality peak8691526886bytes (<16GiB). Gate module/benchmark/oracle files remained reviewed MAIN bytes; worker guard PASS.

Preserved first primary set

Exact benchmark: `python /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/acceptance_runner.py .`; control adds `--negative-control`. Both use pinned Python and common lock. Five complete AB/BA alternating suites,16 ordered warmups plus16 measured requests per arm,10 fresh source arms,320 full outputs. No trimming, optional stopping, extra baseline or redraw.

| Pair | Order | Base-ON ms | Candidate-ON ms | Gain |
|---|---|---:|---:|---:|
| 1 | AB | 3686.312528 | 3659.149580 | +0.736860% |
| 2 | BA | 3719.576880 | 3700.197124 | +0.521020% |
| 3 | AB | 3719.481311 | 3627.043339 | +2.485238% |
| 4 | BA | 3817.919471 | 3800.469136 | +0.457064% |
| 5 | AB | 3706.984940 | 3742.668845 | -0.962613% |

Each pair’s metric is the registered equal-category geometric mean. Acceptance requires every pair>0 and median>0, then independent supervisor confirmation; no positive effect-size floor. Pair5 is negative, so the worker anchor FAILS. Case guard PASS: worst tool-zh-search candidate/base=1.006787244786≤1.03. No single pair or descriptive aggregate can override that failure. The raw structured artifact remains the same first draw, SHA `9357670b2a150dec935a9dd65f70969e966706d2e91ab6e1f8f3cc936215893c`.

Complete candidate OFF/ON comparison studies

Both trusted MAIN bench_dspark.py studies finish their registered five alternating pairs:160 measured plus160 nested warmups each. NormalEOS max256 is behavioral/performance context; fixed64 deliberately continues after EOS and is diagnostic. Both are separate from base-ON→candidate-ON admission. TTFT/TPOT below are the arithmetic mean of16 per-case medians; latency is the registered geometric metric. Counts sum80 measured rows per mode; all warmup values remain in raw artifacts.

| Protocol | Mode | Latency ms | Mean case-median TTFT ms | Mean case-median TPOT ms | Proposals | Proposed tokens | Accepted | Verify calls | Fallbacks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | OFF | 1626.583314 | 557.716797 | 56.823329 | 0 | 0 | 0 | 0 | 0 |
| normal | ON | 3681.864361 | 548.024391 | 156.831085 | 710 | 4970 | 1465 | 710 | 0 |
| fixed64 | OFF | 3911.136275 | 542.612651 | 54.628427 | 0 | 0 | 0 | 0 | 0 |
| fixed64 | ON | 12785.273059 | 552.754050 | 204.304831 | 2470 | 17290 | 2690 | 2470 | 0 |

Normal ON/OFF cost ratio=2.263557193; fixed64 ON/OFF ratio=3.268940829. Manual ON remains slower; default OFF is preserved. These studies cannot authorize changing that selector.

Measured request-phase wall shares (sum of actual prefill/draft/verify/emit timings):

| Protocol | Mode | Prefill | Draft | Verification | Emit |
|---|---|---:|---:|---:|---:|
| normal | OFF | 26.997995% | 0.000000% | 73.002005% | 0.000000% |
| normal | ON | 12.722814% | 5.371127% | 81.897829% | 0.008230% |
| fixed64 | OFF | 13.612487% | 0.000000% | 86.387513% | 0.000000% |
| fixed64 | ON | 4.257663% | 5.845177% | 89.885653% | 0.011507% |

| Protocol | Mode | Cold model-preparation range ms | Lifecycle upper bound bytes |
|---|---|---:|---:|
| normal | OFF | 552.297708–1684.918708 | 6631627902 |
| normal | ON | 1701.308209–2204.845916 | 6631627902 |
| fixed64 | OFF | 567.708125–1576.463125 | 6631627902 |
| fixed64 | ON | 1990.104917–2149.622875 | 6631627902 |

All upper bounds≤17179869184bytes. Raw artifacts retain cold preparation peak, request peak and lifecycle max; preparation peaks may include the preceding arm, explicitly reported by the trusted benchmark. Source-pair lifecycle max6631627902bytes. Cold compiler counters are zero in each arm; all32 prefills use the selected final-row head across warmup/measured suites. Full per-arm norm/rotation traces, block fallbacks, step path hits and compiler preparation are retained, not folded into a synthetic kernel metric.

- normal/off: measured step-hit deltas 415, 415, 415, 415, 415; cold-to-warm step traces 4, 4, 4, 4, 4; warm-to-measured trace increments 0, 0, 0, 0, 0.
- normal/on: measured step-hit deltas 142, 142, 142, 142, 142; cold-to-warm step traces 4, 4, 4, 4, 4; warm-to-measured trace increments 0, 0, 0, 0, 0.
- fixed64/off: measured step-hit deltas 1006, 1006, 1006, 1006, 1006; cold-to-warm step traces 4, 4, 4, 4, 4; warm-to-measured trace increments 0, 0, 0, 0, 0.
- fixed64/on: measured step-hit deltas 494, 494, 494, 494, 494; cold-to-warm step traces 4, 4, 4, 4, 4; warm-to-measured trace increments 0, 0, 0, 0, 0.

Full-answer review and bindings

Reviewer: Codex bounded task worker /root, minicpm-dspark-row-grid-batch. Read complete messages, tools, rubrics and every full frozen/candidate answer. Original corpus `36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412`; reference/oracle `8b46f1702cafb2f6bea4f66bad0be313ba40a6d9ce65165525d192c336617443`. Originals remain the original6247e326 selection, never regenerated or replaced with this candidate. Twelve fresh semantic pairs are identical and four non-regressing; the trusted adapter’s --check-review ACCEPTED. Per-occurrence source-pair decisions cover320; both candidate-mode comparison sets cover640. Reuse requires exact id/source_commit/full token_ids/raw_text/finish_reason hash, never keywords. New/unknown payloads remain unreviewed until fully read.

Changed normal answers, with full pairs retained beside individual reasons:

- code-zh-fix: “This returns a new sorted list” → “This function returns a new sorted list”; same sorted-copy code and non-mutation. Original English response to the Chinese request is unchanged in meaning.
- code-zh-review: original false equivalence claim/exampleNone → same claim/example0. The0 example is a genuine difference for `x or []` versus an explicit None check; this does not introduce the already-present incorrect equivalence claim. The baseline is a regression reference, not factual gold.
- retrieve-zh-exception: original local-index prohibition until unblocked → broader rebuilding wording in the same context; Mira, restored snapshot, checksum and unblock conditions remain.
- retrieve-zh-table: `['B','C']` → an array carrying B=检查缓存/负责人陈 and C=修复路径/负责人周; same unfinished tasks, correct owners, improved completeness while retaining requested array form.

Unchanged dry_run=false, equivalence claim, missing rooted paths, ignored Chinese correction and English plan’s premature commit remain baseline observations, not newly introduced regressions. No reviewed case is uncertain/regressed.

For fixed64, read every full64-token unique payload and every retained post-EOS tail. All first-EOS prefixes exactly match the corresponding fully reviewed normal outputs. Tails include repeated stop controls, duplicate answers/system or user fragments, an unrelated Python function, synthetic tool/XML fragments and truncation. They are fully retained with named per-payload reasons and original/candidate excerpts, labeled diagnostic, never executed or substituted for normal inference. No claim that those full diagnostic tails are equivalent normal answers. Every320 fixed64 occurrence binds its entire payload, not merely the prefix. The reviewed MAIN policy helper validates the exact ordered320 source and640 comparison occurrences and complete original/output decisions; it does not convert the failed raw performance set into PASS. A fresh independent320 ledger belongs to the manager/supervisor, not this worker.

Recipe judgments and JUDGE

- batch-independent-rows-to-fill-the-grid: DID_NOT_HOLD for stable end-to-end gain on this exact Metal target. It nominated the sole scheduling lever; arithmetic transfer held, performance admission did not.
- minicpm-packed-residual-ownership: HELD as the reused accepted single-output consumer/rollback. Both rounded consumers and owned instance binding remain; full resource gates stay within16GiB. This trial does not newly explain historical retention.
- cross-backend-norm-rope-cast-parity: HELD. Preserve the exact TG256 reduction and two BF16 round sites; leave RoPE and M1 projection arithmetic intact; screen and actual quality pass.
- compile-fusion-of-parity-mandated-seams: NOT_APPLICABLE to a newly enabled fusion. Existing whole-step compilation is retained; this task changes row grid geometry, not graph scope or expression fusion. It cannot close graph-optimization coverage.

No new recipe draft: this is an existing batching recipe’s target transfer plus a noise-sensitive failed admission set, without a newly established transferable performance mechanism. Source scope permits candidate.py only. Manager may curate this transfer outcome into the existing recipe from the archived evidence. The retained task variant and required rollback have VERDICT docstrings; their final observed e2e disposition is STOP here. Routine reject source remains on the task branch for archive, never in the integration runtime portfolio.

JUDGE=STOP after the first selected candidate. A second version is not required by a cap, and no measured distinct improvement justifies recollection within this bounded task. Reopen only through a newly registered distinct method, current consumed-path headroom evidence and a fresh prospectively fixed complete stable paired protocol. The one negative pair does not prove row-grid scheduling can never help another workload or implementation. No same-source redraw, campaign self-dispatch or frontier-impossibility claim.

Completion and evidence

Sequential collection receipts record exact argv/source/log hashes and five terminal stages (exit codes1,0,0,0,0). Started primary 2026-10-06T13:09:55.649610+00:00; completed final comparison 2026-10-06T14:50:23.490302+00:00. Deadline remains2026-10-06T16:04:05Z; collection cutoff15:49:05 reserved15min for reporting/handoff. Report prepared 2026-10-06T14:53:12.316952+00:00. All worker source committed before reporting; no runtime edits after selected commit. completion-audit.json checks source-only scope/one commit, unchanged oracle/original/contract/environment, complete sets, all finite real timings/counters,<=16GiB, quality/control and reviewed occurrence hashes. This is worker completion evidence; independent verification remains the controller’s authority.

| Preserved artifact | SHA256 |
|---|---|
| [source-pair.json](runs/minicpm-dspark-row-grid-batch/source-pair.json) | `9357670b2a150dec935a9dd65f70969e966706d2e91ab6e1f8f3cc936215893c` |
| [source-pair-review.json](runs/minicpm-dspark-row-grid-batch/source-pair-review.json) | `fecaa78ab33fbeb4e08162bfa89a4939cf90ae71c22246e64c1144523666f8e6` |
| [evidence/gate.log](runs/minicpm-dspark-row-grid-batch/evidence/gate.log) | `a4b4429cef063286a2a324ea8e348cdddd87bd722f4cddce818f8c69933a2c0e` |
| [evidence/gate.json](runs/minicpm-dspark-row-grid-batch/evidence/gate.json) | `a7ce5237b50edf0636e45d86bf0f4cf8fb14d70ae6e516242bb914d9e0bcf56c` |
| [evidence/control.log](runs/minicpm-dspark-row-grid-batch/evidence/control.log) | `1a22a06f59b7deccb34d7d02406e0756f0832ba7b26d81d4534c7b19b2fea77c` |
| [evidence/control.json](runs/minicpm-dspark-row-grid-batch/evidence/control.json) | `38537024e47d67cb193221b4aec0fd3c259e9b64d8c921fe48b67fdc77184b49` |
| [semantic/candidate.json](runs/minicpm-dspark-row-grid-batch/semantic/candidate.json) | `1bd973463114fa7fc639b0e2e7cb21ff9dda3cd2908b18e762263791c0cb1b52` |
| [semantic/pairs.json](runs/minicpm-dspark-row-grid-batch/semantic/pairs.json) | `dca6ef0759d66b4040f14df5e25c91cae4c3ab4d7e875988e77545853cae446d` |
| [semantic/review.json](runs/minicpm-dspark-row-grid-batch/semantic/review.json) | `618a1b0741b106a0e03b5e224b3ce7ad64991d00cb305b097459747d7ff72f86` |
| [semantic/receipt.json](runs/minicpm-dspark-row-grid-batch/semantic/receipt.json) | `f9379cc0d4cd2e48a0782555c8cdf0ed3c08d939749b4beeefd7603a3a2b1ffc` |
| [comparison-normal/comparison.json](runs/minicpm-dspark-row-grid-batch/comparison-normal/comparison.json) | `e926542953aabd55e29f80e423a05073f6d2f195660d5c0dc3d28cca6a4896c8` |
| [comparison-fixed64/comparison.json](runs/minicpm-dspark-row-grid-batch/comparison-fixed64/comparison.json) | `0a8c176dbcf681f21b8a6568e81c470eb5b38ca2ee251215ccdaab27be019905` |
| [evidence/comparison-reviews.json](runs/minicpm-dspark-row-grid-batch/evidence/comparison-reviews.json) | `c81f6ee5cecef218609036b4f7416168c95dd8daedceee6c762dbe61166c30df` |
| [evidence/all-observation-review.json](runs/minicpm-dspark-row-grid-batch/evidence/all-observation-review.json) | `bd98ffb65843aa96bb46725bde2b0c038ecaa0b0ab116a6093c7d0cd75379c5d` |
| [evidence/completion-audit.json](runs/minicpm-dspark-row-grid-batch/evidence/completion-audit.json) | `56c5f98e410b35076e94aa40fcae023c073a5de03caafcd0b4c8e180a9ae097c` |
| [evidence/review-policy-check.json](runs/minicpm-dspark-row-grid-batch/evidence/review-policy-check.json) | `f496090dec0d98d39b513a575f030062657662c6403c9cb26429ee38ffc55af4` |
| [evidence/trusted-authority-after.json](runs/minicpm-dspark-row-grid-batch/evidence/trusted-authority-after.json) | `4bbb1bd5464bb7ef8c98604adb17c9eac0ebcc6663740557092c243c463c6e1a` |
| [evidence/collection-receipts.json](runs/minicpm-dspark-row-grid-batch/evidence/collection-receipts.json) | `8c7607820bbc7caaeed6ea4c0d881271f160dafe3a1523b3c8177b75568e6d61` |

Final guard/smoke, package inventories, source-audit, full-width screen, hypothesis, reviewed payload catalogs and collection scripts are under runs/minicpm-dspark-row-grid-batch/evidence. MAIN worker_handoff is run after this report; its receipt and at least one observed supervisor poll are retained there. RESULT.md/runs stay untracked, no refs or main files are mutated.

TASK-DONE minicpm-dspark-row-grid-batch

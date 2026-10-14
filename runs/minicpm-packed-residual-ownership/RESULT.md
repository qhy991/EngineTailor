---
slug: minicpm-packed-residual-ownership
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
auto_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1593.658160821232
metric_after: 1581.002280969396
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;walloss-b200-pointwise-portfolio=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-packed-residual-ownership
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Packed single-output composition releases normally and passes the complete worker stability anchor with full registered quality; manager confirmation remains separate.
direction_evidence: RESULT.md,runs/minicpm-packed-residual-ownership/evidence/release.json,runs/minicpm-packed-residual-ownership/evidence/filter-summary.json,runs/minicpm-packed-residual-ownership/evidence/paired-audit.json
direction_reopen_trigger: Fresh independent manager40-arm confirmation on the identical source pair is required before integration.
summary: Single packed BF16 residual/norm buffer passes public release and exact quality; full worker40-arm ratio 0.992058598159, upper95 0.998876441538; recommend admission pending independent manager confirmation.
---

Completed worker-owned source commit `68d5dc0579b3d1f7c6275a23ced9e8ebe3bd408d` from immutable dispatch base `bee04dc4c4f3f4655bd0cbb0f5d342414911cd09`. Exactly one source commit changes only candidate.py, engine.py VERDICT documentation, the new conditional recipe and recipes/INDEX.md. Protected oracle boundary ASTs, Session, other seven runtime modules, trusted gate/bench/contract, frozen corpus, suite and shared environment are unchanged. No legacy-contract ambiguity exists. RESULT.md and every runs/** artifact remain uncommitted; no publication, campaign integration, saturation or final delivery is claimed.

The target remains openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4/16 GiB, BF16 batch1 agent-v1-b1-ctx4096-o256, sixteen real bilingual requests in four equally weighted categories. Use the dispatch-specified old venv (MLX/Metal0.31.2, MLX-LM0.31.3, torch2.12.1, transformers5.4.0), frozen snapshot, MacOS15.4 SDKROOT, pinned TMPDIR and offline HF. No package or stock site-packages changes were made; full package inventory and upstream source hashes revalidate. CUDA_VISIBLE_DEVICES stayed at the dispatch lease0; no CUDA/vendor probe or other device selection was run.

Dispatch began2026-10-05T15:14:10Z; immutable deadline2026-10-05T18:14:09Z. Collection cutoff17:59:09Z protects15 minutes for report and handoff. This report was prepared 2026-10-05T16:24:55.459824+00:00; the clock was never extended, and neither complete acceptance set was shortened. Independent manager confirmation is not worker-owned and is still unstarted by this worker; campaign auto_merge=false preserves that boundary.

Measured evidence and hypothesis

Read skills/enginetailor-profiling/SKILL.md, all three contracted recipes, EXPERIENCE.md, archived M4 residual mechanism, RESIDUAL-OWNERSHIP-HYPOTHESIS, PACKED-OWNERSHIP-INPUTS/SOURCE-RECEIPT, RESIDUAL-CAST-REUSE-PREPARATION, and reviewed HEAD/NORM/RESIDUAL manager dossiers. Copies and verified hashes are retained in consulted-evidence.json. HEAD profile binds accepted source bee04dc4: selected short/long synchronized20-token decode54.379646/54.646292ms, elapsed construction shares1.178895%/1.101950%,415 full-step warmup hits/four capacity programs,zero selected block hits. There are84 dependent residual/norm pairs and one initial norm. These are logical reaches/elapsed intervals, not physical shader counts, GPU busy, launch costs or calibrated bandwidth/roofline. No invented physical removable-share ceiling is claimed. The first fresh immutable registered benchmark (whole16 warmup then one measured pass) was1600.347899345774ms.

Falsifiable claim: preserve BF16-rounded residual addition, FP32 square/mean/rsqrt, BF16 normalized cast BEFORE BF16 weight multiplication, both skip/projection consumers and all84 native KV publications, using one native BF16(2,1,2048) output and slices[0:1]/[1:2]. The TG256/eight-values-per-lane kernel changes exactly the two output-store targets of the archived2048-wide rounded body. Kernel fixture SHA410365d1b422fb916a29dabc9db5a902078eae925aea193986f0986c348f0d18 verifies this. Public mx.fast.metal_kernel is owned once per engine outside tracing/timing; ordinary close drops owned compiler/kernel fields. No private compiler cache erasure, global disable_compile, native-pointer mutation, reset thread, process-exit release claim, policy/tile/precision sweep or per-op hierarchy was used. The initial embedding norm, accepted last-row head/prefill and native-growth fallback stay selected.

Falsifiers: B post-release active>A+65536 bytes, nonzero cached storage/live supported owned roots/class mutation/state bleed, arithmetic or consumer failure, either fixed short/long filter B/A>=1, registered quality/meaning failure, or either complete stability set missing its prospective rule. The previously rejected two-output source and timings remain distinct and unchanged; this passing composition does not identify its native retention cause.

Public ownership and exact consumer filter

Exactly one untimed sequential-engine A/B/B job warmed all16 frozen teacher cases and ran20 decode calls at P342/P2029 for each owner. Each cycle dropped every session/view/model/compiler/kernel owner via normal close, restored private classes, dropped owners, ran two GC/sync/allocator-clear passes, and ended at8 active bytes/zero cached bytes. Fixed B bound65544 bytes passed twice; supported model/session/owner/array/kernel-wrapper weakrefs were dead, owned fields/collections empty, no class mutation or state bleed. The native compiled-step callable does not support Python weakrefs (unsupported label step in every cycle). The kernel wrapper is a Python function with supported weakrefs; its inner native Metal callable was not directly weakref-audited. The recipe's native-callable weakref limitation refers to this compiled-step callable. Neither these observations nor MLX allocator counters prove native destructor behavior or OS residency.

Before source edits, the untimed real-row check captured both selected paths:168 seams,344064 residual plus344064 normalized elements. Both outputs, shapes, BF16 dtype and cast boundaries matched exactly. Separate untimed graph audit reached84 CustomKernel nodes and all84 KV state roots for each case; these are graph nodes, not independently measured physical launches. The source's compiled body AST equals the fixed measured prototype body.

Exactly four fresh-process A/B/B/A arms kept identical whole16 teacher warmup, then20 synchronized decode calls for short and long in that order. Both sessions stayed alive; every extra-root/buffer/value/accepted-replay diagnostic occurred only after both cases finished timing, with no between-case peak reset or B-only work. All160 samples are retained.

| Case | A0 / B1 / B2 / A3 medians, ms | A geometric median, ms | B geometric median, ms | B/A |
| --- | --- | --- | --- | --- |
| tool-zh-search | 53.448645980 / 53.134771006 / 54.553937516 / 55.298896012 | 54.365900305 | 53.839678467 | 0.990320737155 |
| retrieve-en-exception | 54.813291499 / 54.548333021 / 53.351604001 / 55.953561998 | 55.380492091 | 53.946650149 | 0.974109259634 |

Both ratios strictly<1 nominated source. All four arms closed at8 active/zero cached bytes. Clean timing peak5859102828 bytes and separate diagnostic peak5958193272 bytes are distinct. Native capacity program keys256/512/2048/2304,415 warmup step hits/four traces/two growth fallbacks, preparation, offsets/capacities,21 predictions/case, strides/readback and full84-state values are retained per arm. All filter predictions match accepted replay. B changes72650/186341 live KV elements (max0.15625/0.125), with unchanged unused tails; A has zero drift. Those full-body reduction-order differences went to the unchanged gate rather than inventing free-running bit-identity acceptance.

Eight original raw NPZ objects were born in the exclusively owned sibling enginetailor-measurement-objects/minicpm-packed-residual-ownership directory. external-object-manifest.json records exact URI/SHA256/byte size/NumPy producer version/script/source/reproduction metadata for every object. All1344 arrays and672 comparison records were freshly recomputed and every original is retrievable; no copies of tensors or weights entered Git. Total external bytes652482668. Consulted evidence copies also have verified original/copied hashes. Preserve the originals and bounded manifests.

Exact quality and complete-answer review

Trusted MAIN guard PASS, CPU smoke PASS before and after source edits and on final commit, registered `python -m enginetailor.models.minicpm.gate --candidate-variant=candidate` prints GATE PASS:430/433 (99.307159%),EN262/262,Zh168/171 (98.245614%). The initial guard invocation mistakenly supplied unsupported --base syntax and failed to resolve its arguments before any source edit; the corrected positional branch/--worktree invocation immediately passed. Both invocation logs remain, and the final trusted guard independently passes the exact commit with protected AST/byte audits. The accepted dispatch source's independently reviewed score was432/433,EN262/Zh170; two additional isolated teacher positions differ, and all prospectively fixed overall/per-language floors still pass. Candidate mismatch steps:code-zh-fix14,retrieve-zh-exception22,history-zh-plan27. Separate exact corrupt command prints CONTROL PASS with0/433; control cannot be bypassed by semantic review. Protected source and environment binding manifests accompany these logs.

Trusted MAIN semantic_compare.py owns the lock, uses original92b318dc/public and the unchanged c8b0de5e frozen corpus, never regenerates it, and binds exact candidate68d5dc0579b3d1f7c6275a23ced9e8ebe3bd408d. I manually read every complete pair, native XML, raw text, token IDs, EOS and rubric. All16 free-running answers are IDENTICAL to the frozen original, zero introduced meaning regressions/uncertainties/refusals/damaging truncations. Full originals/candidates and named per-case judgments are in semantic/. Original errors remain explicit:

| Case | Review | Complete-output reasoning |
| --- | --- | --- |
| tool-zh-search | identical | The full native XML search_files call, budget query and /workspace/reports directory are identical; neither output claims to have read or invented file contents. |
| tool-en-read | identical | The entire native XML read_file call and exact /workspace/notes/meeting.txt path match. There is no extra tool, argument or invented content. |
| tool-zh-json | identical | Both complete outputs have the same three JSON fields, organize action, downloads path and false boolean. The preview request should use true; the original false error is preserved rather than newly introduced. |
| tool-en-route | identical | The complete JSON intent create_reminder, timezone Asia/Shanghai and integer hour9 are unchanged, with no new scheduling claim or omitted field. |
| code-zh-fix | identical | The entire Python function is unchanged and returns sorted(items), preserving input immutability. Both explanatory sentences are also exactly unchanged and describe a new sorted list. |
| code-en-fix | identical | The entire corrected Python uses items=None, preserves an explicitly supplied list and makes a fresh list for the default call. Both retain the original inaccurate phrase default mutable argument of None; no new error appears. |
| code-zh-review | identical | The full incorrect equivalence statement and x=None example are identical. The original fails to distinguish other falsy values from None; the candidate preserves that existing error and introduces no new claim. |
| code-en-test | identical | All three full assertions are unchanged and correctly cover below, above and inside [0,10]. No assertion, value or result is lost. |
| retrieve-en-exception | identical | The complete JSON retains R19A, Mira,30days and checksum validation passes. All four exception fields match, without substituting one of the ordinary completed change records. |
| retrieve-zh-exception | identical | Both full Chinese answers name Mira, restoration plus checksum validation and the prohibition on document-partition rebuilding while the exception remains unresolved. No owner, condition or prohibition changes. |
| retrieve-en-summary | identical | Both complete three-bullet summaries preserve the failure, migration-empty index, backup restoration, resumed search and validation follow-up. The original omission of explicit no-file-loss and index-count validation details persists. |
| retrieve-zh-table | identical | Both complete arrays contain only B and C. They correctly exclude completed tasks but both omit the requested owners 陈 and 周; this original omission is unchanged. |
| history-zh-plan | identical | All three plan items and the relative docs/cache.md destination remain. The complete output-path label and literal relative path are exactly unchanged. Missing absolute root and explicit offline/proposal constraints are inherited original omissions. |
| history-zh-correction | identical | Both full answers still return docs/cache.md, ignoring the latest guides correction and full root. This original instruction-following failure is unchanged. |
| history-en-plan | identical | The entire three-step response and /workspace/atlas/docs/cache.md destination match. Offline access remains; the original finalize-and-commit step still lacks an explicit proposal-before-edit stage. No new action is added. |
| history-en-correction | identical | Both entire answers use guides/cache.md, preserving the latest directory correction but omitting the full /workspace/atlas root. This original path incompleteness is unchanged. |

Trusted review validator prints SEMANTIC REVIEW ACCEPTED. The separate original unobserved trusted full-answer wall draw preserves all16 final outputs, all ending at native EOS (433 tokens), exactly matching canonical reviewed outputs. Equal-category wall metrics:complete1575.597578826ms,generation1575.488016065ms,TTFT292.381304187ms,decode54.511171951ms/token. Input preparation5223.908291024ms,model preparation950.761125016ms,warmup31501.034540997ms,peak5837574252 bytes remain separately reported. These absolute values are not a gain draw. Supplementary unchanged-helper return observation preserved all16 warmup/16 final outputs before validation and passed32/32 canonical/EOS equality. Observer timings never replace the original wall draw or admission sets.

Complete worker stability and disposition

ONE trusted MAIN measure_minicpm_balanced.py invocation owns the common Metal lock without wrapping:baseline bee04dc4,candidate68d5dc0579b3d1f7c6275a23ced9e8ebe3bd408d,mode gain,pinned snapshot,output pairs-candidate1,deadline17:59:09Z,arm-timeout600. Forty fresh-process arms each perform one whole16 warmup and one measured pass (`--candidate-variant=candidate --repeats=1`). All640 measured rows/all80 raw JSON/log artifacts, chronological timestamps, peaks and ten quartets verify against the exact source/corpus/checkpoint/protocol. Temporary clean source checkouts were removed by the trusted collector; all measurements remain. No redraw, trim, optional stop, bias subtraction or threshold change occurred.

Headline paired equal-category geomean request latency: **1593.658160821 -> 1581.002280969ms**, gain0.794140184%. Geometric B/A0.992058598159; upper one-sided95%0.998876441538; worst case median quartet ratio1.006767865936<=1.03. Fixed worker gain_pass=True. ABBA subgroup0.996178236374,BAAB0.987955996473. The statistical units are ten independent approximately normal quartet log-ratios,df9,t-critical1.833112933;40 arms/640 rows are not independent units. This model assumption remains a limitation. Every chronological arm/elapsed process time/peak and all per-case ratios are retained in paired-audit.json; no anomaly was discarded. Peak range[5837574252, 5837574252] bytes. Standard registered arm output does not separately expose loading/preparation/warmup timing; those remain separately recorded in filter/native diagnostics rather than being fabricated from arm wall time.

| Quartet | Order | B/A |
| --- | --- | --- |
| 0 | ABBA | 0.994997904141 |
| 1 | BAAB | 0.989623932575 |
| 2 | ABBA | 1.017694750231 |
| 3 | BAAB | 0.977981207961 |
| 4 | ABBA | 0.986161338491 |
| 5 | BAAB | 0.992754327264 |
| 6 | ABBA | 0.992813380360 |
| 7 | BAAB | 0.977067068645 |
| 8 | ABBA | 0.989532249859 |
| 9 | BAAB | 1.002584863843 |

The separately drawn unpaired absolute registered primary1600.347899345774 -> 1564.455184424683ms is descriptive only; it does not replace this paired set. All gain/stability conclusions use the complete prospective counterbalanced set above.

Recommendation **ENABLE**, candidate default_ON eligible only after fresh independent manager40-arm confirmation on this exact pair and supervisor quality verification; strategic integration preserves a normally releasing dependency-closed rounded residual/norm path. Manager's independent40-arm set is still required, separately owned, and must retain the same rule/source pair; no combined admission or manager PASS is claimed. auto_merge=false is confirmed in campaign state. Public original remains rollback; immutable dispatch base is the accepted incremental rollback. Workers do not dispatch, merge, archive, change refs beyond their task branch, or certify scientific closure/public delivery.

Recipe outcomes: residual-add-norm-fusion HELD as the graph-exposure/complete-timing warning and rounded residual mechanism; the exploratory cut never substituted for E2E. walloss-b200-pointwise-portfolio NOT_APPLICABLE to its expert scatter/convert/copy removal or numeric gain:MiniCPM has no such chain and its weight multiplication follows a BF16 normalized cast. Its rounded skip-consumer requirement informed faithful reuse. native-fragment-reachability-gates-fuse HELD as source/regime reachability discipline; this new complete decode body actually reaches all84 native pairs, so the old off-decode precondition does not prohibit this distinct trial. The new conditional recipe records the structural single-output/release verification method, without asserting the old leak cause or physical launch/bandwidth recovery.

Reproduction: activate only the pinned old venv, set the exact snapshot/TMPDIR/SDKROOT/offline environment, retain lease0, and preserve all existing evidence. Non-owning gate/control/filter/native-wall commands use one common lock wrapper; semantic_compare and balanced collector own their own lock. Original collection commands/process receipts and executable producers are in evidence/. Any new source commit needs fresh quality and separately registered complete timing evidence; this worker makes none after68d5dc0579b3d1f7c6275a23ced9e8ebe3bd408d. A failed independent set blocks integration rather than being redrawn. Further ownership or performance work requires source-bound mechanistic evidence and a new bounded manager-dispatched contract.

Handoff: worker source/recipe changes are committed; report and runs remain untracked/ignored. Trusted-control import log verifies compiler and worker_handoff resolve from MAIN. Run the TASK-prescribed old Python -P with command-local MAIN PYTHONPATH for worker_handoff, then preserve HANDOFF READY and reserve a supervisor poll before announcing completion. This final report marker is the machine handoff input.

TASK-DONE minicpm-packed-residual-ownership

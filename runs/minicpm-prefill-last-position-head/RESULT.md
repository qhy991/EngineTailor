---
slug: minicpm-prefill-last-position-head
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1976.221445885919
metric_after: 1615.8932656963043
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr: 
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-last-token-head
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Complete worker40-arm set passes the fixed stability and case rule with 18.233188 percent geometric latency gain; independent manager confirmation remains required before source admission.
direction_evidence: RESULT.md,runs/minicpm-prefill-last-position-head/performance-audit.json,runs/minicpm-prefill-last-position-head/pairs-candidate1/receipt.json,runs/minicpm-prefill-last-position-head/gate.json,runs/minicpm-prefill-last-position-head/semantic/review.json
direction_reopen_trigger: A separately registered distinct implementation or measured noise mechanism, full unchanged quality and both complete40-arm sets; no redraw of this candidate.
successful_source_qualification: false
hardware_qualified: false
independent_manager_confirmation: pending
source_admission: pending_independent_manager40_arm
worker_stability_rule: PASS
summary: Complete worker40-arm set passes the fixed stability and case rule with 18.233188 percent geometric latency gain; independent manager confirmation remains required before source admission.
---

WIN: Complete worker40-arm set passes the fixed stability and case rule with 18.233188 percent geometric latency gain; independent manager confirmation remains required before source admission.

Exact candidate `34b65bb4a075f01f2224292e896a1a1c64e68b07` from immutable dispatch base `a1c78e9a56cc9ff283b580d645b026f800cece4c`. Only worker-owned source and recipes were committed once, before committed quality and canonical timing. No later source/recipe commit occurred. RESULT.md and every runs/** artifact remain uncommitted for supervisor archive. This worker recommendation does not claim source integration, final qualification, scientific saturation or public delivery. Supervisor auto_merge=false retains the verified candidate; the manager must independently pass a fresh complete40-arm set on this same exact source pair before admission.

Target/environment: openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4 GPU/16GiB unified memory/macOS27.0 arm64, BF16 B1 agent-v1-b1-ctx4096-o256. All16 bilingual real requests/four equally weighted categories, native template, greedy non-thinking, context4096/output256, EOS and full130560 vocabulary remain unchanged. Python3.14.3 is /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python; mlx/mlx-metal0.31.2, mlx-lm0.31.3, transformers5.4.0, tokenizers0.22.2, torch2.12.1. Snapshot is /Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52. SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk; TMPDIR=/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/. HF/Transformers stayed offline. CUDA_VISIBLE_DEVICES=0 matches the dispatch lease; no CUDA probe, device reselection, package install/upgrade or stock site-packages write occurred. Full package/RECORD inventories are checked before and after. No legacy contract warnings or unknown acceptance fields exist.

Dispatch start07:40:34Z and hard deadline10:40:34Z on2026-10-05 are immutable and match the supervisor worker_budget binding. Ordinary bounded drivers include lock waits and signal only owned groups. Canonical collection cutoff09:30:00Z is earlier than the hard collection ceiling10:20:34Z, reserving at least20min and a supervisor poll. Actual40-arm collection 2026-10-05T08:06:03.518591+00:00 to 2026-10-05T08:56:53.900029+00:00; process records preserve exact argv/timestamps/terminal status. No clock was extended.

MEMORY/EVIDENCE: read recipes/INDEX.md, MiniCPM EXPERIENCE history, native-fragment-reachability-gates-fuse, skills/enginetailor-profiling/SKILL.md, trusted continuation authorization/PLAN/head/core/budget reviews, timing amendment and both archived seed/core reports plus selected profiles. Chinese-red whole-prefill compilation and unfavorable single-storage trials remain skipped. The consulted recipe HELD as consumer/regime reachability discipline, without transferring CUDA ceilings to Metal. Upstream Llama.model computes all42 decoder positions and final ordered norm, then lm_head projects supplied rows. Session consumes only logits[:,-1,:], evaluates top1 and all42KV states, and reads back the scalar. Existing full-step decode has84 explicit arrays and a moving index; native growth remains its fallback.

Old qualified selected profile nominated output-head work: native P342/P2029 prefill522.314/3141.056ms; barrier-separated decoder460.483/2778.538ms and full-sequence head59.822/338.203ms, approximately11% of those diagnostic sums. Decoder dominates. Forced barriers change lazy materialization and do not establish removable composed cost. Physical GPU busy/top shaders/bandwidth and calibrated roofline remain UNKNOWN.

HYPOTHESIS/TRY: reuse the complete upstream decoder and final norm, then supply hidden[:,-1:,:] to the unchanged native BF16 untied Linear. The instance-owned selected-forward seam chooses only fresh B1 int32 inputs, no external embeddings and42 zero-offset/unallocated native KV caches. Preserve all previous decoder positions, complete vocabulary, cast/weight semantics, argmax/synchronization, local/block/full-step arithmetic and native growth. Public remains the frozen rollback; immutable dispatch base is the incremental rollback. No copied weight, per-op wrapper, new compiler, full-prefill capture, quantization or projection concatenation. Falsifiers are absent native savings, changed state/first token, quality regression or failure of fixed complete-quartet admission.

Guard/CPU smoke passed before edits and before model loading. The registered immutable dispatch-base candidate/repeats1 benchmark ran one full16-case warmup and one measured pass: primary1961.562967ms, peak6318714980bytes. This noisy absolute anchor is not the paired gain denominator; all rows/spikes remain. One source candidate and one complete canonical set were tried.

Exploratory native filter: whole16-case old/narrow warmup, then three synchronized fresh comparisons per case with alternating order. All48 first top1s and all4032 state-array comparisons are identical, all42 offsets/positions preserved. All16 median ratios favored narrowing, with large retained old-path spikes (P89/P126 medians450.766/419.652ms). No filter/redraw or physical attribution; this is non-admitting. The CONDITIONAL recipe records the native consumer/state lesson, with definitive E2E disposition bound here.

| Case | P | Native old/narrow p50(ms) | Ratio |
|---|---:|---:|---:|
| tool-zh-search | 342 | 552.928 / 501.743 | 0.907428 |
| tool-en-read | 338 | 608.070 / 499.995 | 0.822266 |
| tool-zh-json | 89 | 450.766 / 154.742 | 0.343286 |
| tool-en-route | 89 | 171.323 / 159.497 | 0.930973 |
| code-zh-fix | 76 | 170.611 / 159.436 | 0.934499 |
| code-en-fix | 83 | 172.147 / 158.012 | 0.917889 |
| code-zh-review | 77 | 174.422 / 161.579 | 0.926366 |
| code-en-test | 91 | 179.784 / 163.084 | 0.907111 |
| retrieve-en-exception | 2029 | 3379.909 / 2870.441 | 0.849266 |
| retrieve-zh-exception | 2032 | 3190.608 / 2952.070 | 0.925237 |
| retrieve-en-summary | 126 | 419.652 / 191.593 | 0.456553 |
| retrieve-zh-table | 100 | 200.745 / 181.859 | 0.905920 |
| history-zh-plan | 181 | 284.737 / 257.774 | 0.905306 |
| history-zh-correction | 183 | 285.414 / 258.269 | 0.904893 |
| history-en-plan | 168 | 298.788 / 258.403 | 0.864835 |
| history-en-correction | 169 | 281.166 / 255.317 | 0.908064 |

Committed consumer/state check: all16 first tokens and84 complete arrays per case match the full native fallback; all42 cache offsets equal each full prompt length. The committed narrowed head has16 hits, then17 for the growth test. P2029+20 decode inputs reaches2049 with all42 offsets2049/capacity2304,19 full-step hits and one growth_or_state fallback. source-audit.json proves protected oracle helpers/Session AST, local/table/block arithmetic and full-step body AST unchanged; seven other target files are byte-identical to dispatch.

Registered committed gate printed GATE PASS:432/433=99.769053%, EN262/262=100%, ZH170/171=99.415205%, above98% overall and each language. Only retrieve-zh-exception teacher step22 differs, as in the qualified old-stack seed. Separate registered negative control printed CONTROL PASS, actual corrupt0/433, EN0/262 and ZH0/171. All raw per-case scores/timings remain in gate/control JSON/log. Guard and CPU smoke passed before/after edits and on committed source. Cold gate timing does not substitute for warmed performance.

Canonical meaning review: trusted main semantic_compare.py reused92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public originals, SHA c8b0de5e0b4e99d3cb28b11a12b2a8544f5ccd510c142148e277fe4057490673, without regeneration. Codex /root read every complete original/candidate text, rubric, native XML/JSON/Python, token IDs, finish and character diagnostics.14 identical/two equivalent; all16 EOS, no new refusal, contradiction, omission, unreadability or damaging truncation. code-zh-fix changes 'This returns a new sorted list without modifying the original.' to 'This function returns a new sorted list without modifying the original.', with identical sorted(items) code and immutability. history-zh-plan changes '输出路径：docs/cache.md' to '输出完整路径：docs/cache.md', same actions/destination and inherited omissions. Original preview dry_run=false, mutable-None wording, wrong None/falsy equivalence, missing owners/no-file-loss wording, relative paths and Chinese guides-correction failure are recorded honestly as unchanged original defects. No generated code/tool call was executed. Each named per-case review gives substantive reasoning/excerpts; trusted --check-review printed SEMANTIC REVIEW ACCEPTED. Provenance validates binding, not semantic judgment.

PERFORMANCE/JUDGE: trusted main measure_minicpm_balanced.py owned the common Metal lock and was not externally wrapped. Exactly ten alternating ABBA/BAAB quartets,40 fresh immutable-source arms; each unchanged registered repeats1 benchmark has one whole16-case warm pass and one measured pass. All640 measured case rows,80 raw JSON/log artifacts and40 start/end pairs are preserved. No redraw, trimming, optional stopping, pooling, bias/stock subtraction or fixed effect-size floor. Ten quartet log-ratios are statistical units; df9, Student critical1.833112933, with the prescribed approximate independence/normality limitation. Independent CPU audit recomputes every raw equal-category metric, source/corpus/hash binding, quartet ratio/CI and case guard; all80 artifact hashes match.

Primary before→after **1976.221446→1615.893266ms**; geometric B/A **0.817668115615**, gain **18.233188%**. Lower/upper one-sided95% bounds **0.775499048656/0.862130196617**. Case guard **PASS**, worst median quartet B/A **0.977357491761** versus≤1.03. ABBA **0.815531783629**, BAAB **0.819810043845**. All chronological movements, case ranges and anomalous samples remain in performance-audit.json and raw receipt; no drift correction is applied.

| Quartet | Placement | B/A |
|---|---|---:|
| 0 | ABBA | 0.859402295001 |
| 1 | BAAB | 0.831479128252 |
| 2 | ABBA | 0.652785080932 |
| 3 | BAAB | 0.790779541810 |
| 4 | ABBA | 0.862456320077 |
| 5 | BAAB | 0.797051332105 |
| 6 | ABBA | 0.907876205043 |
| 7 | BAAB | 0.801653672811 |
| 8 | ABBA | 0.821247357248 |
| 9 | BAAB | 0.881426935286 |

Below are descriptive medians over each role's20 observations; admission instead uses each case's median of ten geometric quartet ratios.

| Case | A/B request p50(ms) | A/B TTFT(ms) | A/B decode(ms/token) | Quartet B/A p50 |
|---|---:|---:|---:|---:|
| tool-zh-search | 1928.696 / 1797.197 | 546.128 / 479.820 | 56.290 / 54.844 | 0.783409697 |
| tool-en-read | 1831.295 / 1572.089 | 689.977 / 479.754 | 55.592 / 54.642 | 0.826540025 |
| tool-zh-json | 1361.810 / 1138.112 | 377.602 / 155.675 | 55.354 / 54.497 | 0.822809808 |
| tool-en-route | 1536.902 / 1527.849 | 167.298 / 155.213 | 54.864 / 54.785 | 0.977357492 |
| code-zh-fix | 1895.792 / 1523.660 | 502.656 / 154.098 | 55.649 / 54.727 | 0.799650315 |
| code-en-fix | 2667.835 / 2511.987 | 328.454 / 156.602 | 55.572 / 54.787 | 0.932701181 |
| code-zh-review | 1623.098 / 1203.480 | 595.552 / 154.520 | 54.303 / 55.132 | 0.789847598 |
| code-en-test | 2690.746 / 2577.985 | 259.778 / 156.599 | 55.455 / 55.018 | 0.957816873 |
| retrieve-en-exception | 7067.050 / 5153.526 | 4371.986 / 2807.728 | 65.162 / 57.178 | 0.744364506 |
| retrieve-zh-exception | 5426.341 / 4689.342 | 3194.405 / 2852.373 | 68.739 / 58.206 | 0.733673185 |
| retrieve-en-summary | 2554.054 / 2384.271 | 201.443 / 181.714 | 55.831 / 55.080 | 0.959515364 |
| retrieve-zh-table | 911.089 / 503.766 | 592.552 / 175.695 | 53.821 / 54.853 | 0.643823328 |
| history-zh-plan | 2362.175 / 2170.813 | 403.769 / 249.848 | 55.572 / 54.982 | 0.937347533 |
| history-zh-correction | 505.559 / 470.436 | 277.642 / 249.084 | 56.432 / 55.372 | 0.808341477 |
| history-en-plan | 2346.622 / 2268.853 | 275.276 / 248.793 | 55.478 / 54.616 | 0.942164122 |
| history-en-correction | 510.055 / 465.522 | 285.302 / 245.585 | 55.625 / 54.980 | 0.646473750 |

Paired peak MLX memory ranges(bytes): A[6318714980, 6318714980], B[5837574252, 5837574252]. Peak allocator memory does not establish physical bandwidth.

Trusted complete-answer helper SHA bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580 ran through one lock_run wrapper, whole16-case native warmup and full native-EOS pass. All text/raw text/token IDs/finish reasons match the reviewed candidate. Absolute equal-category full wall1582.784373ms, TTFT289.930238ms, decode54.436545ms/token, peak5837574252bytes. Input preparation4219.842ms, model preparation802.798ms and warmup31435.046ms are separate. Native output lengths/EOS and all16 raw timings remain in complete-answer-wall.json. This diagnostic is not a gain denominator or fewer-token claim.

Lock/process audit: baseline/native filters/gate/control/native wall each had exactly one lock_run wrapper at /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock. Semantic and balanced collectors own the lock and were never wrapped. All model-bearing owned children are reaped; no model service is resident. Final preservation/cleanup/evidence manifests bind task/source/helper/environment/corpus/outputs. Only candidate.py, engine.py documentation, the CONDITIONAL recipe and INDEX were committed.

Bindings: numerical corpus622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8; suite9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842; snapshot manifestc3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b. Intake0d6f1cc82a983a8abbf024de20aff5486d9fe39a60ab9c320d79ae8a812f000d and admitted mlx/mlx-lm selection remain unchanged. Complete semantic hashes and named reviews live beside exact-commit performance. Trusted MAIN compiler/handoff import paths are verified in trusted-control-imports.log; command-local PYTHONPATH and -P prevent old control shadowing. Target checks still execute task modules. Final HANDOFF READY is required before the completion marker is printed.

The worker gain is larger than the barrier head nomination and ordinary native-filter savings. Baseline A arm primaries span1615.867..2776.486ms; candidate B spans1580.245..1693.207ms. A retrieval request reaches12561.042ms versus B maximum5947.400ms, and several short A prefills have repeated large spikes. This is a role-associated end-to-end observation, not identified pure head arithmetic recovery. The measured peak reduction481140728bytes could nominate allocation pressure, but physical memory pressure/host interference/shader causes remain UNKNOWN. All spikes stay in the fixed statistic; no clean-card estimate, trimming, bias correction or extra draw is made. timing-anomaly-review.json records chronological first/last-five descriptive aggregates. Independent manager confirmation on the same exact source pair must pass the unchanged full set before any admission.

Exact evidence bindings: paired receipt SHA256 4ae4bd17510388b1c49ec248975af250474661b126b29f5e41c7b6dcd84ec643; semantic pair SHA256 956bff6a58957ff7baf00ac48ca6227438afbbf3a553ab6e608833c51b6c762a. Every measured arm binds the same numerical corpus, suite, checkpoint manifest and exact source. Full raw output pairs, per-case named judgments and native complete outputs remain preserved beside all timing evidence.

Completion audit passed at2026-10-05T09:01:36Z; source inputs and declared scope are clean, all registered worker evidence is complete, and98minutes remain before the immutable hard deadline for handoff/observation.

TASK-DONE minicpm-prefill-last-position-head

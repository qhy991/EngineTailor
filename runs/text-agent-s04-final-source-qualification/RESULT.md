---
slug: text-agent-s04-final-source-qualification
verdict: FAIL
gate: FAIL
successful_source_qualification: false
candidate_commit: 060c58b20e40faffe3f70b4c220f21a8d85c6b08
default_on: false
win_bar_met: false
strategic_merge: false
regressions: short TTFT median paired ratio 1.088279605714 exceeds 1.03; no introduced semantic regression
metric_name: text_agent_perf8_geomean_complete_response_ms
metric_before: 10301.7649235243
metric_after: 10279.155888087962
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-text-agent32-v1
gate_module: enginetailor.models.mlx.gate_agent_text
precision: bf16
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: text-agent-final-source-qualification
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The complete unchanged-source qualify draw failed short TTFT at 1.088279605714 versus the 1.03 guard despite passing numerical groups and identical full answers; the prescribed control was refused after that failed confirmation.
direction_evidence: RESULT.md,runs/text-agent-s04-final-source-qualification/validation.json,runs/text-agent-s04-final-source-qualification/worker-gate.log,runs/text-agent-s04-final-source-qualification/worker-control.log
direction_reopen_trigger: Manager disposition and a separately authorized prospective task with evidence addressing short TTFT variability; no same-source redraw, threshold change or deadline extension is authorized here.
summary: All32 fresh answers, numerical32 and all12 performance arms completed; short TTFT rejected final source qualification, control admission failed, source unchanged, archive-only.
---

Final source qualification FAILED. The complete worker gate printed GATE FAIL and exited 1. Its only failed performance guard was short TTFT, whose median paired candidate/base ratio is **1.088279605714**, above 1.03. The primary perf8 complete-response geometric mean was **10301.764923524 to 10279.155888088 ms**, ratio 0.997805324078. A lower aggregate point estimate cannot override the failed guard. Both labels execute the identical source and fusion selection; no source speedup is established.

The prescribed negative-control command was invoked once and printed CONTROL FAIL, exit 1: `earlier same-source confirmation failed or is incomplete; redraw forbidden`. It refused admission before evaluating corruption, so no successful corrupt-output discrimination is claimed. The faithful failure is retained and no redraw was attempted. Successful_source_qualification is false; there is no source-promotion or public-qualification authority from this task.

This task measures the unchanged source at `060c58b20e40faffe3f70b4c220f21a8d85c6b08`. The contract is measurement/archive_only with no source_change_paths. There is no worker source commit. Source, oracle, frozen originals, dependencies, generation settings and acceptance sets remain unchanged.

The hypothesis is that the unchanged fusion source preserves the complete frozen round32 answer payloads, reaches at least 98% teacher-forced agreement overall and in each language/length group, and satisfies every registered perf8 E2E and defined length TTFT/TPOT median ratio at most 1.03 with the complete allocator checks. This qualification does not require or claim source gain. One faithful worker gate and its corrupt control are authorized. A failed or incomplete attempt cannot be redrawn.

The contract's benchmark argv remains exact, including its 21:35:29 UTC option. The dispatch deadline 21:28:14 UTC is stricter and controls this task. An inherited ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC limits model work to 21:25:14 UTC, leaving three minutes for failure reporting and handoff. The trusted guard takes the minimum deadline. No clock extension is used.

Initial CPU smoke passed before the model run. All model work uses one real /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock acquisition with inherited descriptors. The absolute controller scripts and immutable /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv interpreter are used with -P. No CUDA probe, CUDA visibility change, package installation or site-packages edit is performed.

The admitted calibration candidate32 collection was copied solely for the prescribed semantic prerequisite. Its receipt SHA256 is `3b7925c552997f4b79e08e15e62eb9a083aafb0ffc81c440a64ede9b1252d826`. No calibration timing draw or confirmation was copied. The trusted semantic tool generated new complete pairs, and Codex independently read all 32 original/candidate texts and finish reasons. Six rubric cases were assessed against the complete input messages; every rubric criterion and critical failure has a case-specific reason. The trusted review checker accepted this newly authored review. All 32 answer payloads are identical. Absolute round quality is 6 passed and 26 failed. The original full212 quality remains 15 passed, 196 failed and 1 uncertain; this round observes 32 candidate cases and leaves 180 unobserved. Full212 public qualification remains separate.

Retained defects include the Chinese summary's truncated repeated citations, both joins' malformed/truncated JSON, both untrusted-text cases' incorrect Birch-000/budget9999 result, synthesis-zh's invented D-17 citation and fourth heading, and synthesis-en's repetitive actions and unsupported approval advice. These are baseline failures. English rewrite, recipient clarification and the four tool-selection/recovery cases supply the six absolute passes.

The consulted feedback-rollout-gate-length-must-match-production recipe is HELD as scope discipline: full registered prompts, native EOS, all output caps, long-context cases and warmup output joins are retained. The source is unchanged, so this task does not independently reproduce the recipe's shape-change numerical mechanism. ceiling-estimates-expire-when-the-tip-moves is HELD as source-bound evidence discipline: fresh full evidence is required at this exact tip, and no old ceiling or unchanged-source calibration is used to close optimization directions. No new generalizable optimization mechanism is established, so no recipe or runtime variant is added.

No profiler or speedup coding belongs to this bounded contract. Top-kernel attribution and recoverable optimization headroom are not measured here. Performance reporting describes the registered complete-response boundary and its TTFT/TPOT strata without claiming kernel bottlenecks, whole-step graph coverage, saturation or public hardware qualification. The selected API is recorded per request; model loading and tokenization are outside the request interval, while fresh KV, generation, stream drain, synchronization and full text decode are inside it.

Independent supervisor re-collection, gate/control verification and archive are subsequent mandatory lifecycle actions. Worker completion cannot declare those actions accepted in advance. Public full212 collection/review and publication are outside this task.

The exact registered benchmark was invoked once; benchmark_repeats=6 denotes its internal six pairs, not six gate invocations. Its command and the once-invoked control command are:

```sh
/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_agent_text.py --runtime-worktree . --mode=qualify --deadline-utc=2026-10-10T21:35:29Z
/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/mlx/gate_agent_text.py --runtime-worktree . --mode=qualify --negative-control --deadline-utc=2026-10-10T21:35:29Z
```

Numerical agreement uses the frozen independent PyTorch/MPS BF16 trajectories. All registered overall, language and length groups passed the 98% floor. Per-case values remain reported without adding a new per-case acceptance threshold.

| Group | Agreement | Percent | Result |
|---|---:|---:|---|
| all | 3622/3637 | 99.587572% | PASS |
| language:zh | 1709/1710 | 99.941520% | PASS |
| length:short | 935/945 | 98.941799% | PASS |
| language:en | 1913/1927 | 99.273482% | PASS |
| length:2k | 1390/1393 | 99.784637% | PASS |
| length:32k | 1104/1106 | 99.819168% | PASS |
| length:8k | 193/193 | 100.000000% | PASS |

The reported cases below 98% were clarify-en 22/23, synthesis-en 286/294 and edit-en 5/6. They do not change the registered group rule. All 32 case counts are retained in result.json and validation.json.

All six pairs and their raw arm scores are retained. No trimming, pooling, optional stopping, extra draw or favorable redraw was used.

| Pair | Order | A score ms | B score ms | B/A |
|---|---|---:|---:|---:|
| 1 | AB | 10304.676613806 | 10291.069135642 | 0.998679485182 |
| 2 | BA | 10274.403783862 | 10294.755800675 | 1.001980846504 |
| 3 | AB | 10281.912436149 | 10280.068194066 | 0.999820632388 |
| 4 | BA | 10384.287344017 | 10298.549505147 | 0.991743502849 |
| 5 | AB | 10267.587211390 | 10283.758337663 | 1.001574968485 |
| 6 | BA | 10298.164335264 | 10226.905670371 | 0.993080449819 |

All 16 performance guards follow. Each E2E guard is the median of six paired case ratios. Each phase/length guard is the median of six within-pair bilingual geometric-mean ratios. These are not ratios of pooled medians.

| Guard | Median paired B/A | Limit | Result |
|---|---:|---:|---|
| synthesis-zh--short--natural | 0.998949286340 | 1.03 | PASS |
| synthesis-en--short--natural | 1.000965820866 | 1.03 | PASS |
| summary-zh--2k--middle | 1.007568897222 | 1.03 | PASS |
| summary-en--2k--middle | 0.997532764759 | 1.03 | PASS |
| memory-zh--8k--middle | 0.990508751632 | 1.03 | PASS |
| memory-en--8k--middle | 1.009131424331 | 1.03 | PASS |
| semantic_retrieval-zh--32k--middle | 1.000122336217 | 1.03 | PASS |
| semantic_retrieval-en--32k--middle | 0.999712131527 | 1.03 | PASS |
| ttft_ms:short | 1.088279605714 | 1.03 | FAIL |
| ttft_ms:2k | 0.991919333997 | 1.03 | PASS |
| ttft_ms:8k | 0.999685320577 | 1.03 | PASS |
| ttft_ms:32k | 0.999618901067 | 1.03 | PASS |
| tpot_ms:short | 0.990847119926 | 1.03 | PASS |
| tpot_ms:2k | 1.003052539384 | 1.03 | PASS |
| tpot_ms:8k | 0.991671473903 | 1.03 | PASS |
| tpot_ms:32k | 1.001589472156 | 1.03 | PASS |

The six short TTFT strata show the complete evidence for the failed guard. No cause is established by these observations alone.

| Pair | A zh/en TTFT ms | B zh/en TTFT ms | B/A geometric mean |
|---|---:|---:|---:|
| 1 | 116.263750 / 111.994834 | 117.642584 / 183.849083 | 1.288818772000 |
| 2 | 149.192791 / 185.234584 | 141.918166 / 171.738083 | 0.939111900749 |
| 3 | 124.786709 / 121.218542 | 149.891167 / 436.947375 | 2.080817032609 |
| 4 | 127.349000 / 525.976833 | 131.336166 / 113.642000 | 0.472041871717 |
| 5 | 123.465834 / 169.414667 | 165.294125 / 147.037792 | 1.077939272185 |
| 6 | 128.123042 / 133.703792 | 142.996459 / 144.590792 | 1.098619939242 |

Every raw arm has eight warmups and eight measured requests with full token IDs, text and finish reasons. All 192 performance payloads and the 32 fresh quality answers join exactly to the reviewed complete answers. The arm directories below contain their immutable receipts and full outputs.

| Arm | Pair / role | Measured score ms | Warmup score ms | Full raw output directory |
|---|---|---:|---:|---|
| 00 | 1 / base | 10304.676614 | 10196.622247 | [arm00](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm00) |
| 01 | 1 / candidate | 10291.069136 | 10211.319024 | [arm01](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm01) |
| 02 | 2 / candidate | 10294.755801 | 10255.725848 | [arm02](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm02) |
| 03 | 2 / base | 10274.403784 | 10275.564580 | [arm03](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm03) |
| 04 | 3 / base | 10281.912436 | 10249.481984 | [arm04](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm04) |
| 05 | 3 / candidate | 10280.068194 | 10259.845601 | [arm05](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm05) |
| 06 | 4 / candidate | 10298.549505 | 10204.524798 | [arm06](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm06) |
| 07 | 4 / base | 10384.287344 | 10234.874055 | [arm07](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm07) |
| 08 | 5 / base | 10267.587211 | 10275.050041 | [arm08](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm08) |
| 09 | 5 / candidate | 10283.758338 | 10218.753081 | [arm09](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm09) |
| 10 | 6 / candidate | 10226.905670 | 10231.008366 | [arm10](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm10) |
| 11 | 6 / base | 10298.164335 | 10234.824803 | [arm11](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/independent-draw/arm11) |

Descriptive per-case medians of all six observations per role follow. They do not replace the paired guard decision.

| Case | Input / output tokens | Finish | A / B E2E ms | A / B TTFT ms | A / B TPOT ms |
|---|---:|---|---:|---:|---:|
| synthesis-zh--short--natural | 321 / 257 | stop | 4257.887063 / 4234.500771 | 126.067855 / 142.457313 | 16.020469 / 15.873045 |
| synthesis-en--short--natural | 304 / 403 | stop | 6568.381167 / 6558.862916 | 151.559230 / 159.387937 | 15.923179 / 15.789901 |
| summary-zh--2k--middle | 1536 / 512 | length | 9806.161687 / 9872.958521 | 928.591895 / 935.219750 | 17.381630 / 17.418722 |
| summary-en--2k--middle | 1551 / 296 | stop | 5765.072729 / 5778.186166 | 615.729125 / 602.341354 | 17.455189 / 17.555295 |
| memory-zh--8k--middle | 7243 / 30 | stop | 5045.471562 / 5010.799271 | 4309.002978 / 4280.754396 | 25.587555 / 25.385352 |
| memory-en--8k--middle | 7169 / 36 | stop | 5083.746563 / 5137.361563 | 4218.535063 / 4246.444375 | 25.090060 / 25.249819 |
| semantic_retrieval-zh--32k--middle | 30809 / 31 | stop | 49316.302000 / 49323.659417 | 47669.564625 / 47658.530729 | 55.059701 / 55.081500 |
| semantic_retrieval-en--32k--middle | 30720 / 256 | length | 61782.086854 / 61731.765042 | 47484.061437 / 47441.936125 | 56.022376 / 56.094579 |

The draw's active allocator peak was 5686194536 bytes; its maximum observed same-snapshot active plus cache was 9606917256 bytes. Across all fresh answers, trajectories, warmups and measurements, the active peak was 5686195032 bytes and maximum observed active plus cache was 9606917256 bytes. Preparation maxima were 1208361652 peak-active bytes and 1212234148 observed active-plus-cache bytes. Every preparation/before/after observation passed the unchanged 17179869184-byte limit. Full-lifetime reserved-memory peak remains unknown. No active peak was added to a cache observation from another time.

Recorded selected API: Session.prefill_top1/decode_top1. The environment is Apple M4 16 GiB, macOS 27.0.1 arm64, Python 3.14.3, MLX 0.31.2, MLX-LM 0.31.3 and torch 2.12.1. Full package and checkpoint identity is retained in validation.json and every collection manifest.

The gate admission began 2026-10-10T20:00:46.347793+00:00 and its result was written 2026-10-10T21:16:22.071726+00:00, 4535.724 seconds or 75.595 minutes. This is complete gate wall cost from admission, including fresh answers, numerical collection and all twelve arms. Worker elapsed time at report assembly 2026-10-10T21:18:41.805246+00:00 was 80.463 minutes from dispatch. The dispatch deadline remains 2026-10-10T21:28:14Z.

Initial CPU smoke passed before any model work, and smoke-after.log records the final SMOKE PASS. Trusted load_draw recomputed all raw receipts, fixed order, warmup checks and summary; semantic.check_review revalidated the complete review; the recomputed numerical decision equals the saved result. Gate source hashes match admission and result. Frozen pin hashes still match. HEAD and the tracked source diff remain unchanged. The known gate/collector process IDs are absent after exit. No model service was created.

Evidence links: [gate result](runs/text-agent-s04-final-source-qualification/text-agent/060c58b20e40faffe3f70b4c220f21a8d85c6b08/confirm-1791662446347578000/result.json), [gate log](runs/text-agent-s04-final-source-qualification/worker-gate.log), [control rejection](runs/text-agent-s04-final-source-qualification/worker-control.log), [validation](runs/text-agent-s04-final-source-qualification/validation.json), [all raw timing records](runs/text-agent-s04-final-source-qualification/raw-performance-metrics.json), [full semantic pairs](runs/text-agent-s04-final-source-qualification/semantic/pairs.json), [case-specific review](runs/text-agent-s04-final-source-qualification/semantic/review.json), [fresh-answer review](runs/text-agent-s04-final-source-qualification/fresh-answer-review.json), [final smoke](runs/text-agent-s04-final-source-qualification/smoke-after.log).

The complete task is handed off as FAIL for archival. Independent supervisor disposition remains required; no independent acceptance is claimed. Reopening requires manager disposition and separately authorized prospective evidence addressing short TTFT variability. It cannot be achieved by rerunning this failed same-source draw, relaxing the guard, shortening the workload or extending the clock. RESULT.md and runs/** remain uncommitted. The trusted worker_handoff output is retained at runs/text-agent-s04-final-source-qualification/worker-handoff.log.

TASK-DONE text-agent-s04-final-source-qualification

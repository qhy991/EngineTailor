---
slug: r2-prefill-proj-concat
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: TTFT screen failed; one frozen answer has equivalent wording with changed token identity
metric_name: suite_ttft_ms
metric_before: 26591.6641441072
metric_after: 26716.37372634723
metric_direction: lower
metric_scope: descriptive screen medians only; registered benchmark not run
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: projection-weight-fusion=DID_NOT_HOLD;ceiling-estimates-expire-when-the-tip-moves=HELD;native-control-family-alarm-is-not-hardware-diagnosis=NOT_APPLICABLE
direction_id: r2-prefill-proj-concat
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: All six weighted short-tier TTFT differences were slower and mean 16K TTFT increased 25.77 ms; no registered bench is authorized by the failed screen.
direction_evidence: RESULT.md,runs/r2-prefill-proj-concat/exactness.json,runs/r2-prefill-proj-concat/screen.json,runs/r2-prefill-proj-concat/gate.json,runs/r2-prefill-proj-concat/control.json,runs/r2-prefill-proj-concat/semantic/final/receipt.json,runs/r2-prefill-proj-concat/semantic/final/review.json
direction_reopen_trigger: A separately authorized changed layout or dispatch with measured complete-consumer evidence that removes the observed TTFT loss, followed by the full prospective protocol; no redraw of this candidate.
summary: One exact-at-declared-context-shapes prefill concat candidate failed its fixed TTFT screen; numerical gate, negative control and semantic review pass, but no source integration is requested.
---

# Bounded prefill concat experiment

The pre-registered screen rejected the single combined QKV/gate-up candidate. No formal benchmark was run and no integration is requested. Runtime code is retained only on the task branch for the run archive.

The hypothesis reused public MLX matmul with concatenated BF16 weights at L>1, preserving original weights and calls for L1. It removed three sibling projection calls per layer but introduced strided split consumers and 587,202,560 logical resident bytes. The manager's independent-op savings predicted possible headroom. End-to-end screening did not reproduce a TTFT gain. Layout copies, lost overlap and sustained device state remain possible causes, not established explanations.

The tested commit is 91678d9bf1d46ab2ce67284a98598ff62ae7f8fc. Final source eae4862fd7828caa4ab52f945152618a0fb0de0f changes only verdict docstrings; git diff was read in full. Numerical and semantic collection target the final commit. No performance evidence is relabeled to a different accepted commit.

Exactness passed 560 real projection comparisons at all 28 layers and rows 512/1023/4095/4096. Both prefill schedules passed all 1,512 layer outputs and all written K/V rows through offsets 1K/4K/16K. Both generators at both kill-switch settings produced identical 128-token outputs at all three tiers. Exactness took 194.65 seconds, before all timing.

All six pre-registered weighted TTFT differences were positive. The two 16K differences averaged +25.7664165 ms. Median TPOT guardrails passed at all tiers. The full 28 timed requests plus six warmups were preserved. The screen took 208.61 seconds of wall time under both Metal locks, within its 15-minute limit. No partial-component screen or redraw was taken.

The measured 16/4/1 sum of per-tier screen TTFT medians is 26,591.664144 to 26,716.373726 ms. This is descriptive screening, not a registered rank-statistics estimate. No valid/void ABBA bench blocks, twin calibration, MLX ratios, paired Wilcoxon or HL admission result exist for this rejected candidate. They are unmeasured, not passed.

The screen had zero swap-out growth, zero used-swap growth and OS thermal pressure zero at its boundaries. One-minute host load was 4.052 to 5.081, above the bench's contended-label threshold. Both sides were interleaved. Contention is an observed label and does not prove the cause of the deltas or permit a retry.

## Screen medians

| Input tokens | Baseline TTFT ms | Candidate TTFT ms | Baseline TPOT ms | Candidate TPOT ms |
|---|---:|---:|---:|---:|
| 1024 | 325.204292 | 327.286687 | 15.129731 | 15.044603 |
| 4096 | 1702.539646 | 1718.945853 | 19.286468 | 19.118953 |
| 16384 | 14578.236896 | 14604.003313 | 34.929421 | 34.243581 |

## Every timed screen sample

| Repeat | Input tokens | Arm | TTFT ms | TPOT ms |
|---|---:|---|---:|---:|
| 1 | 1024 | baseline | 322.400583012 | 14.939426842 |
| 1 | 1024 | candidate | 326.561916998 | 15.100338913 |
| 1 | 4096 | baseline | 1702.566292006 | 19.170213583 |
| 1 | 4096 | candidate | 1714.023916007 | 18.828543968 |
| 1 | 16384 | baseline | 14481.986749990 | 34.024087929 |
| 1 | 16384 | candidate | 14598.968499995 | 33.930741472 |
| 2 | 1024 | candidate | 326.753499990 | 14.871683402 |
| 2 | 1024 | baseline | 319.008916995 | 14.845720803 |
| 2 | 4096 | candidate | 1681.952624989 | 18.852387142 |
| 2 | 4096 | baseline | 1670.835541008 | 18.851563653 |
| 2 | 16384 | candidate | 14609.038125011 | 34.556420598 |
| 2 | 16384 | baseline | 14674.487042008 | 35.834753283 |
| 3 | 1024 | baseline | 330.620291992 | 14.829065614 |
| 3 | 1024 | candidate | 327.819874990 | 14.847844165 |
| 3 | 4096 | baseline | 1710.896874996 | 19.416272961 |
| 3 | 4096 | candidate | 1751.060625000 | 19.405608268 |
| 4 | 1024 | candidate | 328.796375004 | 15.020866142 |
| 4 | 1024 | baseline | 318.981207995 | 15.320034780 |
| 4 | 4096 | candidate | 1697.850917000 | 19.602120732 |
| 4 | 4096 | baseline | 1722.729417001 | 20.625739173 |
| 5 | 1024 | baseline | 329.659874988 | 16.223196189 |
| 5 | 1024 | candidate | 330.168333996 | 15.864717189 |
| 5 | 4096 | baseline | 1702.513000011 | 19.402722110 |
| 5 | 4096 | candidate | 1723.867790992 | 19.188875984 |
| 6 | 1024 | candidate | 324.255291009 | 15.068338913 |
| 6 | 1024 | baseline | 328.007999997 | 16.036456362 |
| 6 | 4096 | candidate | 1750.283416011 | 19.049029205 |
| 6 | 4096 | baseline | 1666.587542000 | 19.032111220 |

Weighted differences in ms, candidate minus baseline, were 112.411839771, 168.381663854, 115.848327987, 57.528672158, 93.554508057, 274.740152236.

## Memory

The added concatenated weights are 560 MiB logically, while all original BF16 weights remain. The screen recorded process-lifetime MLX peaks after each sample. Because all tier warmups preceded samples, the peak was already 4,583,194,740 bytes at each measured tier in both arms. This is a cumulative peak, not isolated per-request tier allocation. Peak RSS was 1,796,571,136 bytes at each tier in the screen; peak RSS in the instrumented exactness check was 4,825,055,232 bytes. No process reached 12 GiB. All per-request active/cache observations and exactness tier observations remain in the JSON receipts.

## Coverage

1K, 4K and 16K completed exactness and screening with 128 generated tokens, batch one and fresh request KV. Their registered benchmark, baseline/twin/MLX arms and TTFT/TPOT ratios are unmeasured because screening failed. The declared 2K, 8K and 32K exclusions remain unchanged. The bilingual gate and frozen-output semantic protocol are additional quality checks, not substitutes for context-tier performance admission.

## Preparation and boundaries

Initial smoke, post-implementation smoke, and final verdict-only smoke passed. The focused candidate test file passed 66 tests under both Metal locks. The trusted reproduce_campaign check passed using the immutable task venv and local snapshot. No CUDA probe, install, oracle edit, judge edit, target change or dependency mutation occurred. The dedicated external submit preflight/best API is not configured in this campaign package. The trusted campaign integration_head equals .task-base b0dec95a782145b3df9451d3a27fd34dbf53921f; the supplied phase-0 evidence binds its unchanged runtime to the prior qualified f6691d81 tip. runs/LATEST.md and prior handoffs did not exist at entry; campaign/task were running and no closure marker existed.

The compiled contract has no legacy warnings. Its explicit MLX-floor-only exception would control the formal bench, but was never reached. GitHub tracking could not be read or updated because gh returned HTTP403 rate-limit and the web fallback failed. No issue or PR update is claimed. Git commit emitted a packed-refs.lock maintenance warning but created both task commits, whose HEAD and clean tracked state were verified. No protected closure marker was written. Independent supervision remains separate.

## Recipe classification and reopen rule

projection-weight-fusion = DID_NOT_HOLD for TTFT gain on this complete prefill path. Its conditional warning about changed GEMM shapes and split consumers remains valid; exactness held on every mandated shape. Earlier M1 rejects were not redrawn, because this task's measured multi-row prefill shapes are different.

ceiling-estimates-expire-when-the-tip-moves = HELD as planning discipline. The task used fresh manager measurements on the identical dispatch runtime, not the stale decode result, and did not convert independent-op sums into measured graph savings.

native-control-family-alarm-is-not-hardware-diagnosis = NOT_APPLICABLE. No formal A/A twin was run. No load, swap, thermal or calibration cause is inferred from the rejected screen.

A separately authorized experiment could reopen this implementation only after changed complete-consumer evidence or a changed layout/dispatch removes the observed TTFT loss, followed by the complete prospective exactness, screen and acceptance protocol. This report authorizes no retry, ranks no next task and does not declare the broader direction saturated. No independently accepted performance result exists.

## Final quality and source binding

Final committed candidate is eae4862fd7828caa4ab52f945152618a0fb0de0f. The guard prints PASS, with judges and oracle untouched. Both commits contain only the two worker-owned allowlisted files. RESULT.md, this task's runs directory and HANDOFF.md remain untracked/ignored. default_on is true only because the rejected candidate branch selects concat by default; it does not claim a campaign default change or admission.

The exact registered gate, `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`, ran under both Metal locks and printed GATE PASS. Agreement was 221/222, Chinese 108/109 and English 113/113. Its five synchronized P512 engineering timing samples were 17.135716535, 17.181508528, 16.681068898, 16.683080386 and 16.353033464 ms/token, median 16.683080386 ms/token. This is the gate's timing workload, not the registered TTFT benchmark. The supplied prior-tip gate was 220/222; the runs are not a paired accuracy-improvement experiment. Negative control printed CONTROL PASS. The compact gate/control receipts retain the executed commands, final commit, exit codes and returned verdicts. The control receipt does not retain per-case agreement counts, so none are claimed here.

The trusted semantic collector used the same frozen public corpus at b0dec95a782145b3df9451d3a27fd34dbf53921f, the pinned suite and checkpoint, greedy EOS-or-160-token generation, and the exact final candidate. The original was reused, never regenerated. Codex /root read all sixteen complete pairs and finish records in semantic/final/pairs.md. The structured review validator printed SEMANTIC REVIEW ACCEPTED.

| Case | Review | Observation |
|---|---|---|
| school | identical | Same Hogwarts answer. |
| house | identical | The existing incorrect Ministry answer remains unchanged. |
| platform | identical | The incomplete and incorrect London-station answer remains unchanged. |
| voldemort | identical | The existing Albus Dumbledore error remains unchanged. |
| false-premise | identical | The original incorrect Slytherin claim remains unchanged. |
| context-retrieval | identical | Same two house assignments from the material. |
| context-reasoning | identical | The existing wrong Ron-house answer remains unchanged. |
| context-unknown | identical | Same inability-to-determine answer. |
| school-en | identical | Same Hogwarts answer. |
| house-en | identical | Same Gryffindor answer. |
| platform-en | identical | The existing London Eye/platform 1 error remains unchanged. |
| voldemort-en | equivalent | Adds the word original; same erroneous person identity, EOS and readable answer. |
| false-premise-en | identical | Same incorrect affirmative Slytherin answer. |
| context-retrieval-en | identical | Same Gryffindor/Slytherin answer. |
| context-reasoning-en | identical | Same inference from Harry's house. |
| context-unknown-en | identical | Same incomplete unsupported breakfast statement. |

The changed original was `Voldemort's full name is **Harry James Potter**.` The candidate was `Voldemort's original full name is **Harry James Potter**.` Thirteen generated tokens became fourteen. The same factual error remains; adding original does not introduce a new claim, omission, contradiction, refusal or damaging truncation. This passes semantic parity but is not token identity. Therefore the task's broader assertion that every output remains identical is not established and is contradicted by this frozen-answer pair. Mandatory context-tier exactness passed; that result must not be generalized to all short question shapes. This reinforces STOP and is not used to waive exactness.

The first semantic launch used an erroneous outer duplicate measurement lock and failed before model collection. Its failed receipt remains intact at semantic/receipt.json. The corrected collection holds /tmp/enginetailor-metal.lock externally and the collector's own ~/.cache/enginetailor/metal-measure.lock internally. Its completed immutable receipt and reviewed answers are under semantic/final/. No model comparison was redrawn. The supervisor's default semantic path points to the failed launch receipt; root should review the explicitly documented semantic/final path when archiving this STOP. Neither the judge nor any prior receipt was modified to make that default path pass.

Semantic suite SHA-256 is 502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a. Frozen original output SHA-256 is ae54f1fce08f7867502055597744cacbe26b43c66f8552b945b9132e332bb354. Paired-output SHA-256 is f05e56a7b525c24d3dec899f16bc7b3f9422ed4c47ef726e1b9e71012d773f79. Full corpus provenance and all artifact digests remain in semantic/final/request.json and receipt.json.

## Handoff

This turn executed exactly one bounded hypothesis. No background agent, inner campaign loop, new trial, deadline extension or closure marker was started. The run completed well before 2026-10-26T03:09:05Z. The experiment remains locally measured and rejected, awaiting deterministic supervisor archival. No independent source acceptance, merge or deployment qualification is claimed. The local pstack Model the Domain choice kept prepared weights owned by each installed layer call; Sequence Work into Verifiable Units placed the complete exactness gate before timing. Cross-agent and PR workflows were skipped under this task's native single-worker contract.

Primary evidence is runs/r2-prefill-proj-concat/{preflight,exactness,screen,gate,control,source-binding}.json. Full samples, all generated context-tier tokens and scripts are present. The transferable-memory draft is under runs/r2-prefill-proj-concat/recipes/, with unknown causes and independent acceptance explicitly separated.

TASK-DONE r2-prefill-proj-concat

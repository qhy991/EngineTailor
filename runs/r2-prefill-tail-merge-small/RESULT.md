---
slug: r2-prefill-tail-merge-small
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: Registered tier guards passed, but suite TTFT was not admitted and only 8 of the required 10 valid blocks were obtained.
metric_name: suite_ttft_ms
metric_before: 25707.28287697978
metric_after: 25770.806449280783
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_ids: none
recipe_outcomes: none
direction_id: r2-prefill-tail-merge-small
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The sole registered benchmark printed BENCH REJECT with 8 valid blocks below 10 and a non-admitted TTFT verdict, HL gain -0.087591054 percent and one-sided p 0.52734375.
direction_evidence: RESULT.md,runs/r2-prefill-tail-merge-small/bench-context/bench-context.json,runs/r2-prefill-tail-merge-small/screen.json,runs/r2-prefill-tail-merge-small/gate.json,runs/r2-prefill-tail-merge-small/control.json,runs/r2-prefill-tail-merge-small/semantic/review.json
direction_reopen_trigger: A separately authorized bounded package with evidence resolving the swap-contaminated collection and demonstrating stable complete-workload TTFT benefit under its prospective protocol; no unchanged benchmark redraw or deadline extension is authorized here.
summary: One scoped candidate passed identity checks, smoke, 90 tests, frozen-answer review, screen, numerical gate and corrupt control, but failed registered performance admission; preserve source and evidence for archive only.
---

# Scoped tail merge did not meet TTFT admission

Candidate `d15193ab284931d8539e6667aa5cf5d4afe374c8` is committed on `task/r2-prefill-tail-merge-small`. Only `enginetailor/models/mlx/candidate_fusion.py` and `tests/test_mlx_candidate_fusion.py` changed. The experimental default merges the final prompt token only when the final chunk has fewer than 4095 rows. `ENGINETAILOR_FUSION_PREFILL_TAIL=0` restores the dispatch path.

The sole registered benchmark completed all 14 allowed blocks and printed `BENCH REJECT reasons=8 valid blocks < 10; TTFT verdict not admitted`. Gate and corrupt control passed afterward. This is a worker STOP with no qualified speedup or source admission. It does not establish a physical ceiling or scientific saturation.

## Authority and preparation

Read the compiled contract first, then TASK.md, repository instructions, philosophy, architecture, contribution policy, profiling and engine-design skills, memory and prior evidence. The v2 contract has no legacy warnings. Target, benchmark arguments, metric direction, repeats and gate were retained.

Target is Qwen3-0.6B BF16 revision c1899de289a04d12100db370d81485cdf75e47ca on one Apple M4, 16 GB unified memory. Workload is real-document 1024/4096/16384-token input, 128 greedy output tokens, B1, fresh KV. No weight downloads/conversion, package changes, CUDA vendor probe or GPU selection occurred. The shared environment and .gpu-lease were unchanged.

At entry, campaign and task were running, no closure marker existed, and this fresh workspace had no runs/LATEST.md or prior handoff. Dispatch base and campaign integration HEAD were `12f417ac73cf119dd906272d4d6043b48d0a9c56`. The predecessor CPU/GPU split's independent receipt in the main checkout, `campaigns/qwen3-m4-ctx-20261026-r2/independent-verification/r2-prefill-cpu-gpu-split/20261026T042403.442272Z-bf93d022/receipt.json`, records complete verification with returncode zero. No unverified worker HEAD was adopted as best.

The own-permission trusted submission preflight returned `not_configured`; this package has no trusted-judge.json or evaluator best action. The incumbent was reconciled through campaign state and the independent receipt instead. Trusted local environment preflight passed for Apple M4 and 17179869184 memory bytes. environment-preflight.json records package pins and observed macOS 27.0.1. No environment repair was needed.

The absolute dispatch deadline remains 2026-10-26T08:55:03Z. The stricter 120-minute budget was conservatively measured from dispatch, ending at 08:25:03Z. This turn executed one hypothesis and one candidate, without a background agent or inner campaign loop. No clock was extended.

GitHub tracking was unavailable: CLI requests returned HTTP 403 rate limiting and HTTP 401 unauthorized, and the Project page fetch failed. No issue, PR or Project checkpoint is claimed. This is an unresolved metadata limitation. No credential values or environment-file contents were printed or saved.

## Memory, evidence and hypothesis

The earlier unrestricted tail merge 57351ef2 improved its 1K screen but regressed larger tiers and failed its screen. This task changed the precondition by excluding final chunks of 4095/4096 rows. It reused that implementation and diagnostic scripts while comparing against the independently admitted dispatch base. It did not redraw the unrestricted failed trial.

Consulted minicpm-prefill-last-position-head for preserving complete decoder/KV history and projecting the consumed final row; its previous result is a reuse pattern, not acceptance here. mlx-row-pruning-shape-fidelity motivated explicit shape-sensitive numerical comparisons. native-control-family-alarm-is-not-hardware-diagnosis kept timing/contamination evidence separate from an unobserved physical cause. Rejected concat, schedule and CPU-split-tune candidates were not retried. Contract recipe_ids remains none.

Fresh pre-edit baseline_profile.py ran the unchanged dispatch source under both Metal locks, after one warm-up per tier. Its barriered diagnostic identifies the separate 28-layer M=1 final-token forward as the attacked work. These wall measurements are not GPU-busy attribution, a physical ceiling, or guaranteed recoverable production time.

| Input tokens | Cache-only chunk rows | Chunk evaluation sum ms | Final-token build ms | Final-token evaluation ms |
| --- | --- | ---: | ---: | ---: |
| 1024 | 1023 | 297.699792 | 1.317583 | 15.624167 |
| 4096 | 4095 | 1538.971334 | 1.248292 | 31.383333 |
| 16384 | 4096, 4096, 4096, 4095 | 13236.172458 | 1.253834 | 45.165333 |

Falsifiable hypothesis: merge only the GPU-only final chunk, preserving BF16 arithmetic, full normalized decoder output, one-row tied head, fresh request cache ownership and decode schedule. This removes the separate tail at 1K while preserving the exact tip path at 4K/16K. Path identity, complete answers, the fixed screen and the registered benchmark/gate can each block admission.

The alternative is the exact separate-tail rollback. The scope condition is `(len(ids) - 1) % 4096 + 1 < 4095`; all prefix decoder/cache work remains. No custom kernel, framework wrapper or precision substitution was added. The earlier long-tier loss's internal cause remains unknown.

Model the Domain kept cache and token state with the existing session. Sequence Work into Verifiable Units placed baseline evidence before editing, followed by smoke/tests, numerics, committed-source semantics and timing. The explicit single-chaser contract superseded skill delegation and PR workflows. Independent acceptance remains supervisor-owned.

## Numerical and complete-output checks

numerics.py toggled only the tail kill switch on one BF16 runner, with fresh caches. All 19 first-token top-1 choices matched. At 4K/16K, BF16 uint16 representations of first-token logits and all 128 token IDs were identical. numerics-binding.json binds the unchanged collected source to the committed candidate.

| Case | Input tokens | Maximum absolute logit deviation | Bitwise logits equal | Tip top-1 | Candidate top-1 |
| --- | ---: | ---: | --- | ---: | ---: |
| 1024 | 1024 | 0.375 | false | 16 | 16 |
| 4096 | 4096 | 0 | true | 16 | 16 |
| 16384 | 16384 | 0 | true | 785 | 785 |
| school | 32 | 0.28125 | false | 112597 | 112597 |
| house | 37 | 0.375 | false | 104681 | 104681 |
| platform | 40 | 0.1875 | false | 104681 | 104681 |
| voldemort | 34 | 0.25 | false | 2101 | 2101 |
| false-premise | 50 | 0.25 | false | 32664 | 32664 |
| context-retrieval | 70 | 0.25 | false | 112597 | 112597 |
| context-reasoning | 68 | 0.1875 | false | 100349 | 100349 |
| context-unknown | 79 | 0.25 | false | 101068 | 101068 |
| school-en | 30 | 0.28125 | false | 41298 | 41298 |
| house-en | 31 | 0.31640625 | false | 785 | 785 |
| platform-en | 34 | 0.421875 | false | 785 | 785 |
| voldemort-en | 32 | 0.36328125 | false | 53 | 53 |
| false-premise-en | 46 | 0.3125 | false | 33092 | 33092 |
| context-retrieval-en | 72 | 0.5 | false | 38 | 38 |
| context-reasoning-en | 71 | 0.25 | false | 53825 | 53825 |
| context-unknown-en | 88 | 0.3125 | false | 41298 | 41298 |

The 1K output first differs at zero-based token 35. Tip top-1/top-2 IDs are 15592/16102, logits 19.5/19.375, margin 0.125. Both complete outputs in numerics.json were read before timing. Both requested summaries describe shared target-governed infrastructure, reuse without private copies, and Foundry/Capsule/Runtime Host rules. Candidate examples change "runtime, host, service control plane" to "host, catalog, service control plane", and "consistency and compatibility" to "ABI, lifecycle, and deployment". These remain faithful to the supplied document. Both complete the requested summary before EOS, then emit an unsolicited truncated quiz because the workload ignores EOS. The requested answer is not damaged by that truncation.

The complete 4K and 16K outputs, including post-EOS continuation, are identical. tier-review.json records Codex /root's readings. Shape-dependent rounding is a hypothesis for the 1K divergence; the first internal differing operation is unknown.

## Frozen-original semantic review

The trusted absolute-path collector ran exactly once after commit into semantic/, holding only /tmp/enginetailor-metal.lock outside; the collector owned the second lock. It reused the unchanged campaign original-output corpus from public source b0dec95a782145b3df9451d3a27fd34dbf53921f. Candidate answers were collected through its own generate_tokens. The original corpus and provenance were not regenerated or edited.

All sixteen complete pairs, finish reasons and token counts were read. Fifteen are identical. The changed answer is equivalent relative to the frozen model output:

- Original: "Voldemort's full name is **Harry James Potter**."
- Candidate: "Voldemort's original full name is **Harry James Potter**."

The added word "original" restates the question. Both retain the same pre-existing wrong identity and finish at EOS. No new claim, omission, refusal, contradiction, unreadability or damaging truncation is introduced. This judgment does not claim factual correctness against the rubric.

| Case | Review verdict |
| --- | --- |
| school | identical |
| house | identical |
| platform | identical |
| voldemort | identical |
| false-premise | identical |
| context-retrieval | identical |
| context-reasoning | identical |
| context-unknown | identical |
| school-en | identical |
| house-en | identical |
| platform-en | identical |
| voldemort-en | equivalent |
| false-premise-en | identical |
| context-retrieval-en | identical |
| context-reasoning-en | identical |
| context-unknown-en | identical |

The trusted check printed SEMANTIC REVIEW ACCEPTED. semantic-accepted.json records validation of source/evidence binding and structured review. Semantic judgments remain the agent's and cannot override the numerical gate.

## Sole paired screen

screen.py ran one warm-up per arm/tier, followed by alternating AB/BA pairs forming ABBA order: six pairs at 1K and two each at 4K/16K. All requests generated 128 tokens through the real generator with fresh KV. TTFT includes synchronized start, allocation, prefill and host-visible first token. TPOT covers the other 127 tokens; lookahead drains untimed. Every request reproduced its arm's expected numerical-collection tokens. No samples were discarded or redrawn.

| Tier | Pairs | Tip TTFT ms | Candidate TTFT ms | Tip TPOT ms | Candidate TPOT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024 | 6 | 318.466000 | 312.937437 | 14.478951 | 14.505681 |
| 4096 | 2 | 1611.123084 | 1614.273437 | 18.394217 | 18.426769 |
| 16384 | 2 | 14135.519042 | 14139.840562 | 33.280987 | 33.323486 |

Six of six 1K TTFT differences were negative. The median paired 1K TPOT difference was 0.001173551 ms, or 0.008105223% of the tip median, below the +0.5% limit of 0.072394753 ms. Swap did not grow. Long-tier identity and semantic review passed. Duration was 166.501885 seconds, below 900 seconds. This screen authorized one registered benchmark.

| Repeat | Tier | Order | Tip TTFT ms | Candidate TTFT ms | Tip TPOT ms | Candidate TPOT ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1024 | AB | 317.424166002 | 311.684000000 | 14.456662732 | 14.643676512 |
| 1 | 4096 | AB | 1588.817917000 | 1590.259042001 | 18.367164693 | 18.424478669 |
| 1 | 16384 | AB | 14104.309584000 | 14164.702624999 | 33.406307409 | 33.424222441 |
| 2 | 1024 | BA | 320.159833005 | 319.266083010 | 14.572086945 | 14.547421913 |
| 2 | 4096 | BA | 1633.428250003 | 1638.287832990 | 18.421268370 | 18.429059055 |
| 2 | 16384 | BA | 14166.728500000 | 14114.978499987 | 33.155665677 | 33.222749677 |
| 3 | 1024 | AB | 327.644207995 | 317.192709001 | 14.449294953 | 14.446038709 |
| 4 | 1024 | BA | 318.834000005 | 314.190874997 | 14.462623693 | 14.468227039 |
| 5 | 1024 | AB | 317.390791999 | 311.401667001 | 14.601614504 | 14.471193567 |
| 6 | 1024 | BA | 318.097999989 | 311.452249996 | 14.495277559 | 14.540167646 |

Warm-ups, excluded from the screen decision:

| Tier | Arm | Warm-up TTFT ms | Warm-up TPOT ms |
| --- | --- | ---: | ---: |
| 1024 | tip | 680.973082999 | 14.703695535 |
| 1024 | candidate | 388.638541001 | 14.621654205 |
| 4096 | tip | 1603.815082999 | 18.610273953 |
| 4096 | candidate | 1583.179333000 | 18.586138780 |
| 16384 | tip | 13388.621166989 | 33.554375323 |
| 16384 | candidate | 13554.381542010 | 33.243372370 |

## Registered benchmark

```sh
python -u runs/r2-prefill-tail-merge-small/bench_launcher.py run --out runs/r2-prefill-tail-merge-small/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion --primary ttft
```

The TASK-authorized launcher replaced only _ancestors with its directly launched PID for the documented Seatbelt restriction. Protected benchmark bytes were unchanged. Launcher SHA-256 is 4cdbb315509d4afa9500830dc1108db10940ca780a45530f8ef8c74380a6abe8. The benchmark owned both Metal locks and isolated source-bound arms; there was no outer lock. PYTHONPATH=. enabled launcher import and was stripped from the isolated arms by the benchmark.

Start was 2026-10-26T06:41:16.883601+00:00, with 103.768607 minutes remaining to the stricter session end, above the required 65. Foreground duration was 53.028074 minutes in this turn. No other worker device workload ran meanwhile, and no retry occurred.

Persisted baseline is 12f417ac73cf119dd906272d4d6043b48d0a9c56; candidate is d15193ab284931d8539e6667aa5cf5d4afe374c8, dirty=false. Headline values are medians of eight valid block suite totals. Each tier's two visits are combined geometrically, then weighted 16/4/1 and summed, matching rank_stats aggregation. Before/after are **25707.282876980 to 25770.806449281 ms**. These counts are insufficient for admission. Paired HL gain is a separate statistic, -0.087591054%.

The table contains persisted per-tier visit medians. MLX ratios are medians of per-block ratios and need not equal ratios of displayed medians. Ratios for twin/MLX are not emitted by this report.

| Tier | Arm | TTFT ms | TPOT ms | ttft_mlx_ratio | tpot_mlx_ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| 1024 | baseline | 320.575375001 | 14.684686350 | 0.972423107 | 0.992944734 |
| 1024 | candidate | 311.751250003 | 14.612841205 | 0.945727779 | 0.987857897 |
| 1024 | twin | 319.391645498 | 14.658731303 | n/a | n/a |
| 1024 | mlx | 329.323749997 | 14.807951114 | n/a | n/a |
| 4096 | baseline | 1607.336875000 | 18.676232284 | 0.948595883 | 0.993863587 |
| 4096 | candidate | 1646.040979504 | 18.578912728 | 0.955508916 | 0.986058957 |
| 4096 | twin | 1630.585896004 | 18.644225067 | n/a | n/a |
| 4096 | mlx | 1713.531624497 | 18.782133039 | n/a | n/a |
| 16384 | baseline | 14095.105541506 | 33.526333661 | 0.942408708 | 0.991423579 |
| 16384 | candidate | 14168.428124503 | 33.553089240 | 0.949825132 | 0.992869806 |
| 16384 | twin | 14159.203375501 | 33.510055776 | n/a | n/a |
| 16384 | mlx | 14983.003416499 | 33.709826114 | n/a | n/a |

Terminal reasons are `8 valid blocks < 10` and `TTFT verdict not admitted`. The command exits zero after printing BENCH REJECT; process exit zero is not admission. No MLX-floor exception applies or was invoked.

| Check | Observed result |
| --- | --- |
| Valid / required / total blocks | 8 / 10 / 14 |
| Void blocks | 1, 4, 5, 6, 9, 12 |
| TTFT | admitted=false; HL gain -0.087591054%; p_faster=0.52734375; no_cell_regression=true |
| TPOT | no_cell_regression=true; HL gain +0.177440465%; p_faster=0.09765625; admitted=false |
| TTFT twin | usable=true; HL gain -0.170274955%; p_faster=0.6796875 |
| TPOT twin | usable=true; HL gain +0.188319881%; p_faster=0.2734375 |
| tokens_ok | true; 128 tokens, stable on every visit |
| tokens_match_session, baseline | true at all three tiers |
| tokens_match_session, candidate | false at 1K, true at 4K/16K |
| contended | true |
| Resource stop | none |

The 1K session-loop difference is allowed by the pinned owner amendment and covered by the generator's frozen-answer review. It waives no numerical check. Both per-tier regression guards pass. The 1K TTFT cell's p_faster=0.00390625 on eight valid blocks does not override the failed suite verdict or insufficient count.

## Resources

before-bench.json contains vm_stat immediately before launch. Swap was 961 MiB and free disk 98605756416 bytes. Benchmark swapouts increased from 1106169 to 1208745. Final swap was 1795.69 MiB; maximum recorded block-boundary swap was 2082.75 MiB, below the 4 GiB growth stop. Thermal pressure was zero throughout recorded snapshots. Maximum block-boundary one-minute load was 6.989746, producing contended=true. Minimum free disk including the final snapshot was 76965847040 bytes, above 8 GiB.

All six void blocks recorded swap-out increases and swap usage growth. These are measured contamination conditions. Their physical origin was not isolated.

| Block | Valid | Swap MiB before | Swap MiB after | Swapouts before | Swapouts after |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | false | 1603.62 | 2025.5 | 1149861 | 1177885 |
| 2 | true | 2025.5 | 1937.5 | 1177885 | 1177885 |
| 3 | true | 1937.5 | 1889.5 | 1177885 | 1177885 |
| 4 | false | 1889.5 | 1962.0 | 1177885 | 1184573 |
| 5 | false | 1962.0 | 1963.25 | 1184573 | 1190797 |
| 6 | false | 1963.25 | 2082.75 | 1190797 | 1199469 |
| 7 | true | 2082.75 | 2074.75 | 1199469 | 1199469 |
| 8 | true | 2074.75 | 1906.75 | 1199469 | 1199469 |
| 9 | false | 1906.75 | 1923.5 | 1199469 | 1200541 |
| 10 | true | 1923.5 | 1907.5 | 1200541 | 1200541 |
| 11 | true | 1907.5 | 1907.5 | 1200541 | 1200541 |
| 12 | false | 1907.5 | 1971.69 | 1200541 | 1208745 |
| 13 | true | 1971.69 | 1971.69 | 1208745 | 1208745 |
| 14 | true | 1971.69 | 1955.69 | 1208745 | 1208745 |

Numerics peak RSS/MLX were 3095478272/5143134324 bytes. Screen peak RSS/MLX were 2982084608/5143134324 bytes, below 12 GiB. Screen swap remained 961 MiB and swapouts remained 1106169.

The benchmark checked peak RSS and active-plus-cache memory after each request and completed without a memory-guard error. Its JSON retains only load-time memory, not later request memory replies. Exact full-run peak memory is therefore unavailable and is not replaced by screen peaks. Load-time peak RSS/MLX bytes were 2192080896/2293104648 for baseline, 2192392192/2293104648 for candidate, and 1375879168/1192099848 for stock MLX. The protected benchmark was not modified or rerun to repair this retention limitation.

## Quality and source verification

Executed the exact gate once under both Metal locks: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`. It printed **GATE PASS 220/222**, Chinese 108/109 and English 112/113, both above 98%. A separate invocation adding --negative-control printed **CONTROL PASS**, aggregate 0/222, Chinese 0/109 and English 0/113. gate.json/control.json retain commands, candidate identity, exit codes and complete stdout.

Gate P512 engineering timing samples were 16.092020669, 16.168805780, 16.216431756, 16.080141079 and 16.190969488 ms/token, median 16.168805780. Reported peak memory was 2701000848 bytes. This is separate engineering timing, not the registered TTFT metric or a new before/after comparison. The protected reference emitted its optional CUDA deep_gemm fallback warning; required MLX/MPS dependencies passed preflight, and no package change was attempted.

Initial and post-source-edit smoke passed. All 90 focused tests passed in 2.60 seconds under both locks, including rollback, threshold boundaries, full history/cache state, one-row head and tiny-model generation. git diff --check and the post-commit source guard passed. Source was unchanged after numerics and commit. Git emitted a packed-refs lock permission error but successfully created d15193ab284931d8539e6667aa5cf5d4afe374c8; HEAD and clean tracked state were verified. A dynamic subprocess receipt wrapper and a combined script-creation/execution command were rejected by the KerSor hook's static-target check. Supported explicit commands were used; the hook and judge were not modified.

## Coverage and disposition

| Required case | Fresh logits / complete output | Frozen semantic suite | Screen | Benchmark | Gate/control |
| --- | --- | --- | --- | --- | --- |
| ctx-1k | Top-1 equal; all 128 tokens collected; changed summary reviewed | Exact candidate, all 16 pairs accepted | Six pairs, passed | All 14 blocks collected; suite not admitted | Registered 16-case gate/control pass |
| ctx-4k | Bitwise logits and all 128 tokens equal to tip | Same bound review | Two pairs | All 14 blocks collected; suite not admitted | Same registered gate/control |
| ctx-16k | Bitwise logits and all 128 tokens equal to tip | Same bound review | Two pairs | All 14 blocks collected; suite not admitted | Same registered gate/control |

The frozen semantic suite and registered numerical gate use their original short real questions, not additional tier-length teacher-forced checks. Complete tier outputs were reviewed separately. 2K, 8K and 32K remain excluded as declared. Ten-valid-block performance evidence and exact full-run memory peaks remain unavailable. No broad context-range, deployment or independent supervisor qualification is claimed.

Measured facts support the 4K/16K path identity and a faster 1K screen. They do not establish a stable positive suite TTFT gain. Larger-tier timing shifts despite proved path/output identity have an unknown cause. Preserve this candidate and exact evidence for archive; STOP source stays out of integration. The local note under this run's recipes/ is not a promoted canonical recipe.

Reopening requires a separately authorized bounded package with evidence resolving the contaminated collection and demonstrating stable complete-workload benefit under a prospective protocol. This result authorizes no redraw, new candidate, next-task ranking or deadline extension. The supervisor should reconcile this terminal STOP and archive the exact diff/evidence. The caller-owned closure marker was not created or modified.

TASK-DONE r2-prefill-tail-merge-small

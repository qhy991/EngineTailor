---
slug: m4ctx-surround-r3
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 67.94956463779708
metric_after: 66.64931626772616
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: qk-norm-rope-fusion-under-graph=HELD;kv-write-fusion-combined-buffer=NOT_APPLICABLE;rope-kvstore-standalone-c-abi=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD
direction_id: m4ctx-surround-fusion
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact joint Q/K fusion plus request KV pre-sizing produced a 1.946210 percent paired suite TPOT gain in ten valid blocks with all task guardrails and quality checks passing.
direction_evidence: RESULT.md,runs/m4ctx-surround-r3/bench-context/bench-context.json,runs/m4ctx-surround-r3/composed/bench-interpretation.json,runs/m4ctx-surround-r3/composed/gate.json,runs/m4ctx-surround-r3/semantic/receipt.json
direction_reopen_trigger:
summary: Worker ENABLE with a stable 1.946210 percent paired gain, admitted by the prospectively authorized MLX-floor-only exception, with gate/control PASS and sixteen identical frozen-answer pairs.
---

# Worker ENABLE pending independent verification

The complete registered benchmark measured a stable positive gain on candidate 79d425e636e1ba171f192226d7618b393daf90d9. The suite sum of visit medians is 67.949565 -> 66.649316 ms. The admission statistic is 1.946210% paired Hodges-Lehmann gain, exact one-sided Wilcoxon p=0.0009765625, with ten valid blocks, usable twins, no tier regression and tokens_ok. The benchmark printed BENCH REJECT solely for the 1K MLX floor; TASK explicitly admits that case. Gate, negative control and completed frozen-answer review pass. This is a worker result, not independent acceptance or a merge.

Candidate 79d425e636e1ba171f192226d7618b393daf90d9 is based on independently verified integration parent 8f14a13ca9485c6b8e510d1da2c353a6000d2661. This is one composed hypothesis under the v2 task, with no legacy contract warnings. The fixed target is Qwen3-0.6B BF16 c1899de289a04d12100db370d81485cdf75e47ca on Apple M4, 16 GiB unified memory, real 1024/4096/16384-token document prompts, 128 greedy tokens, B1 and fresh request KV.

The inherited Q/K Metal kernel and attention dispatch are unchanged from 1d7d84a3. New source initializes each request's existing KVCache buffers to the prompt plus output limit rounded to its step, with zero offset. Dimensions come from the model args, giving (1,8,1280/4352/16640,128) on this target. Upstream KV slice updates, attention-visible prefixes, projection and SDPA order remain intact. Allocation occurs inside TTFT. The session loop retains the tip's dynamic-cache behavior. No native extension, dependency change or stock site-packages edit occurred.

The hypothesis predicts that joint Q/K work plus removal of repeated KV growth copies yields the pre-registered stable screening pattern without changed outputs or TTFT regression. The single composition does not isolate each component's contribution. The prior r1 draw remains a STOP and was not redrawn.

Before source edits, composed/baseline.py measured the dispatch tip and used the trusted MLX profile's separate 16-step barriered diagnostic. Baseline generator medians were 15.316872/19.720247/35.070460 ms TPOT and 332.245500/1676.424584/14644.560541 ms TTFT. Diagnostic leading wall roles were sync wait 11.352 ms (64.56%) and async schedule 4.714 ms (26.80%) at 1K; sync wait 11.533 ms (50.08%) and async schedule 9.899 ms (42.99%) at 4K; async schedule 28.968 ms (74.01%) and sync wait 8.775 ms (22.42%) at 16K. These barriered spans include useful device execution/backpressure and are not isolated GPU kernels or recoverable production ceilings. The uninstrumented paired experiment decides whether the bounded surround change helps.

The Metal doctor started all six CLI probes successfully but xctrace listed no Metal System Trace template. No capture or shader attribution was claimed. Raw diagnostic samples and host snapshots remain in baseline.json. The before-source baseline has no admission authority.

Exactness on the committed candidate passed before timing. All 10,920 real Q/K seam calls across 28 layers, prefill chunk classes and decode offsets had zero bit mismatches. All 588 cache-prefix comparisons had zero mismatches. 252 capacity observations showed no growth, at capacities 1280/4352/16640. The candidate session loop and generator each matched the complete public 128-token output at all three tiers. Clean generator peak MLX bytes were 1,811,808,360 / 2,376,466,472 / 3,836,608,628. Instrumented mirrored checks add memory and are not production footprint claims.

Smoke passed before and after source edits. The first focused test run found that fixed target cache dimensions broke the existing tiny-Qwen3 test. Deriving dimensions from model args repaired the implementation before any candidate timing. All 63 tests passed in 2.44 seconds. Guard passed. Git reported packed-refs.lock housekeeping denial, but created the intended commit and the tracked worktree is clean.

The trusted reproduction preflight passed under this worker's permissions after setting the explicitly supplied immutable venv path. submission_preflight returned not_configured, so there is no external evaluator best endpoint. The current campaign state and independent m4ctx-prefill-r1 receipt establish the verified parent. GitHub Project metadata could not be read or updated due HTTP 403 rate limiting, and web retrieval failed. Stable blocker github-tracking-unavailable is metadata-only.

Recipe consultation:
- qk-norm-rope-fusion-under-graph: preserve the distinction between removed calls and measured request gain. The authorized new composition is measured once.
- kv-write-fusion-combined-buffer: NOT_APPLICABLE. K/V remain separate, with no adjacent packed producer and no combined write.
- rope-kvstore-standalone-c-abi: NOT_APPLICABLE. No direct store or CUDA C ABI exists in this candidate.
- cross-backend-norm-rope-cast-parity: HELD for the full same-input cast/reduction/table discipline and exactness checks.

The pstack workflow was adapted to the explicit single-worker contract. Model the Domain kept request lifetime in the existing session. Sequence Work into Verifiable Units put exactness before timing. No extra agents, PR, campaign loop, source integration or deployment was started. Independent verification belongs to the supervisor.

RESULT.md and all runs evidence are left untracked or ignored. The worker did not create or modify the caller-owned campaign.closed marker. The original deadline remains 2026-10-25T20:27:29Z, with the 120-minute worker budget also enforced.

## One prescribed screen

The same-process alternating screen consumed all 128 output tokens on every fresh request. It ran six pairs at 1K and 4K and two at 16K, with one model. Baseline generation came from the immutable .task-base Git blob. Attention dispatch toggled between the base class and the unchanged candidate wrapper. The entire draw took 205.300 seconds, within 20 minutes. No samples were dropped or redrawn.

| Tier | Base TPOT ms | Candidate TPOT ms | Base TTFT ms | Candidate TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 14.707467 | 14.596546 | 325.171916 | 320.086063 |
| 4096 | 18.786561 | 18.551388 | 1684.076063 | 1668.762500 |
| 16384 | 34.144786 | 33.715240 | 14686.382980 | 14540.380562 |

Sum of tier medians was 67.638812996 -> 66.863173882 ms. All six combined 1K+4K differences were negative, both 16K differences were negative, and every tier's candidate median TTFT was within the 1% ceiling. All outputs matched public. These are screening results, not source admission.

Raw combined 1K+4K differences, candidate minus base in ms: [-0.9795577480392623, -0.471738850302339, -0.21214240158891684, -0.367446519710823, -0.3431607637046561, -0.1353923936959287]
Raw 16K differences in ms: [-0.23619225982019287, -0.6228986141908024]

All 28 timed request samples plus warmups are in composed/screen-samples.jsonl, composed/screen-warmup.jsonl and composed/screen.json.

## Exactly one registered benchmark

The benchmark ran in the foreground of this one chaser turn and exited normally after 2339.148 seconds. Its command preserved all registered arguments. TASK section 1d authorized the launcher replacing only _ancestors because the sandbox cannot execute /bin/ps. PYTHONPATH=. selected the checkout package. The launcher was not nested under lock_run; the unchanged benchmark held both Metal locks and closed every resident arm before returning.

    PYTHONPATH=. python runs/m4ctx-surround-r3/bench_launcher.py run --out runs/m4ctx-surround-r3/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion

Launcher SHA-256: fa960e22c0761a394de8e1747b7a3c5a18520b9e70a2ea898818b27e6c26f5a8. Its source and launch-time vm.swapusage/vm_stat are retained in bench_launcher.py and composed/bench-launch.json. The compiled canonical module command is unchanged; this is the documented execution adapter, not a contract ambiguity.

| Tier | Base TPOT ms | Candidate TPOT ms | Twin TPOT ms | MLX TPOT ms |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 14.763469 | 14.667365 | 14.774580 | 14.699398 |
| 4096 | 18.829973 | 18.567004 | 18.810718 | 18.709827 |
| 16384 | 34.356122 | 33.414947 | 34.401082 | 33.566456 |

| Tier | Base TTFT ms | Candidate TTFT ms | Twin TTFT ms | MLX TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 324.687000 | 318.663333 | 324.296313 | 328.980458 |
| 4096 | 1701.249813 | 1689.526480 | 1699.085104 | 1715.646875 |
| 16384 | 14638.959062 | 14468.383104 | 14637.621542 | 14812.875001 |

| Tier | Base/MLX TPOT | Candidate/MLX TPOT | Base/MLX TTFT | Candidate/MLX TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 1.002665329 | 1.000970259 | 0.987461852 | 0.969351475 |
| 4096 | 1.006409583 | 0.994100474 | 0.989562628 | 0.984741074 |
| 16384 | 1.023188633 | 0.997425664 | 0.987994042 | 0.977137521 |

The sum of tier visit medians is 67.949564638 -> 66.649316268 ms. The admission statistic is the registered paired Hodges-Lehmann workload gain, 1.946210%, with one-sided exact Wilcoxon p=0.0009765625. These are different summaries of the same retained observations. There are 10/10 valid blocks, zero contaminated blocks, twenty timed visits per arm per tier, tpot.admitted=true, tpot.no_cell_regression=true, ttft.no_cell_regression=true, both twins usable and tokens_ok=true.

The terminal message is preserved verbatim:

    BENCH REJECT reasons=candidate TPOT slower than MLX at 1024

This is the only reason. TASK win_bar explicitly admits a rejection whose only reason is the MLX floor. The 1K candidate/MLX paired ratio is 1.000970259, about 0.097% slower than stock; 4K and 16K ratios are below one. The raw benchmark admitted field remains false. composed/bench-interpretation.json separately records task-level performance eligibility. No threshold, sample, oracle or verdict file was modified.

The benchmark reported contended=true because load crossed its reporting threshold. Its registered contamination and twin checks nevertheless passed. Swap-outs stayed 1,013,999, swap usage fell from 2701.62 to 2653.62 MiB, thermal pressure remained zero, and free disk stayed above 101 GB. No resource stop occurred. Full visit ranges, counts and worker interpretation are in composed/bench-interpretation.json; all raw blocks are in bench-context/bench-context.json. The evidence establishes the combined selected path gain, not an isolated causal estimate for either component.

## Quality on the final committed candidate

After the single benchmark completed, the unchanged registered command python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion printed GATE PASS top1=220/222 median_ms_per_token=15.940520. The recorded accepted-parent score was also 220/222. Chinese agreement is 108/109, English agreement is 112/113, and aggregate agreement is 99.099%. This gate's synchronized engineering-prompt timing, median of five with two warmups, is a different workload from suite_tpot_ms and is not the claimed speedup. Peak MLX memory in its measurement was 1,599,996,048 bytes.

The same command with --negative-control printed CONTROL PASS after convicting all 222 corrupted predictions, with zero agreement in either language. Commands, return codes, full output, candidate commit and times are in composed/gate.json and composed/control.json. Both used both Metal locks. The gate's existing optional CUDA DeepGEMM fallback message is outside the selected MLX path; the trusted target environment preflight passed and no required MLX dependency was missing or installed.

The trusted controller collected this candidate against the unchanged frozen public original bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada. The frozen original SHA-256 remains f6ac662ace80412bce28e927b87f6c3186cbafe56365b6975fe081d6284c85b8. It was reused, not regenerated. semantic/request.json, original.json, candidate.json, pairs.json, pairs.md and receipt.json bind all source, input, settings and output evidence. The original absolute deadline and generation protocol did not change.

Codex /root, first_chaser for m4ctx-surround-r3, read all sixteen complete original/candidate pairs and completed semantic/review.json with per-case assessments and excerpts. All complete tokens, decoded text and EOS endings are identical. There are no regressed, uncertain or unreviewed pairs. Original factual mistakes remain, including the Chinese Ministry of Magic house answer, the incorrect Voldemort names and both false-premise affirmations. The English unknown-context answer is still inadequate. Those unchanged baseline errors are not optimization regressions. No new contradiction, omission, refusal, unreadable text or truncation appeared. The trusted CPU validator printed SEMANTIC REVIEW ACCEPTED; its command receipt is composed/semantic-check.json. Evidence validation does not replace the agent's semantic judgment.

## Disposition and ownership

Worker verdict is ENABLE under the task's stable-positive-gain rule. The 1.946210% paired gain is below the optional 5% major-WIN label. default_on describes the task branch's selected fusion path only. The integration value is a measured complete-request improvement using the existing public cache state and an inherited exact Q/K kernel, without new runtime dependencies. Full rollback is the immutable dispatch base; the inherited Q/K-only switch restores separate seams but does not undo request pre-sizing.

The Q/K conditional recipe is classified HELD because fresh end-to-end measurement on the changed consumer and composition demonstrates a useful bounded gain; fewer calls alone were never treated as proof. The two KV-store recipes are NOT_APPLICABLE to this public-cache implementation. Cast-parity is HELD by the complete exactness and quality evidence. The local transferable correctness note is composed/recipes/request-kv-presizing-exactness.md. It explicitly separates the hypothesis, local evidence and still-pending independent acceptance. No new maintained recipe was added outside the source allowlist.

This result does not establish scientific saturation, a broader workload claim, isolated component gains or target delivery qualification. Independent paired confirmation, verification and integration remain the supervisor's authority. All trial draws are spent; no benchmark rerun, new candidate or deadline extension is requested by this handoff. The next action is trusted supervisor verification of this exact candidate with the explicit MLX-floor exception, then archival and an integration decision.

Only the three allowlisted source/test files are committed. RESULT.md, HANDOFF.md, all measurements and the decision trail remain untracked/ignored for orchestration. The initial decision trail timestamp was entered manually and was inaccurate; an append-only correction cites the baseline start time and preserves the original row. GitHub tracking remains blocked by github-tracking-unavailable. No credential values or environment-file contents were read out. No closure marker was created or changed.

TASK-DONE m4ctx-surround-r3

---
slug: m4ctx-surround-r1
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none observed in correctness; formal performance guardrails not assessed
metric_name: suite_tpot_ms
metric_before: 65.44242027162608
metric_after: 65.06885777954145
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: qk-norm-rope-fusion-under-graph=HELD;kv-write-fusion-combined-buffer=NOT_APPLICABLE;rope-kvstore-standalone-c-abi=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD
direction_id: m4ctx-surround-fusion
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact TG32 joint Q/K norm-RoPE reduced the screen suite median but improved only four of six 1K pairs, below the required five.
direction_evidence: RESULT.md,runs/m4ctx-surround-r1/qk-fusion/screen.json,runs/m4ctx-surround-r1/qk-fusion/exactness.json
direction_reopen_trigger: A separately authorized changed implementation with measured additional recoverable work and a fresh prospectively fixed protocol; this spent screening draw must not be repeated.
summary: One exact Q/K fusion candidate failed the pre-registered screen; no formal benchmark or source admission, with numerical gate, control and frozen-output review passing.
---

# STOP at the registered screening condition

Candidate `1d7d84a3267d6189ffb59e17db8b977ea0c391bb` was measured against dispatch base `8f14a13ca9485c6b8e510d1da2c353a6000d2661`. The deterministic campaign state and green independent `m4ctx-prefill-r1` receipt bind that parent to the accepted integration tip. The worker commit is an archived research candidate, not a new verified best. `default_on: true` describes the candidate task branch; it does not authorize integration.

The headline numbers above are **screening measurements only**. Suite TPOT decreased by 0.373562 ms, or 0.570826%, but only four of six 1K paired differences were negative. TASK requires at least five. The fixed screen therefore returned `screen_pass: false`, and the registered benchmark was not run. No candidate retry, benchmark redraw, threshold change or deadline extension occurred.

## Fixed target and one hypothesis

Qwen/Qwen3-0.6B BF16 revision `c1899de289a04d12100db370d81485cdf75e47ca`, one Apple M4 with 16 GiB unified memory, MLX 0.31.2 and mlx-lm 0.31.3. The pinned real-document prompts contain exactly 1024, 4096 and 16384 tokens. Each request uses fresh KV, batch one, greedy generation and all 128 output tokens. The original deadline is `2026-10-25T19:42:06Z`. The compiled contract is v2 with no legacy warnings or unresolved benchmark fields.

The single hypothesis was that combining Q norm, K norm, Q RoPE and K RoPE into one TG32-per-head-row call would produce a screen-qualified TPOT gain on the current asynchronous generator. The source retains FP32 reduction/weight multiplication, the BF16 normalized-row boundary, BF16 RoPE products and sum, and the runner's existing position tables. It reuses the upstream Qwen3 Attention schedule, cache updates and SDPA. Non-B1, non-BF16, unsupported geometry and absent-cache calls retain the original Attention path. `ENGINETAILOR_FUSION_QK=0` restores the dispatch-base separate seams.

Only candidate 1 was tried. Direct KV store and request pre-sizing were not implemented or measured. No dependency, stock package, oracle, benchmark, gate or orchestration source was changed. The exact diff is the worker commit. Its three paths are the compiled allowlist's candidate module, kernel module and candidate tests. VERDICT docstrings mark the fusion as unqualified pending task evidence. This report records its terminal STOP; the source is for archival only.

## Evidence before implementation

`runs/m4ctx-surround-r1/qk-fusion/baseline.py` ran from the unmodified dispatch base under both Metal locks. It used the pinned real tier prompts, one warmup and three generator requests per tier, then the trusted `enginetailor.models.mlx.profile._run_phase_profile` for a separate 16-step barriered diagnostic. Full samples are in `baseline.json`.

| Tier | Generator TPOT median, ms | Generator TTFT median, ms | Diagnostic leading wall roles |
| --- | ---: | ---: | --- |
| 1K | 14.373130 | 320.350125 | sync wait 10.944 ms, 64.01%; async schedule 4.624 ms, 27.05%; graph build 1.524 ms, 8.91% |
| 4K | 18.450186 | 1626.640417 | sync wait 10.849 ms, 49.09%; async schedule 9.380 ms, 42.44%; graph build 1.867 ms, 8.45% |
| 16K | 33.653057 | 13865.754667 | async schedule 29.462 ms, 74.22%; sync wait 8.704 ms, 21.93%; graph build 1.522 ms, 3.83% |

The barriered diagnostic changes synchronization and cache materialization. Its role times include queue progress and submission backpressure, and are not GPU kernel times or recoverable production latency. No capture-based kernel attribution or exact GPU dispatch count is claimed. The current campaign's `DEVICE-HEADROOM.md` separately reports the dominant long-context attention chain near its measured memory-read floor. TASK's approximately 0.3 ms surround headroom is a prior estimate including KV writes, not this candidate's measured saving. The paired screen was the discriminating test for the smaller Q/K region.

The Metal doctor started all six CLI probes. Its template list did not include Metal System Trace. No GPU capture was attempted. The report does not infer usable shader profiling from successful help commands.

## Exactness and resource checks

`qk-fusion/probe.py exact` completed on the committed candidate before timing it. `exactness.json` retains the full output tokens and per-layer/shape/offset mismatch counts.

- 10,920 real Q/K seam calls across all 28 layers had zero bit mismatches. This covers prefill chunk shapes and decode positions near each context tier.
- 588 full cache-prefix comparisons against a mirror fed by the separate base parity sequence had zero key/value bit mismatches.
- At all three tiers, the clean candidate session loop and `generate_tokens` each produced exactly the same complete 128-token output as the public session loop. The separately instrumented generator also matched.
- Clean candidate generator peak MLX active allocations were 1,783,496,808 / 2,347,630,632 / 3,874,357,276 bytes at 1K/4K/16K. The diagnostic mirror adds memory and is not a production footprint claim. All probe resource checks stayed below the 12 GiB process limit and the task swap/disk limits.

## The complete prescribed screen

`qk-fusion/probe.py screen` used one process and one model, unchanged request timing boundaries, fresh caches, and alternating base/candidate order. Base generation came from the immutable dispatch-base Git blob; the candidate generator's AST was checked equal. Attention selection used the original base class or the same installed candidate call. There were six pairs at 1K, six at 4K and two at 16K, after per-arm warmup. The complete draw took 199.076 seconds, within the 20-minute screen budget.

| Tier | Base TPOT median, ms | Candidate TPOT median, ms | Base TTFT median, ms | Candidate TTFT median, ms | Negative TPOT pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1K | 14.129813 | 14.062262 | 317.844771 | 311.461813 | 4/6 |
| 4K | 18.156077 | 18.044665 | 1663.223562 | 1651.583354 | 4/6 |
| 16K | 33.156530 | 32.961931 | 14096.762584 | 13998.528416 | 2/2 |
| Sum of TPOT tier medians | 65.442420 | 65.068858 | | | |

The 1K candidate-minus-base TPOT differences in milliseconds were `[-0.062330, -0.051573, +0.022569, -0.116776, +0.027806, -0.077982]`. Base 1K samples ranged from 14.088269 to 14.136658 ms; candidate samples ranged from 14.015999 to 14.154018 ms. Every timed output matched the public reference. Screen swap-outs increased by zero, swap usage decreased by 16 MiB, thermal pressure stayed zero and free disk stayed above 98 GB.

Raw samples and host/memory records are retained in `screen-samples.jsonl`, `screen-warmup.jsonl` and `screen.json`. The point estimate does not establish a stable admitted gain. There is no causal evidence that the two slower 1K pairs were invalid, so none were dropped.

The conditional registered command was `python -m enginetailor.models.mlx.bench_context run --out runs/m4ctx-surround-r1/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`. It was prohibited by the failed screen. Registered valid blocks, twin usability, TTFT regression tests, MLX floor ratios and BENCH verdict reasons are therefore **not collected**. There is no `bench-context.json`, launcher or launcher hash for this task. No formal BENCH REJECT is fabricated.

## Numerical gate and real-answer review

After screen completion and the required decision to omit the benchmark, the terminal candidate's quality package was completed. Commands used the pinned environment and both Metal locks. `qk-fusion/gate.json` and `control.json` retain argv, full output, return codes, source commit, timing and resource snapshots.

- `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion` printed `GATE PASS top1=220/222 median_ms_per_token=15.310804`. The accepted parent was also 220/222. The gate's synchronized engineering-prompt latency is a different metric from context-tier TPOT and is not a speed claim.
- The same command with `--negative-control` printed `CONTROL PASS`, with 0/222 corrupted predictions agreeing.
- The trusted controller's semantic collector reused the frozen `public` originals at `bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada`; it did not regenerate or replace them. All sixteen complete token/text/finish outputs were identical. Codex `/root`, first_chaser, read every complete pair and recorded per-case judgments in `semantic/review.json`. Original errors such as the Chinese house answer and both false-premise answers remain unchanged; there is no candidate-induced regression, omission or truncation. The trusted `--check-review` printed `SEMANTIC REVIEW ACCEPTED`.

CPU smoke passed before and after edits. All 59 candidate tests passed. The oracle/source guard passed. These are worker-local results; independent supervisor verification and archival remain separate.

## Memory consultation and disposition

| Recipe | Outcome | Decision it changed |
| --- | --- | --- |
| qk-norm-rope-fusion-under-graph | HELD | Treat fewer launches as a hypothesis, retain full paired measurement, and respect the STOP despite a lower median. The old M4 reject used a different selected consumer; the new parity-kernel/lookahead base justified the authorized trial. |
| kv-write-fusion-combined-buffer | NOT_APPLICABLE | This candidate retains separate upstream K/V buffers and does not have the recipe's packed adjacent producer or CUDA consumer. |
| rope-kvstore-standalone-c-abi | NOT_APPLICABLE | No CUDA C ABI or direct store was introduced on this MLX target. Its bitwise-store warning informed the cache-prefix checks only. |
| cross-backend-norm-rope-cast-parity | HELD | Preserve the complete reduction/cast/table order and test identical real inputs before timing. Full numerical and semantic results remained unchanged. |

A proposed correctness-transfer note for the existing cast-parity recipe is under `qk-fusion/recipes/`. It distinguishes this local exactness result from the rejected performance screen and from independent acceptance. No new runtime recipe, impossible-direction claim or scientific-saturation claim is made. The incomplete direct-store and pre-sizing options have no evidence from this turn. Reopening this spent candidate requires a separately authorized changed implementation with measured additional recoverable work; an unchanged retry is not authorized.

## Execution and handoff notes

The trusted target reproduction preflight passed under this worker's execution permissions. The external submission adapter returned `not_configured`; this package has no `trusted-judge.json` or external `best` action. The campaign's independent receipt and merge record were used to resolve verified best. These facts and exact paths are in `qk-fusion/preflight.json`.

GitHub tracking metadata could not be read or updated: the Project API returned HTTP 403 rate limit and web retrieval failed. Stable metadata blocker `github-tracking-unavailable` is recorded for the manager. No credentials or environment-file contents were printed or saved. Git printed a packed-refs housekeeping warning while committing, but the intended task commit was created and its clean tracked state was verified.

The pstack process was adapted to this bounded worker contract. No extra agents, inner campaign loop, PR, source integration or deployment was started. Model the Domain kept cache ownership in the existing session and placed only Q/K arrays at the fusion boundary. Sequence Work into Verifiable Units kept same-input and complete-output checks ahead of timing. The decision trail is `qk-fusion/decisions.tsv`; independent review belongs to the supervisor.

RESULT.md, HANDOFF.md and all run evidence remain uncommitted. Worker source/tests were committed before final evidence. The closure marker is owned by the trusted service/root and was not created or modified. Next action is supervisor verification and archive-only handling of this STOP, retaining the verified integration parent.

TASK-DONE m4ctx-surround-r1

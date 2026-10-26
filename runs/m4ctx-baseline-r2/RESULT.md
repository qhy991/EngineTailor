---
slug: m4ctx-baseline-r2
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: No source change. P2 host swap resource guard failed.
metric_name: suite_tpot_ms
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: metal-shader-registration-history=NOT_APPLICABLE;decode-m1-gemv-vs-e2e-hbm=NOT_APPLICABLE
direction_id: m4ctx-baseline-profile
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: P2 stopped on the mandatory swap resource guard. Protected benchmark permissions are also unavailable. The complete baseline anchor was not established.
direction_evidence: RESULT.md,runs/m4ctx-baseline-r2/round-06-p2/p2.json,runs/m4ctx-baseline-r2/round-06-p2/resources.json,runs/m4ctx-baseline-r2/round-02-bench/summary.json
direction_reopen_trigger: Root reviews the failed receipt and repairs host pressure and benchmark permissions before separately authorizing collection. Preserve the original deadline and spent trials.
summary: Resource guard FAIL with unchanged source and prior gate/control PASS. Benchmark calibration and diagnostic coverage are incomplete. No performance win or source admission.
---

This is a terminal worker FAIL report. The compiled contract specifies FAIL when a guard fails, and TASK.md requires stopping on swap growth over 4 GiB. P2 raised that resource exception and the worker stopped further model work. This is a host resource failure, not a numerical gate failure or scientific rejection of prefill scheduling. The campaign remains under root and supervisor control.

This turn performed exactly one bounded action, P2. No tracked source changed, no package was installed, and no benchmark retry or other model action occurred. The source stays at the immutable dispatch seed. No source commit is appropriate for this measurement task. All reports and runs evidence remain untracked or ignored.

The unchanged source is bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada.
The numerical gate passed 222/222 and the negative control passed with 0/222
agreement. See [round 01](runs/m4ctx-baseline-r2/round-01-correctness/RESULT.md).

The single exact benchmark launch exited 1 in its Metal-lock ancestor helper.
The exception is `PermissionError: [Errno 1] Operation not permitted: '/bin/ps'`.
No model arm, timing block, twin statistic, MLX ratio or suite metric was
collected. See [round 02](runs/m4ctx-baseline-r2/round-02-bench/RESULT.md).
This is a host execution-permission blocker, not a statistical BENCH REJECT.
No rerun is authorized by this progress record.

CPU smoke and the post-attempt oracle guard pass. No tracked source changed.
The 1K profiler completed once. Its five steady samples had a median of
17.263172575 ms/token. The diagnostic samples attributed 70.21% of wall time
to synchronization wait, 25.55% to async submission and 4.22% to graph construction.
These are engineering wall phases, not GPU kernel time or context-suite TPOT.
See [round 03](runs/m4ctx-baseline-r2/round-03-profile-1k/RESULT.md) for all samples,
resource checks and the stale hardware-label correction.

The 16K profiler completed once. Its five synchronized steady decode samples
had a median of 35.840140094486 ms/token, range 35.351662732277 to
36.670334314960. The sixteen diagnostic steps averaged 40.128476562472
ms/token; async submission accounted for 71.52%, synchronization wait 25.44%
and graph construction 3.02%. The reported 29.919658812560 ms/token zero-cost
sum is conditional bookkeeping. It does not prove removable host overhead,
because mx.async_eval may include deferred execution and backpressure.
See [round 04](runs/m4ctx-baseline-r2/round-04-profile-16k/RESULT.md) for raw
sample references, resources and limitations. Both profiles use engineering
prompts rather than the pinned context-tier suite and retain a stale M1 Pro
hardware label; both actual device manifests identify M4.

P2 is incomplete. P3, P4 and frozen-original semantic collection and complete review remain uncollected after the mandatory resource stop. The original deadline remains 2026-10-25T11:08:57Z. See [current handoff](HANDOFF.md). Archive the bounded failure without claiming a complete calibration or qualified source.

P1 completed 54 timed requests and 9 warmups with all 128-token outputs exact.
Session/pipeline/stock median TPOT was 16.259409/16.672739/14.811230 at 1K,
20.074355/23.324917/18.780448 at 4K, and 35.338236/41.215865/33.339641
ms/token at 16K. The tested pipeline was slower on every one of 18 pairs.
This is a scheduling diagnostic, not suite_tpot_ms or source admission.
The physical cause is unestablished; no general host-sync ceiling is claimed.
See [round 05](runs/m4ctx-baseline-r2/round-05-p1/RESULT.md) and its raw p1.json.
P1 consumed 561.169950 seconds conservatively charged to the shared P1-P4
device budget. The remaining allowance before P2 was 1238.830050 seconds. No registered allocation was rerun.

## P2 partial prefill schedule evidence

The falsifiable claim was that probe-local 2048-token prefill chunks, cache-state mx.eval and no inter-chunk synchronize or clear_cache reduce TTFT while preserving the first token and all 128 greedy tokens. The trusted arm retains its 512-token prefill. The alternative retains the same synchronized decode_top1 after prefill. Stock generate_step keeps its own generation stream, logprob work, cache clearing and lookahead. This compares combined schedules, not an isolated chunk-size or CPU effect.

Every request used the pinned context-tier document prompt and fresh KV. Six alternating session/alternative/stock and stock/alternative/session repeats were planned per tier after one warmup per arm. Both Metal locks enclosed the one process. It exited 1 after 240.673838750 seconds. There are 37 saved timed requests and nine warmups. The 1K and 4K subsets have six timed samples per arm. At 16K there is one saved timed session request, with no saved timed alternative or stock request. The next alternative request reached its post-request resource check and was not persisted.

All 37 saved timed outputs and all nine warmups equal the corresponding session trajectory for all 128 tokens. Saved session outputs also equal P1. These captures do not replace the untouched frozen original-answer corpus or its full semantic review.

| Context | Session TTFT ms | Alternative TTFT ms | Stock TTFT ms | Session minus alternative ms | Alternative minus stock ms | Complete pairs |
|---|---:|---:|---:|---:|---:|---:|
| 1024 | 324.129791499 | 319.099478999 | 329.376812500 | 5.030312500 | -10.277333500 | 6 |
| 4096 | 1737.236604500 | 1649.692978500 | 1666.073979000 | 87.543626000 | -16.381000501 | 6 |
| 16384 | unavailable for comparison | unavailable | unavailable | unavailable | unavailable | 0 |

The alternative is lower in all twelve complete pairs. This partial, contended result establishes no complete-workload win or source admission. [Round 06](runs/m4ctx-baseline-r2/round-06-p2/RESULT.md) includes every saved timing, ranges and paired differences. Its p2.json retains all 5888 captured token IDs and nine decoded warmups. The CPU-only analyze.py rebuilds these tables without rerunning measurements. The exact probe is runs/m4ctx-baseline-r2/probe/p2_prefill_schedule.py.

The process raised `RuntimeError: swap grew over 4 GiB` at the post-request resources() check. The failing host snapshot was not saved because the helper raised before returning it. The triggering magnitude and exact timestamp are unknown. The saved final reading after cleanup was 4210.31 MB, initially 1034.62 MB, an increase of 3175.69 MB. This lower final reading is not the triggering peak. Swapouts increased by 419221. The observed exception and missing failure-time telemetry are both preserved without inventing a quantitative spike.

Maximum saved one-minute load was 4.451172, so P2 is contended under the task load >4 rule. Peak RSS was 3,031,744,512 bytes and peak MLX memory was 4,707,909,676 bytes. Minimum saved free disk was 99,737,133,056 bytes. Saved memory and disk readings satisfy their limits. Checks ran between requests, not continuously. Host swap is system-wide. Its attribution to this process or another process is unknown. The failed process exited and released both locks. No raw trace or probe log file was created.

P1 plus P2 consumed 801.843788750 seconds of the combined 1800-second device allowance. Nominally 998.156211250 seconds remain, but unused budget does not override the resource stop. No deadline was extended, trial redrawn or acceptance subset shortened. P3/P4 and semantic collection remain missing rather than passed.

## Calibration coverage

| Context | Benchmark baseline TPOT/TTFT | Candidate TPOT/TTFT | Twin TPOT/TTFT | MLX TPOT/TTFT | tpot_mlx_ratio | ttft_mlx_ratio |
|---|---|---|---|---|---|---|
| 1024 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 4096 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| 16384 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |

The single benchmark launch collected zero valid and zero void blocks, zero model arms and no twin usability statistics. Its failure was startup permission denial rather than a statistical BENCH REJECT. The required suite_tpot_ms before and after are unknown. metric_before and metric_after are deliberately omitted from front matter. Profile and probe values are not substituted for them.

The earlier gate was 109/109 Chinese and 113/113 English. Its corrupt control was 0/109 Chinese and 0/113 English. The source-bound gate/control receipts remain in round-01-correctness. They were not rerun. P2 resource FAIL does not alter those numerical observations, and numerical PASS does not override missing semantic review or the failed resource guard.

## Measured facts, inferred causes and unknowns

Measured facts. The unchanged source passed its gate and corrupt control. Both engineering profiles completed. P1's tested pipeline lost on every pair. P2's completed 1K/4K subsets have lower alternative TTFT and exact outputs, but the 16K set is incomplete and the swap guard failed. The benchmark did not start a model arm. No source was admitted.

Inferred causes. P2 varies a combined prefill schedule. Chunk size, allocator reuse, cache clearing and synchronization are not separately identified. Mixed scheduling and synchronization profile spans do not establish a removable CPU ceiling. No physical bottleneck or general optimization ceiling is established by this turn.

Unknowns. Complete A/A calibration, twin usability, suite metrics, MLX ratios, six-repeat 16K P2 behavior, P3/P4 headroom, frozen-original semantic parity, the triggering swap peak and the pressure's root cause remain unknown. No next task is recommended or ranked.

## Reuse and final verification

`metal-shader-registration-history=NOT_APPLICABLE`. No shader attribution capture was performed. Its warning about mixed host eval spans prevented a CPU-only headroom claim.

`decode-m1-gemv-vs-e2e-hbm=NOT_APPLICABLE`. This task did not substitute a CUDA-graphed GEMV. No isolated diagnostic was promoted to engine acceptance. recipes/INDEX.md and EXPERIENCE.md were skimmed for M4 seam/projection and M1 Pro scheduling evidence without transferring their measurements. No transferable physical mechanism was established, so no new recipe is drafted.

The v2 contract has no legacy warnings. The fixed target, precision, workload, registered commands, repeats and deadline were preserved. The immutable venv was used without package mutations. P2 identifies Apple M4 applegpu_g16g, mlx 0.31.2, mlx-lm 0.31.3, 310 BF16 weight tensors and default-off compiled blocks. CUDA was not probed or selected.

Trusted submission_preflight returned not_configured from this session. trusted-judge.json is absent, so the best-action query is unavailable. The immutable dispatch seed equals the observed integration tip and is only the measurement subject, not a newly verified best. Project README API access returned HTTP 403 rate limiting, so tracking metadata could not be updated. No issue or campaign scope was widened.

CPU smoke passed before collection, after probe creation and after collection. The direct oracle guard passed after collection. Static command hooks rejected combined artifact-writing commands before execution. Explicit artifact patches and direct CPU analysis succeeded without changing protected code or repeating device work.

The pstack Explain the Number principle kept partial timing observations separate from limiter and admission claims. Model the Domain kept arm, tier, repeat, timings, tokens and resources in one record. The native turn contract prohibits background agents, so exploration and review were sequential. Independent supervisor verification remains pending. A ready worker handoff proves report and source hygiene, not performance acceptance.

Root must inspect this failed receipt, independently verify and archive the bounded worker result, and review host pressure plus protected benchmark permissions before separately authorizing any collection. The stable benchmark blocker remains bench_context-lock-ancestor-ps-permission-denied. The worker did not close the campaign or create or modify campaign.closed.

TASK-DONE m4ctx-baseline-r2

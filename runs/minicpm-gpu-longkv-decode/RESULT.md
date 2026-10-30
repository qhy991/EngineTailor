---
slug: minicpm-gpu-longkv-decode
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none observed in 9 clean blocks; no TPOT guard verdict because the bench did not reach its report
metric_name: equal_cell_ttft_ms_sum
metric_before: 44418.108
metric_after: 44291.259
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=NOT_APPLICABLE
direction_id: minicpm-gpu-longkv-decode
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Extending the already-accepted compiled seam window from 4096 to 8448 positions removes the 8K reference-RoPE/native-step fallback and is BF16-identical below 4096, but the registered 9-clean-block paired bench measured only a +0.21% six-cell TTFT point estimate (8/9 blocks positive, median block delta +112.5 ms) - below the 0.32% twin SD noise budget - and the 10th admission block plus the MLX floor did not finish inside the stage/turn budget, so no BENCH ADMIT exists.
direction_evidence: RESULT.md,runs/minicpm-gpu-longkv-decode/bench_stdout.log,runs/minicpm-gpu-longkv-decode/diag/capacity_ab2.json,runs/minicpm-gpu-longkv-decode/diag/micro.json,runs/minicpm-gpu-longkv-decode/semantic/receipt.json,runs/minicpm-gpu-longkv-decode/semantic/review.json
direction_reopen_trigger: A fresh bounded task with a >=90-minute bench window must run the complete registered 10-block (cap 14) bench with all six cells plus the 3 MLX floor blocks under both Metal locks on this exact committed candidate, and let bench-longctx itself judge (BENCH ADMIT/REJECT). Reopen only if that verdict admits with the TPOT no_cell_regression guard; a point estimate below the 0.32% twin SD is not admission evidence.
summary: BF16-exact capacity extension measured +0.21% (8/9 positive blocks) on six-cell TTFT, no bench verdict because only 9 of 10 admission blocks completed before the stage/turn clock; semantic 16/16 identical; STOP without source admission.
---

# RESULT — minicpm-gpu-longkv-decode (GPU BF16-exact long-context windows)

**Verdict: STOP (measured below the win bar / incomplete registered bench).**
Gate was not spent; the composed win bar (`gate_v2_final --mode=gain` GATE PASS **and**
`bench_longctx` BENCH ADMIT) cannot be met from this run, so no source is admitted.

## 1. What was changed (one bounded lever)

Commit `7a7220ee` on `task/minicpm-gpu-longkv-decode`, file
`enginetailor/models/minicpm/candidate.py` (the only compiled `source_change_paths`
entry):

```
LocalSeams.capacity: 4096 -> 8448          # 33 x KVCache.step (256)
```

`capacity` is the position window in which the candidate may use its accepted compiled
seams. Above it, `rope_call` fell back to the eager `_reference_order_rope`,
`block_call`/`step_call` refused (`offset_bound`/`growth_or_state`), and the native
per-layer forward ran every position. The longctx cells reach offset 8192 (prefill) and
8319 (last decode write), so **all 8K prefill rows and every 8K decode step previously
ran on the fallback path**, while <=4096 already used the compiled table/step.

The arithmetic is unchanged in the strong sense required by the direction:
`table()` constructs FP32 positions x inv_freq, `cos`/`sin`, then casts to BF16 exactly
as before; the compiled step body is byte-for-byte the accepted one. `diag/unit_capacity.py`
asserts the 8448-row table's first 4096 rows are bit-identical to the previous 4096-row
table (`prefix_table_bitexact: true`), so the registered <=4096 suite path is unchanged.
KV capacity at 8448 = 42 layers x K/V x 2 heads x 8448 x 128 x 2 B = 346 MiB
(peak MLX 5.05 GB, arm RSS 5.2 GB, far under the 12 GiB arm guard).

## 2. Evidence that nominated the lever

`diag/probe.json` (current candidate, fresh sessions): TTFT 1.71 s / 5.71 s / 13.40 s
and decode ~50-61 ms/token at 1024 / 4096 / 8192; at 4096 and 8192 every decode step
fell back (`offset_bound`), at 8192 the rope trace never hit the compiled path.

`diag/micro.json` (per-call, 8192 rows, eval-synchronized):
| seam | reference/eager | compiled | stock fast |
|---|---|---|---|
| RMSNorm (1,8192,2048) | 6.65 ms | 4.26 ms | 0.93 ms |
| RoPE q (1,16,8192,128) | 4.07 ms | 2.40 ms | 0.92 ms |

So the compiled window removes ~2.7 ms/layer of RoPE fallback at 8K (q+k, x42) and
recovers the compiled decode step; the larger RMSNorm seam gap is intrinsic to the
accepted reference-rounding order and was deliberately **not** touched (a fused kernel
would change reduction order and jeopardise the BF16-exact gate authority).

Chunked prefill was tested and rejected as a lever: `diag/chunk_probe.py` shows
one-shot 13528.9 ms vs 1024/2048/4096-token chunks 13185.8/13120.4/13845.9 ms at doc-8192
(no reproducible gain; token-identical), so no chunking change was made.

## 3. Hypothesis and falsifier

*Claim:* routing the 4096..8320 positions through the already-accepted compiled BF16
table/step arithmetic removes the long-context fallback overhead and improves the
six-cell TTFT sum with no precision change and no TPOT regression.
*Falsified by:* BENCH REJECT / no admitted bench verdict, any TPOT cell regression,
or a gate failure. **The admission half was not reached**, so the claim is not admitted.

## 4. Timing measurements (facts)

**4a. In-process paired A/B (`diag/capacity_ab2.json`, same process, capacity toggled
4096 vs 8448, ABBA order)** — median over two samples per arm:
| cell | TTFT old -> new | decode/token old -> new |
|---|---|---|
| documents-8192 | 13942.6 -> 13736.2 ms (-1.48%) | 59.01 -> 58.04 ms (-1.64%) |
| agent-8192 | 14308.4 -> 14124.8 ms (-1.28%) | 57.93 -> 57.48 ms (-0.78%) |
| documents-4096 | 6101.3 -> 6104.3 ms (+0.05%) | 56.17 -> 53.96 ms (-3.92%) |
| documents-1024 | 1350.1 -> 1340.6 ms (-0.70%) | 50.85 -> 50.88 ms (+0.06%) |

**This A/B over-estimated the effect** (see 4b): its absolute levels drifted 4.7% across
the four runs and the middle (new) samples sat on the cool side of a monotonic drift.
It is retained as mechanism evidence, not as an admission estimate.

**4b. Registered bench, exact contract argv**
(`python -m enginetailor.models.minicpm.bench_longctx run --out
runs/minicpm-gpu-longkv-decode/bench --baseline-ref main`, under both Metal locks).
The complete stdout is `runs/minicpm-gpu-longkv-decode/bench_stdout.log`. All six cells,
`baseline` = `git archive main` (4fa2f68e), `candidate` = 7a7220ee, one fresh process per
visit, palindromic blocks. **Nine blocks completed, every one `contaminated: false`**:

| block | baseline sum ms | candidate sum ms | delta (base-cand) |
|---|---|---|---|
| 1 | 44418.108 | 44236.295 | +181.8 |
| 2 | 44448.265 | 44204.838 | +243.4 |
| 3 | 44324.198 | 44263.101 | +61.1 |
| 4 | 44405.570 | 44293.117 | +112.5 |
| 5 | 44389.177 | 44260.743 | +128.4 |
| 6 | 44332.859 | 44534.304 | -201.4 |
| 7 | 44549.441 | 44291.259 | +258.2 |
| 8 | 44426.832 | 44396.141 | +30.7 |
| 9 | 44517.030 | 44486.521 | +30.5 |

8/9 blocks positive; mean +93.9 ms, median +112.5 ms, i.e. **+0.21% on the six-cell
TTFT sum**, compared with the declared calibration twin budget (HL -0.0768%, **SD
0.3196%**, sign-p 0.7539). The point estimate is **smaller than one twin SD**, and the
run produced **no `bench-longctx.json` and no BENCH ADMIT/REJECT**: the protocol requires
10 valid admission blocks (cap 14) plus 3 MLX floor blocks, which needs ~63-70 min for
the admission blocks alone; the run was cut at 70 min with 9 valid blocks and the floor
stage not started. Block 6 was the one negative block; no block was voided.

**4c. Warmup per-cell medians and MLX floor ratios (single unpaired warmup visit, informational
only, not an admission bar):** candidate/MLX TTFT 1.030 (1024), 1.020 (2048), 1.019
(doc-4096), 1.041 (doc-8192), 1.042 (agent-4096), 1.048 (agent-8192); TPOT 1.089, 1.042,
1.062, 1.062, 1.045, 1.067. These reproduce the owner-brief direction (gap grows with
context) but cannot be judged from one visit each.

## 5. Correctness / semantics

- Source path is BF16-exact below 4096 by construction (`prefix_table_bitexact`), and the
  registered suite lives there.
- **Semantic receipt collected on the final committed candidate** (commit 7a7220ee, clean
  tree) with the trusted collector:
  `runs/minicpm-gpu-longkv-decode/semantic/` contains `receipt.json`, `pairs.md`,
  `pairs.json`, `review.json`. All **16/16 pairs are token-identical**
  (`file:line` provenance bound in `receipt.json`); `review.json` statuses are all
  `identical` and carry the reviewer identity/method. `--check-review` prints
  **SEMANTIC REVIEW ACCEPTED**. No per-case meaning change exists to judge; original
  factual errors, if any, are unchanged.
- The composed `gate_v2_final --mode=gain` was **not run**: its paired-timing arm alone
  would not fit the remaining dispatch clock after the bench overran, and the win bar
  already could not be met. `gate: n/a` means not spent, not passed.

## 6. Stage accounting (dispatch clock, UTC)

`.task-started` 03:52:11Z; deadline 06:17:10Z. Orientation/profile/microbench 03:52-04:30Z;
source change + CPU unit invariants + commit 7a7220ee 04:28-04:33Z; bench 04:08? no -
bench began 04:08Z? See log; it ran 04:08-05:18Z and was cut at 70 min with 9/10 blocks;
semantic retry completed 05:45:15-05:45:57Z (the first attempt stalled ~25 min on the
shared Metal lock and was killed without writing evidence; the empty directory was
reused). Report and handoff occupy the remainder. The 60-minute bench budget in the
contract is smaller than this protocol's real 10-block+floor cost on this host; that is
recorded for the next dispatch.

## 7. Recipe consultation

`resident-dense-layer-gain-needs-model-lifetime-bound=NOT_APPLICABLE`. This change does
not move dense weights, does not extend a resident layer set, and does not change the
model-lifetime memory bound the recipe warns about: it extends the existing per-engine
KV/RoPE-table position window (peak 5.05 GB MLX active vs 12 GiB arm guard), and the
table prefix is bit-identical. No prepared-weight lifetime claim is made.

## 8. Decision and reopen

The measured mechanism is real but **sub-noise**: the registered bench's own point
estimate (+0.21%, 8/9 blocks) is inside the calibration twin SD, and the run did not
reach the verdict the contract requires. Reporting a WIN/ENABLE here would be inventing
a result. The committed diff is preserved on the task branch for archival; no default
change is claimed (`default_on: false`). Reopen only with the complete 10-block bench
(plus 3 MLX blocks) and its own BENCH ADMIT on this exact candidate; if that verdict is
REJECT, the direction is a measured stop and this window shall not be re-run unchanged.

TASK-DONE minicpm-gpu-longkv-decode

---
slug: m1p-minicpm-compose
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_ttft_ms_sum
metric_before: 50888.37
metric_after: 50231.58
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m1pro-ctx
gate_module: enginetailor.models.minicpm.gate_ane
precision: mixed
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: m1p-minicpm-compose
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The composed tip (f4edbb9e; the only admitted lane is the compiled-step capacity 4096->9216) is faster than the calibration-time base in all 11 ABBA/BAAB blocks and materially closer to stock MLX at >=4K, but every block and every MLX-floor block was voided by the host's OS thermal pressure (level 1) for the entire measurement window, so the bench printed BENCH REJECT with 0 valid blocks and produced no admission statistic; the acceptance set is incomplete, not falsified.
direction_evidence: RESULT.md,runs/m1p-minicpm-compose/bench/bench-longctx.json,runs/m1p-minicpm-compose/logs/bench-stdout.log,runs/m1p-minicpm-compose/logs/gate-candidate.log,runs/m1p-minicpm-compose/logs/gate-negative-control.log,runs/m1p-minicpm-compose/semantic/review.json,runs/m1p-minicpm-compose/semantic/receipt.json
direction_reopen_trigger: A bench invocation on this host that starts and ends with thermal pressure level 0 and no swapouts inside a block (the identical command, same six cells, >=10 valid blocks), or an owner decision that qualifies thermal-pressure-level-1 blocks with a stated bias argument; nothing about the candidate source changed.
summary: Gate PASS (1.000 confident agreement, control PASS) and semantic review 16/16 identical at the composed tip, and the tip measured faster than the dispatch base in every block (descriptive TTFT sum -1.29%, TPOT -5.63%), but OS thermal pressure level 1 voided all 11 admission blocks and all 3 MLX-floor blocks, so bench_longctx issued BENCH REJECT with 0 valid blocks and the qualification SLA is not met.
---

# RESULT — m1p-minicpm-compose (M1 Pro, MiniCPM5-2B, six long-context cells)

Read-only composed-tip qualification. Dispatch HEAD `f4edbb9eedf430c142e37a5979e97b3219fc4209`
(= `.task-base`) is unchanged: the tracked tree is clean, nothing was committed, and no gate,
oracle, anchor, original, bench, harness, corpus or frozen input was edited. `RESULT.md` and
`runs/**` are orchestrator-owned artifacts and remain untracked.

## 1. What was composed

The campaign's only admitted lane is the owner-integrated `m1p-minicpm-gpu-longkv-decode`
commit (`766b6def`, merged as `f4edbb9e`): `LocalSeams.capacity` 4096 -> 9216, which keeps the
frozen workload (8192 input + 128 output = 8320 live) on the already-qualified compiled decode
step instead of the eager native fallback. The other two directions did not admit source:
`m1p-minicpm-int8-decode` FAILED its precision gate (rel-RMSE budget), and
`m1p-minicpm-ane-prefill` STOPPED (TTFT +10..14%, TPOT +39..60%). "Every admitted lane on
together" therefore means this single capacity lane; no lane flags are toggled by this task.

## 2. Registered acceptance — PASS

`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock
~/.cache/enginetailor/metal-measure.lock -- python -m enginetailor.models.minicpm.gate_ane
--variant=candidate` at `f4edbb9e`:

- **GATE PASS** — documents-1024: agreement 1.000 (103 confident positions, 0 flips), rms
  0.019887 (budget 0.021558), worst 0.061347 (budget 0.116396); documents-2048: 1.000
  (89 positions, 0 flips), rms 0.020345 (budget 0.021161), worst 0.083042 (budget 0.134707);
  `public_passes_anchors` true, `realistic_negatives_rejected` true, `corrupt_rejected` true.
  Log `runs/m1p-minicpm-compose/logs/gate-candidate.log`, 39 s.
- **CONTROL PASS** — `--negative-control`, log
  `runs/m1p-minicpm-compose/logs/gate-negative-control.log`, 21 s.

## 3. Semantic receipt — ACCEPTED

Trusted collector by absolute path (campaign source
`enginetailor-campaign-minicpm5-m1pro-ctx-20261028b/orchestrate/semantic_compare.py`),
`--runtime minicpm-mlx`, baseline `05e2b690` (public), candidate `f4edbb9e` (candidate),
frozen reference `EngineTailor/campaigns/minicpm5-m1pro-ctx-20261028b/original-output`:
16/16 cases **identical** (byte-identical complete answers), reviewer
`enginetailor-worker/deepseek-v4.1-flash` read every pair; `--check-review` prints
**SEMANTIC REVIEW ACCEPTED**. Evidence `runs/m1p-minicpm-compose/semantic/` (pairs.md,
pairs.json, review.json, receipt.json). The suite is the campaign's registered 16-case agent
envelope (max_context 4096), so the capacity change above the boundary cannot move it — the
identity confirms the composed tip did not disturb the admitted base.

## 4. Bench — the SLA blocker (0 valid blocks, thermal pressure)

Exact registered command, both Metal locks held through `orchestrate.lock_run`, one fresh arm
process per visit:

    python -m enginetailor.models.minicpm.bench_longctx run \
      --out runs/m1p-minicpm-compose/bench --primary ttft --baseline-ref main \
      --blocks 10 --max-blocks 11 --mlx-blocks 1

`--baseline-ref main` resolves to `bfda34f8`, the calibration-time base (source-identical to
`05e2b690` for this engine), so the comparison is composed tip vs pre-integration base, exactly
as the win bar asks. Deviation from the module defaults (`--max-blocks 14 --mlx-blocks 3`) is
recorded in `runs/m1p-minicpm-compose/implementation-notes.md`: a fresh visit measures
~1.82 min on this host, so the default schedule (49 visits) is ~89 min and the 14-block cap
~107 min, outside the 90-minute foreground-command ceiling that killed the calibration run; the
admission criterion (>=10 valid blocks, the bench's own Wilcoxon verdict) and the six cells are
unchanged, and the MLX floor is documented as "reported, never an admission bar".

**Result: BENCH REJECT — "0 valid blocks < 10; fewer than 2 valid blocks: no timing verdict".**
11 admission blocks and 3 MLX-floor blocks ran (95.2 min wall); **every one was contaminated**.

Root cause measured, not inferred: the contamination predicate is
`swapouts increased OR swap_used grew OR thermal pressure > 0`. Swap was *flat or falling* over
the whole run (start swap_used 1255.6 MB / swapouts 14,091,112; end 959.1 MB / same count), but
`host_start.thermal` = 0 and **every block's before/after `thermal` = 1** (host_end thermal 1).
The OS thermal pressure level was elevated for the entire measurement window (1-minute load
5.7-18.7 with a sustained background load ~11 on this 8-core host; the campaign supervisor and
an unrelated `fluvicorn` service were resident). By the bench's arm-blind rule this voids every
block; contaminated blocks are never silently dropped and cannot be admitted. This is a
host-state block, the same class that voided the earlier int8 run, not a candidate property.

### Descriptive measurements (contaminated; NOT an admission statistic)

The bench computes `timing_verdict` only over valid blocks, so no HL gain or exact Wilcoxon p
exists for this run. The raw paired rows are preserved in `bench-longctx.json`; the per-block
gains below are descriptive only and support no admission claim.

Per-block equal-cell TTFT sum (ms, six cells, weight 1), baseline -> candidate:

| block | baseline | candidate | contaminated |
|---|---|---|---|
| 1 | 50935.57 | 50167.83 | true (thermal) |
| 2 | 50870.31 | 50220.99 | true |
| 3 | 50930.45 | 50231.58 | true |
| 4 | 50888.37 | 50282.86 | true |
| 5 | 50914.97 | 50240.22 | true |
| 6 | 50800.84 | 50261.55 | true |
| 7 | 50999.25 | 50283.40 | true |
| 8 | 50942.11 | 50188.71 | true |
| 9 | 50811.18 | 50226.59 | true |
| 10 | 50806.64 | 50206.27 | true |
| 11 | 50821.79 | 50264.29 | true |

Median 50888.37 -> 50231.58 ms (**-1.29%**, every block faster, range -1.06%..-1.51%).
TPOT sum per block: median **-5.63%** (range -5.23%..-6.14%). The direction and tight spread
match the integrated lane's own claim (TTFT -1.43%, TPOT -6.2% at 4K/8K), but only an
uncontaminated run can certify it.

### Per-cell medians and ratios vs stock MLX (descriptive, contaminated)

TTFT / TPOT medians (ms) per arm, and candidate/MLX ratios:

| cell | base TTFT | tip TTFT | mlx TTFT | tip/MLX TTFT | base TPOT | tip TPOT | mlx TPOT | tip/MLX TPOT |
|---|---|---|---|---|---|---|---|---|
| documents-1024 | 1502.9 | 1503.2 | 1550.0 | 0.970 | 36.77 | 36.96 | 35.18 | 1.051 |
| documents-2048 | 3144.9 | 3149.8 | 3152.4 | 0.999 | 38.27 | 38.40 | 35.58 | 1.079 |
| documents-4096 | 6782.7 | 6777.4 | 7019.3 | 0.966 | 45.15 | 40.90 | 38.15 | 1.072 |
| documents-8192 | 16322.9 | 16006.2 | 16180.9 | 0.989 | 49.15 | 45.94 | 41.90 | 1.096 |
| agent-4096 | 6789.1 | 6779.0 | 6843.4 | 0.991 | 45.05 | 40.79 | 37.99 | 1.074 |
| agent-8192 | 16333.2 | 16001.9 | 16213.9 | 0.987 | 49.04 | 45.56 | 41.87 | 1.088 |

Total-time ratio vs stock MLX (`TTFT + 127 x TPOT`), before (calibration-time base) -> after
(composed tip):

| cell | before | after |
|---|---|---|
| documents-1024 | 1.0257 | 1.0297 |
| documents-2048 | 1.0437 | 1.0465 |
| documents-4096 | 1.0550 | 1.0091 |
| documents-8192 | 1.0494 | 1.0157 |
| agent-4096 | 1.0722 | 1.0249 |
| agent-8192 | 1.0478 | 1.0119 |

The composed tip closes 4.6-5.5 points of the >=4K total-time gap to stock MLX; the residual is
decode TPOT (tip is 7-10% above MLX at 4K/8K, while TTFT is now at or below MLX there). The 1K/2K
cells are unchanged within noise, as expected from a path that only affects >4096 live tokens.
These ratios are descriptive: the MLX-floor blocks were contaminated too.

## 5. Hypothesis and what this task establishes

Hypothesis (declared before the run): if the only admitted lane is a compiled-decode capacity
increase, then the composed tip keeps the prefill/gate/semantic behaviour of the dispatch base
exactly and improves 4K/8K request time in every paired block, narrowing the stock-MLX gap
without regressing 1K/2K.

Measured support: gate 1.000 / control PASS, 16/16 identical semantics, and 11/11 paired blocks
faster on both metrics with the >=4K cells carrying the change. What is **not** established is
the admission statistic: the registered bench has no valid block to judge, so the composed tip
cannot be called qualified on this session's evidence. The failure is environmental (thermal
pressure level 1), not a falsified mechanism.

## 6. Recipe outcome

| recipe | outcome | evidence |
|---|---|---|
| ceiling-estimates-expire-when-the-tip-moves | HELD | The composed tip moved the >=4K metric (TPOT 49.15 -> 45.94 ms at documents-8192) and this task re-measured the per-cell stock-MLX ratios instead of reusing the 2026-10-26 profile (total-time 1.031/1.032 at 4K/8K then; 1.009/1.016 now). The recipe's rule — an estimate is a hypothesis with a shelf life, re-measure at the moved tip — is exactly what removed the stale gap number; no stale ceiling was used to dispose anything. |

## 7. VERDICT docstrings

No new variant file was added (read-only task). The composed tip's own docstring is the
committed `enginetailor/models/minicpm/candidate.py` `LocalSeams` note:
"VERDICT: capacity 4096 -> 9216 (frozen workload max 8192+128 = 8320 live) ... the eager seam
cost is the whole >=4K gap ... Above capacity the eager fallback stays, so a longer context is
still correct, just uncompiled." This task confirms the correctness side (gate/control/semantics)
and the direction of the performance effect; it does not certify the timing because the host
voided the blocks.

## 8. Decision

**STOP (BLOCKED, not falsified).** The composed-tip qualification SLA is not met: the bench
completed its full schedule but produced 0 valid blocks and no verdict. Reopen with the
identical command on a host whose thermal pressure level is 0 and which has no swapouts inside a
block; the candidate source is unchanged and the measured per-block direction is consistent with
the integrated lane. No source change, no admission, and no MLX-floor claim is made here.

TASK-DONE m1p-minicpm-compose

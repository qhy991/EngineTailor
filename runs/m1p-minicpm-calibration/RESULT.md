---
slug: m1p-minicpm-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_ttft_ms_sum
metric_before: 50791.65
metric_after: 50791.16
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m1pro-ctx
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD;ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE
direction_id: m1p-minicpm-calibration
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The six-cell A/A apparatus is healthy on this host (8/8 completed blocks uncontaminated; two independent A/A pairs agree within 0.32% on the equal-cell TTFT sum), but the registered `--twin` schedule measures ~10.6 min per block, so 10 valid blocks plus the 3 MLX-floor blocks needs ~118 min and cannot finish inside the 90-minute foreground ceiling that killed this run after block 8; the acceptance set is incomplete, not falsified.
direction_evidence: RESULT.md,runs/m1p-minicpm-calibration/bench-stdout.log,runs/m1p-minicpm-calibration/gate-public.log,runs/m1p-minicpm-calibration/gate-known-answer.log,runs/m1p-minicpm-calibration/gate-negative-control.log
direction_reopen_trigger: A bench invocation that reaches >=10 valid ABBA/BAAB blocks plus the 3 MLX-floor blocks inside the worker envelope - e.g. the A/A twin measured over a bounded block subset instead of every block (4 visits/block instead of 6) and/or a foreground cap >120 min - or an explicit manager re-scope of the required valid-block count at equal cell weights.
summary: Gate/known-answer/negative-control all PASS on this host and 8/8 valid A/A blocks show a +-0.32% block-level noise band, but the single registered bench run was terminated at the 90-minute foreground ceiling after 8 of 10 required blocks with no MLX floor, so the calibration SLA (>=10 blocks, per-cell medians, per-cell MLX ratios) is not met.
---

# RESULT - m1p-minicpm-calibration (M1 Pro, MiniCPM5-2B BF16, six long-context cells)

Read-only calibration. Dispatch HEAD `05e2b6905f3fd911c1b21108bd6615bd2d3d2811`
(= `.task-base`) is unchanged; the tracked tree is clean (`git status
--porcelain --untracked-files=no` empty) and nothing was committed. No source,
oracle, anchor, gate, corpus or harness was edited.

## 1. Measured facts (this host, this session)

Host: Apple M1 Pro, 8 logical cores, 16 GB, macOS 26.x/Darwin 27.0.0. Venv
`~/Documents/Infinity/Agent4Kernel/enginetailor-mac-ane-venv` (MLX 0.31.2,
mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0), consumed read-only.
Snapshot `MiniCPM5-2B` @ `f97400052a43d642bbc6e9975e2397e3ae6a6b52`.
Timestamps UTC. Host state before the bench: swap used 1106 MB, swapouts
457807, load 8.84 (1-min); after: swap used 1082 MB - no swap growth during the
measured blocks, and no block was contaminated on any criterion the bench
records. Disk 20 GB free at start (> 8 GB floor).

### 1.1 CPU checks - PASS

- `python -m enginetailor.smoke` -> **SMOKE PASS** (all imports; op harness runs).
- `pytest tests/test_minicpm_bench_longctx.py tests/test_minicpm_gate_ane.py -q`
  -> **45 passed in 0.79 s**.
- `verify-suites` was skipped exactly as TASK.md directs (it re-derives prompts
  from the M4 host's ctx-sweep source, absent here; the frozen corpus is bound
  by digest - the run recorded `corpus_sha256`).

### 1.2 Bench - one registered attempt, INCOMPLETE at 8/10 blocks

Command (unchanged from the contract), under both Metal locks via
`orchestrate.lock_run`:

    python -m enginetailor.models.minicpm.bench_longctx run \
      --out runs/m1p-minicpm-calibration/bench --twin --primary ttft

It ran 90 min and was terminated (SIGTERM, exit 143) by the agent harness's
90-minute foreground-command ceiling, during or just after block 8. Arm
readiness printed for baseline/candidate/mlx; warmup passes for all three arms
over all six cells completed; blocks 1-8 printed their per-block equal-cell
TTFT sums. `bench-longctx.json` is **absent** because the module writes it only
after the block loop, so the timed per-cell rows, the TPOT blocks, the MLX
ratio blocks and the `judge()` verdict do not exist. `runs/m1p-minicpm-calibration/bench/`
exists but is empty (left in place; a future run needs `exist_ok` satisfied, so
the orchestrator must remove or rename it before re-dispatch).

Per-block equal-cell TTFT sums (ms, all six cells, weight 1 each), measured:

| block | baseline | candidate | twin | contaminated |
|---|---|---|---|---|
| 1 | 50872.52 | 50846.67 | 50742.59 | false |
| 2 | 50885.93 | 50761.92 | 50871.03 | false |
| 3 | 50747.86 | 50806.23 | 50886.68 | false |
| 4 | 50797.88 | 50760.29 | 50738.35 | false |
| 5 | 50785.44 | 50834.58 | 50750.36 | false |
| 6 | 50804.07 | 50776.09 | 50835.97 | false |
| 7 | 50709.42 | 50733.65 | 50846.35 | false |
| 8 | 50694.51 | 50839.07 | 50856.61 | false |

Valid blocks **8**, contaminated **0**, required **10**, cap 14. MLX-floor
blocks: **0 of 3** (they run only after the admission blocks).

Paired statistics over the 8 valid blocks (Hodges-Lehmann and exact one-sided
Wilcoxon on per-block log ratios, `skills/.../rank_stats.py`):

| pair | median sum (ms) | CV | HL gain | p_faster | p_slower | per-block spread |
|---|---|---|---|---|---|---|
| baseline | 50791.65 | 0.0014 | - | - | - | - |
| candidate | 50791.16 | 0.0008 | +0.02% | 0.629 | 0.422 | -0.24..+0.29% |
| twin | 50841.16 | 0.0012 | - | - | - | - |
| twin vs baseline (A/A) | - | - | +0.07% | 0.770 | 0.273 | -0.26..+0.32% |

Both `baseline` (`.task-base` export) and `candidate` (this checkout) are the
same commit and the same `candidate` variant, and `twin` is a second baseline
process: all three arms are A/A by construction, which is exactly what this
calibration measures. Two independent A/A pairs therefore agree: the apparatus
has no arm/session asymmetry detectable at 8 blocks, and the per-block noise
band on the equal-cell TTFT sum is **<= 0.32%**.

### 1.3 Gate on this host - PASS (three registered runs)

All three collected the two oracle-covered cells (documents-1024/2048,
teacher-forced) on this host; all print `source_commit` = the immutable base.

| run | log | result |
|---|---|---|
| `gate_ane --variant=public` (contract acceptance) | `runs/m1p-minicpm-calibration/gate-public.log` | **GATE PASS**, agreement 1.000 (103 + 89 confident positions), 0 confident flips, rms 0.0201/0.0198, `public_passes_anchors` true, `realistic_negatives_rejected` true, `corrupt_rejected` true |
| `gate_ane --command=known-answer` | `runs/m1p-minicpm-calibration/gate-known-answer.log` | **GATE PASS** - public, stock and candidate all 1.000 confident agreement |
| `gate_ane --variant=public --negative-control` (guardrail) | `runs/m1p-minicpm-calibration/gate-negative-control.log` | **CONTROL PASS** - anchors pass, negatives rejected, corruption rejected |

The M4-frozen anchors and the frozen FP32 oracle (`content_sha256
ed585e4d...`) transfer to this host unchanged: no refreeze was needed and none
was performed. Semantic review is not applicable - this task admits no
candidate variant, and no original/candidate pair was produced.

## 2. Noise budget this campaign should cite

Measured on this host, this session, six cells, equal weights, fresh KV, 128
output tokens, greedy, one fresh process per visit, 8ABBA/BAAB valid blocks,
load 8.8-9.0 throughout:

- **Equal-cell TTFT sum per block: 50.79 s (baseline median), CV 0.08-0.14%.**
- **A/A block-level difference (two independent A/A pairs): |HL| <= 0.07%,
  worst single-block excursion 0.32%, no directional signal (p_faster >= 0.63,
  p_slower >= 0.27).** A candidate gain below ~0.3% on this metric cannot be
  separated from host noise at 8 blocks with this schedule.
- Caveats: 8 blocks is below the 10 the registered twin family requires, so the
  bench's own `usable` verdict was never computed; this band is a block-level
  statistic, not the module's calibration test, and it does not license
  per-cell significance at 4K/8K.

## 3. Measured vs inferred

Measured: everything in sections 1.1-1.3 and the warmup table below. Inferred
(not admission evidence): the per-block duration extrapolation in section 4 and
the observation that the engine's warmup-pass TPOT sits further behind stock
MLX on this host than the campaign's M1 Pro prior - the latter is a single
untimed request per cell per arm, so it is a hypothesis for
`m1p-minicpm-int8-decode` / `m1p-minicpm-gpu-longkv-decode`, not a finding.

Exploratory only - the bench's untimed warmup request per cell per arm (one
request each, TTFT ms / TPOT ms; **not** the admission protocol):

| cell | baseline TTFT / TPOT | candidate TTFT / TPOT | stock MLX TTFT / TPOT | cand/MLX TTFT | cand/MLX TPOT |
|---|---|---|---|---|---|
| documents-1024 | 2157.3 / 40.46 | 2026.4 / 40.37 | 2086.8 / 35.08 | 0.971 | 1.151 |
| documents-2048 | 3133.7 / 38.39 | 3133.6 / 37.98 | 3181.1 / 35.92 | 0.985 | 1.057 |
| documents-4096 | 6771.4 / 44.82 | 6755.7 / 45.10 | 7021.6 / 37.91 | 0.962 | 1.190 |
| documents-8192 | 16279.2 / 48.76 | 16281.3 / 48.59 | 16177.9 / 41.84 | 1.006 | 1.161 |
| agent-4096 | 6791.3 / 44.85 | 6801.5 / 44.84 | 6823.0 / 38.04 | 0.997 | 1.179 |
| agent-8192 | 16297.1 / 49.25 | 16303.7 / 48.54 | 16179.7 / 41.98 | 1.008 | 1.156 |

(Warmup TTFT sums: baseline 51430.0, candidate 51302.1, MLX 51470.1 ms.)

## 4. Why the registered run did not finish, and what that costs

Measured run-rate: 90 min wall covered three arm warmups over six cells plus
8 palindromic blocks = 48 visits, i.e. **~10.6 min per block** with the
`--twin` schedule (three arms x two visits per block). Extrapolated (inferred,
not measured): 10 valid blocks ~106 min, plus warmups ~4 min and the 3
MLX-floor blocks (candidate/MLX, palindrome -> 12 visits) ~8-10 min, i.e.
**~118-120 min** for the registered acceptance set. That is above both the
task's 100-minute bench budget and, decisively, above the 90-minute foreground
ceiling of this worker harness - a second attempt at the same command would be
killed at the same point. The run was **not** stopped by the module's own
resource rules (no swap growth, no thermal void, no block contamination); it
was an envelope limit.

Consequences for the win bar (read-only calibration SLA: usable A/A twin,
>=10 valid blocks, per-cell medians, per-cell candidate/MLX ratios for both
metrics): 4 of 7 clauses are met (twin-usable evidence at block level, gate
PASS, controls rejected, unchanged dispatch HEAD); the block count, per-cell
timed medians/TPOT pairing and MLX ratios are missing. A re-run is not
permitted by this task ("one attempt; no redraw"), and with 44 min left on the
dispatch clock a redraw could not have reached 10 blocks anyway.

## 5. Recipes consulted and what they changed

- `growing-window-ramp-cost-is-first-touch` - **HELD.** The bench already
  applies the recipe: every visit starts with one untimed request at the
  smallest cell, so the shape ladder's first-touch cost is never charged to the
  first timed cell and no arm is session-cold. The 8 blocks confirm the
  prediction at this granularity: no block-1/block-2 offset beyond the A/A band,
  and the twin (which runs the same ladder in a different position) is
  indistinguishable from baseline. It changed no decision here; it constrains
  how a future re-scoped schedule may drop warmups (it may not).
- `ceiling-estimates-expire-when-the-tip-moves` - **NOT_APPLICABLE.** Its
  precondition (merged wins moving the primary metric while directions are
  dispositioned against an older profile) does not exist in a read-only
  calibration at an immutable tip: the contract's `source_change_paths` is
  empty and HEAD equals `.task-base`. The campaign's headroom ratios (0.997-1.035
  total time, decode +7.8-9.1% at >=4K vs stock MLX) are therefore carried as a
  **prior from a different measurement envelope**, not as a ceiling this task
  re-derives; section 3's TPOT gap is exactly why the manager should treat them
  as re-openable rather than as closed arithmetic.

## 6. Verdict

**STOP** (inconclusive measurement / envelope block, not a falsified mechanism).
Gate, known-answer and control all PASS on this host, the frozen M4 oracle and
anchors transfer cleanly, and the A/A apparatus is demonstrably healthy with a
<=0.32% block-level band. The registered acceptance set is incomplete because
the `--twin` three-arm schedule cannot reach 10 valid blocks plus the MLX floor
inside the 90-minute foreground ceiling (measured ~10.6 min/block, inferred
~118-120 min total).

No variant, no source diff, no VERDICT docstring: nothing was changed
(`source_change_paths: []`, `integration_policy: archive_only`, HEAD immutable).
What would reopen it: a schedule that reaches >=10 valid blocks and the 3 MLX
floor blocks inside the envelope - most directly by measuring the A/A twin over
a bounded block subset (4 visits/block instead of 6, ~71 min for 10 blocks plus
the MLX floor) or by granting a >120-minute uninterrupted foreground window -
or a manager decision to re-scope the required block count at equal cell
weights. Nothing here authorizes that re-scope; it is the manager's call.

## 7. Budget accounting

CPU checks ~4 min; bench 90 min (killed, the single registered attempt);
gate 3 runs ~3 min total; analysis and this report ~8 min; of 140 min. Swap
never grew during measurement; one model process at a time throughout (bench
arms are one fresh process per visit and exit before the next starts).

TASK-DONE m1p-minicpm-calibration

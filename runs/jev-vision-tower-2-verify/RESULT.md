---
slug: jev-vision-tower-2-verify
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 23878.0
metric_after: 23738.8
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;mlx-explicit-state-compile-boundaries=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-vision-tower-2-verify
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The preserved variant E (per-grid memoization of the verbatim stock pos/rpe pre-block constants, patch_embed and h+pos add kept eager) is bit-exact on both measured grids and a registered-bench ADMITTED stable paired +0.544% suite gain with GATE PASS and control rejection, clearing the 0.5% WIN bar.
direction_evidence: RESULT.md,runs/jev-vision-tower-2-verify/bench/bench.json,runs/jev-vision-tower-2-verify/probe/bitexact-final.json,runs/jev-vision-tower-2-verify/gate/gate.json,runs/jev-vision-tower-2-verify/gate-control/gate.json
direction_reopen_trigger:
summary: Cherry-picked 75a5a0c verified end to end: 12/12 valid twin blocks, candidate +0.544% suite (p 2.4e-4, twin A/A usable, no row slower), bit-exact tower outputs on rows 655/1567, gate_final GATE PASS with control rejected.
---

# jev-vision-tower-2-verify — qualify the preserved vision pre-block candidate (variant E)

Candidate commit on this branch: `cb9e077` (cherry-pick of `75a5a0c` from
`task/jev-vision-tower-2`, applies cleanly onto base `e805159`), plus `b49bc9e`
(README documentation of the installed path, within `source_change_paths`).
The candidate is unchanged from the preserved commit — this task is its full
qualification, which the timed-out 2026-10-31d window could not finish.

## What the candidate is

`enginetailor/models/jev/kernels.py::CompiledVisionTower` keeps `patch_embed`
and the `h + pos` add eager and verbatim, and memoizes per exact grid-thw key
the stock `fast_pos_embed_interpolate` and `rot_pos_emb` outputs (pure
functions of `grid_thw`), removing the per-call host recompute and its forced
`.tolist()` syncs. The compiled graph is unchanged from the verified
jev-vision-tower incumbent (rpe stays a traced argument, cu_seqlens stays a
closure constant). The contracted full pre-block fusion remains falsified:
mx.compile fuses the pos-add into the first residual chain and changes
rounding on the 4820-patch grid (five-arm probe, prior window).

## Evidence

### 1. Bit-exactness (rerun on the cherry-picked commit)

`runs/jev-vision-tower-2-verify/probe/bitexact-final.json` — tower outputs of
the installed `CompiledVisionTower` vs the restored eager stock tower,
`mx.all(e == c)` bitwise:

| grid (row) | patches | bit_exact | eager ms | candidate ms |
|---|---|---|---|---|
| 655 (1x54x54 + 1x34x56) | 4820 | true | 1790.7 | 1785.8 |
| 1567 (1x10x30 + 1x8x44) | 652 | true | 219.4 | 221.8 |

`all_bit_exact: true`. The bench additionally reports
`outputs_identical_to_baseline: true` (candidate probabilities byte-identical
to the baseline arm across all visits), and the gate's candidate KL and worst
error equal the stock anchors exactly — the change is numerics-free end to
end.

### 2. Registered paired twin bench (12 blocks, one run)

Command exactly as contracted (`benchmark_command`), out
`runs/jev-vision-tower-2-verify/bench/`, candidate `cb9e077`, baseline
`e805159` (= `.task-base`), twin A/A on the same baseline. Result:
**BENCH ADMIT**.

- 12/12 valid blocks (0 contaminated), `all_stable: true`, `contended: true`
  (load > 4 during the run; the paired ABBA/BAAB design absorbs it), 3 calls
  per visit, fresh process per visit.
- **Candidate: workload_gain +0.5444%, p_faster 2.44e-4, admitted: true.**
- Twin A/A: workload_gain -0.0399%, p_faster 0.883, **usable: true**.
- Suite medians: baseline 23878.0 ms -> candidate 23738.8 ms.
- Per-row rank_stats cells (median gain, p_faster):

| row | base ms | cand ms | gain | p_faster |
|---|---|---|---|---|
| 673 text-en | 545.5 | 541.1 | +0.88% | 0.008 |
| 1567 text-zh | 551.7 | 548.9 | +0.63% | 0.026 |
| 357 formula-en | 1068.6 | 1065.4 | +0.37% | 0.117 |
| 323 formula-zh | 558.1 | 554.1 | +0.46% | 0.002 |
| 1177 table-en | 4674.6 | 4675.9 | +0.05% | 0.235 |
| 1481 table-zh | 6858.8 | 6844.8 | +0.18% | 0.021 |
| 655 table-en | 4717.3 | 4672.9 | +0.88% | 0.0002 |
| 1196 table-en | 4902.7 | 4847.4 | +1.23% | 0.0002 |

- `no_cell_regression: true` — no timing row is significantly slower
  (Bonferroni per-row guard clean; every row's median gain is positive).

The win bar: suite gain >= 0.5% clearing the twin spread (0.544% vs twin
-0.04%/0.88 p — cleared), no row slower (cleared), bit-exactness on both
grids (cleared), GATE PASS (cleared). **WIN.**

### 3. Registered gate + control

- `runs/jev-vision-tower-2-verify/gate/gate.json`: 72 cases, two
  byte-identical candidate collections, mean KL 1.611e-4 (= stock, ratio
  1.0 <= 1.5), worst error 0.02489 (= stock, ratio 1.0 <= 2.0), no
  stock-supported decision change. **GATE PASS**.
- `runs/jev-vision-tower-2-verify/gate-control/gate.json`: corrupted-copy
  control rejected on all 72 decision changes plus KL and worst-error
  failures. **CONTROL PASS** (control correctly rejected).

## Wall-share context (from prior measured attribution, not re-derived)

r2b attribution at the tip, row 655: text MLP 35.5%, compiled tower body
32.8%, GDN in_proj 12.1%, GDN recurrence 5.1%, attention 6%, vision
pre-block 1.0%. This candidate attacks the pre-block's host recompute; the
measured +0.544% suite is consistent with the r2b pricing band (+0.3-0.9%)
for removing the per-call interpolation/rotary rebuild and its syncs while
the GEMM mass is untouched.

## Skills and knowledge libraries used

- `skills/enginetailor-measurement-design/SKILL.md` (paired A/A admission
  design — followed by the registered bench).
- `skills/enginetailor-profiling/SKILL.md` and
  `skills/metal-profile-report/SKILL.md` (evidence-altitude rules; this task
  is a qualification of an already-profiled candidate, so no new capture was
  collected).
- Metal KernelWiki (`mwiki query`, CPU-only):
  - `wiki/fusion.md` (fusion vs commit overhead; tradeoff framing for the
    falsified full-pre-block fusion)
  - `wiki/mlx-execution.md` (lazy evaluation timing, stable subgraph compile)
  - `wiki/mlx-residual-rms.md` (compile fusion changing rounding order —
    same failure class as the falsified pos-add fusion)
  - `wiki/metal-tensors.md`, `wiki/mlx-async-evaluation.md` (query hits,
    consulted for boundary/sync framing)
- Recipes consulted: `recipes/compile-fusion-of-parity-mandated-seams.md`,
  `recipes/mlx-explicit-state-compile-boundaries.md`,
  `recipes/ceiling-estimates-expire-when-the-tip-moves.md` (outcomes below).

## Recipe outcomes

- `compile-fusion-of-parity-mandated-seams=HELD` — the recipe's core rule
  (compile only seams whose parity is mandated; measure bit-exactness at the
  fused boundary) is exactly what separated the falsified full fusion from
  the adopted memoization-only variant; the held variant cleared the WIN bar.
- `mlx-explicit-state-compile-boundaries=HELD` — explicit boundary discipline
  (cu_seqlens closure constant, rpe traced argument, eager patch_embed)
  preserved the verified compiled graph; bit-exactness held on both grids.
- `ceiling-estimates-expire-when-the-tip-moves=HELD` — the r2b ceiling
  (pre-block 1.0% of row 655, priced +0.3-0.9%) was re-measured rather than
  trusted: the registered bench landed at +0.544%, inside the priced band,
  confirming the estimate at the current tip.

## Hypothesis (as dispatched) and verdict

Falsifiable claim: memoizing the per-grid pos/rpe constants removes
per-request host recompute worth a stable >= 0.5% suite gain without any
numerics change. **Confirmed** by the registered bench (+0.544%, p 2.4e-4,
twin usable, no row slower) and the bit-exact/gate evidence above.

## VERDICT docstrings

Both variants carry VERDICT docstrings in `enginetailor/models/jev/kernels.py`
(the cherry-picked commit updated them): the falsified full pre-block fusion
and the adopted memoization variant, with their measured numbers.

## Deviations and notes

- `python -m enginetailor.smoke` (and `--runtime-only`) FAILS on a dead
  import `enginetailor.models.qwen35_dlite.engine: No module named 'mlx_lm'`.
  This is pre-existing and identical at the dispatch base `e805159` and at
  orchestrator `main` (verified by running the same command in both
  checkouts); `mlx_lm` is not installed in the shared frozen venv and workers
  may not install packages. My diff touches only
  `enginetailor/models/jev/{kernels.py,README.md}`; all Jev modules import
  cleanly, and the full registered acceptance set (bench + gate + control)
  ran and passed. Per the portable-venv policy this is an environment repair
  for the manager, not a worker action.
- The earlier 9/12 partial blocks from the timed-out window were used as
  context only; this run's 12 blocks are the sole admission evidence, per the
  task's ordering rule.
- Semantic review: `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=0` in this
  dispatch, and the task is a non-generating two-class scorer; no semantic
  review evidence was required.
- Budget used: cherry-pick + bit-exact ~13 min, bench ~131 min (23:08 ->
  01:19 UTC), gate + control ~19 min, report within the 210-min wall;
  deadline 2026-11-01T02:38:05Z respected.

## Recommendation

Merge `cb9e077` (+ README doc `b49bc9e`) to the campaign tip. The candidate
is default-on (as the verified incumbent was) with rollback
`JEV_VISION_COMPILE=0`. The next direction per the campaign objective
(jev-fp16-compute) is unaffected by this change.

TASK-DONE jev-vision-tower-2-verify

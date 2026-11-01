---
slug: jev-vision-tower-2-enable
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_ms
metric_before: 23864.2
metric_after: 23723.4
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD; mlx-explicit-state-compile-boundaries=HELD; ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-vision-tower-2-enable
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Per-grid memoization of the interpolated position embedding and rotary position embedding (verbatim stock builder outputs, pure functions of grid_thw) inside the already-admitted compiled vision tower removes the per-call host recompute and its .tolist() syncs while keeping patch_embed and the h+pos add eager: bit-exact on both measured grids, and a stable paired +0.56% suite gain over the current accepted tip on the registered 12-block twin bench (p 2.4e-4, 12/12 blocks won, twin noise -0.02%), GATE PASS with control rejected.
direction_evidence: RESULT.md,runs/jev-vision-tower-2-enable/bench/bench.json,runs/jev-vision-tower-2-enable/bitexact-final.json,runs/jev-vision-tower-2-enable/gate-final/gate.json
direction_reopen_trigger:
summary: Confirmation enable task: cherry-picked preserved variant E (now cd8a39e) onto tip e805159, bit-exact on rows 655/1567, registered 12-block twin bench ADMITTED at +0.56% HL suite gain with usable twin, GATE PASS, control rejected.
---

# RESULT — jev-vision-tower-2-enable (ENABLE under amendment ENABLE-BAR-20261101)

Confirmation of the preserved vision pre-block candidate (variant E) against the
current accepted tip under the amended ENABLE bar (registered 2026-11-01:
stable >= 0.2% gain clearing the A/A twin spread, no timing row > 1% slower
Bonferroni over 8 rows, bit-exactness on both measured grids, GATE PASS with
control rejected). The source was not redesigned: the task cherry-picked the
preserved, previously-measured candidate `b49bc9e1` (= `75a5a0c`) onto this
task's base and re-ran the complete registered acceptance set.

## What was done, in order

1. **Cherry-pick / apply.** The base is `e805159` (task start HEAD,
   `.task-base`). `git cherry-pick b49bc9e1` applied the README doc commit as
   `35d194c` only (its parent `cb9e077` is a sibling of the base, so the
   kernels.py hunk did not carry); the kernels.py diff
   `e805159..b49bc9e1` was then applied and committed as `cd8a39e`.
   `enginetailor/models/jev/kernels.py` and `README.md` in the task tree are now
   byte-identical to candidate `b49bc9e1` (verified: `diff` against
   `git show b49bc9e1:...` → identical; full `git diff HEAD b49bc9e1` on the
   allowed paths → empty). Cosmetic note: git printed
   `Unable to create .../.git/packed-refs.lock: Operation not permitted` during
   the commits (sandboxed shared git dir); every commit itself succeeded and
   the branch tips are correct — same known fence behavior as the
   jev-vision-tower-accept session.
2. **Smoke.** `python -m enginetailor.models.jev.smoke` → **JEV CPU SMOKE
   PASS**. The global `python -m enginetailor.smoke` fails on
   `enginetailor.models.qwen35_dlite.engine: No module named 'mlx_lm'` — a
   pre-existing environment-level failure reproduced on the untouched dispatch
   base (documented in runs/jev-vision-tower-accept/RESULT.md); it does not
   touch the Jev path. Model-scoped smoke is the authority for this model.
3. **Bit-exactness check** (`runs/jev-vision-tower-2-enable/bitexact-final.json`,
   script `/tmp/jev-bitexact-enable.py`, run under both Metal locks):
   installed candidate tower vs the stock eager `VisionModel.__call__`
   (the wrapper's saved `_orig_call`, i.e. exactly what `JEV_VISION_COMPILE=0`
   runs), 2 warm + 3 timed calls per grid:
   - row 655 grid (1,54,54, 1,34,56): **bit_exact: true**, eager 1910.22 ms →
     candidate 1846.85 ms (context timing, -3.3%)
   - row 1567 grid (1,10,30, 1,8,44): **bit_exact: true**, eager 235.07 ms →
     candidate 218.66 ms (-7.0%)
   - `all_bit_exact: true`, dtype float32 both grids, candidate_commit cd8a39e.
4. **Registered paired twin bench, verbatim, from scratch, one run, 12 valid
   blocks.**
   `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- python -m enginetailor.models.jev.bench --model $ENGINETAILOR_MODEL_DIR --workload $ENGINETAILOR_JEV_WORKLOAD --out $ENGINETAILOR_JEV_BENCH_OUT --baseline-ref $(cat .task-base) --twin --blocks 12 --max-blocks 16 --calls 3`
   with `ENGINETAILOR_JEV_WORKLOAD=/Users/haiyan/Documents/Infinity/Agent4Kernel/minicpm-ocr-bringup/jev-corpus/workload.json`
   (the frozen JevOCRBench a26c4b32 corpus, schema/revision/token-cap verified
   by the contract reader) and
   `ENGINETAILOR_JEV_BENCH_OUT=runs/jev-vision-tower-2-enable/bench`.
   Ran 01:53Z–04:12Z (~139 min), 13 blocks run, 12 valid (block 12 contaminated
   by the rank_stats host filter; its numbers are excluded everywhere below).
   Report: `runs/jev-vision-tower-2-enable/bench/bench.json`
   (candidate cd8a39e vs baseline e805159; raw per-visit logs in `bench/visits/`).
   **BENCH ADMIT** (`admitted: true` in the report).
5. **Registered gate + control.**
   `python -m enginetailor.models.jev.gate_final` → **GATE PASS**: 72 cases,
   `numerical_passed: true`, `repeatable: true` (two byte-identical candidate
   runs), `mean_candidate_kl = mean_stock_kl = 1.611e-4` (ratio 1.5 ≤ 1.5),
   `worst_candidate_error = worst_stock_error = 0.02489` (ratio 2.0 ≤ 2.0),
   candidate_commit cd8a39e, oracle/stock commit 872f631
   (`runs/jev-vision-tower-2-enable/gate-final/gate.json`).
   `--control` → **CONTROL PASS** (control rejected: 68 stock-supported decision
   changes, mean KL 2.99 vs stock 1.6e-4, worst error 1.0; the sentinel arm
   correctly fails, so the gate is discriminating)
   (`runs/jev-vision-tower-2-enable/gate-control/gate.json`).

## Headline measurement (registered bench, 12 valid blocks)

- Suite (sum of 8 row medians): **23864.2 → 23723.4 ms**; Hodges-Lehmann
  workload gain **+0.564 %** (rank_stats `workload_gain 0.005642`), one-sided
  exact Wilcoxon **p_faster = 2.4e-4** over 12/12 valid ABBA/BAAB blocks.
- **Candidate beats its paired baseline in 12/12 valid blocks**; mean paired
  block delta -67.4 ms = **-0.565 %** (median -0.538 %).
- A/A twin: workload gain **-0.005 %** (mean paired block delta -2.1 ms =
  -0.018 %), `usable: true` — candidate effect ~100x the twin noise, so the
  >= 0.2 % ENABLE threshold clears the twin spread with wide margin.
- Per-row regression guard: **no row slower** — every timing row's median gain
  is positive (smallest +0.036 % on row 1177), `no_cell_regression: true`
  (Bonferroni > 1 % slower guard clean).
- `all_stable: true` (every visit's probabilities byte-identical to the first
  visit of its arm, 12 blocks x 6 visits) and
  `outputs_identical_to_baseline: true` — the candidate's probabilities are the
  same bytes as the tip baseline's, as expected for a bit-exact change.
- `contended: true` is recorded (max 1-min load 8.95 around the fresh-process
  visits — this laptop's owner-side activity during the run); the rank_stats
  contaminated-block filter voided exactly one block (12) and the twin remained
  usable, so admission is unaffected. The load was equally present across both
  arms (palindromic ordering) and the twin shows it averaged out (-0.018 %).

Per-row medians (baseline → candidate, median gain; twin for reference):

| row | shape | baseline ms | candidate ms | gain | twin ms |
|---|---|---|---|---|---|
| 673  | text-en 318 tok    | 545.7 | 540.8 | +0.90 % | 546.1 |
| 1567 | text-zh 266 tok    | 549.0 | 544.9 | +0.76 % | 547.6 |
| 357  | formula-en 531 tok | 1071.6 | 1069.3 | +0.21 % | 1068.2 |
| 323  | formula-zh 272 tok | 560.0 | 558.0 | +0.35 % | 559.1 |
| 1177 | table-en 2288 tok  | 4670.0 | 4668.3 | +0.04 % | 4678.2 |
| 1481 | table-zh 2676 tok  | 6849.0 | 6837.1 | +0.17 % | 6851.7 |
| 655  | table-en 2786 tok  | 4712.3 | 4662.6 | +1.05 % | 4718.9 |
| 1196 | table-en 2733 tok  | 4906.6 | 4842.4 | +1.31 % | 4897.5 |

Paired valid-block suite samples (ms per arm, from `bench/blocks.jsonl`):

| block | order | candidate | baseline | twin |
|---|---|---|---|---|
| 1  | C T B B T C | 23740.1 | 23858.8 | 23837.3 |
| 2  | B C T T C B | 23716.2 | 23920.3 | 23834.5 |
| 3  | B C T T C B | 23728.7 | 23875.5 | 23842.1 |
| 4  | T C B B C T | 23758.8 | 23820.0 | 23871.1 |
| 5  | T C B B C T | 23761.9 | 23876.4 | 23886.3 |
| 6  | C T B B T C | 23726.7 | 23883.6 | 23887.6 |
| 7  | C B T T B C | 23733.1 | 23871.2 | 23861.6 |
| 8  | B C T T C B | 23761.1 | 23872.1 | 23871.2 |
| 9  | B C T T C B | 23707.5 | 23881.0 | 23874.9 |
| 10 | B C T T C B | 23750.0 | 23867.2 | 23855.9 |
| 11 | C B T T B C | 23703.5 | 23883.6 | 23880.3 |
| 13 | B T C C T B | 23746.5 | 23842.2 | 23897.5 |

(Block 12 ran but was voided as contaminated by the rank_stats host filter;
its samples are preserved in `blocks.jsonl` and excluded from all numbers here.)

## Mechanism

The tip already runs the tower body (24 blocks + merger) under `mx.compile`
(admitted +2.12 % in jev-vision-tower-accept). What remained eager and per-call
was the pre-block's host work: `fast_pos_embed_interpolate(grid_thw)` and
`rot_pos_emb(grid_thw)` are pure functions of `grid_thw` but were rebuilt on
every request, each rebuild forcing `.tolist()`-style host syncs and eager
dispatch rounds before the compiled body could start. Variant E computes both
once per distinct grid (verbatim stock builder outputs cached in the
grid-keyed compile table), so repeat requests on a seen grid skip the host
recompute entirely; `patch_embed` and the `h + pos` add stay eager and verbatim
because moving the pos-add inside the compiled closure changes rounding on the
4820-patch grid (falsified earlier, `five-arm.json`). The gain concentrates on
the two largest-image rows (655 +1.05 %, 1196 +1.31 %) whose grids recompute
the most, and is smallest on the small-image rows where the interpolation was
already cheap — consistent with the mechanism, not noise. Row-level wall
attribution context (r2b, OBJECTIVE.md): compiled tower body 32.8 % of row 655,
vision pre-block 1.0 %, so this recovers part of the residual dispatch/host
mass the earlier compile left on the table.

## Skills, recipes and knowledge sources

- Skills re-read this session: `skills/enginetailor-measurement-design/SKILL.md`
  (the paired ABBA/BAAB + twin protocol this bench implements). The
  profiling skill chain (`enginetailor-profiling`, `metal-profile-report`,
  `references/metal.md`) governed the prior sessions that authored and
  attributed the candidate (runs/jev-profile); this session's steps were the
  budget's prescribed acceptance sequence with no new lever selection, so no
  new profile was taken. Recorded as a deliberate skip, not a missing
  capability.
- Metal KernelWiki: not queried — no new symptom to diagnose (the mechanism was
  already attributed; the acceptance re-measured it end-to-end). Deliberate
  skip, same as the acceptance session precedent.
- Recipes (TASK `recipe_ids`, each classified exactly once):
  - `compile-fusion-of-parity-mandated-seams` **HELD** — the compiled unit
    keeps the stock cast order and FP32 norm boundaries; the memoized pre-block
    stores verbatim stock builder outputs, and bit-exactness held on both
    measured grids plus byte-identical bench probabilities.
  - `mlx-explicit-state-compile-boundaries` **HELD** — cu_seqlens stays a
    closure constant, the pos/rpe caches live in the grid-keyed table outside
    the traced graph, rpe remains a traced argument; no cross-grid bleed
    (per-grid keys verified by the two-grid bit-exact check).
  - `ceiling-estimates-expire-when-the-tip-moves` **HELD** — the earlier
    9-of-12-blocks partial estimate (+0.544 %) was not reused as admission
    evidence; this task re-measured the full 12 blocks against the current tip
    and got +0.564 %, confirming rather than inheriting the number.

## Environment notes

- Frozen venv `minicpm-ocr-env` (mlx 0.32.4, mlx-vlm 0.7.11) honored; nothing
  installed or mutated. `ENGINETAILOR_MODEL_DIR`,
  `ENGINETAILOR_JEV_WORKLOAD`, `ENGINETAILOR_JEV_ANCHORS` set per dispatch;
  model-scoped smoke and both Metal locks used for every device stage.
- Worker fence: the packed-refs.lock EPERM noted above is cosmetic; commits,
  the baseline worktree and the home accelerator lock all worked.

## VERDICT

**ENABLE** (amended bar, campaigns/jev-m1pro-20261101e amendment
ENABLE-BAR-20261101 registered 2026-11-01). Stable paired positive gain
**+0.56 %** (p 2.4e-4, 12/12 blocks, twin -0.005 %) clears the >= 0.2 %
threshold with the twin spread far below it; no row slower (all 8 positive);
bit-exact on both measured grids; GATE PASS with control rejected. Below the
>= 5 % major-WIN bar, so `win_bar_met: false`. `default_on: true` — the change
is bit-exact with byte-identical request probabilities, installed on the
default path, rollback is `JEV_VISION_COMPILE=0` (restores the stock eager
tower; verified in the predecessor session) or the revert itself.
`strategic_merge: true`: it is a task-qualified stable gain on the registered
workload, and the memoization seam is durable substrate for later vision-side
levers (batched two-image call, fused patch embed) which can now assume
per-grid constants are free.

Worker-owned source is committed on `task/jev-vision-tower-2-enable`
(`35d194c` README doc, `cd8a39e` kernels.py — tree identical to preserved
candidate `b49bc9e1` on the allowed paths). RESULT.md and `runs/**` remain
untracked per the delivery boundary.

TASK-DONE jev-vision-tower-2-enable

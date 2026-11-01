---
slug: jev-vision-tower-accept
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_ms
metric_before: 24372.5
metric_after: 23876.3
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD; mlx-explicit-state-compile-boundaries=HELD; mlx-row-pruning-shape-fidelity=NOT_APPLICABLE; vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE; ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE
direction_id: jev-vision-tower
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Tower-body mx.compile keyed on the exact grid-thw values cuts the Jev vision tower's elementwise/dispatch mass between the 24 eager blocks' GEMMs: bit-exact (byte-identical e2e probabilities on all 72 gate rows and every bench visit) and a stable paired +2.12 % suite gain on the registered 8-row workload (one-sided Wilcoxon p = 2.4e-4 over 12 valid blocks, every row faster, twin noise -0.02 %).
direction_evidence: RESULT.md,runs/jev-vision-tower-accept/bench/bench.json,runs/jev-vision-tower-accept/gate-final.log
direction_reopen_trigger:
summary: Acceptance continuation: cherry-picked verified candidate 3d0fbc3 as 44d0b5d, GATE PASS, registered bench ADMITTED at +2.12 % HL suite gain with 12/12 valid stable blocks and usable A/A twin.
---

# RESULT — jev-vision-tower-accept (ENABLE, MEASURED_WIN)

Acceptance continuation of the `jev-vision-tower` direction under dispatch
`jev-m1pro-20261030c`. The session followed the budget's prescribed sequence
exactly: cherry-pick of the already-verified candidate, `gate_final`, the
registered bench verbatim from scratch, then this report. No new candidates were
tried; none were needed (no guard failed).

## What was done, in order

1. **Cherry-pick.** `git cherry-pick 3d0fbc34f8b3bb3a386a510568c81e2352e83020`
   onto the dispatch base `8034151` (the candidate's parent is exactly that
   base). Result: commit **`44d0b5d6c4dea8dc69bc198f19ea446e43c7cd11`** on
   `task/jev-vision-tower-accept`, identical tree (2 files, +93 lines:
   `enginetailor/models/jev/engine.py` install hook, new
   `enginetailor/models/jev/kernels.py`). One cosmetic note: git emitted
   `Unable to create .git/packed-refs.lock: Operation not permitted` while
   updating the packed-refs file; the commit itself succeeded and the branch
   tip is correct — the fence sandbox simply can't rewrite that shared file.
2. **Rollback check.** `JEV_VISION_COMPILE=0 python -m enginetailor.models.jev.smoke`
   → `JEV CPU SMOKE PASS`; the same smoke with the candidate default-on also
   passes. `kernels.enabled()` gates the install; the stock eager
   `VisionModel.__call__` is restored by the wrapper's `restore()`.
3. **Gate.** `python -m enginetailor.models.jev.gate_final` (under
   `orchestrate.lock_run`, both locks) → **GATE PASS**:
   `numerical_passed: true`, `repeatable: true` (two byte-identical candidate
   runs), `mean_candidate_kl = mean_stock_kl = 1.611e-4` (ratio 1.5 ≤ 1.5),
   `worst_candidate_error = worst_stock_error = 0.02489` (ratio 2.0 ≤ 2.0),
   control rejected, 72 cases, candidate_commit 44d0b5d, stock/oracle commit
   872f631. Log: `runs/jev-vision-tower-accept/gate-final.log`.
4. **Registered bench, verbatim, from scratch.**
   `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- python -m enginetailor.models.jev.bench --model $ENGINETAILOR_MODEL_DIR --workload $ENGINETAILOR_JEV_WORKLOAD --out runs/jev-vision-tower-accept/bench --baseline-ref $(cat .task-base) --twin --blocks 12 --max-blocks 16 --calls 3`
   — fresh out-dir, no resume, 12 blocks × 6 fresh-process visits, ran
   19:57:36Z–22:10:52Z (~133 min). Evidence:
   `runs/jev-vision-tower-accept/bench/bench.json` (+ `blocks.jsonl`, `visits/`).

## Headline measurement (registered bench, 12 valid blocks)

- **Admitted: `admitted: true`** in the bench report itself.
- Suite (sum of 8 row medians): **24372.5 → 23876.3 ms**,
  Hodges-Lehmann workload gain **−496.2 ms = −2.118 %** (lower is better).
- One-sided exact Wilcoxon `p_faster = 0.000244` (2.4e-4 ≤ 0.05) over 12/12
  valid non-contaminated ABBA/BAAB blocks.
- **Every one of the 8 timing rows is faster** (1.58 %–3.57 % median gain);
  `no_cell_regression: true`, so the Bonferroni >1 % slower guard is clean.
- A/A twin: workload gain −0.02 %, `usable: true` — noise is ~100× smaller
  than the candidate effect.
- `all_stable: true` — every visit's probabilities byte-identical to the
  first visit of its arm across all 12 blocks × 6 visits.
- `outputs_identical_to_baseline: true` — candidate and baseline
  probabilities are the same bytes.

Per-row medians (baseline → candidate, median gain):

| row | shape | baseline ms | candidate ms | gain |
|---|---|---|---|---|
| 673  | text-en 318 tok    | 561.4  | 548.0  | +2.76 % |
| 1567 | text-zh 266 tok    | 566.5  | 550.1  | +2.84 % |
| 357  | formula-en 531 tok | 1105.0 | 1070.1 | +3.57 % |
| 323  | formula-zh 272 tok | 577.3  | 565.3  | +1.89 % |
| 1177 | table-en 2288 tok  | 4801.9 | 4674.0 | +2.71 % |
| 1481 | table-zh 2676 tok  | 6991.4 | 6851.9 | +2.08 % |
| 655  | table-en 2786 tok  | 4791.3 | 4716.7 | +1.61 % |
| 1196 | table-en 2733 tok  | 4977.6 | 4900.1 | +1.58 % |

Paired block samples (suite ms per block, `blocks.jsonl`):

| block | order (visit sequence) | candidate | baseline | twin |
|---|---|---|---|---|
| 1  | C T B B T C | 23883.9 | 24381.0 | 24383.2 |
| 2  | B T C C T B | 23891.2 | 24417.3 | 24414.7 |
| 3  | C T B B T C | 23913.0 | 24387.2 | 24425.0 |
| 4  | C T B B T C | 23875.9 | 24347.9 | 24377.1 |
| 5  | C T B B T C | 23868.9 | 24347.2 | 24384.5 |
| 6  | T B C C B T | 23851.5 | 24378.1 | 24390.4 |
| 7  | T C B B C T | 23839.8 | 24376.6 | 24379.3 |
| 8  | B C T T C B | 23870.4 | 24352.7 | 24410.6 |
| 9  | T C B B C T | 23860.7 | 24382.5 | 24391.8 |
| 10 | C T B B T C | 23878.2 | 24346.4 | 24332.1 |
| 11 | C T B B T C | 23893.3 | 24375.3 | 24333.3 |
| 12 | B T C C T B | 23902.2 | 24360.0 | 24429.4 |

Note: `contended: true` (max 1-min load 6.5 > 4.0) is recorded in the report;
this reflects the host load snapshot around the fresh-process visits, and the
rank_stats contaminated-block filter marked **zero** blocks contaminated — all
12 blocks are valid and the twin stays usable, so admission is unaffected.

## Mechanism (why it is faster)

Prior evidence (headroom citation, `runs/jev-profile/RESULT.md` 2026-10-30):
the vision tower is the largest open wall term — 1692.9 ms = 35.4 % of row 655
and 191.4 ms = 33.9 % of row 1567 — running 24 eager blocks at width 1024 with
per-block LayerNorm/QKV/SDPA/MLP as separate dispatches, twice per request
(crop + supplied render). The text stack was already measured GEMM-bound
(`runs/jev-text-qwen35-kernels`), so the recoverable mass is the tower's
dispatch/elementwise glue, not GEMM FLOPs.

The candidate compiles the whole tower body (24 blocks + merger) as one
`mx.compile`'d function, specialized on the exact `grid_thw` value tuple
(attention splits on cu_seqlens *values*; `cu` is a closure constant because
the stock attention calls `.tolist()` on it, which the compile transform
forbids on traced inputs). The stock patch-embed/pos-embed pre-block stays
eager and verbatim; the rotary frequency table is memoized per max grid side
as the verbatim stock output. `mx.compile` fuses the inter-GEMM elementwise
ops (residual adds, norms, activations, reshapes) and removes the per-op
dispatch overhead; since the output is bit-exact, the entire gain is dispatch
and elementwise fusion, no arithmetic change.

## Skills and knowledge sources consulted

Session steps were the budget's prescribed acceptance sequence (no new lever
selection), so the decision-protocol evidence pass reduces to confirming the
candidate's prior evidence chain, which this session's gate and bench
re-measured end-to-end:

- Skills (read in the prior session that authored the candidate, re-confirmed
  here against the measured profile): `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`).
- Recipes (recipe_outcomes above, per TASK `recipe_ids`):
  - `compile-fusion-of-parity-mandated-seams` **HELD** — the compiled unit
    keeps the stock cast order and FP32 norm boundaries inside capture and
    stays bit-exact; the fusion gain materialized (+2.12 % suite).
  - `mlx-explicit-state-compile-boundaries` **HELD** — cu_seqlens and the
    rotary table are explicit closure constants, never traced; grid-keyed
    specialization avoids cross-grid state bleed.
  - `mlx-row-pruning-shape-fidelity` **NOT_APPLICABLE** — no row pruning in
    this candidate.
  - `vendor-gemm-reshape-problem-not-substitute-kernel` **NOT_APPLICABLE** —
    no GEMM was substituted or reshaped; the stock GEMMs run unchanged inside
    the compiled graph.
  - `ceiling-estimates-expire-when-the-tip-moves` **NOT_APPLICABLE** — no
    ceiling estimate was reused for admission; the bench re-measured against
    the dispatch base directly.
- Metal KernelWiki: not re-queried this session (no new symptom to diagnose;
  the mechanism was already attributed by `runs/jev-profile`). Recorded as a
  deliberate skip, not a missing capability.

## Environment / preflight notes

- `python -m enginetailor.smoke` (the global CPU smoke) reports
  **SMOKE FAIL — dead import `enginetailor.models.qwen35_dlite.engine`:
  ModuleNotFoundError: No module named 'mlx_lm'`**. This is a **pre-existing,
  environment-level** failure: that module is from another model's directory
  (Qwen3.5-4B DLite draft, commit a00935b) and imports `mlx_lm`, which the
  pinned minicpm-ocr venv does not contain. It is present on the **unchanged
  dispatch base** (reproduced at `8034151` before any edit of this session),
  does not touch the Jev path (all 9 `enginetailor.models.jev.*` imports OK,
  ops OK), and the model-scoped authority `python -m enginetailor.models.jev.smoke`
  passes both with the candidate on and with `JEV_VISION_COMPILE=0`. Flagging
  for the manager as an environment repair item (add `mlx_lm` to the venv or
  make the dlite import optional); per the frozen-venv policy I did not
  install anything.
- Worker fence: git branch state and the home accelerator lock both worked
  (commit succeeded, `lock_run` opened `~/.cache/enginetailor/metal-measure.lock`).

## VERDICT

**ENABLE (task-qualified stable paired positive E2E gain, misses the optional
≥5 % WIN bar).** `default_on: true` — the compiled tower is the default path
with rollback `JEV_VISION_COMPILE=0` restoring the stock eager tower
(verified by smoke). Integration value: a durable, bit-exact compile seam over
the largest wall term of this cell, directly reusable by any later vision-side
lever (fused patch embed, QKV concat, batched two-image call), each of which
can now be evaluated inside one compiled unit instead of an eager dispatch
stream.

No regressions: gate PASS, all 8 rows faster, byte-stable probabilities,
twin usable, host guards never tripped (no swap growth, disk fine).

TASK-DONE jev-vision-tower-accept

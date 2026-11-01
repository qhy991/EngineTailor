---
slug: jev-vision-preblock-fuse
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_ms
metric_before: 20243.6
metric_after: 20073.7
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD;mlx-explicit-state-compile-boundaries=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-vision-preblock-fuse
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: the contracted pre-block-into-compile fusion is a measured wash (the eager pre-block's wall is real conv3d device time, not dispatch), but evaluating that same conv3d as its K-reassociated dense GEMM (weight transposed to (O,C,D,H,W) before flattening) is a stable +0.89% paired suite gain with gate margins better than the tip incumbent
direction_evidence: RESULT.md,runs/jev-vision-preblock-fuse/bench/bench.json
direction_reopen_trigger:
summary: GEMM-form patch-embed pre-block admitted WIN at +0.89% suite (12-block twin, p=2.4e-4, all 8 rows faster) with gate_final PASS (mean KL 1.19e-5) and control rejected
numerics_changing: true
rollback: JEV_VISION_PREBLOCK_GEMM=0
candidate_commit: 4f3d00e
---

# RESULT — jev-vision-preblock-fuse

## What was tried, in order

1. **Path A (bit-exact compile fusion)**: the pre-block (`patch_embed` +
   `h + pos` add + rpe reshape) entered the per-grid compiled closure with
   pos/rpe and the flattened patch-embed weight as closure constants and the
   raw pixel tensor as the traced input. **Bit-exact** on both measured grids
   (rows 655, 1567) — the 1031d falsifier (pos-add fused into the residual
   chain) did not reproduce when the add is the first traced op. But it is a
   **wash**: fused tower 1795.6/213.0 ms vs installed 1777.6/212.2 ms
   (`probe-stage1.json`, `probe-stage1-r2.json`). The section decomposition
   (`probe-sections.json`) shows the eager pre-block's ~33 ms wall on row 655
   is ~28 ms of real conv3d device time; the compiled boundary saves only
   ~0.4 ms host. The r2b/r3 pricing (30–50% of vt_pre as recoverable
   dispatch) is falsified on this tip.
2. **Frontier probe** (precomputed cos/sin rotary tables in the closure,
   `probe-frontier.json`): bit-exact, also a wash (1361.3 vs 1358.4 ms).
3. **The real lever — conv3d as dense GEMM**: conv kernel == stride
   (2,16,16), so one output patch reads each input pixel row exactly once:
   `patch_embed(x) == x @ W_flat.T + bias` with the conv weight transposed
   to (O,C,D,H,W) before flattening. First attempt (commit 072910b) paired
   the pixel rows' (C,D,H,W) memory order with the conv weight's (D,H,W,C)
   flat K order — a permutation, not a re-association — and gate_final
   FAILED catastrophically (44 decision changes, worst error 0.971, mean KL
   1.09). Diagnosed by FP32-reference comparison (the conv3d matched the
   reference 7x better than the "GEMM" did, proving the GEMM computed
   different math). Fixed in e377978; receipts for the falsifier are
   preserved in `runs/jev-vision-preblock-fuse/gate-final/`.

## Corrected candidate: numerics (Path B, gate-decided)

- Pre-block output: max |conv3d − gemm| **0.0039** at |h|~60, 99.977% of
  elements bit-equal; both paths agree with the FP32 reference to the same
  rms (1.62e-4) — the delta is pure K-reduction re-association rounding.
- Tower output max-abs delta: 0.11 (grid 655), 0.018 (grid 1567).
- **gate_final on e377978 (72 frozen rows, candidate collected twice,
  byte-identical): PASS** — mean KL 1.186e-5 vs stock 1.611e-4 (tip
  incumbent receipt: 1.35e-5), worst |dp| 0.01044 (tip: 0.01035), zero
  decision changes. Receipts:
  `runs/jev-vision-preblock-fuse/gate-final-fixed/gate-final.json/gate.json`.
- **Control (--control, class order swapped): REJECTED** as required — 72
  decision changes, worst error 0.9999, mean KL 2.996. Receipt:
  `runs/jev-vision-preblock-fuse/gate-final-fixed/control.json/gate.json`.
- Admitted under the owner 2026-10-27 gate-decided numerics rule: gate
  margins are *better* than the tip incumbent's on mean KL. **Flagged
  numerics-changing**; rollback `JEV_VISION_PREBLOCK_GEMM=0` restores the
  verbatim conv3d (README boundary record added).

## Paired twin bench (registered command, all 12 blocks, one run)

`runs/jev-vision-preblock-fuse/bench/bench.json` — **BENCH ADMIT**:

- rank_stats verdict: candidate workload gain **+0.892%**, p_faster
  **0.000244**; twin (A/A) gain −0.030%, p 0.715, usable; 12/12 valid
  blocks, all arms output-stable, host contended but uncontaminated.
- Median per-row (24 visits/arm):

  | row | baseline (f87fc87) | candidate | delta |
  |---|---|---|---|
  | 1481 | 5822.8 | 5773.9 | −0.84% |
  | 1196 | 4128.0 | 4092.9 | −0.85% |
  | 655 | 3978.4 | 3950.2 | −0.71% |
  | 1177 | 3976.9 | 3940.8 | −0.91% |
  | 357 | 920.9 | 913.1 | −0.84% |
  | 323 | 481.1 | 474.9 | −1.29% |
  | 1567 | 468.2 | 467.9 | −0.06% |
  | 673 | 467.3 | 460.0 | −1.56% |

  All 8 timing rows faster — the >1% regression guardrail (Bonferroni over
  8 rows) passes with worst delta **−0.06%** (no regression at all).
- Suite medians: 20243.6 → 20073.7 ms (**+0.84%** by per-row-median
  composition; +0.892% by the registered rank_stats verdict). Clears the
  ≥0.5% WIN bar.

Why the mechanism is real: the conv3d kernel runs ~7× off the measured
~3.5 TFLOP/s FP16 GEMM roofline at Jev patch shapes (K = 2·16·16·3 = 1536,
M = patch count). The GEMM form cuts the pre-block 33.3→5.0 ms (grid 655)
and 5.8→0.9 ms (grid 1567) — matching the measured suite gain (the 8-row
suite is dominated by the four ~4 s rows whose grids differ).

## Recipe outcomes

- `compile-fusion-of-parity-mandated-seams` — **DID_NOT_HOLD**: the
  compile-fusion mechanism itself is bit-exact here, but the priced gain
  (eval boundary + dispatch rounds, 30–50% of vt_pre) measured as ~0.4 ms —
  the eager wall was device compute, not host dispatch. Recipe's promise of
  a stable suite gain from fusing this seam did not hold on the FP16 tip.
- `mlx-explicit-state-compile-boundaries` — **HELD**: the closure-constant
  pattern (pos/rpe/weights captured per grid, cu_seqlens a traced-adjacent
  constant) again preserved seam parity — bit-exact tower outputs, and it
  is the same pattern that carries the adopted GEMM weight constant.
- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: r2b's ceiling
  for this seam (priced on the pre-FP16 tip) expired on the FP16 tip; the
  profitable lever at the same seam was invisible to the old attribution
  (conv3d kernel efficiency, not dispatch).

## Skills and knowledge used

`enginetailor-engine-design`, `enginetailor-measurement-design` skills;
Metal KernelWiki (`$ENGINETAILOR_METAL_KERNELWIKI`, GEMM roofline rows);
prior receipts `runs/jev-profile-r3`, `runs/jev-profile-r2b`,
`runs/jev-vision-tower-2-verify`, `runs/jev-vision-tower-2-enable`,
`runs/jev-fp16-compute`.

## Source

- `enginetailor/models/jev/kernels.py` — `JEV_VISION_PREBLOCK_GEMM`
  (default on) with the corrected weight permutation; VERDICT docstring
  carries the full measurement record.
- `enginetailor/models/jev/README.md` — boundary record for the GEMM
  pre-block (permutation rationale, numerics class, rollback).
- Candidate commits: 072910b (GEMM variant, wrong permutation — falsifier),
  e377978 (corrected permutation — gate PASS), 4f3d00e (VERDICT finalization,
  benched source).
- The bit-exact fused-closure variant is **not** retained as a runtime
  path: it measured as a wash and adds a second owner of the pre-block
  semantics. Its evidence (`probe_stage1*.py`, `probe-stage1*.json`) is
  preserved under runs/.

## Deviations from the contract

- Stage 1 conclusion inverted the premise: the contracted fusion mechanism
  was implemented and is bit-exact, but its priced gain is a wash; the
  admissible win at the same seam is the GEMM re-association (Path B,
  gate-decided), which the contract explicitly allows. No budget-stage
  overrun: stage 1 ~40 min, bench 114 min, gate+control 6 min.

TASK-DONE jev-vision-preblock-fuse

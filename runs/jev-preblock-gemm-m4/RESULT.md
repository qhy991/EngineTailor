---
slug: jev-preblock-gemm-m4
verdict: keep-correctness-no-speedup
gate: PASS
metric:
  suite_ms:
    baseline: 18559.131
    candidate: 18507.903
receipts:
  bench: runs/jev-preblock-gemm-m4/bench/bench.json
  probe: runs/jev-preblock-gemm-m4/probe-numerics.json
  gate_final: runs/jev-preblock-gemm-m4/gate-final/gate.json
  gate_control: runs/jev-preblock-gemm-m4/gate-control/gate.json
---

# jev-preblock-gemm-m4 — vision pre-block conv3d → preblocked GEMM

## Change

Replace the vision pre-block `conv3d` patch-embed with an equivalent
preblocked GEMM (weight reshaped `[1024, 2, 16, 16, 3]` → `[1024, 1536]`)
behind the env flag `JEV_VISION_PREBLOCK_GEMM`. Default on; setting
`JEV_VISION_PREBLOCK_GEMM=0` rolls back to the stock conv3d path.

## Probe numerics (probe-numerics.json)

Patch-embed output is bit-close to stock; vision-tower output drift is small
and within the envelope the gate accepts.

| row | N | pe max\|Δ\| | pe mean\|Δ\| | tower max\|Δ\| | tower mean\|Δ\| |
|-----|----|------------|-------------|----------------|------------------|
| 673 | 624  | 7.629e-06 | 6.543e-08 | 0.01056 | 8.056e-05 |
| 655 | 4820 | 1.287e-05 | 1.469e-07 | 0.09179 | 1.996e-04 |

## Gate

- Final (`gate-final/gate.json`): **PASS** — 72 cases, no failures;
  worst candidate probability error 0.01086 vs worst stock 0.05732;
  mean KL candidate 1.495e-05 vs stock 3.100e-04.
- Control (`gate-control/gate.json`): FAIL as designed — 72/72 decision
  flips, mean KL 2.998, confirming the gate can see a broken vision path.

## Bench summary (bench/bench.json)

- valid_blocks 3/3 required, all_stable true, not contended
  (max load1 3.156), twin usable (twin workload_gain −0.00111).
- Candidate: workload_gain **+0.00312** (0.31%), p_faster 0.375,
  p_slower 0.75, no_cell_regression true, **admitted: false**.
- Suite sums per call (ms): baseline mean 18559.131, candidate mean
  18507.903, twin mean 18575.739.

Per-row deltas (candidate cells, ms):

| row | baseline | candidate | median_gain | p_faster | p_slower |
|-----|----------|-----------|-------------|----------|----------|
| 673  | 449.430 | 444.763 | 0.00489 | 0.375 | 0.75  |
| 1567 | 447.810 | 447.566 | 0.00823 | 0.625 | 0.625 |
| 357  | 904.320 | 910.899 | 0.00507 | 0.625 | 0.625 |
| 323  | 452.373 | 448.068 | 0.00416 | 0.125 | 1.0   |
| 1177 | 3715.138 | 3676.432 | 0.01199 | 0.125 | 1.0  |
| 1481 | 5423.323 | 5429.756 | 0.00574 | 0.625 | 0.625 |
| 655  | 3452.882 | 3448.059 | 0.00401 | 0.375 | 0.75  |
| 1196 | 3680.086 | 3670.152 | 0.00188 | 0.125 | 1.0   |

## Verdict

The change is numerically equivalent (gate PASS, patch-embed deltas at
fp32 rounding scale) but the measured speedup (+0.31% workload gain,
p_faster 0.375) is inside noise — the harness does not admit it
(`admitted: false`). Keep the code behind the flag as a structural
simplification if desired, but record no perf win.

## Deliberately not done

- No ANE/CoreML compile of the preblocked GEMM; this is the CPU/GPU path
  only.
- No fusion of the patch-embed GEMM with downstream vision-tower ops.
- No re-benchmark with more blocks to chase the sub-0.5% signal; the
  3-block protocol result stands.
- No change to the stock conv3d path: rollback is
  `JEV_VISION_PREBLOCK_GEMM=0`, and the reference oracle was not touched.

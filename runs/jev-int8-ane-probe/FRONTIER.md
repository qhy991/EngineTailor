# Frontier — jev-int8-ane-probe (evidenced closure statement)

Scope: measurement-only (`enginetailor/` untouched). Every number below cites a
receipt in `runs/jev-int8-ane-probe/`; every "closed" names the falsifier that
would reopen it. 38 steps, 8 self-corrections. Main is now `57dd5b70` with
int8 default ON (rollback `JEV_ANE_MLP_INT8=0`), gate PASS (72, KL 1.5148e-5).

## The win (merged)

int8 ANE MLP, per-channel linear-symmetric weight quant, no host prescale.
Per-predict at the deployed PAD=1408 tile: **12.0 ms int8 vs 17.5 ms fp16 =
1.45x** (Steps 4/27/36). Decomposed: a precision-independent, column-scaling
IO floor 0.26→2.32 ms (N=64→1408) + compute where int8 is **1.58x** (ANE
integer pipeline) — the headline is the compute win diluted by the shared
floor (Step 30). Request level: 24-layer lane **296 vs 430 ms = 1.454x, 134 ms
saved/pass** (Step 34); cold-load 24 programs **9.57 vs 14.51 s** + ~0.86 GB
footprint (Steps 15/33). Semantics: per-layer error bound generalizes, gate
PASS (Steps 3/7/10 + Lead's post-merge gate).

## Directions CLOSED (each with its falsifier)

| direction | verdict | receipt | falsifier that reopens |
|---|---|---|---|
| Tile shape K∈{2,3,4,6} × {one-family, per-chunk-rightsized} × {int8,fp16} | deployed K=2/PAD=1408/one-family is the GLOBAL optimum | step25/28/31 | a workload whose rows sit far below the 1144–1393 tlens, making per-call floor stacking lose to a smaller tile |
| K>2 (split further) | loses on every real row (per-call floor paid K×) | step25 | a measured per-call floor ≪ 0.89 ms |
| Right-sizing the K=2 tile | small (~0–2 ms/predict, ~16 ms/req avg) — real wavefront rows are near the 1408 ceiling | step24 | rows with tlens ≪ 1144 |
| Bucket-tuned tile sizes | no stable under-load structure; noise | step23 | a repeatable bucket minimum with IQR ≪ neighbour gap |
| GPU-overlap hiding the right-size win | win GROWS under overlap, but every tile slows under DRAM contention | step20/21/22 | a tile size immune to bandwidth load (none found, N=64 degrades 1.72x) |
| Residency per-predict edge | NULL once resident (Step 32); no pressure amplifier at load (Step 33) | step32/33 | a pressure regime where int8's half-size measurably speeds a resident predict |
| Under-load mechanism | DRAM-bandwidth contention, precision-independent (1.157x both) | step21/22/37 | a precision or shape whose degradation is compute-bound |
| Per-layer generality | all 24 layers in a 1.422–1.458 band, no outlier | step36 | a layer outside the band |
| Composition linearity | cross-program +2%, same-program ±0.6% — all ×24/×2 arithmetic valid | step34/35 | a non-additive chain |

## What is NOT yet measured (open, not closed)

1. **Host feed-repack elimination — ~24 ms/request (~8% of the int8 lane), the
   largest remaining single overhead** (Step 38). The output copy is already
   free (ANE async); only the per-chunk `build_feed` numpy repack (0.516
   ms/predict) is real. Recovering it needs an enginetailor-side change
   (device-resident feed slicing, or fold the repack into the program).
   **Falsifier-first ceiling is priced; the fix is a cell/merge decision — the
   user's call, out of this branch's scope.**
2. **The remaining ~70% of the wall-clock the probe does not instrument** —
   attention, the vision tower, the GPU mixer, and host orchestration outside
   the MLP predict lane. int8/Step 38 only touch the MLP lane. No falsifier
   measured; simply out of scope.
3. **Decode-phase / small-T behaviour** — all timing is prefill-shaped
   (column-scaling down to N=64 measured, but not the decode loop itself).

## Register note (Lead's flag)

M1 Pro's registered target now also defaults to int8. The probe's numbers are
Apple **M4**-specific (ANE integer-pipeline advantage, floor curve, load
times). M1 Pro needs its own gate or `JEV_ANE_MLP_INT8=0` pin — the int8 win
is NOT portable by assertion.

## Bottom line

The int8 win is merged, gate-verified, and fully decomposed. Every
measurement-only direction is closed with a named falsifier. Two real levers
remain, both outside this branch: the priced ~24 ms/req feed-repack (needs an
enginetailor change) and the un-instrumented non-MLP wall-clock. Nothing left
to measure here.

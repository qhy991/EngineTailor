---
slug: minicpm5-285-sdown-refit
candidate_commit: 6ab1a27028ab1678818807a5e407f39a4bcc0867
verdict: STOP_RESIDENCY_INFEASIBLE
gate: NOT_RUN
control: NOT_RUN
semantic: NOT_RUN
timing: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: census_rel_rmse_vs_bf16_gpu_mlp
metric_before: 0.935818
metric_after: 0.001005
metric_direction: lower
metric_level: L0
cell: minicpm5-m4-agent-v1
precision: fp16
direction_id: minicpm5-285-sdown-refit-unlock-k37
direction_outcome: PARTIAL
direction_reason_code: NUMERICS_FIXED_MEMORY_BOUND
direction_reason: The per-layer s_down refit is confirmed on device for all five
  over-budget layers; every one passes the production census at its fitted scale,
  and four of the five fail it at the shipped fixed scale. K=37 remains
  infeasible, and the refit cannot change that: K=37 already means all 37 clean
  layers, the refit alters program size by +15 B each (2e-7, against BYTE_TOL
  0.02), and it leaves the number of resident programs at a given K unchanged.
  Numerics are fixable; the bottleneck is memory.
direction_evidence: RESULT.md
direction_reopen_trigger: A reduction in resident bytes per program or in the
  prefill working set. Not reachable by refitting scales. Separately, the refit
  raises the eligible pool from 37 to 42 layers, which changes which layers an
  achievable K may select; that is untested.
summary: s_down refits as predicted and the five over-budget layers become
  census-clean, but K=37 is bounded by unified-memory residency, which the refit
  does not touch. Recorded with the gate gap it exposed: the census admits L01 at
  the shipped scale despite an 18x clean-band error.
---

# #285 — s_down refits, the five layers come clean, and K=37 is still memory-bound

The ticket asked for four steps in order: refit `s_down` for L1 and run the G1
census, repeat per layer for L1/7/8/40/41, then assess whether 37 fp16 programs
can be resident, and only run gate/control/semantic if they can. Steps 1 and 2
pass. Step 3 does not, so step 4 was not run.

**数值可修，瓶颈在内存。**

## 1. The fit, reproduced without the device

`s_down = max(0, min(8, floor(log2(16384 / act_true))))` where
`act_true = max |SiLU(gate_proj(z)) * up_proj(z)|` in FP32 over the calibration
capture. The shipped ANE cache already holds `calibration-activations.npz`, so
the fit needs no device time at all: it is numpy over cached activations and the
checkpoint's BF16 weights.

Run over all 42 layers and cross-checked against probe-8's device-measured
`act256_absmax`, the two agree to **1.07e-07 worst case across 42 layers**. The
fitted scales reproduce probe-8's five exactly.

| Layer | act_true | act256 | fitted s_down | probe-8 |
|---:|---:|---:|---:|---:|
| L01 | 237.672 | 60,844.05 | **6** | 6 |
| L07 | 4212.516 | 1,078,404.18 | **1** | 1 |
| L08 | 134.496 | 34,430.87 | **6** | 6 |
| L40 | 840.175 | 215,084.85 | **4** | 4 |
| L41 | 517.577 | 132,499.71 | **4** | 4 |

The fit is identical whether computed from FP32-widened BF16 weights or from the
FP16 weights the program compiles with. No layer disagrees across that choice.

## 2. The G1 census, on device, at the criterion that actually gates

`Wavefront._census` is what decides whether a layer may run on the ANE. It
compares the program against the **bf16 GPU MLP** on the real calibration
activations, checks `isfinite` first, then requires Pearson `corr >= 0.99`. That
is a different and less demanding reference than probe-8's FP64 oracle, so this
is a fresh measurement rather than a restatement of probe-8.

Both arms were compiled and run for every layer: `f16at8` at the shipped fixed
scale, `f16rs` at the fitted scale. Every program passed the byte guard
(75,517,159 B at s=8 and 75,517,174 B refitted, against `EXPECT_FP16_BYTES`
75,517,159 and `BYTE_TOL` 0.02). Every output was finite, with zero NaN and zero
Inf in all eighteen runs.

| Layer | s_down | corr | rel-RMSE | census | fitted s_down | corr | rel-RMSE | census |
|---:|---:|---:|---:|:--|---:|---:|---:|:--|
| L01 | 8 | 0.999408 | 0.073513 | **PASS** | 6 | 0.999999 | 0.001950 | PASS |
| L07 | 8 | 0.643522 | 0.935818 | FAIL | 1 | 1.000000 | 0.001005 | PASS |
| L08 | 8 | 0.978510 | 0.317010 | FAIL | 6 | 0.999992 | 0.004789 | PASS |
| L40 | 8 | 0.783821 | 0.631495 | FAIL | 4 | 0.999992 | 0.003993 | PASS |
| L41 | 8 | 0.965274 | 0.264522 | FAIL | 4 | 0.999995 | 0.003146 | PASS |

Clean-layer controls at the same criterion, which set the band the refits should
land in:

| Layer | act256 | s_down 8 rel-RMSE | fitted | fitted rel-RMSE |
|---:|---:|---:|---:|---:|
| L00 | 923.17 | 0.003229 | 8 | 0.003229 |
| L02 | 3,376.07 | 0.003900 | 8 | 0.003900 |
| L09 | 16,945.49 | 0.004102 | 7 | 0.004102 |
| L22 | 20,348.97 | 0.004172 | 7 | 0.004172 |

The clean band is **0.003229 to 0.004172**. Four of the five refits land inside
or below it. **L08 lands at 0.004789, 1.15x the band top** — a pass on the
criterion (corr 0.999992, far above 0.99) but not identical to a clean layer, and
recorded as such rather than rounded into the band.

L00 and L02 fit to 8, so their two arms are the same program compiled twice;
they return identical numbers, which is the determinism check.

## 3. Two findings that outlive the stop

**The census would admit L01 at the shipped scale.** L01 at `s_down = 8` reads
corr 0.999408, comfortably past the 0.99 threshold, while its rel-RMSE is
0.073513 — **18x the top of the clean band**. Four of the five over-budget layers
are caught by the census; L01 is not. `OVER_BUDGET = (1, 7, 8, 40, 41)` is
therefore load-bearing in its own right: it is not a cached restatement of what
the census would conclude, and removing the static list in favour of trusting the
census would admit L01 with a 7% relative error. This is a gap in the gate, found
by running it, and it is independent of anything to do with K=37.

**The 16384 ceiling is conservative by one binary decade.** probe-8's own
docstring places the breaking threshold between L09 (16,945, fine) and L08
(34,431, broken), around 2**15. Ordering all 42 layers by `act256_absmax` against
probe-8's measured error separates them perfectly at 2**15 = 32,768, with the
five broken layers exactly the top five. The fit rule's 2**14 ceiling sits a
factor of two below that, which is why applying it universally also moves L09 and
L22 off 8. Measured here, that move costs nothing and gains nothing: both layers
return **identical census numbers at s_down 8 and 7** (0.004102 and 0.004172). So
a universal refit is safe for them, and so is leaving them alone. No criterion was
relaxed to reach that; the 16384 rule was applied as written and the device was
asked what it did.

## 4. Residency: K=37 still does not fit, and the refit cannot change that

**K=37 is not a new frontier; it is today's ceiling.** `clean_layers()` is 42
minus the five over-budget layers, which is 37, so `ane_layers_for_k(37)` selects
all 37 clean layers either way. The refit raises the eligible *pool* from 37 to
42. It does not raise the number of programs resident at a given K.

The three quantities residency depends on:

| | today | after the refit |
|---|---:|---:|
| programs resident at K=37 | 37 | 37 |
| bytes per program | 75,517,159 | 75,517,174 |
| total at K=37 | 2.602 GiB | 2.602 GiB + 555 B |

The refit moves **555 bytes**. The gap it would have to close is 0.211 GiB — the
three programs between K=34, the largest budget measured to fit, and K=37. That
is a ratio of 2.4e-06.

The measured verdict stands unchanged from
`runs/minicpm5-wf-aney-kbudget-20261110`: K=34 fits with guard growth 0 across 30
samples; K=37 voids on 9012 swapout pages, and the lighter noise harness still
pages +2924 pages during **program load alone**.

The arithmetic explains why this is a knife edge rather than a comfortable
verdict. Three more programs need 0.211 GiB; K=34's worst-case margin over its 30
guard samples was 0.266 GiB. On paper K=37 clears by **56 MiB** — and the lighter
noise harness already paged **46 MiB** during program load alone at K=37, which
is most of that margin consumed before any prefill working set exists. The static
arithmetic says "just fits" and the measurement says it does not; the measurement
is the one with a guard on it. A budget whose feasibility turns on 56 MiB depends
on what else the host is doing, which is why it voids.

**probe-8 loading 42 programs is not a counterexample.** Its fit-sweep reports
`programs_loaded: 42` with swapouts flat, which reads like 42 programs fitting.
The page record says otherwise: `stored_compressed` went 0.684 -> 6.106 GiB,
+5.422 GiB, while free memory never rose above 0.116 GiB. Nothing reached disk
because the memory compressor absorbed it. That is the machine at the wall, not
headroom. The two measurements do not conflict once the compressor is read.

## 5. What is not claimed

- **No speed claim.** No bench, gate, control or semantic run was made. Step 4 is
  conditional on residency and residency failed.
- **No claim that the refit is ready to ship.** The engine was not modified. The
  refitted programs were built through probe-8's parameterized builder into a
  devlocal cache; `enginetailor/models/minicpm/wavefront.py` is untouched and the
  shipped ANE cache was never written.
- **No claim about +2~4% prefill.** That was the ticket's expectation for
  unlocking K=37. K=37 is not unlocked, so the figure is untested here.
- **No claim that L09 and L22 should move.** They are measured identical either
  way; this records the fact, not a recommendation.
- **No claim to have explained the saturation mechanism.** An offline FP16
  simulation of the program was built to predict the damage and **failed its own
  validation**: it put L08 at 0.0004 where the device measures 0.317, and
  overflowed to inf where the device stays finite. It was discarded rather than
  reported. The device census is the evidence; the simulator is not.

## 6. Reopen conditions

K=37 becomes worth revisiting only if resident bytes per program fall or the
prefill working set shrinks. Refitting scales reaches neither.

The one direction this work genuinely opens, and which is **untested**: with the
pool at 42 instead of 37, an achievable K (<= 34) can select a different set of
layers, including a contiguous prefix containing L1, L7 and L8 rather than one
with holes in it. Whether layer selection at fixed K changes prefill time is a
hypothesis, not a result, and it needs its own measurement.

## 7. Reproduction

The fit and the residency arithmetic need no device. The census needs the Metal
lease and runs in about 30 seconds for nine layers in both arms.

```
devlocal/minicpm5-285-sdown-refit/scripts/fit_sdown.py        # all 42 layers, CPU
devlocal/minicpm5-285-sdown-refit/scripts/crosscheck_probe8.py # vs probe-8, CPU
devlocal/minicpm5-285-sdown-refit/scripts/residency_arithmetic.py
devlocal/minicpm5-285-sdown-refit/scripts/residency_contradiction.py
devlocal/minicpm5-285-sdown-refit/scripts/run-census.sh 1,7,8,40,41,0,2,9,22 <out>
```

Evidence stays in `devlocal/minicpm5-285-sdown-refit/` per AGENTS.md and is not
tracked.

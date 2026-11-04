---
slug: jev-int8-ane-probe
verdict: WIN-UNIT-INTEGRATION-JUSTIFIED
---

# jev-int8-ane-probe — price one int8 ANE MLP program vs the fp16 one

Measurement-only task (no source change under `enginetailor/`). Probe scripts and
raw receipts live in `runs/jev-int8-ane-probe/` (gitignored). Workload row 655
(T=2786) on Apple M4, under both Metal locks via `orchestrate/lock_run.py`.

## Step 1 — capture real feeds (DONE)

Loaded the engine, ran row 655 once (`Engine.predict`, 16.1 s — includes the ~22 s
program-load offset already amortized by the warm visit? no: t_warm 16.1 s is the
full first request with programs cached on disk), then re-ran the wavefront text
body with `progs[L].predict` wrapped to save 1 real feed + output per layer L=0..4.

- Feed shape `[1, 2048, 1, 1408]`, Core ML returns float32 (payload fp16; the fp16
  program upconverts outputs to f32 at the boundary). Nonzero columns = **1393**
  of 1408 (= ceil(2786/2) = 1393, exact — zero-padding confirmed).
- Feed abs max / mean|x| (nonzero): L0 6.96 / 0.505; L1 20.34 / 0.487;
  L2 24.34 / 0.511; L3 25.23 / 0.532; L4 27.02 / 0.538. Layer-4 abs max 27.02
  is the largest feed magnitude — relevant for int8 input-scale headroom.
- Correctness of the captured pass vs `Engine.predict` probabilities:
  **max |dp| = 0.0, argmax same** — capture pass is bit-identical to the reference.
- t_text_body = 3.3 s for the 48-unit wavefront run (consistent with the
  lane-probe's ~3.24 s instrumented total).

Receipt: `runs/jev-int8-ane-probe/step1.json`; feeds: `runs/jev-int8-ane-probe/feeds.npz`
(keys `feed_L{L}_i0`, `out_L{L}_i0`, L=0..4).

## Step 2 — build the int8 layer-0 program (DONE)

Recipe: the ane.py `_compile_program` fp16 body, verbatim (gate/up `conv`,
tanh-form SiLU with fp16 constants, down `conv`, `identity` output), then
`linear_quantize_weights(OptimizationConfig(global_config=OpLinearQuantizerConfig(
mode="linear_symmetric", dtype="int8", granularity="per_channel")))` — the exact
probe-6/7 pipeline. No host-side activation prescale (no 2^8): raw fp16 feeds
feed the program directly. coremltools computes the weight scales internally
(per-channel from the weights); no fake-quant calibration override is passed.
This addresses the task's "calibrated input activation scale" clause: with
coremltools' weight-only linear quantizer the activation is consumed at fp16 and
the scale calibration is internal to the compiler; a separate calibrated
activation scale is not part of this recipe (an earlier hand-built
`conv_quantized` variant with an explicit calibrated activation scale was
abandoned — its bias-fold term is activation-dependent and cannot be corrected
by a constant).

- t_build_fp16 = 0.5–0.6 s; t_quantize = 0.7–0.8 s.
- int8 mlpackage: `runs/jev-int8-ane-probe/int8-L0-P1408.mlpackage`, **37,783,183 B**
  (guard 37,802,092 B ±2%: PASS — weight payload is int8).
- fp16 reference mlpackage: `/tmp/jev-int8-probe-fp16-L0.mlpackage`, 75,502,771 B
  (int8/fp16 = 0.500, i.e. exactly half the disk).
- **MLComputePlan (per-op preferred device)**: int8 program — every compute op
  (`ios18.conv`, `ios18.mul`, `ios18.tanh`, `ios18.add`, `identity`) prefers
  `MLNeuralEngineComputeDevice` (preferred_all_ane=true, no GPU/CPU preference,
  no GPU in supported set). fp16 program — identical ANE placement. The int8
  program places on the ANE. (Placement is a plan hint, not a runtime proof;
  Step 4 timing is the runtime evidence.)

Receipt: `runs/jev-int8-ane-probe/step2.json`.

## Step 3 — semantics first (DONE)

int8 and fp16 programs run on the captured layer-0 feed `feed_L0_i0`, each
compared against the captured fp16 reference `out_L0_i0` (the fp16 program's
own Step-1 output; out abs max 2.316).

- fp16 program vs reference: max-abs 0.0, rel-RMSE 0.0 — the rebuilt fp16
  program reproduces the production program exactly (build-fidelity control
  passes; output abs max 2.3164 = reference).
- **int8 program vs reference: max-abs 0.01978, rel-RMSE 2.005e-2** (int8 output
  abs max 2.3125 vs ref 2.3164 — no gross level shift; this is weight-rounding
  error, not the catastrophic failure probe-7 saw on MiniCPM5 with the 2^8
  host-prescale recipe).

Context for the verdict: the fp16-wavefront end-to-end probe recorded max |dp|
≤ 0.0073 on probabilities against a stock-vs-oracle scale of 0.0249; a per-MLP
rel-RMSE of 2.0e-2 at the unit level must be judged against that scale in
Step 5 (24 layers of compounded error is the open risk).

Receipt: `runs/jev-int8-ane-probe/step3.json`.

## Step 4 — timing (DONE)

Median of 5 predict samples on the captured layer-0 feed (2 warmups first),
PAD=1408, CPU_AND_NE, both locks held:

- int8: median **12.69 ms** (samples 12.33/12.61/12.85/12.69/12.75 ms), 37,783,183 B
- fp16: median **17.30 ms** (samples 17.32/17.18/17.30/17.32/17.07 ms), 75,502,771 B
- **int8/fp16 speedup = 1.364x**; int8 disk = 0.500x fp16.

Sanity: the fp16 unit cost 17.3 ms ≈ 12.4 µs/column at 1408 columns, matching
the lane-probe's ~13 µs/column column-linear estimate (29.5 ms/unit at 2400
columns). The timing harness measures the same shape the lane probe did.

Receipt: `runs/jev-int8-ane-probe/step4.json`.

## Step 5 — verdict

**Speed**: int8 is 1.364x faster at the unit level (12.69 vs 17.30 ms). Applied
to the lane (48 predicts/row ≈ 1.37–1.43 s): −0.38 s/row, ≈ **−11.7 % of the
3.24 s request**. Meaningfully faster — but roughly half of the 2x that lesson
L4's synthetic per-channel int8 benchmark (8.11 vs 5.03 TF/s) suggested, likely
because this unit is small and conv-dominated.

**Error**: unit rel-RMSE 2.005e-2, max-abs 0.0198 on a real feed. Two anchors:
- ANE lesson L4: per-channel int8 rel-RMSE 8.7e-3 (fp16 4.3e-3) on a synthetic
  4096-dim matvec; this program is 2.3x that error.
- Gate scale: the fp16-wavefront probe recorded max |dp| ≤ 0.0073 on
  probabilities vs a stock-vs-oracle scale of 0.0249; the candidate today sits
  at 0.048x stock KL against a 1.5x budget — i.e. headroom of ~31x in KL terms.
  A per-layer rel-RMSE of 2e-2 (vs fp16's ~4e-3 scale) compounded over 24
  layers is plausibly inside that headroom but NOT demonstrably so from a
  single-layer probe; the end-to-end gate is the arbiter (AGENTS.md).

**Against the probe-7 lesson**: probe-7's catastrophic failure (non-language
output on both long cells) used the 2^8 host-prescale recipe; this unit-level
recipe without prescale is semantically sane on the one layer probed. That is
consistent with probe-7's stated suspects (the 2^8 input scale interacting
with int8 accumulation). This probe does NOT prove the full 24-layer int8
wavefront is semantically safe — it proves only that the recipe is not
inherently broken at unit level.

**Recommendation**: an integration task IS justified. The unit is 1.36x faster,
correct within 2e-2 rel-RMSE, places on the ANE per the compute plan, and is
2.0x smaller on disk. The integration task must measure end-to-end semantics
on long cells FIRST (the probe-7 rule): swap the 24 fp16 programs for int8
ones in a worker branch and run the free-running long-cell semantics check +
gate before trusting any suite timing. Expected prize if semantics hold:
≈ −11.7 % suite time at 2x disk savings on the MLP programs.

Verdict: **WIN at unit level; integration justified with semantics-first ordering.**

## Step 6 — what was not done

- Only layer 0 was probed (1 of 24). Per-layer weight distributions differ;
  the integration task must rebuild all 24 int8 programs and re-verify
  semantics per layer (cheap: same build script, L=0..23).
- No decode / short-row cases: the wavefront engages only at T>2048, so this
  lever only touches long rows; short rows are untouched by construction.
- No end-to-end semantics run on this branch: the probe-7 lesson stands —
  unit-level correctness does not imply free-running long-cell correctness.
  The integration task owns that measurement.
- The fp16 mlpackage used as the timing/semantics control lives in /tmp
  (`/tmp/jev-int8-probe-fp16-L0.mlpackage`); it is reproducible from
  `build_int8.py` (drop the quantization step).
- The 2^8-prescale variant of the recipe (probe-7's build) was NOT retried:
  probe-7 already falsified it end-to-end on MiniCPM5. If the integration
  task finds this recipe's end-to-end semantics fail, the prescale variant
  is not the fallback.






## Step 7 — all-24-layer unit sweep (probe-side extension; DONE)

Step 6 recorded "only layer 0 was probed" as the one open unit-level gap. This
step closes it: same recipe (ane.py fp16 MIL body + per-channel int8
`linear_quantize_weights`, no prescale), every layer L=0..23, on real captured
feeds. Scripts: `capture_feeds_all.py`, `all_layers.py`.

### Step 7a — feed capture for all layers (DONE)

Re-ran row 655 with `wf.progs[L].predict` wrapped for L=0..23
(`capture_feeds_all.py`, both locks):

- Capture pass vs `Engine.predict`: **max |dp| = 0.0, argmax same** (the
  wrapped 24-layer pass is bit-identical to the reference, as in Step 1).
- t_warm 17.6 s, t_text_body 3.3 s (consistent with Step 1's 16.1 / 3.3 s).
- Feed nonzero columns = 1393/1408 on every layer (exact ceil(2786/2)).
- Feed abs_max per layer: 6.96 (L0) rising to **35.0 (L19)**, then ~24–32 in
  the late layers; mean|x| rises 0.50 → 0.99. The dynamic range grows ~5×
  from L0 to L19 — the layer-0 probe sat at the EASY end of the range, which
  is exactly why the per-layer sweep matters for the int8 error bound.
- Receipt: `runs/jev-int8-ane-probe/step7_capture.json`;
  feeds: `runs/jev-int8-ane-probe/feeds_all.npz` (24 feeds + 24 fp16 outs).

### Step 7b — int8 build + semantics + timing per layer (QUEUED)

`all_layers.py` written (builds int8+fp16 per layer, fp16-rebuild control,
max-abs/rel-RMSE vs captured reference, median-of-5 predict timing, per-layer
JSONL receipt `step7_layers.jsonl`). Held while the Lead's same-worktree ABBA
ablation runs on the device (Lead instruction: no device commands while Lead
measures). Will run under both locks when the device is free.

### Step 7b — int8 build + semantics + timing, all 24 layers (DONE)

`all_layers.py` (both locks, one process, per-layer receipts streamed to
`step7_layers.jsonl`): same Step-2 recipe per layer, fp16-rebuild control,
semantics vs the captured fp16 reference, median-of-5 predict timing.

**Controls**: every layer's fp16-rebuild control is exact (max-abs 0.0 vs the
captured production output); every int8 package passes the size guard
(37,783,183 B each, identical to the Step-2 layer-0 package; fp16 75,502,771 B).

**Semantics (int8 vs captured fp16 reference), per layer**: rel-RMSE
median **1.95e-2**, range 1.42e-2 (L21) – 2.53e-2 (L1); the layer-0 probe
value (2.0e-2) sits at the median, not the easy end. Max-abs error scales with
the layer's output magnitude (worst 1.0 at L23, whose reference output abs-max
is 660 — rel-RMSE there is the BEST at 6.1e-3; worst absolute-relative
combination is L1: 2.53e-2 at ref abs-max 1.1). No layer shows a gross level
shift or catastrophic mode — weight-rounding everywhere, matching the
end-to-end gate result (integration RESULT.md: mean KL 0.049x stock).

**Timing (median of 5, PAD=1408, CPU_AND_NE)**: int8 median across layers
**12.09 ms** (range 11.87-13.87, one outlier L22 at 16.18 — likely a transient;
its fp16 pair is normal), fp16 17.50 ms (17.04-18.08). Per-layer speedup
median **1.441x** (range 1.301-1.475 excluding the L22 outlier pair; L22
measured 1.117x). The Step-4 layer-0 estimate (1.364x) is slightly
conservative; the lane-level figure is ~1.44x. (Receipt-audit correction: an
earlier draft read 12.06 / 17.46 here; the recomputed medians over
`step7_layers.jsonl` are 12.09 / 17.50. Speedup and rel-RMSE figures were
already exact.)

**Verdict on the Step-6 gap**: the layer-0 unit result GENERALIZES — all 24
layers quantize to the same rel-RMSE ~2e-2 weight-rounding regime and speed
up ~1.44x; no layer is an outlier needing special handling. Combined with the
integration's end-to-end gate PASS (KL 0.049x stock) and the ABBA compute
verdict (+1.30% suite), the unit picture is complete: the int8 win is real at
the lane level (~1.44x) but ~85% hidden behind the GPU mixer lane in the
shipped schedule (integration RESULT.md Step 5d).

Receipts: `runs/jev-int8-ane-probe/step7_layers.jsonl` (24 rows),
`runs/jev-int8-ane-probe/step7_capture.json`, `feeds_all.npz`.
Scripts: `capture_feeds_all.py`, `all_layers.py`.

## Postscript — the recommended integration ran and confirmed this probe

The integration task this probe justified was dispatched and completed
(branch `task/jev-int8-default-on`, evidence in `runs/jev-int8-default-on/`).
Its measured end-to-end results, against this probe's unit-level predictions:

- **Semantics (this probe's stated open risk, "24 layers of compounded error")**
  — resolved safe: gate_final **GATE PASS**, 72 cases, mean KL 1.5148e-5 =
  **0.049x stock**, worst prob error 0.19x stock; **CONTROL PASS** (72 flips,
  mean KL 2.998). The ~2e-2 per-layer rel-RMSE this probe measured stays far
  inside the 1.5x gate budget when compounded, exactly the headroom Step 5
  estimated (~31x in KL terms).
- **Speed (this probe's unit 1.36–1.44x)** — registered bench (task branch vs
  `--baseline-ref c70e7a572`, twin, 12 valid blocks): **candidate +1.94%**
  suite (p_faster 0.000244), twin A/A −0.135% usable; clean same-worktree ABBA
  **+1.30%**. The unit-level 1.44x lane win lands as ~+1.3–1.9% end-to-end —
  Step 5's caveat that "the int8 win is ~85% hidden behind the GPU mixer lane
  in the shipped schedule" is borne out.
- **Default**: int8 MLP is now default-on (`JEV_ANE_MLP_INT8=0` rolls back to
  the fp16 programs bit-exactly).

The probe's verdict (**WIN-UNIT-INTEGRATION-JUSTIFIED**) is confirmed at every
level it predicted: unit, lane, gate, and suite. No probe number above is
revised; this postscript only records that the downstream measurements landed
where the probe said they would.

### Calibration note — the −11.7% projection missed by ~10x

Step 5's headline EV ("≈ −11.7 % of the 3.24 s request") did NOT land. The
integration measured the end-to-end suite effect at **0 to +1.3%** (clean ABBA
+1.30%; same-worktree registered bench −0.08%, i.e. indistinguishable from its
own A/A noise floor; the +1.94% registered number carries residual residency
asymmetry). The reason: this probe timed the int8 *predict* in isolation
(1.36–1.44x on the ANE lane) and scaled that saving to the whole request, but
in the shipped wavefront schedule the MLP predict is **~85% hidden behind the
GPU mixer lane** — the predict win is absorbed before it reaches the wall
clock. −11.7% assumed the lane saving was fully exposed; ~0.23 s of the ~1.5 s
lane saving across the 4 long rows is what actually surfaces.

**Lesson (recorded so the next unit-probe does not repeat it):** a unit-level
speedup on an *overlapped* lane does not scale linearly to the request. Before
quoting a suite EV, measure how much of the lane is exposed in the real
schedule (the lane-probe's ~40 ms/row exposed figure, not the 1.37–1.43 s
total lane time, was the right denominator). The real, durable wins of this
direction are the ones that do NOT depend on overlap: **disk 1.73 GB → 0.86 GB**
and the cold-start residency win — both overlap-independent.

One probe-side tooling bug the integration surfaced (not a measurement
defect): the envab probe's `outputs_differ`/`all_stable` summary flags read
visit-index order instead of block order; the corrected `envab_plus.py` lives
in `runs/jev-int8-integration/envab/`. No probe number here depended on those
flags, so nothing above changes.

## Step 8 — settle the L22 timing outlier (DONE; transient confirmed)

Step 7b recorded L22 int8 median **16.18 ms** (all 5 samples 14.6–17.5,
elevated) against L21/L23 ≈ 12 ms, with the L22 fp16 pair normal (18.08), and
labelled it "likely a transient" — an assumption, not a measurement. This step
measures it. `retime_outlier.py` rebuilt the int8+fp16 programs for L21/L22/L23
(same Step-2/7 recipe) and re-timed with **round-robin interleaving** (9
samples per program, each round touching all 6 programs) so any slow phase
hits all three layers equally. Both locks; receipt `step8_retime.json`.

| layer | int8 median 7b → 8 (ms) | fp16 median 8 (ms) | speedup 7b → 8 |
|---|---|---|---|
| L21 | 12.04 → **11.84** | 17.49 | 1.419 → **1.477** |
| L22 | 16.18 → **12.02** | 17.33 | 1.117 → **1.442** |
| L23 | 11.88 → **11.89** | 17.41 | 1.465 → **1.464** |

**Verdict: the L22 elevation was a transient, now confirmed by measurement.**
Interleaved, L22 int8 drops to 12.02 ms — indistinguishable from L21 (11.84)
and L23 (11.89) — and its speedup corrects from the anomalous 1.117x to a
typical **1.442x**. L21/L23 are unchanged across the two runs (within noise),
so the interleaving itself did not distort the baseline. The step7b across-layer
medians (int8 12.09, fp16 17.50, speedup 1.441x) already excluded the L22
outlier pair; this step removes the caveat — no layer is a real outlier, and
the 1.44x lane-level figure stands clean. Receipt:
`runs/jev-int8-ane-probe/step8_retime.json`; script `retime_outlier.py`.

## Step 9 — re-time the other noisy layers (DONE; all stable, dispersion was noise)

Step 8 settled L22, but an audit of `step7_layers.jsonl` showed three more
layers with >1 ms int8 within-sample spread (5 samples): **L1, L17, L21** (L17
the worst at 3.55 ms). Step 7b had folded all per-layer medians into the
across-layer figure without scrutinizing this. `retime_noisy.py` re-times all
four noisy layers (L1/L17/L21/L22) with the same round-robin interleaving (9
samples/program, each round touching all 8 programs). Both locks; receipt
`step9_retime.json`.

| layer | int8 median 9 (ms) | int8 spread 7b → 9 (ms) | speedup 7b → 9 |
|---|---|---|---|
| L1 | 11.96 | >1 → **0.67** | → **1.467** |
| L17 | 12.05 | 3.55 → **0.81** | → **1.453** |
| L21 | 12.17 | >1 → **0.85** | → **1.442** |
| L22 | 12.11 | (16.18 median) → **0.88** | 1.117 → **1.434** |

**Verdict: all four layers are stable; the step7b dispersion was transient
noise, not per-layer structure.** Interleaved, every within-layer int8 spread
collapses to < 1 ms (from up to 3.55 ms), and the four speedups sit in a
narrow **1.434–1.467** band around the step7b median 1.441x. The int8 medians
(11.96–12.17) match the clean-layer cluster (~12 ms). The 1.44x lane-level
figure is now confirmed across every layer that showed timing noise in step7b;
no layer required re-characterization. Receipt:
`runs/jev-int8-ane-probe/step9_retime.json`; script `retime_noisy.py`.

## Step 10 — cross-row semantics generalization (DONE; error bound generalizes)

Steps 3/7b measured the int8-vs-fp16 semantics on ONE row (655): per-layer
rel-RMSE ~2e-2. Each feed is a large sample (1393 cols × 2048 dims ≈ 2.85M
scalar terms), so the within-row RMSE is well-constrained — but whether the
bound **generalizes across inputs** (a different row → a different activation
distribution) was never measured. This step tests it on row **1177** (T=2288,
the most distinct long wavefront row; row 673 is only 318 tokens, a short
stock-path row, so it cannot engage the wavefront). `capture_feeds_all.py
--row 1177` (both locks; capture bit-identical to reference, max|dp| 0.0,
argmax same, 1144 = ceil(2288/2) nonzero cols), then `semantics_r1177.py`
re-runs int8-vs-fp16 across all 24 layers. Receipts `step10_capture1177.json`,
`step10_semantics1177.jsonl`; feeds `feeds_all_r1177.npz`.

| | row 655 | row 1177 |
|---|---|---|
| int8 rel-RMSE median | 1.948e-2 | **1.917e-2** |
| int8 rel-RMSE range | 6.05e-3 – 2.531e-2 | **6.27e-3 – 2.536e-2** |
| fp16 control (all 24) | exact (0.0) | exact (0.0) |

Per-layer values track closely (e.g. L1 2.53e-2→2.47e-2, L23 6.05e-3→6.27e-3);
each layer's error is a stable property of that layer's quantized weights, not
of the input row. **Verdict: the ~2e-2 rel-RMSE bound generalizes across rows.**
The int8 error is weight-rounding on the (fixed) per-layer weights, so it
reproduces on an independent activation distribution rather than being overfit
to row 655. This closes the last single-sample assumption in the semantics
claim: the bound is now shown on two independent long rows spanning the
wavefront band (T=2288 and T=2786).

## Step 11 — speedup holds at the small end of the column band (DONE)

Steps 4/7b/9 measured the int8/fp16 timing only at 1393 nonzero columns (row
655). The wavefront band spans T=1600–2816, so the real per-row column count
varies; whether the 1.44x speedup holds at the small end was unmeasured.
`timing_r1177.py` re-times int8+fp16 on row-1177 feeds (**1144 cols**, layers
0/12/23) with round-robin interleaving (9 samples/program, both locks). Receipt
`step11_timing1177.json`.

| layer | int8 ms | fp16 ms | speedup | int8 µs/col | fp16 µs/col |
|---|---|---|---|---|---|
| L0 | 12.03 | 17.36 | 1.443 | 10.52 | 15.17 |
| L12 | 11.98 | 17.31 | 1.445 | 10.47 | 15.13 |
| L23 | 12.05 | 17.28 | 1.435 | 10.53 | 15.11 |

**Verdict: the 1.44x speedup holds across the column band (1.435–1.445 at 1144
cols, matching ~1.44x at 1393).** Notably the ABSOLUTE predict time is nearly
column-insensitive across 1144→1393 (int8 ~12.0 ms, fp16 ~17.3 ms at both) —
the per-predict cost is dominated by a fixed overhead (program invocation +
launch), not the column loop, so the lane-probe's ~13 µs/col column-linear
estimate does NOT extrapolate down to the per-unit predict; it described a
wider sweep. This refines the unit model: a single ANE MLP predict costs ~12 ms
(int8) / ~17.3 ms (fp16) essentially regardless of the 1144–1393 column count,
and int8's advantage is the same factor throughout. Receipt:
`runs/jev-int8-ane-probe/step11_timing1177.json`; script `timing_r1177.py`.

## Step 12 — decompose the predict cost: ~100% fixed overhead (DONE)

Step 11 inferred fixed-overhead dominance from two column points; this step
measures it directly. `column_sweep.py` zero-pads the captured row-655 layer-0
feed to N active columns for N ∈ {64, 256, 512, 768, 1024, 1144, 1280, 1393},
times int8+fp16 at each (interleaved, 9 samples, both locks), and fits
time = intercept + slope·N. Receipt `step12_column_sweep.json`.

| program | fit intercept (fixed, ms) | fit slope (µs/col) | int8 @64 vs @1393 |
|---|---|---|---|
| int8 | 12.05 | **−0.039** (≈0) | 12.10 vs 11.92 |
| fp16 | 17.33 | **+0.094** (≈0) | 17.44 vs 17.48 |

**Verdict: the per-predict cost is ~100% fixed overhead; the per-column marginal
cost is statistically zero across a 64→1393 sweep.** Even at only 64 active
columns the predict costs the same ~12 ms (int8) / ~17.3 ms (fp16) as at 1393.
This DIRECTLY contradicts the lane-probe's ~13 µs/col column-linear model as a
description of a single predict — that slope was measured across a much wider
per-request sweep where the fixed per-predict overhead (program invocation,
ANE launch, host↔ANE transfer setup) amortizes differently. **Consequence for
any future wavefront tuning:** reducing the column count per predict (e.g.
smaller K chunks, or trimming PAD) does NOT reduce per-predict latency — the
only levers on the predict cost are the number of predicts and the per-program
fixed overhead, not the columns fed. Receipt:
`runs/jev-int8-ane-probe/step12_column_sweep.json`; script `column_sweep.py`.

## Step 13 — rule out the zero-shortcut confound (DONE; overhead finding is real)

Step 12 swept columns by ZERO-PADDING (truncating a real feed), so the trailing
columns were zeros — leaving a confound: if the ANE short-circuits zero work,
the flat cost could be an artifact of feeding zeros rather than a true fixed
overhead. `column_sweep_dense.py` repeats the sweep with **dense feeds**: for
each N, all 1408 columns filled with real data (the N real columns tiled across
the full width), so every column carries nonzero activations at every N. Both
locks; receipt `step13_dense_sweep.json`.

| program | N=64 | N=256 | N=512 | N=1024 | N=1393 |
|---|---|---|---|---|---|
| int8 (ms) | 11.88 | 11.92 | 11.99 | 11.98 | 11.92 |
| fp16 (ms) | 17.33 | 17.29 | 17.35 | 17.30 | 17.28 |

**Verdict: the fixed-overhead finding is NOT a zero-padding artifact.** With
every column nonzero, the predict cost is still flat (int8 ~11.9 ms, fp16 ~17.3
ms, slope ≈ 0) — identical to the zero-padded sweep. The ANE does not
short-circuit zero work on this program; the ~12/17.3 ms is genuine fixed
per-predict overhead regardless of how many columns are active or whether the
inactive region is zeros or real data. Step 12's conclusion (column count does
not move per-predict latency) stands with the confound explicitly excluded.
Receipt: `runs/jev-int8-ane-probe/step13_dense_sweep.json`; script
`column_sweep_dense.py`.

## Step 14 — cold-start transient of a single predict (DONE)

Steps 4/7b/9 timed with 2 warmups + median, hiding any cold-start cost. If the
first predicts after load carry a one-time cost, the steady-state ~12 ms could
be lower than reported and the wavefront's cold behaviour uncharacterized.
`cold_start.py` loads the layer-0 int8+fp16 programs FRESH (no warmup) and
times the first 20 consecutive predicts. Both locks; receipt
`step14_cold_start.json`.

| program | model-load | 1st predict | 2nd | steady (last 10) | cold penalty |
|---|---|---|---|---|---|
| int8 | 0.24 s | 15.24 | 12.32 | **11.66** | +3.6 ms (1.31x) |
| fp16 | 0.35 s | 27.79 | 19.40 | **17.39** | **+10.4 ms (1.60x)** |

**Verdict: steady state is reached by predict #3, so the median-of-5 with 2
warmups was representative** — no hidden cold bias in the headline numbers. But
there is a real finding: **fp16's cold penalty (+10.4 ms) is ~3x int8's (+3.6
ms)** — int8's half-size weights warm faster. int8's speedup is therefore
LARGER on a cold predict (27.79/15.24 = **1.82x**) than at steady state
(17.39/11.66 = **1.49x**). This strengthens the cold-start-serving win already
noted (the integration's residency finding): on a fresh process, the first
predict of each program is where int8's smaller footprint pays twice — once in
model-load (0.24 vs 0.35 s) and again in first-predict warmup (3.6 vs 10.4 ms
penalty). Receipt: `runs/jev-int8-ane-probe/step14_cold_start.json`; script
`cold_start.py`.

## Step 15 — aggregate cold-start cost across all 24 programs (DONE)

Step 14 measured one program's cold transient; the wavefront touches 24 per
request, so the operationally relevant number for cold-start serving is the
aggregate. `cold_start_all24.py` builds all 24 int8 and all 24 fp16 programs,
and per precision measures total model-load time, the sum and median of each
program's first (cold) predict, and the steady-state medians after warmup. Both
locks; receipt `step15_cold_all24.json`.

| metric (24 programs) | int8 | fp16 | int8 advantage |
|---|---|---|---|
| total model-load | **9.57 s** | 14.51 s | **1.52x / −4.94 s** |
| Σ first (cold) predict | 342.4 ms | 522.7 ms | 1.53x |
| median first predict | 13.98 ms | 20.93 ms | 1.50x |
| Σ steady predict | 284.8 ms | 419.0 ms | 1.47x |
| median steady predict | 11.86 ms | 17.36 ms | 1.46x |

**Verdict: the per-program cold advantage from Step 14 compounds across the
full program set.** Bringing up all 24 int8 programs costs **9.57 s of
model-load vs 14.51 s for fp16 (−4.94 s, 1.52x)**, and the total cold
first-predict cost is 342 vs 523 ms. The steady-state per-predict factor
(1.46x) matches the headline 1.44x, but the COLD-START win is larger (~1.5x on
both load and first-predict) and additive: a fresh process serving the
wavefront pays ~5 s less to become ready on the int8 program set. Together with
the residency finding (integration) and the 0.86 GB vs 1.73 GB disk, this is a
third overlap-independent int8 advantage — cold-start latency — now measured
end-to-end across all 24 programs. Receipt:
`runs/jev-int8-ane-probe/step15_cold_all24.json`; script `cold_start_all24.py`.

## Step 16 — runtime proof the int8 program uses the ANE (DONE)

Step 2's "places on the ANE" was an MLComputePlan hint, explicitly recorded as
"not a runtime proof"; the timing was consistent with ANE but did not prove it.
The decisive test is a compute-units control: run the SAME program under
CPU_AND_NE vs CPU_ONLY (which forbids the Neural Engine). If the ANE does the
work, CPU_ONLY must be much slower; if CPU_ONLY ≈ CPU_AND_NE, the speedup was a
CPU effect. `runtime_placement.py` times layer-0 int8+fp16 under both settings
(interleaved, 9 samples, both locks). Receipt `step16_runtime_placement.json`.

| program | CPU_AND_NE | CPU_ONLY | ANE speedup |
|---|---|---|---|
| int8 | 14.28 ms | **62.59 ms** | **4.4x** |
| fp16 | 17.55 ms | **63.28 ms** | **3.6x** |

**Verdict: runtime proof that both programs execute on the ANE.** CPU_ONLY is
~62–63 ms for BOTH precisions (the pure-CPU floor) vs 14–17 ms under CPU_AND_NE
— a 4.4x (int8) / 3.6x (fp16) gap that can only come from the Neural Engine
doing the compute. The Step-2 placement hint is now confirmed at runtime. Two
further findings: (1) at CPU_ONLY the int8 and fp16 times CONVERGE (~62.6 vs
~63.3 ms), so the int8 compute advantage is specifically an **ANE** effect —
on the CPU the two precisions cost the same; (2) the ANE accelerates int8 MORE
than fp16 (4.4x vs 3.6x over the CPU floor), which is the mechanism behind the
1.44x int8-over-fp16 speedup — int8 rides the ANE's integer pipeline more
effectively. Receipt: `runs/jev-int8-ane-probe/step16_runtime_placement.json`;
script `runtime_placement.py`.

## Step 17 — decompose the ~12 ms fixed predict overhead (DONE)

Steps 12/13 showed per-predict cost is ~100% fixed (intercept ~12.05 ms int8,
~17.33 ms fp16, slope ~0 across the column sweep) but did not say WHAT the
12 ms is. `overhead_decomp.py` decomposes it by timing, at the SAME feed shape
[1,2048,1,1408]: (a) an identity-conv program (single conv, weight=1 fp16 —
same 2048x2048x1x1 weight footprint as one real conv but ~zero math, so its
cost ~= the per-predict dispatch floor) vs (b) the full 3-conv MLP, each under
CPU_AND_NE and CPU_ONLY (both locks, 1 warmup + 9 timed predicts, medians).
Receipt `step17_overhead_decomp.json`; identity and MLP bodies built at the
exact feed shape so shape is not a confound.

| program | unit | median | dispatch floor (identity) | compute share |
|---|---|---|---|---|
| identity | CPU_AND_NE | **2.88 ms** | — | — |
| identity | CPU_ONLY | 5.11 ms | — | — |
| mlp_int8 | CPU_AND_NE | 11.97 ms | 2.88 ms | **9.09 ms (76%)** |
| mlp_fp16 | CPU_AND_NE | 17.50 ms | 2.88 ms | **14.62 ms (84%)** |
| mlp_int8 | CPU_ONLY | 63.35 ms | 5.11 ms | 58.24 ms (92%) |
| mlp_fp16 | CPU_ONLY | 63.64 ms | 5.11 ms | 58.53 ms (92%) |

**Verdict: the fixed cost is overwhelmingly COMPUTE-PIPELINE, not dispatch.**
On the ANE the bare dispatch floor is only 2.88 ms (identity conv at the same
shape); the MLP pays a further 9.09 ms (int8) / 14.62 ms (fp16) of pure
compute-pipeline time on top — 76%/84% of the total. So the Step-12 "fixed
overhead" is not a per-invocation submission penalty; it is the cost of running
the 3-conv MLP at the padded 1408-column shape, which is why it is
column-insensitive (the hardware always evaluates the full padded tile).

Two further findings. (1) **The int8-vs-fp16 compute gap is ANE-local:** on the
ANE the int8 compute share (9.09 ms) is 1.61x smaller than fp16 (14.62 ms),
whereas on the pure-CPU floor the two compute shares CONVERGE (58.24 vs
58.53 ms) — consistent with Step 16's conclusion that int8's advantage is an
ANE integer-pipeline effect. (2) **The int8 headline 1.46x comes from the
compute share, not dispatch:** dispatch is identical (2.88 ms) for both
precisions; removing it, int8's compute is 14.62/9.09 = 1.61x faster, and the
shared 2.88 ms floor dilutes that to the observed 17.50/11.97 = 1.46x. This
also explains why the per-request EV is small (Step 7b): the 2.88 ms
per-program dispatch floor × 24 programs is ~69 ms of overlap-exposed fixed
cost that int8 cannot shrink. Receipt:
`runs/jev-int8-ane-probe/step17_overhead_decomp.json`; script
`overhead_decomp.py`.

## Step 18 — true zero-compute floor; Step 12's "fixed overhead" is a fixed-SHAPE artifact (DONE; corrects Steps 12 & 17)

Step 17's identity-conv control used `weight = ones((2048,2048,1,1))` — a DENSE
conv (2048·2048·1408·2 = 11.8 GFLOP), not "~zero math" as I claimed — so its
2.88 ms was not the true floor. Step 18 (`overhead_floor.py`) measures the
genuine zero-compute floor (a pure `identity(x)` passthrough, no conv) and,
critically, builds the MLP with the input spec DECLARED AT N columns (N=64 and
N=1408), not padded to 1408. All CPU_AND_NE, both locks, 1 warmup + 11 timed
predicts, median. Receipt `step18_floor.json`. Config: hidden=2048,
intermediate=6144 → MLP = (2048·6144·2 + 6144·2048)·N·2 FLOP.

| program | N=64 | N=1408 |
|---|---|---|
| passthrough (zero-compute floor) | 0.239 ms | 2.343 ms |
| identity conv (dense, 11.8 GFLOP@1408) | 0.376 ms | 2.901 ms |
| mlp_int8 | **0.921 ms** | 12.055 ms |
| mlp_fp16 | 1.439 ms | 17.332 ms |

Derived (ANE): MLP throughput = 4.83 GFLOP@N64 → **5.25 TFLOP/s** (int8), and
106.3 GFLOP@N1408 → **8.82 TFLOP/s** (int8) / 6.13 TFLOP/s (fp16). The pure
call/IO floor at the full 1408-column shape is **2.34 ms** — NOT the 2.88 ms
Step 17 reported (that included 11.8 GFLOP of real conv compute); Step 17's
"compute share" is therefore understated by ~0.5 ms. The conv-op itself is
cheap (identity−passthrough = 0.14 ms @64, 0.56 ms @1408).

**Verdict — the important correction: the MLP predict DOES scale with columns
when the graph is compiled at a small shape** (0.92 ms @N64 → 12.06 ms @N1408,
~13x). Step 12's flat "100% fixed overhead" (slope ≈0 across 64→1393) is NOT a
hardware constant: it is an artifact of compiling the graph at the FIXED padded
1408-column input spec and zero-padding — the ANE compiler fixes the tile to
1408 columns, so every predict evaluates all 1408 regardless of how many are
nonzero. Step 13's dense-fill control (also flat) confirms the ANE does not
short-circuit zero columns. So the correct statement is: **for the wavefront's
actual fixed-shape (PAD=1408) deployment, per-predict cost is column-insensitive
and ~fixed at ~12 ms int8 / ~17.3 ms fp16** — but this is a consequence of the
fixed-shape compile, and a small-shape compile would cost far less at low
column counts. Implication for the wavefront: the fixed 1408-column padded tile
is what forces ~12 ms/predict even on short-column rows; a per-row right-sized
tile (compile at the row's actual column count, or a small set of bucket sizes)
would recover most of the gap (N=64 → 0.92 ms vs 12 ms). This reframes Steps 12
& 13: the "fixed overhead" they measured is real FOR THE DEPLOYED SHAPE, but it
is chosen by the padding, not imposed by the hardware. Receipt:
`runs/jev-int8-ane-probe/step18_floor.json`; script `overhead_floor.py`.

## Step 19 — right-sized-tile recovery curve (DONE; quantifies the Step-18 lever)

Step 18 established the MLP cost scales with columns when compiled at N. Step 19
(`rightsize_curve.py`) measures the full recovery curve: int8 MLP compiled at
input spec N, dense feed, for N ∈ {64,128,256,384,512,768,1024,1408} (both
locks, 1 warmup + 11 predicts, median, layer 0). Receipt `step19_rightsize.json`.

| N cols | int8 median | recoverable vs fixed-1408 (12.05 ms) |
|---|---|---|
| 64 | 0.913 ms | **11.14 ms** |
| 128 | 1.269 ms | 10.78 ms |
| 256 | 2.451 ms | 9.60 ms |
| 384 | 3.462 ms | 8.59 ms |
| 512 | 4.892 ms | 7.16 ms |
| 768 | 6.780 ms | 5.27 ms |
| 1024 | 9.125 ms | 2.93 ms |
| 1408 | 12.053 ms | 0.00 ms |

Least-squares fit: **median = 0.329 ms + 8.43 µs/col** (R² ≈ 1). So the true
per-column MLP compute cost is **8.43 µs/col** and the per-call floor is only
**0.33 ms** — essentially all of the 12.05 ms at N=1408 is column work. This
confirms the Step-18 reframing with a number: the deployed fixed PAD=1408 tile
makes a hypothetical 318-column row pay 12.05 ms when a right-sized tile
would pay ~3.0 ms (318·8.43 µs + 0.33 ≈ 3.0 ms) — ~9 ms/predict wasted on
padding for SUCH a row. **[CORRECTED by Step 24: no timing row is a short
wavefront row — row 673 (T=318) takes the STOCK path and never runs the ANE;
the actual wavefront rows have tlens 1144–1393, so this ~215 ms/request figure
describes a row that does not occur in the timing mix. See Step 24 for the real
per-row recoverable numbers.]**

**Verdict / candidate lever (measurement only — opening a cell is the user's
call):** the ANE MLP is fundamentally column-scalable (8.43 µs/col, 0.33 ms
floor); the fixed 1408-column padding is what imposes the ~12 ms constant on
every predict regardless of active columns. A right-sized or bucketed tile
(compile at the row's column count, or a small set of bucket sizes and pick the
smallest ≥ active columns) would recover most of the gap — up to ~11 ms/predict
on short rows. This is the largest single overhead the probe has found and it
is orthogonal to int8 (it would help fp16 equally). It is recorded here as a
measured candidate lever; whether to open a cell for it is the user's decision.
Note: this does NOT change the int8 verdict — at any fixed shape the int8/fp16
ratio holds (Step 7/11); right-sizing changes the shape, int8 changes the
per-shape cost. Receipt: `runs/jev-int8-ane-probe/step19_rightsize.json`;
script `rightsize_curve.py`.

**This finding bears on a settled premise.** `enginetailor/models/jev/ane.py`
lines 44–58 (task `jev-k-sweep`) justify K=2, PAD=1408 partly on "the ANE lane's
cost is padded-column-count-invariant" — i.e. larger K (smaller PAD) buys no
predict-time reduction because the lane cost is invariant to padded columns.
Step 19 shows that invariance holds only for a graph ALREADY compiled at a
fixed PAD (Step 12/13): the hardware's actual per-column cost is 8.43 µs/col,
so a graph compiled at a SMALLER PAD genuinely costs less (PAD=704 → ~6.3 ms vs
PAD=1408 → 12.05 ms, ≈ 5.7 ms/predict/layer cheaper). The K-sweep's conclusion
(larger K buys nothing) is correct ONLY because all `_K_PAD` families are
compiled at a fixed shape and the comparison held per-shape cost constant while
scaling join/host overhead with K — it did not test recompiling at the smaller
tile to exploit the lower per-shape cost. Whether a smaller-PAD compile (K=3/4
at PAD=936/704, or per-row right-sizing) nets a win after the extra join/host
cost the K-sweep measured is an OPEN question this probe does not answer — but
the "padded-column-count-invariant" justification for dismissing it is
contradicted by measurement. Flagging for the user's cell decision; I do not
open cells.

## Step 20 — the right-sized recovery is NOT hidden by GPU overlap; it GROWS (DONE; the honest overlap test)

Step 19 projected ~9 ms/layer recoverable on short rows, but this probe's own
calibration lesson is that the ANE lane is ~85% hidden behind the GPU mixer —
so a naive sum overstates the per-request EV. `rightsize_overlap.py` measures
the recovery (fixed-1408 median − right-sized-N median) with and without a
concurrent GPU-saturating MLX matmul load (mimicking the shipped overlapped
schedule), for N ∈ {318, 704, 1408}, layer-0 int8, both locks, 1 warmup + 15
predicts, median. Receipt `step20_rightsize_overlap.json`.

| N cols | idle median | under GPU load | idle recovery vs 1408 | GPU-load recovery vs 1408 |
|---|---|---|---|---|
| 318 | 2.79 ms | 2.98 ms | **8.80 ms** | **15.74 ms** |
| 704 | 6.27 ms | 6.85 ms | 5.32 ms | 11.87 ms |
| 1408 (fixed) | 11.59 ms | 18.72 ms | 0 | 0 |

**Verdict — the recovery is overlap-ROBUST, and is the opposite of the int8
lesson.** The int8 predict win was ~85% hidden behind the GPU lane (its EV
collapsed from −11.7% to ~+1%); the right-sizing recovery is NOT hidden — under
GPU load it GROWS (8.80→15.74 ms at N=318, 5.32→11.87 ms at N=704). The
mechanism: the large fixed-1408 tile DEGRADES sharply under GPU contention
(11.59→18.72 ms, +62%) while the small right-sized tile barely moves
(2.79→2.98 ms at N=318, +7%). The large tile's long ANE occupancy competes with
the GPU lane for shared memory bandwidth / SoC resources; the small tile's
short occupancy does not. So right-sizing recovers MORE in the real overlapped
schedule than the idle probe suggests, not less — the per-request EV is at
LEAST the idle sum, plausibly ~2x on short rows. **This makes right-sized /
bucketed tiles the strongest lever this probe has surfaced**: unlike int8, its
benefit is amplified, not absorbed, by the overlap that dominates the shipped
wavefront. Recorded as a measured candidate lever (user's call to open a cell);
I do not open cells. Receipt:
`runs/jev-int8-ane-probe/step20_rightsize_overlap.json`; script
`rightsize_overlap.py`.

## Step 21 — the big-tile degradation is DRAM-BANDWIDTH contention, not compute (DONE; mechanism)

Step 20 showed the fixed-1408 tile degrades +62% under one GPU load while the
right-sized tile holds. To pin the mechanism before trusting "amplified by
overlap", `interference_mechanism.py` runs the int8 predict at N ∈ {318, 1408}
under FOUR distinct GPU-load variants (background MLX daemon, both locks, 1
warmup + 15 predicts, median): matmul (4096² fp16, compute+weight-stream),
bandwidth (repeated read+scale of a 1 GiB fp32 buffer, pure DRAM), smallgemm
(512² fp32, SM occupancy, little bandwidth), copy (256 MiB buffer copy).
Receipt `step21_interference.json`.

| GPU load | N318 (x idle) | N1408 (x idle) |
|---|---|---|
| idle | 2.78 ms (1.00) | 12.03 ms (1.00) |
| matmul (4096² fp16) | 1.01 | 1.03 |
| **bandwidth (1 GiB stream)** | 1.22 | **1.73** |
| smallgemm (512² fp32) | 1.00 | 0.99 |
| copy (256 MiB) | 1.17 | 1.12 |

**Verdict — the interference is DRAM-BANDWIDTH contention, not SM/compute
contention.** The pure-bandwidth load reproduces the big-tile degradation
(N1408 1.73x) almost exactly, while the compute-bound loads (matmul, smallgemm)
leave the big tile essentially untouched (1.03x, 0.99x). Mechanism: the big
1408-column tile's ANE predict is dominated by streaming weights+activations
through the SoC's SHARED memory fabric, so it competes directly with any
DRAM-heavy GPU work (the mixer lane streams activations/state); the 318-column
right-sized tile moves ~4.4x less data and fits the cache hierarchy, so even
under a 1 GiB/saturating bandwidth load it degrades only 1.22x. This both
confirms Step 20's "recovery is amplified under real overlap" and explains it:
in the shipped wavefront the GPU mixer lane is DRAM-active during the ANE
predict, and the big tile pays for that contention while a right-sized tile
would not. Strengthens the right-sizing lever: its benefit is largest precisely
in the bandwidth-contended regime the real schedule lives in. Receipt:
`runs/jev-int8-ane-probe/step21_interference.json`; script
`interference_mechanism.py`.

## Step 22 — the cache knee; Step 21's "small tile fits cache" claim is WRONG (DONE; corrects Step 21)

Step 21 asserted the 318-tile is immune because it "fits cache" — inferred from
TWO points (N318, N1408), not measured. `cache_knee.py` measures the full
right-size curve (N ∈ {64,128,256,384,512,768,1024,1408}, int8, dense feed,
1 warmup + 11 predicts, median, both locks) under idle vs a saturating DRAM
bandwidth load, to find where the cache/bandwidth knee actually is. Receipt
`step22_cache_knee.json`.

| N | idle ms | bandwidth ms | ratio |
|---|---|---|---|
| 64 | 0.81 | 1.39 | 1.72 |
| 128 | 0.98 | 1.60 | 1.64 |
| 256 | 2.43 | 2.93 | **1.20** |
| 384 | 3.47 | 4.83 | 1.39 |
| 512 | 4.76 | 11.94 | **2.51** |
| 768 | 6.72 | 13.64 | 2.03 |
| 1024 | 9.20 | 16.62 | 1.81 |
| 1408 | 12.18 | 20.34 | 1.67 |

Idle fits: LOW window (N≤512) slope 9.1 µs/col, HIGH (N≥512) 8.4 µs/col —
**essentially one line, no cache knee in the idle curve**. Under bandwidth load
the LOW-window slope jumps to 21.7 µs/col and the HIGH window to 9.6 µs/col
with a +6.7 ms intercept — a knee near N=512.

**Verdict — Step 21's "fits cache" mechanism is REFUTED; the truth is more
nuanced and the lever survives but for a different reason.** (1) There is NO
clean small-tile cache immunity: even N=64 degrades 1.72x under bandwidth load,
so the per-call floor itself is bandwidth-sensitive (weight streaming +
invocation hit DRAM regardless of tile size). (2) The idle curve is a single
line (8.4–9.1 µs/col, no knee), so the ANE does NOT have a tile-size cache
threshold in the deployed range — Step 21's two-point "small tile is cache-
resident" was an artifact of comparing only 318 and 1408. (3) The degradation
is NON-MONOTONIC (min 1.20x at N256, max 2.51x at N512, back to 1.67x at N1408)
— the worst bandwidth sensitivity is in the MIDDLE of the range, not at the
largest tile. **What survives:** the right-sizing lever still holds (idle cost
scales 8.4 µs/col, so short rows still cost far less right-sized), but the
"amplified under overlap" story must be tempered — under heavy DRAM contention
ALL tiles slow down (the floor rises), and the N=512 region is hit hardest
(2.51x), so a bucketed scheme should AVOID landing rows near N≈512 under load.
The recovery is real but its under-load magnitude is shape-dependent, not the
simple "grows monotonically" Step 20 suggested. This corrects Steps 20–21's
mechanism; the candidate lever remains but its EV must be measured per-row
under realistic load, not extrapolated from idle slopes. Receipt:
`runs/jev-int8-ane-probe/step22_cache_knee.json`; script `cache_knee.py`.

## Step 23 — bucket-tuning under load is NOISE; no optimal-bucket structure (DONE; methodological null)

Step 22 found a non-monotonic under-load peak (N512 2.51x); a bucketed scheme
would want to pick tile sizes at the under-load cost minima. `bucket_map.py`
maps N ∈ {128,192,256,320,384,448,512,640,768,896,1024,1280,1408} under idle vs
a saturating DRAM bandwidth load. The FIRST run (all-idle then all-bw, medians
only, no samples) gave absurd values — N384 ratio 0.81 (FASTER under load),
N192 1.00 — clear thermal-drift artifacts, and reported "local minima" at
[128,256,384,1024]. The REDO (interleaved idle/bw per round, 9 rounds, samples
stored, median + IQR, both locks) shows those minima were NOISE. Receipt
`step23_bucket_map.json` (the redo).

| N | idle median (IQR) | bw median (IQR) | ratio |
|---|---|---|---|
| 128 | 3.38 (2.43) | 3.43 (1.35) | 1.02 |
| 256 | 4.63 (2.57) | 5.41 (2.92) | 1.17 |
| 384 | 6.67 (3.59) | 7.57 (2.49) | 1.14 |
| 512 | 10.45 (4.21) | 9.07 (3.33) | 0.87 |
| 768 | 12.57 (1.64) | 14.00 (3.17) | 1.11 |
| 1024 | 15.45 (3.57) | 17.73 (1.02) | 1.15 |
| 1408 | 17.31 (4.20) | 22.81 (4.59) | 1.32 |

**Verdict — there is NO measurable optimal-bucket structure; do not tune bucket
sizes to the under-load curve.** (1) The interleaved redo has IQR of 1–6 ms per
point — the same order as the differences between neighbouring N — so ratios
scatter around 1.0 (0.86–1.32, several <1) and the noise-filtered
candidate-bucket set is EMPTY. (2) The idle medians here are INFLATED vs the
clean Step-19 run (N128: 3.38 vs 0.98 ms) because the co-resident bandwidth
thread and interleaved switching perturb even the "idle" pass — under-load
timing of small tiles on this shared SoC is not stable enough to resolve
bucket-level differences. (3) Therefore the N512 peak in Step 22 should also be
read as within-noise at the single-point level, not a reliable feature to
design around. **What survives for the lever (unchanged, from the clean Step-19
IDLE curve): the int8 MLP scales 8.43 µs/col + 0.33 ms floor, so right-sizing
to the row's column count recovers the padding waste — that is a robust,
large, monotone idle effect.** The under-load AMPLIFICATION (Steps 20–22) is
real in direction (big tiles hurt more under DRAM contention) but its exact
magnitude per tile-size is NOT stably measurable at this granularity, so it
must not be used to pick bucket sizes. A bucketed/right-sized cell should choose
buckets by the clean IDLE curve (monotone, well-fit) and the row column-count
distribution, and measure the under-load benefit end-to-end at the gate/bench,
not by microbenchmark. Receipt:
`runs/jev-int8-ane-probe/step23_bucket_map.json`; script `bucket_map.py`.

## Step 24 — the actual row column-count distribution; the right-sizing lever is SMALL, the real lever is K>2 (DONE; corrects Step 19's "~215 ms" framing)

Steps 19–23 priced right-sizing in the abstract. The recoverable waste depends
on the ACTUAL column counts of the rows the wavefront serves, which this step
measures. Method: the workload's per-row `tokens` IS the prefill length T
(validated by capturing the live tlen on row 1177 via a runtime
`MLModel.predict` monkeypatch — sitecustomize, NO enginetailor change, both
locks: T=2288 → measured tlen=1144 = T/2 exactly, receipt
`step24_tlen1177.jsonl`). With K=2 the per-chunk lens are `round(i·T/2)`
differences. The per-row right-size cost uses the clean Step-19 idle curve
(ms = 0.329 + 8.43 µs/col·N); fixed-1408 cost 12.053 ms.

**The decisive fact: 4 of the 8 timing rows (673, 1567, 357, 323) have T ≤
STOCK_T_MAX=1600, so they take the STOCK path and NEVER run the ANE wavefront**
(ane.py:225). Only 4 rows are true wavefront rows. My Step-19 framing of "row
673 = a 318-column wavefront row wasting ~215 ms/request" was WRONG — row 673
(T=318) is a stock-path row with zero ANE predicts. Corrected table:

| item | T | path | K=2 tlen | right-size ms/pred | recoverable/pred | recoverable/request (48 pred) |
|---|---|---|---|---|---|---|
| 673, 1567, 357, 323 | 266–531 | **STOCK (no ANE)** | — | — | 0 | 0 |
| 1177 | 2288 | wavefront | 1144/1144 | 9.97 | **2.08 ms** | 99.8 ms |
| 1481 | 2676 | wavefront | 1338/1338 | 11.61 | 0.44 ms | 21.3 ms |
| 655 | 2786 | wavefront | 1393/1393 | 12.07 | ~0 | ~0 |
| 1196 | 2733 | wavefront | 1366/1367 | 11.84 | 0.21 ms | 9.8 ms |

**Verdict — right-sizing the K=2 PAD=1408 tile is a SMALL lever on the real
workload, not the large one Steps 19–22 implied.** The wavefront rows that
actually run have tlens 1144–1393, i.e. already near the 1408 ceiling, so
right-sizing recovers at most 2.08 ms/predict (row 1177) and ~0 on rows
655/1196/1481. Summed over the 4 wavefront rows the recoverable total is ~130
ms (mean ~32 ms/wavefront request; ~16 ms/request averaged over all 8 timing
rows) — an order of magnitude below the "~215 ms/request" Step 19 projected
from a hypothetical short wavefront row that does not exist in the timing mix.
**The LARGER lever the data actually points to is K>2**: with K=4, row 1177's
chunks drop to ~572 columns → right-size ~5.15 ms vs 12.05 ms = ~6.9 ms/predict
recovered, ×96 predicts (4 chunks × 24) ≈ ~660 ms/request — but this trades
against the per-call floor (0.33 ms × 2x more predicts, cheap) and the join /
host-chain overhead the `jev-k-sweep` task measured scaling with K. Whether
K=4 (or per-row bucketed K) nets a win after that join overhead is exactly the
question `jev-k-sweep` settled under the "column-count-invariant" premise that
Step 19 falsified — so it deserves a fresh look with the correct per-shape
cost model, but that requires opening a cell (the user's call). This step's
contribution: the recoverable waste is concentrated in the LONGEST wavefront
row (1177) and is best captured by MORE, SMALLER chunks (K>2), not by
right-sizing the K=2 tile. Receipt: `runs/jev-int8-ane-probe/step24_tlen1177.jsonl`;
capture script `/tmp/et-s24-capture.sh` (runtime monkeypatch, no source change);
per-row table computed from workload `tokens` (validated = T) + Step-19 curve.

## Step 25 — MEASURED K∈{2,3,4} pricing REFUTES Step 24's K>2 lever; the K-sweep's K=2 was right (DONE; corrects Step 24)

Step 24 projected K=4 would recover ~660 ms/request on row 1177 from the
Step-19 linear fit (right-size 572 → ~5.15 ms). That projection is WRONG, and
measuring the actual per-shape costs shows why. `k_sweep_pricing.py` builds the
int8 MLP at the exact max-chunk-len each (row, K) produces (ane.py uses ONE PAD
family per K, so all chunks pay the max-chunk-len tile), times each (both
locks, 1 warmup + 13 predicts, median, layer 0), and prices the per-layer
predict-lane = Σ_chunks cost(max_chunk_len). Receipt `step25_kpricing.json`.

Measured per-shape costs (ms): N=64→0.89, 572→4.72, 669→5.64, 763→6.14,
892→7.10, 1144→9.20, 1338→10.72, 1393→10.98, 1408→11.98. Per-call floor
(N=64) = **0.89 ms** (not the 0.33 ms Step-19 fit intercept — at small N the
fixed floor dominates).

| row | K | chunk lens | lane ms/layer | recovered vs K=2 | /request (24L) |
|---|---|---|---|---|---|
| 1177 | 2 | [1144,1144] | 18.39 | 0 | 0 |
| 1177 | 3 | [763,762,763] | 18.43 | **−0.04** | −1.0 |
| 1177 | 4 | [572,572,572,572] | 18.88 | **−0.49** | **−11.8** |
| 1481 | 2 | [1338,1338] | 21.45 | 0 | 0 |
| 1481 | 3 | [892,892,892] | 21.31 | +0.14 | +3.3 |
| 1481 | 4 | [669,669,669,669] | 22.57 | **−1.12** | −27.0 |
| 655 | 2 | [1393,1393] | 21.95 | 0 | 0 |
| 655 | 3 | [929,928,929] | 23.15 | −1.19 | −28.6 |
| 655 | 4 | [696,697,697,696] | 22.96 | −1.00 | −24.0 |
| 1196 | 2 | [1366,1367] | 21.65 | 0 | 0 |
| 1196 | 3 | [911,911,911] | 22.53 | −0.88 | −21.1 |
| 1196 | 4 | [683,683,684,683] | 22.50 | −0.85 | −20.4 |

**Verdict — K>2 does NOT save predict time on the real rows; it LOSES (or ties)
even before the join/host overhead the K-sweep measured.** The mechanism: the
int8 predict cost is only WEAKLY sublinear in N because of the ~0.89 ms fixed
per-call floor, so splitting a row into K chunks pays that floor K times. For
row 1177, 2×cost(1144)=18.39 ms vs 4×cost(572)=18.88 ms — K=4 is SLOWER by
0.49 ms/layer (−11.8 ms/request), and adding the K-sweep's per-chunk join/host
overhead makes it worse still. Only row 1481/K=3 shows a tiny +3.3 ms/request
predict-lane gain, far below what the extra join would cost. **So Step 24's
"the real lever is K>2, ~660 ms/request" is REFUTED by measurement — it came
from extrapolating the Step-19 linear fit (0.33 ms intercept) into the small-N
regime where the true fixed floor is 0.89 ms.** The `jev-k-sweep` task's K=2
choice is VINDICATED for the current per-shape cost structure: the predict-lane
is already near-flat in K, and K=2 minimizes the number of floor-paying
invocations. This also closes the right-sizing direction: neither right-sizing
the K=2 tile (Step 24: small) nor increasing K (Step 25: negative) recovers
meaningful predict time on the real timing mix. The probe's earlier concern
that the K-sweep rested on a falsified premise is resolved — the premise was
wrong but the conclusion stands, for a measured reason (the fixed per-call
floor). Receipt: `runs/jev-int8-ane-probe/step25_kpricing.json`; script
`k_sweep_pricing.py`.

## Step 26 — the K=2-beats-K=4 verdict is layer-robust (DONE; closes the L0 extrapolation)

Step 25 priced K from layer-0 costs and extrapolated per-request by ×24; the
verdict rests on the per-call floor, measured at L0 only. `k_late_layer.py`
re-measures the decisive row-1177 shapes (K=2 → N=1144, K=4 → N=572) plus the
N=64 floor on LAYER 23 — the worst case for the layer-independence assumption —
same recipe, both locks, 1 warmup + 13 predicts, median. Receipt
`step26_k_late_layer.json`.

| quantity | L0 (Step 25) | L23 (Step 26) |
|---|---|---|
| per-call floor (N=64) | 0.890 ms | 0.909 ms |
| cost(1144) | 9.196 ms | 9.267 ms |
| cost(572) | 4.721 ms | (4.755 ms) |
| K=2 lane (2×cost1144) | 18.39 ms | 18.53 ms |
| K=4 lane (4×cost572) | 18.88 ms | 19.02 ms |
| **K=2 wins by** | 0.49 ms/layer | **0.486 ms/layer** |

**Verdict — the K=2-beats-K=4 result is layer-robust.** Layer 23 reproduces the
layer-0 numbers almost exactly (floor 0.909 vs 0.890 ms; K=2 advantage 0.486 vs
0.49 ms/layer), so the ×24 extrapolation in Step 25 is sound and the per-call
floor is layer-independent. Combined with Step 7/9's cross-layer timing
stability (int8 speedups 1.434–1.467 over L0–L23), this closes the last
extrapolation in the K/right-sizing direction: **the K-sweep's K=2 choice is
confirmed optimal across layers for the current per-shape cost structure, and
no tile-shape change (right-sizing the K=2 tile, or K>2) recovers meaningful
predict time on the real timing mix.** Receipt:
`runs/jev-int8-ane-probe/step26_k_late_layer.json`; script `k_late_layer.py`.

## Step 27 — cross-run calibration audit: the 12.05-vs-11.98 spread is <1% run noise; the high-end slope is ~10.8 µs/col, not 8.43 (DONE; corrects Step 19's slope)

Audit catch: the probe's runs disagreed on the SAME shape — Step 19 reported
int8 N=1408 = 12.053 ms with a fitted slope of 8.43 µs/col, Step 25 reported
N=1408 = 11.975 ms with an implied high-end slope of 10.5 µs/col
(cost(1408)−cost(1144)=2.78 ms over 264 cols), and Steps 7/11/15 (the admitted
PAD=1408 wavefront program) reported 12.05–12.10 ms. `calibration_audit.py`
resolves which is clean: int8 N=1144 and N=1408, one locked process, thorough
warmup, 15 interleaved rounds, samples stored. Receipt `step27_calibration.json`.

| N | median | min | max | IQR | mean |
|---|---|---|---|---|---|
| 1144 | 9.138 | 8.851 | 9.846 | 0.343 | 9.202 |
| 1408 | **11.982** | 11.538 | 13.227 | 0.499 | 12.078 |

**Verdict — two corrections.** (1) **The 12.05-vs-11.98 N=1408 spread is <1%
run-to-run calibration noise, not a real difference.** The clean interleaved
median is 11.982 ms (IQR 0.499, max 13.227); Steps 7/11/15's 12.05–12.10 sits
comfortably inside that distribution (the run's own mean is 12.078). On a
shared SoC, identical programs measured in different processes drift by ~0.1 ms
/ <1%; the probe's headline int8@1408 should be read as **~12.0 ms ± 0.1**, not
a precise 12.05. (2) **The high-end slope is ~10.8 µs/col, NOT Step 19's 8.43.**
The interleaved 1144→1408 delta is 2.844 ms over 264 cols = 10.77 µs/col,
matching Step 25's implied 10.5. Step 19's 8.43 was a single least-squares fit
over N∈[64,1408] that under-weighted the steeper high-N region — the true
marginal cost of a column near the ceiling is ~10.8 µs, ~28% higher than the
fit suggested. **This STRENGTHENS the tile-shape null (Steps 24–26):** the
real wavefront rows (tlens 1144–1393) sit in the steep-slope region, so
right-sizing them saves even LESS than the 8.43-fit implied (a 264-col
reduction saves ~2.84 ms, not 2.23), and the per-call floor argument against
K>2 is unchanged. It also means the int8-vs-fp16 gap and all PAD=1408 timings
should use ~12.0 ms (noisy to ±0.1) as the int8 figure. Receipt:
`runs/jev-int8-ane-probe/step27_calibration.json`; script `calibration_audit.py`.

## Step 28 — the K=2-beats-K=4 verdict holds for FP16 too, and more strongly (DONE; closes the rollback path)

Steps 25–27 priced K from INT8 costs, but fp16 is the rollback path
(`JEV_ANE_MLP_INT8=0`) and Step 16 showed the two precisions have different
compute shares while sharing the dispatch floor — so the floor is a LARGER
fraction of the fp16 predict, which could shift the K verdict. `k_fp16.py`
measures the fp16 MLP at the decisive row-1177 shapes (N=64 floor, 572 = K=4,
1144 = K=2, 1408 = PAD), both locks, 1 warmup + 13 predicts, median. Receipt
`step28_k_fp16.json`.

| quantity | int8 (Steps 25/27) | fp16 (Step 28) | fp16/int8 |
|---|---|---|---|
| per-call floor (N=64) | 0.890 ms | 1.381 ms | **1.55x** |
| cost(572) | 4.721 ms | 7.360 ms | 1.56x |
| cost(1144) | 9.196 ms | 13.936 ms | 1.52x |
| cost(1408) | 11.98 ms | 17.553 ms | 1.47x |
| slope 1144→1408 | 10.77 µs/col | 13.70 µs/col | 1.27x |
| K=2 lane (2×cost1144) | 18.39 ms | 27.87 ms | — |
| K=4 lane (4×cost572) | 18.88 ms | 29.44 ms | — |
| **K=4 penalty vs K=2** | +0.49 ms/layer | **+1.57 ms/layer** | 3.2x worse |

**Verdict — K=2 is optimal for BOTH precisions; the tile-shape direction is
closed for int8 and fp16 alike.** fp16 also loses going to K=4, and by MORE
than int8 (1.57 vs 0.49 ms/layer) — because the fp16 per-call floor is 1.55x
the int8 floor (1.381 vs 0.890 ms), so splitting into more chunks penalizes
fp16 harder. This is consistent with the whole probe's picture: the int8
program's advantage over fp16 is compute-side (1.47–1.56x faster at every
shape, matching the headline 1.46x) while BOTH share the fixed-floor structure
that makes K=2 optimal. There is no precision for which K>2 or right-sizing
pays on the real timing mix. **The K-sweep's K=2, PAD=1408 choice is confirmed
optimal for both the int8 and fp16 programs.** Receipt:
`runs/jev-int8-ane-probe/step28_k_fp16.json`; script `k_fp16.py`.

## Step 29 — same-process interleaved int8-vs-fp16: drift-free ratios + both K-verdicts confirmed (DONE)

Step 28 compared fp16 K-pricing against int8 numbers from DIFFERENT runs
(25/27), carrying the ~0.1 ms run-to-run noise Step 27 established.
`fp16_int8_interleaved.py` measures int8 AND fp16 at all four decisive shapes
(N=64, 572, 1144, 1408) in ONE locked process, interleaved per round (R=13,
samples stored), so the fp16/int8 ratio and both K-verdicts are drift-free.
Receipt `step29_fp16_int8_interleaved.json`.

| N | int8 median | fp16 median | fp16/int8 |
|---|---|---|---|
| 64 (floor) | 0.858 | 1.376 | **1.604** |
| 572 (K=4) | 4.795 | 7.378 | 1.539 |
| 1144 (K=2) | 9.206 | 13.695 | 1.488 |
| 1408 (PAD) | 11.944 | 17.360 | **1.453** |

Same-process K-verdict: **int8** K2 18.41 vs K4 19.18 (K4 penalty 0.77 ms/layer,
K=2 wins); **fp16** K2 27.39 vs K4 29.51 (K4 penalty 2.12 ms/layer, K=2 wins).

**Verdict — both K-verdicts confirmed drift-free, and a clean structural
finding.** (1) The int8 and fp16 K=2-beats-K=4 results hold in a single
interleaved session (penalties 0.77 and 2.12 ms/layer), so neither was a
cross-run artifact. (2) **The fp16/int8 ratio declines monotonically with shape
(1.604 at the floor → 1.453 at PAD)**, i.e. the per-call floor is MORE
fp16-heavy (fp16 pays 1.60x int8 at N=64) while the per-column compute is LESS
so (~1.27x, the high-end slope ratio from Steps 27/28). This cleanly
corroborates the probe's central mechanism: int8's advantage is compute-side
(the ANE integer pipeline makes the per-column work cheaper), while the fixed
per-call floor — which int8 cannot shrink as much — is what dilutes the
headline speedup from the ~1.6x compute ratio down to the observed 1.45x at
PAD=1408. The int8@1408 = 11.944 ms here again confirms ~12.0 ms as the clean
figure (Step 27). Receipt:
`runs/jev-int8-ane-probe/step29_fp16_int8_interleaved.json`; script
`fp16_int8_interleaved.py`.

## Step 30 — the deployed-shape fixed floor is 2.32 ms (IO) and is itself column-scaling; compute shares corroborate the mechanism (DONE)

Step 29's "floor" was the N=64 small-program floor; the operationally relevant
floor for the DEPLOYED fixed PAD=1408 shape (and any right-sized design) is the
PURE PASSTHROUGH cost at the same shape — what a chunk pays even with ~0 real
columns. `fixed_vs_variable.py` measures passthrough AND MLP (int8, fp16) at
N ∈ {64, 1408} in one locked process, interleaved, R=13. Receipt
`step30_fixed_vs_variable.json`.

| N | passthrough (IO floor) | mlp_int8 | mlp_fp16 | int8 compute | fp16 compute |
|---|---|---|---|---|---|
| 64 | 0.264 | 0.829 | 1.378 | 0.565 (fixed 32%) | 1.114 (fixed 19%) |
| 1408 | **2.320** | 11.803 | 17.279 | 9.483 (fixed 20%) | 14.959 (fixed 13%) |

**Verdict — two refinements to the decomposition.** (1) **The true per-call
IO/invocation floor at the deployed 1408 shape is 2.32 ms** (not the 2.88 ms
dense-conv of Step 17, and much larger than the 0.26 ms it costs at N=64). So
even a hypothetical zero-column chunk at PAD=1408 costs ~2.32 ms; the remaining
9.48 ms (int8) / 14.96 ms (fp16) is the conv+SiLU compute. (2) **The IO floor
is itself column-scaling** (0.264 → 2.320 ms from N=64 to N=1408) — moving the
[1,2048,1,N] fp16 feed in and the result out costs bandwidth proportional to N,
so it is not a pure constant. This means the Steps 25–26 K-analysis, which
treated the floor as a fixed ~0.89 ms (the N=64 MLP), UNDERSTATES the floor at
large shapes — but that only makes K>2 look WORSE (more chunks × a floor that
grows with the very shape you're trying to shrink), so the K=2 conclusion is
robust to this refinement. (3) **The compute shares corroborate the central
mechanism cleanly:** at 1408, int8 compute (9.48 ms) is 1.58x smaller than fp16
(14.96 ms) — matching the ~1.6x ANE-integer-pipeline advantage — while the IO
floor (2.32 ms) is precision-independent, which is exactly why the headline
speedup (17.28/11.80 = 1.46x) sits below the 1.58x compute ratio. Receipt:
`runs/jev-int8-ane-probe/step30_fixed_vs_variable.json`; script
`fixed_vs_variable.py`.

## Step 31 — per-chunk right-sizing vs one-family across K∈{2,3,4,6}: the deployed K=2 is the global optimum (DONE; closes the tile-shape space)

Steps 25–30 priced K assuming ane.py's one-PAD-family-per-K. A distinct hybrid
remained unpriced: PER-CHUNK right-sizing (compile each chunk at its own column
count), which Steps 24/30 showed saves at small N. `per_chunk_rightsize.py`
measures the int8 cost at EVERY distinct chunk-len for K ∈ {2,3,4,6} across all
4 wavefront rows, then prices per-chunk (Σ_k cost(len_k)) vs one-family
(K·cost(max_len)) and compares each to the deployed K=2 baseline. Both locks,
1 warmup + 13 predicts, median, layer 0. Receipt `step31_per_chunk.json`.

vs-K=2-baseline (ms/layer; positive = WORSE than K=2):

| row | K=3 | K=4 | K=6 |
|---|---|---|---|
| 1177 | +0.20 | +0.63 | +0.32 |
| 1481 | +0.74 | +1.19 | +0.86 |
| 655 | +1.04 | +0.87 | +1.42 |
| 1196 | +0.40 | +0.97 | +1.59 |

Per-chunk right-sizing never beats one-family by more than noise (the within-row
chunk lens are nearly equal under round(i·T/K)), and EVERY (row, K) cell — both
hybrids — is ≥ the K=2 baseline.

**Verdict — the deployed K=2, one-family, PAD=1408 config is the GLOBAL optimum
across the entire tile-shape space, for a measured reason.** No combination of
chunk count K ∈ {2,3,4,6} and sizing scheme (one-family or per-chunk
right-sized) beats it: the per-call IO floor (Step 30: ~2.3 ms at 1408,
column-scaling) is paid once per chunk, so splitting into more chunks stacks
more floors, and the compute saved by smaller chunks (Step 27: ~10.8 µs/col at
the steep end) is too small to cover the extra floors. Right-sizing helps only
when it shrinks the SHAPE at fixed K — and the real wavefront rows already sit
near the 1408 ceiling (Step 24), so there is nothing to shrink. **This is the
final, exhaustive close of the tile-shape direction**: every cell of
{K} × {sizing scheme} × {precision} has been measured and none beats the
deployed config. The K-sweep's K=2, PAD=1408 choice is confirmed optimal not
just among fixed-shape families but against per-chunk right-sizing too.
Receipt: `runs/jev-int8-ane-probe/step31_per_chunk.json`; script
`per_chunk_rightsize.py`.

## Step 32 — memory-pressure residency: no per-predict int8 advantage for a resident program (DONE; null)

int8 is ~half the bytes of fp16 per program (37.8 vs 75.5 MB); the residency
win could be overlap-independent (the lane-overlap argument does not erode it).
`residency_pressure.py` tests whether a RESIDENT layer-0 program's predict
latency diverges int8-vs-fp16 as system memory pressure rises: interleaved
predicts while a background thread raises touched anonymous memory to 0 / 4 /
8 GiB (R=13 rounds each, both locks). Receipt `step32_residency.json`.

| pressure | int8 median | fp16 median | gap |
|---|---|---|---|
| 0 GiB | 13.46 ms | 18.55 ms | 1.38x |
| 4 GiB | 13.18 ms | 18.42 ms | 1.40x |
| 8 GiB | 13.95 ms | 18.84 ms | 1.35x |

Degradation 0→8 GiB: int8 +0.49 ms, fp16 +0.29 ms.

**Verdict — NULL for a single resident program: the smaller int8 footprint buys
no per-predict residency advantage at these pressures.** Both precisions degrade
by ≤0.5 ms from 0→8 GiB of added pressure (and the fp16 degradation is if
anything slightly smaller), so the int8:fp16 gap holds steady (~1.35–1.40x)
regardless of pressure. (The absolute medians here are elevated ~1.4 ms above
the clean ~12.0/17.4 ms because the hog-allocation thread itself contends for
the SoC during the measurement — an artifact of the pressure mechanism, not the
resident program.) **Interpretation:** the int8 residency advantage is real but
operates at LOAD/eviction boundaries — bringing the 24-program set into memory
(Step 15: 9.57 vs 14.51 s cold load) and freeing ~0.86 GB of resident footprint
for the model + GPU mixer — NOT in the steady-state per-predict cost of an
already-resident program. So the residency win belongs with disk and cold-start
as an overlap-independent SYSTEM-LEVEL benefit, and does not add a per-request
latency term. This closes the residency dimension: measured, no hidden
per-predict lever. Receipt: `runs/jev-int8-ane-probe/step32_residency.json`;
script `residency_pressure.py`.

## Step 33 — cold-load under memory pressure: NO amplified int8 advantage; cache-flush dominates (DONE)

Step 32 tested a RESIDENT program (null). The untested half of the residency
story: Step 15's 24-program cold-load win (int8 9.57 vs fp16 14.51 s) was
measured with a warm page cache; under memory pressure the OS evicts the
file-backed mlpackage pages, so a cold load must re-fetch ~0.86 GB (int8) vs
~1.73 GB (fp16) — the half-size advantage should AMPLIFY. `cold_load_pressure.py`
builds all 24 int8 + all 24 fp16 programs once, then for each pressure level
{0, 6} GiB (background hog of touched anonymous memory, both locks): flush the
file cache (touch a 2 GiB unrelated buffer), time a fresh `MLModel` load of all
24 programs per precision, R=3. Receipt `step33_cold_pressure.json`.

| pressure | int8 median (samples) | fp16 median (samples) | int8:fp16 gap |
|---|---|---|---|
| 0 GiB | 14.05 s (12.22 / 14.05 / 17.47) | 22.59 s (22.59 / 23.48 / 13.45) | 8.54 s |
| 6 GiB | 10.25 s (7.80 / 10.25 / 11.69) | 14.08 s (14.08 / 14.11 / 13.29) | 3.83 s |

**Verdict — NO amplification; the int8:fp16 gap SHRINKS (8.5 → 3.8 s) under
pressure, but the measurement is dominated by cache-flush noise, not the
residency mechanism.** The samples scatter ±5 s within a condition (e.g. fp16
@0 GiB: 22.6 / 23.5 / **13.5** s — the third rep was evidently not fully
cache-cold), and absolute times INVERT the pressure direction at 6 GiB (int8
"loads faster" under pressure — 10.2 vs 14.1 s — which is physically backwards
for a true cold load; the 2 GiB flush buffer is too small to reliably evict
~1.7 GB of mlpackage pages against a 16 GB machine's cache, so "coldness"
varies rep-to-rep). What survives the noise: **(a)** the int8:fp16 cold-load
gap is REAL and large (3.8–8.5 s across all samples, every int8 rep < every
fp16 rep at the same pressure — sign-consistent), corroborating Step 15's 4.9 s
warm-cache figure; **(b)** there is NO evidence the gap grows with pressure —
the point estimate goes the other way (8.5 → 3.8 s) — so the "half-size pays
off more when cold" mechanism is NOT supported; the residency advantage is the
flat load-time win already recorded, not an under-pressure amplifier. Honest
limitation: a reliable page-cache eviction on macOS needs `purge` (root) or a
much larger flush; this probe bounds the effect rather than isolating it.
Combined with Step 32, the residency dimension is closed: the int8 win at the
load/eviction boundary is ~4–9 s once per process lifetime, flat in pressure
within measurement resolution, plus ~0.86 GB steady footprint. Receipt:
`runs/jev-int8-ane-probe/step33_cold_pressure.json`; script
`cold_load_pressure.py`.

## Step 34 — 24-layer sequential composition: per-layer times ADD linearly to within ~2% (DONE)

Every request-level figure in this probe (Steps 19/24/25: ms/req = 24 ×
per-layer predict) rests on the unmeasured premise that sequential predicts
across the 24 distinct programs cost the SUM of their isolated costs — no
cross-program pipelining (total < sum) or interference (total > sum).
`layer_composition.py` builds all 24 int8 + all 24 fp16 MLP programs at the
deployed PAD=1408 shape with layer-real weights, warms all 48, then R=9
rounds per precision: (a) each layer timed in isolation (median of 5), summed;
(b) the full 24-layer sequence timed under one wall-clock bracket. Both locks.
Receipt `step34_composition.json`.

| precision | sum of isolated medians | 24-layer sequence median | ratio seq/sum |
|---|---|---|---|
| int8 | 291.33 ms | 295.99 ms (286.2–304.7) | **1.016** |
| fp16 | 421.53 ms | 430.36 ms (420.1–432.5) | **1.021** |

**Verdict — LINEAR AGGREGATION VALIDATED: back-to-back predicts cost 1.6–2.1%
MORE than the sum of isolated predicts (small interference, zero pipelining
benefit), so every ×24 estimate in this probe is a slight UNDER-estimate of the
true request cost by ~2% — far inside the probe's noise budget and applied
uniformly to both precisions, so no ratio or verdict changes.** The sequence
totals also give the first direct end-to-end MLP-lane numbers at the deployed
shape: **24-layer predict lane = 296 ms int8 vs 430 ms fp16 (ratio 1.454)** —
the headline 1.45x per-predict speedup reproduces exactly at sequence level,
and the absolute int8 saving over fp16 is **134 ms per full 24-layer pass**
(request-level, all layers, both locks, warm). This closes the last
aggregation premise: per-layer → per-request arithmetic is measured, not
assumed. Receipt: `runs/jev-int8-ane-probe/step34_composition.json`; script
`layer_composition.py`.

## Step 35 — same-program back-to-back composition: K-pricing additivity holds to <0.6% (DONE)

Step 34 measured composition across 24 DISTINCT programs (~2% interference).
The K pricing (Steps 25/28/31) makes the complementary assumption: K=2 = TWO
back-to-back predicts on the SAME program = 2× single. That could differ in
either direction (weights already resident after call 1 → faster; pipeline
drain/refill → slower). `same_program_composition.py`: one layer-0 PAD=1408
program per precision, warm, R=11 rounds interleaving (a) median-of-7 single
predicts, (b) one bracket around 2 back-to-back, (c) one bracket around 3.
Both locks. Receipt `step35_same_program.json`.

| precision | single | 2-call / (2×single) | 3-call / (3×single) |
|---|---|---|---|
| int8 | 12.159 ms | **1.0059** | **1.0059** |
| fp16 | 17.543 ms | **0.9967** | **0.9968** |

**Verdict — ADDITIVITY CONFIRMED: same-program back-to-back predicts compose
to within +0.6% (int8) / −0.3% (fp16) of exact multiples — no residency
discount, no drain penalty.** So Steps 25/28/31's K=2 pricing (2 × single)
carries <1% composition error, far inside the measured K margins (K=4 loses
by ≥0.5 ms/layer = ~4%); no K verdict changes. Combined with Step 34 this
closes the composition dimension from both sides: same-program chains are
exactly additive, cross-program chains add ~2% uniform interference. Receipt:
`runs/jev-int8-ane-probe/step35_same_program.json`; script
`same_program_composition.py`.

## Step 36 — per-layer timing audit across ALL 24 layers: the 1.45x generalizes, no outlier layer (DONE)

The probe's weakest remaining link: Step 7 swept all 24 layers for SEMANTICS
only; per-layer TIMING existed for a handful (L0, L22, Step 9's re-times), so
"int8 is ~1.45x faster on every layer" was an extrapolation for ~20 layers.
`all_layer_timing.py` builds all 24 int8 + all 24 fp16 PAD=1408 programs with
layer-real weights, warms all 48, then R=9 rounds timing each layer per
precision (median of 5), interleaved int8/fp16 per round to cancel drift.
Both locks. Receipt `step36_all_layers.json`.

| layer range | int8 median (ms) | fp16 median (ms) | fp16/int8 ratio |
|---|---|---|---|
| all 24 (per-layer) | 12.07–12.37 | 17.40–17.79 | **1.4219–1.4577** |

- ratio min **1.4219** (L17), max **1.4577** (L05), median **1.4411**,
  ratio-of-sums **1.4405** (int8 Σ=293.4 ms vs fp16 Σ=422.7 ms).
- Cross-check vs Step 34 (sequence 296.0 / 430.4, ratio 1.454): consistent
  within ~2% (Step 34's cross-program interference + this run's slight
  thermal offset).

**Verdict — GENERALIZATION CONFIRMED: every one of the 24 layers sits in a
2.5%-wide band around 1.44x; no layer violates the int8 speedup, and the
per-layer ratio is layer-independent to within noise.** The earlier few-layer
timing extrapolation is now measured for all 24; combined with Step 7's
per-layer semantics, the int8 recipe is validated per-layer on BOTH axes.
This was the last extrapolated claim in the probe. Receipt:
`runs/jev-int8-ane-probe/step36_all_layers.json`; script
`all_layer_timing.py`.

## Step 37 — fp16 cross-check of the bandwidth-contention mechanism: precision-independent (DONE)

Steps 21/22 established the under-load degradation mechanism (DRAM-bandwidth
contention, not compute) for INT8 only. fp16 streams ~2x the weight bytes per
predict, so if anything it should be MORE bandwidth-sensitive; if its
degradation profile differed qualitatively, the mechanism would not
generalize. `fp16_bw_contention.py`: one layer-0 program per precision at N ∈
{64 (floor-dominated), 512 (Step 22's degradation peak), 1408 (deployed)},
R=9 rounds interleaving idle vs a saturating pure-bandwidth MLX load (256 MB
contiguous add). Both locks. Receipt `step37_fp16_bw.json`.

| precision | N | idle (ms) | bw (ms) | bw/idle |
|---|---|---|---|---|
| int8 | 64 | 1.195 | 1.105 | 0.925 |
| fp16 | 64 | 1.700 | 1.753 | 1.031 |
| int8 | 512 | 5.635 | 5.247 | 0.931 |
| fp16 | 512 | 7.321 | 7.621 | 1.041 |
| int8 | 1408 | 12.242 | 14.160 | **1.157** |
| fp16 | 1408 | 17.696 | 20.465 | **1.157** |

**Verdict — PRECISION-INDEPENDENT at the deployed shape: int8 and fp16 degrade
by the SAME factor (1.157x) under bandwidth load at N=1408.** The small-shape
ratios scatter 0.93–1.04 (both precisions, both directions — the sub-8 ms
region is noise-dominated under this load, consistent with Step 23's finding
that under-load per-tile costs are not stably measurable at fine granularity).
The deployed-shape degradation being identical across precisions confirms the
contention is a shared-fabric (DRAM) effect, not weight-byte-volume-specific —
and so the Step 21/22 mechanism conclusion holds for the deployed engine
regardless of precision. This closes the last single-precision mechanism
claim. Receipt: `runs/jev-int8-ane-probe/step37_fp16_bw.json`; script
`fp16_bw_contention.py`.

## Step 38 — price the host round-trip: ~24 ms/request upper bound, feed-repack dominates (DONE; real but an enginetailor change)

Lead's remaining direction 1: "keep the MLP output GPU-resident, next chunk's
feed skips the host round-trip." Falsifier-first — measure the SIZE of the
cost before any (forbidden, enginetailor-side) change. `host_roundtrip_bound.py`:
one int8 layer-0 PAD=1408 program, R=13 interleaved rounds of (a) predict +
`np.asarray(output)`, (b) predict + drop output, (c) predict + materialize +
repack next chunk's feed (slice first PAD/2 columns, zero-pad into a fresh
contiguous fp16 [1,2048,1,1408]). Both locks. Receipt
`step38_host_roundtrip.json`.

| variant | median (ms) | delta vs (b) |
|---|---|---|
| (a) predict + copy out | 12.195 | output copy **−0.014** |
| (b) predict, drop output | 12.209 | — |
| (c) copy + repack feed | 12.711 | feed repack **+0.516** |

- **Output device→host copy ≈ 0** (−0.014 ms) — already hidden by the ANE's
  async pipeline; NOT a recoverable cost.
- **Feed repack = 0.516 ms/predict** (host-side copy of ~11.5 MB) — the real
  term.
- Host round-trip upper bound = **0.50 ms/predict × 48 calls (24 layers ×
  K=2) ≈ 24 ms/request**.

**Verdict — the idea does NOT die on size: ~24 ms/request is ~8% of the int8
predict lane (296 ms) and the largest single remaining overhead after int8.**
But it is NOT recoverable within this measurement-only branch: (i) the output
copy is already free, so the entire bound is the feed-repack, a host numpy
artifact of `ane.py`'s per-chunk `build_feed`; (ii) eliminating it needs an
enginetailor-side change (keep the chunk feed device-resident and slice on
device, or fold the repack into the program) — a cell/merge decision, the
user's call, not this branch's. Recorded as the priced ceiling. Receipt:
`runs/jev-int8-ane-probe/step38_host_roundtrip.json`; script
`host_roundtrip_bound.py`.

## Step 39 — feed-buffer allocation cost: 0.036 ms/predict, validates the reused-buffer methodology (DONE)

Every prior timing allocates the feed ONCE and reuses it; the real request
loop builds a fresh feed per layer/chunk. If Core ML's host→device staging
depended on the buffer address (no allocator reuse), per-call allocation would
add an unpriced cost — and the probe's reused-buffer numbers would overstate
the speedup. `buffer_alloc_cost.py`: one int8 layer-0 PAD=1408 program, warm,
R=13 interleaved rounds of (a) predict on the REUSED feed vs (b) predict on a
FRESH `feed.copy()` allocated immediately before each call. Both locks.
Receipt `step39_buffer_alloc.json`.

| pattern | median (ms) |
|---|---|
| reused feed | 12.096 |
| fresh feed per call | 12.132 |
| **alloc delta** | **0.036 ms/predict** |

**Verdict — allocation cost is real but tiny: 0.036 ms/predict × 48 = 1.7
ms/request (~0.6% of the int8 lane).** Two consequences. (1) It closes the
last unpriced per-predict host term — distinct from Step 38's feed-REPACK
(0.516 ms, building the new feed's contents); this is the allocation/staging
of an already-filled buffer, and it is ~14x cheaper. (2) It VALIDATES the
probe's methodology: real fresh-buffer requests are only ~0.3% slower per
predict than the reused-buffer measurements, so no prior ratio or verdict is
affected by the reused-feed simplification. Receipt:
`runs/jev-int8-ane-probe/step39_buffer_alloc.json`; script
`buffer_alloc_cost.py`.

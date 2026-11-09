---
slug: minicpm5-wf-fp16-cachefit
verdict: MEASURED
gate: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pre_rotation_swapout_pages
metric_before: 0
metric_after: 31120
metric_direction: lower
metric_level: L1
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: fp16-ane-mlp
fp8_baseline_attr:
recipe_outcomes: ane-resident-mlp-gain-needs-unified-memory-headroom=REVISED
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: OPEN_BLOCKED
direction_reason_code: MEASURED_STOP
direction_reason: Round-29 complement run owning the owner's two step-2 residency questions while the sibling run (ticket wavefront-gate-fix-308cdc2ecb69, runs/minicpm5-wf-probe-8/) owns the attribution table and configuration search. Question 1, the one probe-5 named and the owner prioritized: does lowering the MLX buffer-cache limit give 42 fp16 ANE programs enough uncompressed room to hold zero swapouts through timing? Measured NO at two ladder points for the mechanism that matters: with the engine resident and all 42 fp16 programs loaded (loading itself is clean, zero swapouts at every point), the first-touch rotation swaps +32,012 pages (0.49 GiB) at a 256 MiB cache limit and +31,120 pages (0.47 GiB) at 64 MiB, reproducing the owner-measured +138,688-page timing-stage failure at 1 GiB. The cache limit is irrelevant: the programs compete with the machine's whole reclaimable pool (~0.1-0.2 GiB after loads), not with the MLX cache. Question 2: how many fp16 programs CAN rotate swap-free -- the operative fit bound for hybrid placement. Ascending cumulative rotation sweep separates first-touch from steady state: 20 programs clean on both, 25 clean in steady state but with a 7,304-page first touch, 30 over the guard. AMENDED 2026-11-10 after owner review: an earlier revision concluded all-fp16 was not timeable on this machine; that over-reached, because this run measured first-touch, not steady state. The sibling's paced-load, phase-separated 42-program run measured steady state swapout-flat at -27.92% (1921.7 vs 2666.0 ms), and the owner's K=20/K=25 three-arm interleaved runs measured zero swapouts end-to-end at -11.22%/-15.22% and -17.01%/-18.54%. The corrected boundary: K=20 conservative, K=25 pressure-dependent (clean in the owner's run, first-touch paging in this one), K=42 deployment-shaped only (no co-resident large allocations).
direction_evidence: RESULT.md,READING-RULES.md,runs/minicpm5-wf-fp16-cachefit/evidence/residency-256mib.json,runs/minicpm5-wf-fp16-cachefit/evidence/residency-64mib.json,runs/minicpm5-wf-fp16-cachefit/evidence/rotation-fit.json
direction_reopen_trigger: Settled by the sibling's GO (runs/minicpm5-wf-probe-8/RESULT.md): the deliverable configuration is 42 fp16 programs with the five 2^8-overflow layers re-scaled per layer, loaded paced, timed in steady state. This run's residual contributions are the guard (wf_fp16_guarded.py), the cache-limit verdict, and the K-budget curve for deployments that cannot hold 42: K=20 conservative, K=25 boundary, both measured at zero swapouts by the owner.
summary: Measured the owner's step-2 priority experiment dead at two ladder points: one first-touch rotation of the 42 fp16 ANE programs swaps ~0.5 GiB at both 256 and 64 MiB MLX cache limits, because the programs compete with the machine's whole reclaimable pool, not the MLX cache. The rotation-fit sweep prices the hybrid budget: 20 fp16 programs rotate fully clean, 25 clean in steady state but pressure-dependent on first touch, 30 over the guard. Amended after owner review to separate first-touch from steady state: the sibling's paced-load phase-separated run holds all 42 in steady state at -27.92%, and the owner's K=20/K=25 interleaved runs hold zero swapouts at -11.2%/-15.2% and -17.0%/-18.5%.
---

# MiniCPM5-2B/M4 — can fp16 ANE programs be timed at all, and how many fit? — RESULT

Archive-only measurement. No runtime source changed. This is the
round-29 complement run; the sibling run
`runs/minicpm5-wf-probe-8/` (ticket `wavefront-gate-fix-308cdc2ecb69`)
owns the per-layer attribution table and the configuration search. The two
tickets discovered each other mid-flight and divided rather than duplicate;
the division is recorded here because the receipts cross-reference.

## The two questions, and why they are the ones that matter

Owner step-2 (2026-11-09, issue #252) ruled the fp16 staged timing **void**:
+138,688 swapout pages during the timing stage of a run whose load stage was
clean. It named two next steps:

1. **probe-5's pending experiment** — "调低 MLX cache limit，给 42 个程序留未压缩的空间再跑"
   (lower the MLX cache limit so the 42 programs get uncompressed room). It
   was originally proposed to recover int8's +6.82% rotation cost; for fp16
   it decides *whether fp16 can be timed at all*.
2. **The inverted attribution** — find which layers can move back to int8 (or
   to the GPU) to shrink the resident set, owned by the sibling run.

This run measures 1, and then the quantity any shrink has to respect: how
many fp16 programs can *rotate* at zero swapouts.

## Environment

- Apple M4, 16 GiB, idle apart from this run and the sibling's (serialized by
  both Metal locks via `orchestrate.lock_run`).
- Interpreter `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`,
  mlx 0.32.3, mlx-lm 0.32.0, coremltools 9.0.
- fp16 programs: the owner's step-1 builds, 42 × 75,517,159 bytes,
  `f16-L{00..41}-T1024.mlmodelc`, each size-guarded ≥ 1.8× the int8 size so
  an int8 program cannot masquerade as fp16 (the owner's mirror guard).
- The guard the owner's step-2 ruling requires and the inherited staged
  script lacked: swapouts read after *every* stage including timing, with any
  growth past 1024 pages voiding the run (`scripts/wf_fp16_guarded.py`).

## Result 1 — the MLX cache limit does not change first-touch paging, measured twice

Engine resident (full model touched, MLX cache cleared), 42 fp16 programs
loaded one at a time with one charging predict each, then one pre-rotation
pass (one predict per program) — the first touch each program's pages get
after being compressed at load:

| cache limit | after loads: wired / stored_compressed / reclaimable | swapouts during loads | first-touch rotation: swapout delta |
|---|---|---|---|
| 1024 MiB (owner's staged run, step-2) | 4.39 / 5.20 / 0.119 GiB | 0 | (+138,688 over the full timing stage — void) |
| 1024 MiB (sibling all_f16) | 4.84 / 6.40 / 0.091 GiB | 0 | `swapouts_flat: false`, +199,916 over its run |
| **256 MiB** | 4.19 / 7.45 / 0.244 GiB | **0** | **+32,012 pages (0.49 GiB), 0.92 s** |
| **64 MiB** | 5.13 / 6.68 / 0.090 GiB | **0** | **+31,120 pages (0.47 GiB), 0.55 s** |

Two ladder points, 4× apart in the cache limit, produce the same swap within
measurement noise. The cache limit is not what the programs compete with.

**Mechanism.** Loading is comfortable precisely because the programs go into
the *compressor* (stored_compressed reaches 6.7–7.4 GiB); a mapped program is
not a resident one. The moment the schedule touches each program once, its
~116 MB (median wired increment; probe-4 measured the same 116.3 MB) is pulled
back into wired — one rotation is ~2.5 GiB of wired growth (4.19 → 6.68 GiB)
against 0.09–0.24 GiB of reclaimable pages. macOS pays for that with the only
remaining source: swapping dirty anonymous pages to disk, ~0.5 GiB per
first-touch pass. The MLX buffer cache (0.06–1 GiB)
is an order of magnitude too small to matter to this arithmetic.

This also explains why int8 survives the same schedule (probe-5: zero
swapouts): 42 int8 programs decompress to ~1.6 GiB, not ~4.9 GiB, and a
rotation's ~1.6 GiB churn fits in the pool fp16 overflows.

**What this run did NOT measure (correction, 2026-11-10, owner review on PR
#257).** The +32,012/+31,120 figures are **first-touch**: one predict per
program right after the compressed load. This run did not measure the
*steady state* of a 42-program rotation, and an earlier revision of this
receipt's "all-fp16 is not timeable on this machine" said more than its
data. Two measurements after this one bound the steady state:

- **Sibling probe-8** ran the 42-program (5 layers re-scaled) wavefront with
  paced loading (0.2 s per program) and phase-separated arms: the first
  wavefront after load pays a one-time ~+17k-page decompression (+0.75 s),
  then 7 steady-state rounds are swapout-flat, giving **1921.7 ms vs
  2666.0 ms production = −27.92%** on the English cell. Steady state at 42
  holds **when the process holds no other large allocation at the same
  time** — a deployment-shaped condition, not one a three-arm interleaved
  measurement satisfies.
- **The owner's K-budget runs** (this script, `gpu` placement added,
  256 MiB, three arms interleaved, 18 guard samples): with only 20 or 25
  programs resident, swapouts stayed at exactly zero **including the
  first-touch pass** — pre_rotation delta 0 at both K.

probe-5's pending experiment is nonetheless settled for its purpose: the
cache limit is not the lever for residency at any K. (It was never run for
int8 either; int8's rotation cost is bounded at ~1.2 points end-to-end by
probe-6 and is not worth it.)

## Result 2 — rotation-fit: the fp16 program budget, and it is pressure-dependent

Same process, engine resident (wired 3.76 GiB), all 42 fp16 programs mapped.
For ascending k, one settling pass then two measured passes over programs
0..k-1, swapouts read across the measured passes (`evidence/rotation-fit.json`).
The sweep separates **first-touch** (cumulative `swapout_delta`, includes the
settling pass) from **steady state** (`pass_delta`, the measured passes):

| rotating programs | first-touch (cumulative) | steady state, 2 passes |
|---|---|---|
| 10 | 0 | 0 |
| 20 | 0 | 0 |
| 25 | +7,304 pages | +624 pages (~5 MB/pass) |
| 30 | +17,900 pages | +1,424 pages (~11 MB/pass) — ceiling, guard fired |
| 42 (Result 1, both cache limits) | ~+31,500 pages | not measured here; flat in the sibling's phase-separated run |

**The boundary is pressure-dependent, not a fixed k.** The owner's K=25 run
(three arms interleaved, same 256 MiB, same guard) read **zero** swapouts
end-to-end, first-touch included, on the same k where this sweep read a
7,304-page first touch — the machine's reclaimable pool differed between the
two nights' runs. K=20 is the largest value that has now been clean in two
independent runs (this sweep and the owner's); K=25 is the boundary.

The owner's three-arm interleaved timings at zero swapouts, 6 rounds, guard
on every reference, check and round (`kbudget-k20/k25/staged.json`):

| config | ANE lane | en vs full | zh vs full |
|---|---|---|---|
| K=20 fp16 + 22 GPU | 557.6 ms | **−11.22%** (full 2665.0, wf 2366.1) | **−15.22%** (2816.1 / 2387.6) |
| K=25 fp16 + 17 GPU | 656.0 ms | **−17.01%** (2681.6 / 2225.4) | **−18.54%** (2820.6 / 2297.6) |
| K=42 fp16 (sibling, phase-separated) | 1107.3 ms | **−27.92%** (2666.0 / 1921.7) | — |

Three things fall out of the same receipts:

- The ANE lane scales with K (557.6 / 656.0 / 1107.3 ms ≈ 20 / 25 / 42):
  moving a layer's MLP back to the GPU removes its ANE time one-for-one.
- `attn_wait_after_predict` collapses 4.43 ms (42) → 0.16 (K=20) / 0.27
  (K=25): below 42 programs the ANE stops being the lane the GPU waits on;
  the GPU-resident MLPs are the binding side, so **in-budget headroom exists**
  — the budget, not the schedule, is what costs the missing points.
- The numerics improve monotonically as ANE layers come off (owner's
  measurements): logits max abs 6.59 (42 ANE) → 0.56 (25) → 0.52 (20),
  top-1 intact on both long cells — one more line for "the error is the ANE
  MLP path, accumulated per layer".

So the deliverability curve is: **K=20 conservative (−11.2% / −15.2%), K=25
boundary (−17.0% / −18.5%), K=42 only in deployment shape (−27.9%, paced
load, no co-resident large allocations).** A production engine does not run
a `full` control arm, so the 42-program case is defensible for deployment;
what it cannot claim is a controlled three-arm timing on this machine.

## What this changes for the direction

- **all-fp16**: semantics pass (owner step-1: 15/16 token-identical to
  `gpu_k2`, both long cells correct; sibling `all_f16`: en tf 42/42, zh tf
  29/33, readable; sibling `f16_rs5` re-scaling the 2^8-overflow layers
  L01/L07/L08/L40/L41 lifts zh to 32/33 — the sibling's reading: the one zh
  mismatch is baseline's own pre-existing divergence, predicting the
  registered gate at baseline's own 430/433). Residency: **not closed —
  regime-dependent.** It pages on first touch everywhere measured, and in
  a three-arm interleaved measurement it keeps paging (owner's void run);
  in the sibling's paced-load, phase-separated regime its steady state is
  swapout-flat at −27.92%. Deployment is the second shape.
- **The hybrid budget is measured.** K=20 is clean across independent runs
  (−11.2% / −15.2%), K=25 is the pressure-dependent boundary (−17.0% /
  −18.5%). The gain scales with the ANE share, and the sibling's
  attribution table says which layers an ANE slot is worth spending on —
  its int8 substitution is dead (no layer's int8 is inside the op-level
  budget; 27 of 42 saturate outright), so the only mixing left is
  fp16-on-ANE versus GPU, which is exactly the curve above.

## Addendum 2026-11-10 — owner step-4: the registered gate per K, and two corrections

After this receipt's amendment, the owner measured the **registered gate**
(`enginetailor.models.minicpm.gate`, its own scorer) on nested K-budget maps,
all at 256 MiB, zero swapouts across 48 guard samples per run, each arm
reproduced (`gate-k{20..25}/gate.json`):

- **K=20–24: PASS 431/433** (zh 169/171, en 262/262). **K=25: FAIL 429/433**
  (zh 167/171). K=20 and K=25 re-runs reproduce exactly.
- **The pass rests on one exactly-tied token.** Baseline's own zh margin is
  exactly 0 (168/171 against the 168 floor); every wavefront difference lands
  on `retrieve-zh-exception`, one token per run. The owner then measured that
  the deciding step (22) is an **exact tie** in the production logits
  (`由于` vs `无法`, equal values; the production choice is the argmax
  minimum-index convention, not a model preference), one of 2 exact ties in
  the zh corpus and 5 in en. K=24→25 flips the verdict with the perturbation
  magnitude essentially unchanged (0.516 → 0.5625). The owner deferred
  "pass → implementation plan" on exactly this ground — a product line
  resting on a tie-break — and named the two ways to settle it (grow the zh
  corpus, or a divergence-inside-model-uncertainty criterion).
- So the budgets read together as: **gate budget 24** (this addendum),
  **residency budget 20 conservative / 25 boundary** (Result 2). They are
  different axes: the gate binds on numerics per layer, residency on
  decompressed bytes per program.
- 12-round timings (owner, all zero-swapout): **K=24 — the largest
  gate-passing budget — en −20.28% CI [19.60, 22.47], zh −17.64% CI
  [16.26, 19.36]**; K=20: en −16.2% CI [13.3, 19.4], zh −15.4% CI
  [13.9, 17.5]. The `full` arm is the drifting side
  (+5.6% across two independent runs; wavefront stable to 0.1–0.3%), and
  the owner demonstrated `max/min` tightens monotonically with rounds and
  should be replaced by IQR/median as the contamination statistic.
- **Step-5 replaces the decision metric with a calibrated one.** Zero
  points measured first: `rerun` and `pinned_split` are bit-identical
  433/433. The reference noise floor — the same MLP computed in fp32, the
  error the production bf16 path already carries — reads rel-RMSE median
  0.0285 / max 0.0588 / max abs 1.595 and moves **5** gate tokens. On that
  ruler **K=20 and K=24 sit at 1.03× / 1.05× median and 0.90× / 0.82× max
  abs — inside the reference noise floor** — and each flips exactly one
  token, the same exact tie the floor arm itself flips. The verdict no
  longer rests on the tie-break. The same measurement found that 2 of
  baseline's 3 zh mismatches vanish under the fp32-MLP floor arm: the
  "zero zh margin" is ~2 tokens of bf16 noise, not a model boundary.
  Separately, the 42-layer fp16 read (10.28× floor) is attributable to the
  five known saturated layers (L1/7/8/40/41), not to fp16 accumulation —
  the owner corrected their own earlier monotone reading here.
- **The int8 arm is retracted, and the reason is not precision.** The
  owner's corrected 42-layer census (counting non-finite outputs as
  failures, after `nan < 0.99` silently passed 4 CPU-side layers):
  **int8 has 19 ANE-only failures** — CPU correct (rel-RMSE 0.015–0.031,
  probe-6's single-layer figure), ANE wrong (rel-RMSE 58–486,
  reproducible across a recompile) — and **fp16 has exactly 1** (L8).
  The other 4 bad layers (L1/7/40/41) fail on **both** execution units
  with non-finite outputs: that is feed-scale saturation at the fixed 2^8
  (the high-input-RMS layers, RMS 5.6–11.8), a calibration defect with a
  known fix (probe-8's per-layer scale refit), not an ANE defect.
  Per-channel int8 MLP programs do not execute reliably on this machine's
  ANE — a precondition failure, not a budget failure — and the byte-size
  guard cannot see it (same bytes, wrong numerics); the discriminator is
  a per-layer correlation census on real activations with the runtime's
  own compute unit (finite-first: threshold comparisons must reject NaN
  before comparing). All 24 layers used by K=20/K=24 pass the census
  (fp16 rel-RMSE 0.0026–0.0049, corr ≥ 0.99999), so the fp16 conclusions
  stand; the int8 gate/noise readings are withdrawn, never a measurement
  of quantization quality.
- **Correction this receipt inherits:** earlier receipts (probe-2/5, and
  Result 1's table here) call `gpu_k2` bit-exact against production. The
  owner's pin-transparency check measured the pinned k/v path as **not**
  bit-transparent (padding to 1025 rows moves the low bits; 42/42 KV layers
  differ). `gpu_k2` remains a valid **top-1** control (433/433 against
  `full` in all six gate runs); the earlier bit-exact statements compared
  two arms that were both pinned. Nothing in this receipt's timing claims
  relied on bit-level transparency — the schedule's own numbers are
  wall-clock — but the label is corrected here.

## Not claimed

- **That 42 fp16 programs cannot be timed.** The first-touch paging this run
  measured is real, but the steady state at 42 was measured by the sibling
  (phase-separated, paced load) as swapout-flat. What this run bounds is the
  regime with co-resident control arms, which is what an interleaved
  three-arm measurement needs and a production engine does not.
- **That all-fp16's win is any number measured here.** The −27.92% is the
  sibling's steady-state figure; the K=20/K=25 figures are the owner's. This
  run contributed the guard they were measured under, the cache-limit
  verdict, and the rotation-fit boundary.
- **That the cache limit never matters.** It does not decide fp16 residency;
  it was not re-tested for int8 (not worth it, probe-6).
- **The attribution table and configuration choices.** Sibling-owned; cited
  here only where this run's bounds constrain them.
- **The k boundary as a constant.** It moved between two runs on the same
  machine at the same k; K=20 is the value that has been clean twice.

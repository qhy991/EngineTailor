---
slug: oasis-gemm-tile-occupancy-cublaslt-enumeration
verdict: STOP
gate: PASS
cell: oasis-b200
metric_level: L2
gate_module: omoe.gate_oasis
precision: bf16
metric_name: ms_per_frame_saturated
metric_direction: lower
metric_before: 28.70
metric_after: 28.70
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none — the shipped `graph` tip is bit-for-bit AND kernel-for-kernel unchanged; 200-frame gate re-run on it PASSES at rel-L2 0.000e+00
direction_id: oasis-gemm-tile-occupancy-cublaslt-enumeration
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: "The four M=144 block GEMMs are NOT far from roofline once the roofline is measured instead of quoted. A cold-L2 single-launch copy_ on this B200 reaches only 1.53/3.06/3.49 TB/s at 2/6/8 MiB and 6.42 TB/s at 512 MiB, so the incumbents sit at 1.15x-1.97x of a pure memcpy of their own ncu-measured DRAM traffic, not the 4-10x that 10-29% of 8 TB/s implied. Making all four as fast as a memcpy — physically impossible — is worth 1.584 ms/frame (5.51%), barely at the 1.434 ms bar. A 2,792-point cuBLASLt enumeration (heuristic + explicit tile/stages/split-K/cluster over both operand layouts) found exactly one exact improvement, worth 0.248 ms/frame device and +0.81% e2e. The vendor heuristic is already right at these shapes."
direction_evidence: runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/bandwidth-floor.json, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/gemm-roofline.json, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/ncu-gemm-incr.txt, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/cublaslt-sweep.json, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/cublaslt-enumeration.json, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/kernel-profile-tip.json, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/kernel-profile-ab.json, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/paired-ab.json, runs/oasis-gemm-tile-occupancy-cublaslt-enumeration/evidence/gate-200f-graph_gemm.log, RESULT.md
direction_reopen_trigger: "A lever that changes BYTES PER LAUNCH, not which CTA owns which output element: a lossless fp16 re-encoding of the projection weights, or a structural change giving two projection sites a shared input the way the 33 adaLN heads had one. Not fp8/int8 (per-op rounding, closed on a feedback rollout), and not another tile sweep — the explicitly configurable cuBLASLt space was exhausted at 0.437x-0.613x of the incumbent."
recipe_outcomes: vendor-gemm-reshape-problem-not-substitute-kernel=DID_NOT_HOLD; walloss-b200-m32-gemm-portfolio=HELD; ceiling-estimates-expire-when-the-tip-moves=HELD; autoregressive-rollout-compounds-fusion-drift=HELD; feedback-rollout-gate-length-must-match-production=HELD
summary: "STOP with the roofline. The 22.8%-of-tip GEMM bucket is real but is NOT recoverable headroom: measured against a single-launch transfer-size roofline rather than an 8 TB/s datasheet figure, the four incumbents run at 1.15x-1.97x of a pure memcpy. 2,792 cuBLASLt configurations yielded one exact 0.248 ms/frame improvement (+0.81% e2e, 5% bar). Shipped OFF as `graph_gemm`; the tip is unchanged."
---

# RESULT — `oasis-gemm-tile-occupancy-cublaslt-enumeration`

**VERDICT: STOP** (`TESTED_STOP` / `CEILING_BELOW_BAR`). The direction's question —
*"are these four GEMMs tile/occupancy bound at `M=144`, and is a faster exact
vendor algorithm available?"* — is answered **no** and **no**, with numbers.

One exact candidate was built, gated and measured anyway, because a projection
is not a measurement. It is **+0.81%** against a **5%** bar and is shipped
**off** (`graph_gemm`). The `graph` tip is bit-for-bit and kernel-for-kernel
unchanged.

## 0. Contract ambiguity (recorded as instructed)

`benchmark_command` is `python -m omoe.bench_oasis --num-frames 200
--ddim-steps 10 --repeats 5 --warmup 2` with **no `--path`**, and
`bench_oasis`'s default is `--path oracle`. Run verbatim it measures the eager
oracle: **607.45 ms/frame** (median of 5, min 603.81 / max 610.32) —
`evidence/bench-baseline.log`. The `win_bar` cites the 28.689 ms tip, which is
the `graph` arm. Every number below therefore uses `--path graph` (or the
round-blocked `--ab`), and the verbatim oracle run is kept as the arc anchor
(612.48 eager → … → 28.689).

Tip reproduced: **28.73 ms/frame** (median of 5, span 0.11), vs the declared
28.689 — **+0.15%**, inside the 2%/5 ms noise budget.
`evidence/bench-tip-graph.log`.

## 1. Deliverable 1 — re-verified attribution at `a6e5095f` (TASK §0)

`evidence/kernel-profile-tip.json`, 20 timed graph replays per body.
Device **28.038 ms/frame** over **5,349 launches/frame**; `fill` 9.532 ms/frame
at 552 launches/fwd, `incr` 2.056 ms/run × 9 = **18.506 ms/frame** at 533
launches/fwd (3.86 µs/kernel).

| kernel (`incr`, 32 launches/fwd) | ms/frame | µs/launch | site | §2 said |
|---|---:|---:|---|---:|
| `nvjet_sm100_hsh_24x64_64x16_4x1_v_bz_bias_TNN` | 2.379 | 8.26 | `mlp.fc2` | 2.398 |
| `nvjet_sm100_hsh_64x80_64x16_2x2_2cta_h_bz_bias_TNT` | 1.523 | 5.29 | `mlp.fc1` | 1.510 |
| `nvjet_sm100_hsh_64x48_64x16_2x1_2cta_v_bz_TNT` | 1.404 | 4.87 | `to_qkv` | 1.379 |
| `nvjet_sm100_hsh_64x16_64x16_2x1_2cta_v_bz_bias_TNT` | 1.254 | 4.36 | `to_out` | 1.252 |
| **total** | **6.560** | | | **6.539** |

**§2 survived re-measurement at the new tip: +0.3%.** Both the ms/frame figures
and all four kernel→site mappings are confirmed. 6.560 ms/frame is **22.8%** of
the 28.73 ms tip, exactly as the contract said.

**How the mapping was resolved** (TASK §0 forbids inferring it from tile shape,
launch count or cost — and note every one of these runs at `2 × depth = 32`):

1. **Isolated replay on real operands.** `evidence/capture_gemms.py` hooks all
   128 `nn.Linear`s under `dit.blocks` and records the exact input tensor
   (shape, stride, contiguity) and weight each site receives, replaying both
   captured bodies eagerly with `ContextRuntime.mode` set as the dispatch sets
   it. Replaying each captured operand set in isolation reproduces exactly the
   kernel the graph profile attributes to it (`evidence/gemm-roofline.json`).
2. **A causal name-carrying probe.** Enabling the transposed-weight layout on
   *precisely* those four site classes changed *precisely* those four kernel
   lines in the in-model profile from `T?T`/`TNN` to `N?T`, and nothing else
   (`evidence/kernel-profile-ab.json`). A coincidental mapping cannot do that.

Measured shapes, both bodies, all contiguous inputs: `to_qkv` 1024→3072 no bias,
`to_out` 1024→1024, `fc1` 1024→4096, `fc2` 4096→1024; `M = 144` (`incr`,
`T=1`) and `M = 4608` (`fill`, `T=32`); `s_*` and `t_*` identical.

## 2. Deliverable 2 — the roofline, which dispositions the direction (TASK §4.2)

### 2a. The control the campaign was missing

Every headroom figure in this campaign is a percentage of **~8 TB/s**. Before
using it I measured what one launch can actually do on this part: a perfectly
coalesced `copy_`, cold L2 (enough distinct buffers that no launch finds its
bytes in the 126 MiB L2), timed under graph replay. `evidence/bandwidth-floor.json`.

| bytes/launch | µs | achieved | % of 8 TB/s |
|---:|---:|---:|---:|
| 2 MiB (`to_out` w) | 2.737 | 1.53 TB/s | 19.2% |
| 6 MiB (`to_qkv` w) | 4.106 | 3.06 TB/s | 38.3% |
| 8 MiB (`fc1`/`fc2` w) | 4.812 | 3.49 TB/s | 43.6% |
| 16 MiB | 7.414 | 4.53 TB/s | 56.6% |
| 32 MiB | 12.757 | 5.26 TB/s | 65.8% |
| 128 MiB | 44.457 | 6.04 TB/s | 75.5% |
| 388 MiB (batched adaLN w) | 127.436 | 6.39 TB/s | 79.8% |
| 512 MiB | 167.165 | 6.42 TB/s | **80.3%** |

Two independent errors were hiding in "% of peak":

* **the attainable peak is 6.42 TB/s, not 8.0** — even at half a gigabyte per
  launch, so every "% of peak" in this campaign is ~25% pessimistic before
  transfer size is considered at all; and
* **below ~32 MiB the curve is a fixed cost plus a slope**, `µs ≈ 2.10 + 0.167 ×
  traffic_MiB` (fits the 4–32 MiB points to <2%). At 4 MiB of traffic the fixed
  2.10 µs *is* most of the launch, and no tile choice touches that term.

*(Instrument note: my first probe used `sum()`, which is a multi-stage reduction
with a ~10 µs fixed floor — it reported 0.21 TB/s for a 2 MiB buffer, i.e. the
GEMMs "beating" the memory system by 4×. Single-pass `copy_` is the correct
instrument and the reason both numbers are in the evidence.)*

### 2b. The four incumbents against that line

In-graph µs from direct graph replay with cold-L2 weight rotation (**not** ncu
durations — ncu serializes and flushes, and inflates these by ~1.6×); DRAM bytes
and grid from ncu. `evidence/gemm-roofline.json`, `evidence/ncu-gemm-incr.txt`.

| site (`M=144`) | grid | DRAM read | +out | traffic | memcpy-equiv | measured | **ratio** | naive % of 8 TB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `to_qkv` | 144 | 6.60 MB | 0.88 | 7.48 MB | 3.29 µs | 3.902 µs | **1.19×** | 23.9% |
| `to_out` | 144 | 2.41 MB | 0.29 | 2.70 MB | 2.53 µs | 3.282 µs | **1.30×** | 10.2% |
| `fc1` | 128 | 8.71 MB | 1.18 | 9.89 MB | 3.67 µs | 4.241 µs | **1.15×** | 29.1% |
| `fc2` | 132 | 9.59 MB | 0.29 | 9.88 MB | 3.67 µs | 7.239 µs | **1.97×** | 17.0% |

"10.2% of peak" reads as a 10× opportunity. "1.30× of a memcpy that also has to
run a `K=1024` MMA pipeline and a bias epilogue" reads as what it is.

**The honest ceiling.** Making all four as fast as a *pure memcpy of their own
measured traffic* — physically impossible — saves 5.501 µs per site-set,
i.e. **1.584 ms/frame = 5.51% of the tip**. The WIN bar is 1.434 ms. So even the
unattainable limit only just clears the bar, and **22.8% of tip is the bucket's
cost, not its headroom.**

Weight-read redundancy is **1.04–1.15×** across all four (ncu DRAM read vs weight
bytes) — the L2 absorbs the M-tile re-reads, so "the tile makes it read its
weights three times" is refuted, not assumed.

### 2c. The `fill` body is compute-bound and already near peak

| site (`M=4608`) | in-graph µs | TFLOPS | % of ~2.25 PFLOPS dense fp16 |
|---|---:|---:|---:|
| `to_qkv` | 19.233 | 1507 | 67.0% |
| `to_out` | 8.257 | 1170 | 52.0% |
| `fc1` | 25.511 | 1515 | 67.3% |
| `fc2` | 25.190 | 1534 | 68.2% |

All four collapse onto one kernel (`nvjet_..._128x256_64x6_2x1_2cta`) at
2.449 ms/frame. Nothing to recover here either.

## 3. Deliverable 3 — cuBLASLt enumeration (TASK §4.3)

`evidence/cublaslt_enum.py` (heuristic) and `evidence/cublaslt_sweep.py`
(explicit), both via ctypes into the `libcublasLt` torch is already bound to,
timed in-graph with cold-L2 rotation, every candidate `torch.equal`-checked
against `F.linear` on the **real captured activations**.

### 3a. The heuristic path

8 results per shape, **all `algo_id = 66`** — the JIT `nvjet_*` family. Best
*exact* alternative to the heuristic's own first pick:

| shape | `F.linear` | best exact heuristic algo | ratio |
|---|---:|---:|---:|
| `to_qkv` | 3.892 µs | 4.035 µs (tile 15) | 0.965× |
| `to_out` | 3.272 µs | 3.309 µs (tile 312) | 0.989× |
| `fc1` | 4.198 µs | 4.320 µs (tile 318) | 0.972× |
| `fc2` | 7.223 µs | 6.963 µs (tile 312) | **1.037×** |

### 3b. The explicit path — and why it cannot win

`cublasLtMatmulAlgoGetIds` returns **{16, 21, 23, 24}**. **`algo_id = 66` is not
in that list and `cublasLtMatmulAlgoInit` cannot construct it** — the kernels
that actually run are JIT'd and reachable only through the heuristic. So the
explicit sweep can only configure the older CUTLASS-style families:

1,563 configurable points per shape per layout → 345 pass
`cublasLtMatmulAlgoCheck` → **690 timed per shape** (both layouts), 2,760 total.

| shape | `F.linear` | best explicit **exact** | ratio |
|---|---:|---:|---:|
| `to_qkv` | 3.888 µs | 6.338 µs | **0.613×** |
| `to_out` | 3.269 µs | 6.078 µs | **0.538×** |
| `fc1` | 4.204 µs | 9.049 µs | **0.465×** |
| `fc2` | 7.176 µs | 16.438 µs | **0.437×** |

Every explicitly configured point in the whole reachable space is **1.6–2.3×
slower** than the incumbent. The vendor heuristic is already right.

### 3c. Exactness — the mechanism, and its exception

| configuration | exact | inexact | max abs diff |
|---|---:|---:|---:|
| `splitk > 1`, explicit | **0** | 2,064 | 3.906e-03 |
| `splitk > 1`, heuristic | **0** | 6 | 3.906e-03 |
| `splitk == 1`, explicit | 640 | **56** | 3.906e-03 |
| `splitk == 1`, heuristic (`algo_id 66`) | 26 | 0 | — |

Split-K cuts the K reduction into pieces and adds them back — a re-association,
and it never survives. Tile / stages / cluster / operand layout do not touch the
K loop and almost always do. **Almost**: the 56 exceptions are entirely
`algo_id` 16 and 24, legacy families that re-associate internally even at
`splitk == 1`, missing by the same 3.906e-03 — one fp16 ULP at this magnitude,
and the same figure the predecessor measured for batch-axis batching.

TASK §5 said *"do not assume a tile change is exact, and do not assume it is
inexact"*. It is right, and this quantifies it: **8% of the split-K=1 space is
still inexact**, so the runtime per-shape `torch.equal` gate is load-bearing.

## 4. The one exact improvement, built and gated (TASK §4.4)

`_TransposedWeightGemm` in `omoe/oasis_glue.py`. Not an algorithm override — a
**layout** change on the same vendor path: `nn.Linear` stores `weight` as
`(N,K)` row-major so `F.linear` asks for a `T?T` GEMM; a materialised `(K,N)`
transpose asks for the `N?T` sibling.

| site (`M=144`) | `F.linear` | transposed | kernel |
|---|---:|---:|---|
| `to_qkv` | 3.902 µs | 3.690 µs | `64x48…_TNT` → `…_NNT` |
| `to_out` | 3.282 µs | 3.129 µs | `64x16…_TNT` → `…_NNT` |
| `fc1` | 4.241 µs | 3.966 µs | `64x80…_TNT` → `…_NNT` |
| `fc2` | 7.239 µs | 6.741 µs | `24x64…_TNN` → `64x16…_NNT` |

**Acceptance.**

* `python -m orchestrate.guard task/oasis-gemm-tile-occupancy-cublaslt-enumeration`
  → `guard: PASS — judges and oracle untouched by this branch.` **Zero WARN lines.**
* `python -m omoe.gate_oasis 200 --variant=graph_gemm` → **GATE PASS**
  * [1] rel-L2 **0.000e+00** (bar 8.000e-03), cosine 1.000000
  * [2] **worst single-frame rel-L2 0.000e+00 at frame 0**
  * [3] decoded uint8: **0 / 138,240,000 bytes differ (0.0000%)**
  * [4] oracle rerun bit-identical · [5] all 302 parameter tensors untouched
  * [6] 169 saturated-window frames exercised of 200
* `python -m omoe.gate_oasis 200 --variant=graph_gemm --negative-control` →
  **CONTROL PASS**, rel-L2 7.354e-01, worst frame 1.008e+00 at frame 52 — the
  gate still convicts.
* `python -m omoe.gate_oasis 200` (the unchanged `graph` tip) → **GATE PASS**,
  rel-L2 0.000e+00. No regression.
* `python -m omoe.smoke` → **SMOKE PASS**.
* Runtime exactness: **256/256 (site, shape) pairs `torch.equal`**, 0 fallbacks
  on served shapes, 128 tables / 768 MiB (`evidence/gemm-exactness.json`).

**Launches/forward and GPU busy per body, before → after** (`evidence/kernel-profile-ab.json`):

| body | launches/fwd | GPU busy ms/frame before | after | Δ |
|---|---:|---:|---:|---:|
| `fill` (×1) | 552 → 552 | 9.533 | 9.524 | −0.009 |
| `incr` (×9) | 533 → 533 | 18.505 | 18.266 | **−0.239** |
| **device total** | 5,349 → 5,349 | **28.038** | **27.790** | **−0.248 (−0.88%)** |

Launch count is identical — this is a layout change, not a fusion. The four
projection classes in `incr` go 6.566 → 6.318 ms/frame (−3.8% of that bucket).

**End-to-end, round-blocked median of 5** (`evidence/paired-ab.log`):

| run | baseline | candidate | Δ | consistent sign |
|---|---:|---:|---:|---|
| `graph_nogemm → graph` (layer default-ON build) | 28.61 | 28.44 | **+0.63%** | 5/5 yes |
| `graph → graph_gemm` (shipped opt-in build) | 28.70 | 28.47 | **+0.81%** | 4/5 (round 0 inverted) |

**+0.63% / +0.81% against a 5% (1.434 ms) bar.** Both runs' spans are 0.02–0.20 ms
and both arms report `NOISE OK`; the effect is smaller than the declared 2%
noise budget and only the pairing resolves it. Device time agrees at −0.88%.

**Why it ships OFF.** It costs 768 MiB of duplicated fp16 weights, and it adds
one Python frame to each of 128 projection calls on the **ramp**, which runs
eagerly. An earlier build that served every window length also paid 4,096
one-time `torch.equal` syncs there and cost +10.28 ms/frame of ramp against a
−0.15 ms/frame saturated gain — over a 200-frame rollout, +308 ms for −25 ms.
Confining the layer to the two saturated shapes (`T ∈ {1, 32}`) removed the
syncs, and the residual ramp delta is +1.4% (270.34 → 274.05 ms/frame), within
that regime's own round-to-round spread. Even so: a 0.8% saturated gain does not
justify moving a tip that three merged wins were built on, so `graph` keeps the
incumbent and `graph_gemm` carries the candidate.

## 5. Recipe dispositions, with numbers (TASK §6)

**`vendor-gemm-reshape-problem-not-substitute-kernel` — DID_NOT_HOLD.**
Its decision rule is *"if the incumbent is on the good path AND far from
roofline, the headroom is real and the lever is the problem shape."* Applied
literally at `M=144` it predicts real headroom (10–29% of 8 TB/s) and it is
**wrong** — the four sites are at 1.15–1.97× of a memcpy of their own traffic.
The failure is in the yardstick, not the reasoning: "roofline" was a datasheet
figure the part cannot reach at 2–8 MiB per launch.

`M=1` was not pathological *per se*. What made adaLN special is that **33 sites
shared one input**, so concatenating along N multiplied **bytes per launch** by
32× (12.6 MB → 407 MB) — and against §2a's curve, 407 MB is worth ~6.4 TB/s
while 12.6 MB caps near 4.2. The batched kernel reached 6.05 TB/s ≈ 95% of what
the memory system gives at *that* size; the incumbent was at ~32% of what it
gives at *its* size. The grid going 96 → 1036 CTAs is a consequence, not the
mechanism. The four projections here consume their own block's activations —
nothing to concatenate — so the lever is unavailable, not merely unhelpful.
Recorded as `recipes/single-launch-bytes-set-the-bandwidth-roofline.md`.

**`walloss-b200-m32-gemm-portfolio` — HELD**, precondition confirmed with
numbers. Every incumbent is on the TCGen/TMA path at `M=144`:

| site | kernel | grid | UTCMMA `matrix_a` | TMA active cycles |
|---|---|---:|---:|---:|
| `to_qkv` | `64x48_64x16_2x1_2cta_v_bz_TNT` | 144 | 147,456 | 130,044 |
| `to_out` | `64x16_64x16_2x1_2cta_v_bz_bias_TNT` | 144 | 147,456 | 93,408 |
| `fc1` | `64x80_64x16_2x2_2cta_h_bz_bias_TNT` | 128 | 131,072 | 144,185 |
| `fc2` | `24x64_64x16_4x1_v_bz_bias_TNN` | 132 | 540,672 | 353,483 |

None is a degenerate legacy tile, so the ANTI transfers and **no Triton GEMM was
written**. The sweep strengthens it: even the *vendor's own* non-JIT algorithms
lose by 1.6–2.3×. (`fc2` is the outlier at 4.1× the UTCMMA wavefronts of its
identically-sized sibling `fc1` and 33.2% SM throughput vs 12.1% — a `K=4096`
reduction into a 144-column output feeds the tensor core poorly. That is the
2.06×-of-memcpy row, and it is the one place a better tile would have paid; the
enumeration found none.)

**`ceiling-estimates-expire-when-the-tip-moves` — HELD.** This task was its
test and the discipline paid, in both directions: §2's ms/frame figures
**survived** re-measurement at `a6e5095f` (6.539 → 6.560, +0.3%) and all four
kernel→site mappings were confirmed — but the *headroom* attached to them did
not, because it was expressed against a roofline the part cannot reach. The
recipe's rule ("an estimate is a hypothesis with a shelf life") is exactly what
caught it; this run adds that a **ceiling can be stale in the optimistic
direction too**, and that the expiry event can be a better measurement rather
than a merged win.

**`autoregressive-rollout-compounds-fusion-drift` — HELD.** Nothing inexact was
shipped; the 8e-3 bar was never approached, let alone widened. 2,070 candidates
landing at 3.906e-03 — comfortably inside the gate — were all rejected on
`torch.equal`. The enumeration also sharpens the recipe's mechanism from
"fusion changes rounding" to a testable rule (§3c): **split-K re-associates the
K reduction; tiling does not — except in 8% of cases, which is why the runtime
check stays.**

**`feedback-rollout-gate-length-must-match-production` — HELD.** Gate run at the
declared 200 frames, not its 36-frame default; stage 2 (worst single frame)
reported explicitly (0.000e+00 at frame 0); negative control also run at 200
frames and it convicts (worst frame 1.008e+00 at **frame 52** — a defect the
short gate's frame range would still have caught, but the discipline is cheap).
This candidate is in the *safe* class the recipe describes — same shapes, same
kernels-per-shape — but it was gated as though it were not.

## 6. Judgment and what would reopen this

**STOP.** The GEMM bucket is 22.8% of the tip and is **not** 22.8% of headroom.
The reachable exact improvement across every configuration the vendor exposes is
0.248 ms/frame — **15.7% of an unattainable 1.584 ms/frame ceiling**, +0.81%
against a 5% bar. An honest close of a 22.8% question is what TASK §8 asks for,
and this is it.

Two variants are kept with VERDICT docstrings: `_TransposedWeightGemm` (measured,
exact, sub-bar, default OFF) and the `graph_gemm` arm that carries it.

**Reopen trigger:** a lever that changes **bytes per launch**, not which CTA owns
which output element — a lossless fp16 re-encoding of the projection weights, or
a structural change giving two projection sites a shared input the way the 33
adaLN heads had one. **Not** fp8/int8 (a per-op rounding difference, closed on
any feedback rollout by this target's own ANTI), and **not** another tile sweep:
the explicitly configurable cuBLASLt space was exhausted here at 0.437×–0.613×
of the incumbent, and the JIT space is the heuristic's 8-result shortlist, which
was also exhausted.

**Two recipes written**
(`recipes/single-launch-bytes-set-the-bandwidth-roofline.md`,
`recipes/cublaslt-jit-algos-unreachable-by-explicit-enumeration.md`) — the first
because this campaign's remaining directions are all sized in "% of 8 TB/s" and
that yardstick is wrong by 4–8× at these transfer sizes.

TASK-DONE oasis-gemm-tile-occupancy-cublaslt-enumeration

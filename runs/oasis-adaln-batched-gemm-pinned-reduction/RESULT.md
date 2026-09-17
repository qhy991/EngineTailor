---
slug: oasis-adaln-batched-gemm-pinned-reduction
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 29.688
metric_after: 28.689
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=NOT_APPLICABLE;walloss-b200-m32-gemm-portfolio=HELD;adarms-modulation-table-precompute=HELD;native-fragment-reachability-gates-fuse=DID_NOT_HOLD;native-elementwise-256bit-vectorization=DID_NOT_HOLD;autoregressive-rollout-compounds-fusion-drift=HELD;feedback-rollout-gate-length-must-match-production=HELD
direction_id: oasis-adaln-batched-gemm-pinned-reduction
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The N-concatenated adaLN GEMM IS bit-exact (33/33 sites, T=1..32, 0 mismatched elements) and ships default-ON at +3.37%, but the direction cannot reach its 5% bar - the dispatched headroom citation misattributed the kernel, and against the corrected 1.693 ms/frame exposure the 388 MiB weight read imposes a 4.05% ceiling.
direction_evidence: RESULT.md,runs/oasis-adaln-batched-gemm-pinned-reduction/evidence/paired-ab.json,runs/oasis-adaln-batched-gemm-pinned-reduction/evidence/shipshape-exactness.json,runs/oasis-adaln-batched-gemm-pinned-reduction/evidence/kernel-profile-graph_noadaln-graph.json
direction_reopen_trigger:
summary: Batched adaLN projection (33 launches -> 1) is bit-identical and worth +3.37% e2e; the 5% bar was unreachable because the task's headroom citation named the wrong kernel.
---

# Collapse the 32 adaLN projections into one GEMM with a *pinned* reduction order

**Answer to the question the task was dispatched to settle: the pinning is not
needed, because N-concatenation does not perturb the K reduction.** The
concatenated GEMM is `torch.equal` to the incumbent per-site `M=1` GEMM for all
33 sites at all 32 window lengths the rollout produces — even though cuBLAS
selects a *different* nvjet kernel for the wide shape.

It ships, default-ON, bit-identical, `GATE PASS`, at **+3.37%**. It does not
clear the 5% bar, and the second half of this report shows the bar was **not
reachable by this lever** — the task's own headroom citation attributed
2.404 ms/frame of a *different* kernel group to adaLN.

---

## 1. EVIDENCE — what the tip actually spends on adaLN

`runs/<slug>/evidence/kernel-profile-graph_noadaln-graph.json`, both captured
bodies profiled separately by direct graph replay, 20 replays each.

| body | runs/frame | GPU busy/frame | launches/forward | us/kernel |
|---|---:|---:|---:|---:|
| `fill` (DDIM step 1, `T=32`) | 1 | 9.617 ms | 584 | 16.47 |
| `incr` (DDIM steps 2-10, `T=1`) | 9 | 19.342 ms | 565 | 3.80 |

**The task's headroom citation names the wrong kernel.** TASK §2 and
`.task-contract.json` both attribute `nvjet_sm100_hsh_24x64_64x16_4x1_v_bz_bias_TNN`
(2.404 ms/frame, 32 launches/forward) to the adaLN projection. It is not adaLN:
after this candidate batches **every** adaLN site away, that group is still
present at **32 launches/forward and 2.398 ms/frame**. The groups that actually
disappear are:

| body | kernel | ms/frame | /fwd | after |
|---|---|---:|---:|---|
| `incr` | `nvjet_sm100_hsh_64x8_64x16_4x1_v_bz_bias_TNT` (32 block sites) | 1.445 | 32 | **gone** |
| `incr` | `nvjet_sm100_hsh_16x64_64x16_4x1_v_bz_bias_TNN` (final layer) | 0.049 | 1 | **gone** |
| `fill` | `nvjet_sm100_hsh_128x16_64x11_4x2_h_bz_bias_TNT` (32 block sites) | 0.194 | 32 | **gone** |
| `fill` | `nvjet_sm100_hsh_64x8_64x16_1x4_h_bz_bias_TNT` (final layer) | 0.005 | 1 | **gone** |

So the true adaLN exposure at the tip was **1.693 ms/frame (5.73% of 29.53)**,
not the 2.598 ms/frame (8.8%) the task was dispatched against.

**What the cited kernel actually is.** `runs/<slug>/evidence/kernel-attribution.json`
replays each candidate call shape of the `T=1` body in isolation
(`M = B*T*H*W = 144`, `D = 1024`) and reads the selected kernel. Every 32/fwd
nvjet group in the `incr` body is now named, and every name matches the profile:

| kernel (32 launches/forward) | ms/frame | is actually |
|---|---:|---|
| `nvjet_sm100_hsh_24x64_64x16_4x1_v_bz_bias_TNN` | 2.398 | **`mlp.fc2`** (4096 -> 1024) |
| `nvjet_sm100_hsh_64x80_64x16_2x2_2cta_h_bz_bias_TNT` | 1.510 | `mlp.fc1` (1024 -> 4096) |
| `nvjet_sm100_hsh_64x48_64x16_2x1_2cta_v_bz_TNT` | 1.379 | `attn.to_qkv` (the only bias-less one) |
| `nvjet_sm100_hsh_64x16_64x16_2x1_2cta_v_bz_bias_TNT` | 1.247 | `attn.to_out` (1024 -> 1024) |
| `nvjet_sm100_hsh_64x8_64x16_4x1_v_bz_bias_TNT` | 1.445 | **the 32 adaLN sites** (M=1) |

The kernel the task cited as "the adaLN projection [...] the LARGEST single
kernel group at the tip" is the **MLP down-projection**. Two independent proofs:
it survives the adaLN being fully batched away (§1 table), and an isolated
`F.linear` at the `fc2` shape selects exactly it. The largest group at the tip
is indeed `24x64...TNN` — it just is not this task's target.

## 2. HYPOTHESIS

> There exists an available GEMM instance for the concatenated
> `(M, K=1024, N=198656)` shape whose output, sliced per site, is `torch.equal`
> to the incumbent per-site `(M, K=1024, N=6144)` `F.linear` at every window
> length the rollout produces — and installing it behind a per-shape runtime
> `torch.equal` gate recovers most of the adaLN group's device time.

Falsifiable both ways: a single mismatched element at any site or any `T` kills
it, and the device time is measured per body before and after.

## 3. THE ENUMERATION (the task's primary scientific output)

`runs/<slug>/evidence/gemm-enumeration.json` — real fp16 weight tables and real
`silu(c)` captured from the running tip (`capture_adaln.py`), reference =
`F.linear(silu_c, W_i, b_i)` per site.

### 3a. Concatenation along N — EXACT at every group size

| instance | `torch.equal` | mismatch (M=1) | mismatch (M=32) | us/fwd (M=1) |
|---|---|---:|---:|---:|
| `cat_N_x2` | **True** | 0 / 196,608 | 0 / 6,291,456 | 271.88 |
| `cat_N_x4` | **True** | 0 | 0 | 158.69 |
| `cat_N_x8` | **True** | 0 | 0 | 90.51 |
| `cat_N_x16` | **True** | 0 | 0 | 65.34 |
| `cat_N_x32` | **True** | 0 | 0 | 63.19 |

`shipshape-exactness.json` extends this to the shipped shape — 32 block sites
**plus** the final layer's `1024 -> 2048`, `N_total = 198656` — and to every
window length the rollout produces: **33/33 sites `torch.equal` at every
`T = 1..32`, 0 mismatched elements.**

### 3b. Batching along the BATCH axis — NOT exact, and never substitutable

| instance | `torch.equal` | mismatch (M=1) | mismatch (M=32) | max abs diff |
|---|---|---:|---:|---:|
| `bmm_baddbmm_x32` | False | 48,297 / 196,608 (24.6%) | 1,551,783 / 6,291,456 | 3.906e-03 |
| `bmm_plus_bias_x32` | False | 48,297 | 1,551,783 | 3.906e-03 |
| `matmul_bcast_x32` | False | 48,297 | 1,551,783 | 3.906e-03 |
| `grouped_mm_x32` (`torch._grouped_mm`) | False | 48,297 | 1,551,783 | 3.906e-03 |

### 3c. The mechanism — why no pinning was needed

The candidate does **not** run the same kernel as the incumbent:

| body | incumbent kernel | batched kernel |
|---|---|---|
| `incr` (M=1) | `nvjet_sm100_hsh_64x8_64x16_4x1_v_bz_bias_TNT` | `nvjet_sm100_hsh_192x8_64x8_2x1_v_bz_bias_TNT` |
| `fill` (M=32) | `nvjet_sm100_hsh_128x16_64x11_4x2_h_bz_bias_TNT` | `nvjet_sm100_hsh_192x32_64x8_2x1_2cta_v_bz_bias_TNT` |

and is still bit-identical. **Concatenating along N changes the M/N tiling, not
the K loop.** Every nvjet instance in this family runs `K=1024` as one in-order
`split-K=1` accumulation, so each output element's reduction is the same
sequence of the same 1024 products no matter how many columns are produced
beside it. What *does* move the bits is changing the **batching axis** — §3b,
where each of the 32 problems gets its own tile and its own accumulator
schedule. The predecessor's `_rejected_batched_adaln` feared a retile; the
retile is real, and it is the wrong axis to fear.

**This is an inference, not a contract**, so the shipped code does not rely on
it: `_BatchedAdaLN` runs both paths on the first call at each shape,
`torch.equal`s all 33 sites, caches the verdict, and permanently demotes any
shape that ever disagrees back to the per-site path. A future cuBLAS that
split-K's this shape is a slowdown, never a wrong answer.

## 4. WHAT SHIPPED

`omoe/oasis_glue.py`: `_BatchedAdaLN` + `GlueRuntime.adaln`, reached from the
existing block/final-layer shadows. The 33 fp16 weight tables
`_build_pointwise_shadows` already installs are concatenated once (388.0 MiB,
`(198656, 1024)` fp16) and every site becomes a slice of one GEMM's output.
Slices are **views** (row stride 198656 instead of 6144); both fused pointwise
kernels index their broadcast operand through `stride(-2)` and are indifferent,
so nothing downstream copies.

`omoe/model_oasis.py`: two non-frozen method bodies only — `forward_candidate`
learns the new arm name, and `enable_candidate` resolves `graph_noadaln` to
`graph` for the membership tests (`base_variant`) so `omoe/oasis_context.py`,
which this task does not own, stays untouched.

Kill switches: `OMOE_OASIS_ADALN=0`, or the `graph_noadaln` arm (the paired A/B
baseline). Structural check at build time: every per-site table must be a
byte-identical copy of its slice of the concatenation, or the layer refuses to
arm.

### Verified reachability and exactness

`runs/<slug>/evidence/reachability.json`:

| | `graph_noadaln` | `graph` |
|---|---:|---:|
| `adaln_batched` (capture-time) | 0 | **10,164** |
| `adaln_fallback` (capture-time) | 10,164 | **0** |
| shapes checked / all verdicts True | – | 32 / **True** |
| per-site `torch.equal` (33 sites x 32 shapes) | – | **all True** |
| rollout latents vs the other arm, 36 frames | `torch.equal` **True**, rel-L2 **0.000e+00** | |

## 5. MEASURED RESULT

```
python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 \
    --warmup 2 --ab graph_noadaln,graph
```

Round-blocked, median of 5, 200 frames, `--warmup 2` (both shape ladders
prewarmed; ramp reported separately, never averaged into the metric).

| arm | ms/frame saturated | min / max | span (budget 5.00) | noise |
|---|---:|---|---:|---|
| `graph_noadaln` (baseline) | **29.688** | 29.538 / 29.726 | 0.188 | OK |
| `graph` (candidate) | **28.689** | 28.519 / 28.750 | 0.231 | OK |

**PAIRED A/B: 29.688 -> 28.689 ms/frame = +3.37%** (median of per-round deltas
+3.41%; per-round `[3.417, 3.402, 3.056, 3.406, 3.450]`, **consistent sign**).
Ramp, reported separately: 244.894 -> 241.913 ms/frame.

Device-side, per body (the same 1.0 ms, independently measured):

| | launches/frame | device ms/frame | adaLN group ms/frame | adaLN launches/fwd |
|---|---:|---:|---:|---:|
| `graph_noadaln` | 5669 | 28.959 | 1.693 | 33 |
| `graph` | **5349** | **27.872** | **0.668** | **1** |

**-1.025 ms/frame of device time, -320 launches/frame, 33 GEMM launches per
forward -> 1, at zero numerical change.**

## 6. WHY THE 5% BAR WAS NOT REACHABLE BY THIS LEVER

The 33 sites have distinct weights totalling **388.0 MiB** of fp16, and the
denoiser runs **10 forwards/frame** (1 fill + 9 incremental). Concatenation
along N does not reduce weight bytes — it was never going to — so the lever's
floor is `10 x 388.0 MiB = 3.79 GiB/frame`, which at the part's ~8 TB/s is
**0.497 ms/frame irreducible**.

    corrected adaLN exposure          1.693 ms/frame   (5.73% of 29.53)
    irreducible weight read           0.497 ms/frame
    ------------------------------------------------
    theoretical ceiling for the lever 1.196 ms/frame   (4.05%)
    WIN bar                           1.477 ms/frame   (5.00%)
    measured                          1.025 ms/frame   (3.47% device, 3.37% e2e)

So the lever's *best possible* outcome was 4.05%, and this candidate captured
**87% of it** (1.025 of 1.196). The shipped GEMM runs at 74% of the weight
roofline (0.668 ms/frame measured vs 0.497 ms/frame floor). The 5% bar was set
against a headroom citation that over-stated the group by 53% (§1); it was not
missed through under-execution.

## 7. THE THREE RECIPES THE TASK REQUIRED A NUMBER FOR

### `projection-weight-fusion` -> **NOT_APPLICABLE** (mechanism, not omission)

Its lever is "concatenate q/k/v (or any sibling projections over a shared
input) into one GEMM at small M". Two findings:

1. **On q/k/v specifically it is already done upstream.** `attention.py`
   defines `self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)` in *both*
   `SpatialAxialAttention` and `TemporalAxialAttention`. There is no per-site
   q/k/v to fuse; TASK §4.4's premise ("attention.py uses per-site
   projections") does not hold for this checkpoint. Confirmed in the profile:
   the incumbent emits one bias-less GEMM group at 32 launches/forward
   (`nvjet_sm100_hsh_64x48_64x16_2x1_2cta_v_bz_TNT`, 1.379 ms/frame) — 32, not
   96, and the only 32/fwd group without a `bias` epilogue — confirmed by
   isolated replay in `runs/<slug>/evidence/kernel-attribution.json`.
2. **Its "concat along N can change the accumulation schedule" warning is
   correct in general and false here**, measured: it *does* change the kernel
   (§3c) and does *not* change a bit. Its "row views of the concatenated
   storage let the reference issue separate GEMMs without duplicating weight
   memory" suggestion was examined and **declined**: because
   `enable_candidate` records each shadow's previous value for exact reversal,
   the per-site fp16 tables stay referenced for the lifetime of the enabled
   candidate, so aliasing would save none of the 388 MiB while making the
   byte-copy structural check unavailable. 388 MiB on a 180 GB part is the
   cheaper trade.

### `walloss-b200-m32-gemm-portfolio` (ANTI) -> **HELD** (precondition CONFIRMED at M=1)

The task asked: *is the incumbent on the TCGen/TMA path, or is it a degenerate
GEMV tile? That decides whether the ANTI transfers or inverts at M=1.*
Measured with ncu (`runs/<slug>/evidence/ncu-gemm-instruction-mix.txt`):

| arm | kernel | grid | UTCMMA `matrix_a` wavefronts | TMA active cycles | DRAM read | duration | achieved |
|---|---|---|---:|---:|---:|---:|---:|
| incumbent M=1 | `nvjet_..._64x8_64x16_4x1_v_bz_bias_TNT` | (96,1,1) | **98,304** | **52,909** | 12.61 MB | 9.34 us | **1.35 TB/s (16.9%)** |
| batched M=1 | `nvjet_..._192x8_64x8_2x1_v_bz_bias_TNT` | (1036,1,1) | **3,182,592** | **1,676,192** | 407.27 MB | 67.30 us | **6.05 TB/s (75.6%)** |
| incumbent M=32 | `nvjet_..._128x16_64x11_4x2_h_bz_bias_TNT` | (96,1,1) | **196,608** | **116,833** | 12.68 MB | 8.90 us | **1.42 TB/s (17.8%)** |
| batched M=32 | `nvjet_..._192x32_64x8_2x1_2cta_v_bz_bias_TNT` | (1036,1,1) | **3,182,592** | **2,146,080** | 407.38 MB | 72.13 us | **5.65 TB/s (70.6%)** |

**The precondition holds: the incumbent is NOT a degenerate GEMV tile.** It runs
non-zero UTCMMA (Blackwell TCGen) wavefronts and non-zero TMA cycles at `M=1`.
So the recipe's ANTI **transfers**, and it correctly predicts that a
source-written Triton GEMM against this incumbent would have lost. This task
did not attempt one — it replaced 33 nvjet launches with **one nvjet launch**,
vendor-against-vendor, which is the move the recipe leaves open.

**Transfer refinement this target adds:** *being on the TCGen/TMA path does not
mean being efficient.* The incumbent is on the good instruction path and still
only reaches 16.9% of the part's bandwidth, because `M=1` and a 96-CTA grid
give it nothing to do. The recipe protects against substituting a **weaker
instruction path**; it says nothing against reshaping the **problem** on the
same path, which is worth 4.5x here (1.35 -> 6.05 TB/s). Recommend the recipe
carry that distinction, since "vendor already emits UTCHMMA" was read on this
target as "leave the GEMM alone" and that reading costs 1.0 ms/frame.

Its step 1 ("capture real activations and weights and time both arms under CUDA
Graph replay") was honoured: §5's device table comes from replaying the two
captured bodies directly, not from subtracting an empty graph.

### `adarms-modulation-table-precompute` -> **HELD** (predecessor's zero-saving claim REFUTED with a number)

`_rejected_adaln_modulation_table` refused this on arithmetic: hoisting the 9
incremental steps' projections into the fill step is "9 x 32 projections
computed once per frame, which is exactly the 9 x 32 the loop already does.
Zero saving."

**That arithmetic is about launch count, and it stops being true once the 33
sites are one GEMM.** Within a frame the 9 incremental steps share `actions`
and differ only in `t`, so their 9 `c` vectors are all determined at the fill
step; stacking them is ONE `(M=9, K=1024, N=198656)` GEMM that reads the
388 MiB weight **once instead of nine times**.

The recipe's own stated failure mode is the gate — "batched (M=N) projection
can differ ~1 ULP from the per-step (M=1) GEMM — build the table at M=1 to stay
bit-identical". Measured on this target
(`runs/<slug>/evidence/mstack-exactness.json`):

| M | row k of the M-stack vs the M=1 GEMM of row k | mismatch | us/GEMM |
|---:|---|---:|---:|
| 2 | **`torch.equal`** | 0 / 397,312 | 65.13 |
| 4 | **`torch.equal`** | 0 / 794,624 | 65.17 |
| 8 | **`torch.equal`** | 0 / 1,589,248 | 65.38 |
| **9** | **`torch.equal`** | 0 / 1,787,904 | **65.78** |
| 16 | **`torch.equal`** | 0 / 3,178,496 | 66.31 |
| 32 | **`torch.equal`** | 0 / 6,356,992 | 68.30 |

Nine separate `M=1` GEMMs: **582.1 us**. One `M=9` GEMM: **65.8 us**. So the
hoist is worth **516 us/frame (1.75% of 29.53) and it is bit-exact** — the
recipe's failure mode does not fire on this shape family, and its
`NOT_APPLICABLE` status on this target is wrong.

**It was not implemented, deliberately.** It is a different direction
(`adarms-modulation-table-precompute`), and the campaign addendum is explicit
that a worker "must not self-dispatch" newly discovered ideas. It is also
genuinely blocked at a seam this task does not own — see §8.

## 8. THE TWO CHEAP MEASUREMENTS THE MANAGER ASKED FOR

### 8.1 `native-fragment-reachability-gates-fuse` -> **DID_NOT_HOLD** as instrumented

`dispatch_stats` is three counters in `ContextRuntime.forward`
(`omoe/oasis_context.py:380-400`): `bypass` counts calls where
`x_curr.shape[1] != self.window` (the ramp — returns `None`, caller's path
runs), `incr` counts reuse-key hits that replay the `T=1` body, `fill` counts
everything else. My 36-frame run reads `{fill: 5, incr: 45, bypass: 300}` =
30 ramp frames x 10 steps, 5 saturated frames x (1 fill + 9 incr). Consistent.

**`bypass == 0` does NOT certify that every installed fused op is on the
`ms_per_frame_saturated` path.** Four reasons:

1. **Wrong granularity.** These count *denoiser dispatches*, not per-op
   dispatches. A fused op that fell back internally — `eligible()` False, or a
   per-shape `torch.equal` verdict False — still sits inside the same captured
   body and leaves `bypass` at 0. It is necessary, not sufficient.
2. **`bypass == 0` is an artifact of the reading window.** The predecessor read
   it over a region that starts after the ramp. Over a real 200-frame
   production rollout `bypass` is ~310. A reported 0 cannot be read as "no call
   ever left the captured path".
3. **The counters that *would* answer the recipe's actual demand — "per-op
   dispatch counts captured during CAPTURE, not replay" — are `GlueRuntime.stats`,
   not `dispatch_stats`.** They are incremented in Python, which runs during
   the eager ramp and during graph *capture* and never during replay. That is
   precisely the instrument the recipe asks for, and it is a different one.
4. **Neither counter is decisive; the replayed graph's own kernel list is.**
   Capture-time counts prove what Python *issued*; only profiling the replay
   proves what the metric's path *executes*.

So the honest verdict is that the instrumentation supports only the weaker
claim "every denoiser call in the profiled region went to one of the two
captured bodies". For this candidate I supply both of the instruments that do
carry the claim: capture-time per-op counts (`adaln_batched=10164`,
`adaln_fallback=0`, §4) **and** a replay kernel-list diff in which the two
incumbent adaLN kernels go 32/fwd and 1/fwd -> **0** while the batched kernel
appears at exactly **1/fwd** (§1). An installed-but-unreachable fuse would have
left the incumbent kernels in the replay list.

### 8.2 `native-elementwise-256bit-vectorization` -> **DID_NOT_HOLD** (precondition falsified)

Its precondition is that the kernel is genuinely L1/bandwidth-bound rather than
floor-bound. **Measured**, not modelled: DRAM bytes per launch from ncu
(`dram__bytes_{read,write}.sum`, one replay of the captured `T=1` body,
`runs/<slug>/evidence/ncu-glue-bandwidth.json`) divided by the **in-graph**
per-launch time from direct graph replay (ncu serializes and flushes, so its
own durations are not the ones to divide by):

| kernel | /fwd | in-graph us/launch | DRAM MB/launch | achieved GB/s | % of ~8 TB/s |
|---|---:|---:|---:|---:|---:|
| `vectorized_layer_norm_kernel<float,...>` | 65 | 3.74 | 0.614 | 164 | **2.05%** |
| `elementwise_kernel<128,4,...nocast>` | 66 | 2.82 | 0.314 | 111 | **1.39%** |
| `rope_kernel` | 64 | 2.11 | 0.354 | 168 | **2.10%** |
| `residual_kernel` | 64 | 2.00 | 0.595 | 297 | **3.72%** |
| `modulate_scale_kernel` | 65 | 1.89 | 0.597 | 316 | **3.94%** |
| *(bonus)* `GeluCUDAKernelImpl` | 32 | 2.15 | 1.192 | 555 | **6.94%** |

Every one of the five is between **1.39% and 3.94%** of the part's peak — a
factor of 25-70 away from bandwidth-bound. **The precondition is falsified.**

The cause is grid underfill, not request width: the `T=1` incremental shape is
`(1,1,9,16,1024)` = 147,456 elements, i.e. 144 CTAs at 1024 threads on a 148-SM
part — barely one wave. A 256-bit `LDG.E.ENL2.256` halves the request count of a
kernel that is not waiting on requests. Widening these memory ops is an **ANTI**
on this target.

This is consistent with — and explains — the predecessor's observation that
deleting 33.3% of kernels recovered only 25.9% of device time while us/kernel
*rose* 3.42 -> 3.81: what is left after each deletion is progressively more
floor and less payload. It also independently corroborates §6 — the one place
on this body where bandwidth *is* the binding constraint is the adaLN GEMM
(75.6% of peak after batching), which is exactly why its ceiling is a hard one.

## 9. THE OTHER RECIPES

* **`autoregressive-rollout-compounds-fusion-drift` (ANTI) -> HELD.** It is why
  the acceptance condition here was `torch.equal` and not 8e-3, and it is the
  reason §3b's four batched instances — each within 3.906e-03, i.e. *inside*
  the gate's tolerance — are recorded as rejected rather than shipped. This
  target has already taken a 200-frame gate to rel-L2 1.637e-01 on a 9.537e-07
  perturbation.
* **`feedback-rollout-gate-length-must-match-production` -> HELD.** Acceptance
  is the 200-frame gate; the 36-frame runs in this report are iteration only
  and are labelled as such. Stage 2 (worst single frame) is reported in §10,
  not just the trajectory norm.

## 10. ACCEPTANCE

### `python -m orchestrate.guard task/oasis-adaln-batched-gemm-pinned-reduction`

```
guard: PASS — judges and oracle untouched by this branch.
```

**Zero WARN lines.** All six frozen oracle methods AST-identical; no new
module-level import, assignment or class in `omoe/model*`; no `__init__`
change. Everything new lives in `omoe/oasis_glue.py` (whose path does not start
with `omoe/model`) and is reached by function-local import from a non-frozen
method body, exactly as TASK §1 requires.

### `python -m omoe.gate_oasis` — 200 frames, variant `graph`

```
  [1] PASS  candidate(graph) vs oracle latents: rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000 (bar 0.999)
  [2] PASS  worst single-frame rel-L2 0.000e+00 at frame 0 (bar 8.000e-03)
  [3] PASS  decoded uint8 frames: 0/138240000 bytes differ (0.0000%), rel-L2 0.000e+00
  [4] PASS  oracle rerun is bit-identical (rel-L2 0.000e+00) — the pinned noise stream is actually pinned
  [5] PASS  candidate seam left all 302 parameter tensors untouched
  [6] PASS  exercised 169 saturated-window frames (i >= 31) of 200
GATE PASS — eligible for acceptance.
```

**Stage 2, worst single frame: rel-L2 `0.000e+00`, at frame 0** — i.e. there is
no worst frame, because there is no difference at any frame. That is the
standard TASK §3 sets ("both merged predecessors landed at rel-L2 exactly
0.000e+00 and that is the standard"), and it is the number that matters on a
target whose failure signature is *the last frame is the worst*.

### `python -m omoe.gate_oasis --negative-control` — 200 frames

```
  [1] off-by-one rotary control: gate said FAIL — correctly REJECTED
      (candidate(graph) vs oracle latents: rel-L2 7.354e-01 (bar 8.000e-03), cosine 0.715705 (bar 0.999))
      (worst single-frame rel-L2 1.008e+00 at frame 52 (bar 8.000e-03))
CONTROL PASS — the gate convicts a broken denoiser.
```

The gate that scored this candidate at `0.000e+00` still convicts a
one-row rotary shift at `7.354e-01`. It is an acceptance authority, not a
rubber stamp.

### `python -m omoe.smoke`

```
SMOKE PASS — everything imports and the op harness runs.
```

Re-run after every edit; the run recorded above is post-final-edit.

## 11. VARIANTS KEPT, WITH VERDICTS

* **`_BatchedAdaLN`** — VERDICT: WIN (shipped inside `graph`). Carries the
  mechanism, the four rejected batching axes, and an explicit reopen trigger
  for the next worker (the only lever left on this group is to stop reading
  388 MiB, i.e. a *lossless* weight encoding — not fp8/int8, which is the
  per-op rounding difference this target's ANTI recipe forbids).
* **`_rejected_batched_adaln`** — VERDICT: SUPERSEDED. Kept verbatim beneath a
  header recording that its own reopen trigger was met and *why* its reasoning
  was sound but its conclusion wrong (it feared a retile; the retile is real
  and is on the M/N axis, which does not reach the K reduction). Its demand for
  a runtime per-site `torch.equal` was kept, not discarded.
* **`_rejected_adaln_modulation_table`** — VERDICT unchanged in code, but §7
  refutes its zero-saving arithmetic with a measurement (516 us/frame,
  bit-exact). Left in place because implementing it is a different direction.
* **`graph_noadaln`** — VERDICT: baseline (not a candidate). `graph` with this
  one kill switch flipped; the paired A/B baseline.

## 12. JUDGE

**ENABLE, default-ON, `win_bar_met: false`.** The candidate is a measured,
bit-identical, gate-passing **+3.37%** with no regression and a kill switch,
and it is durable substrate: the concatenated weight table plus the per-shape
`torch.equal` gate is what any future adaLN work (bitwidth, hoisting) builds
on. I am not calling it a WIN, because 3.37% < 5% and the report should not
launder a partial into a bar it did not clear.

**Direction outcome: TESTED_STOP.** Not because the hypothesis failed — it was
confirmed exactly — but because §6 shows the direction is *exhausted*: its
ceiling is 4.05% against a 5% bar, and 87% of that ceiling is now banked. No
further work on "batch the adaLN GEMM" can clear the bar.

### What would reopen it, and what the manager should register instead

The remaining 0.668 ms/frame is 388 MiB read 10x per frame. Two distinct
follow-ups, both measured here, neither self-dispatched:

1. **Read the weights fewer times (the bigger one, 516 us/frame, bit-exact).**
   §7's `M=9` hoist. It is blocked by a *capture-ordering* seam this task does
   not own: the `T=1` incremental body is captured by
   `ContextRuntime.forward` on the first saturated frame, so a 9-row step table
   would have to exist — at a fixed address, with the gather baked in — before
   that capture. The schedule *is* learnable earlier (the ramp exposes 10 calls
   per frame with a growing window, well before saturation), so the fix is
   small and local: **give the glue layer a hook to arm a fixed-address table
   before `ContextRuntime` captures the incremental body, or allow one
   re-capture after the first saturated frame.** Reopen on that hook existing.
2. **Read fewer bytes.** Only a *lossless* fp16 re-encoding qualifies (e.g. an
   exponent/mantissa plane split recombined in the epilogue). fp8/int8 is a
   per-op rounding difference and is closed by
   `autoregressive-rollout-compounds-fusion-drift` on this target.

TASK-DONE oasis-adaln-batched-gemm-pinned-reduction

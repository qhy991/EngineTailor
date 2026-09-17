---
slug: oasis-residual-launch-config-and-copy-elision
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 28.106
metric_after: 27.353
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;captured-body-hoist-armed-slot-value-keyed=DID_NOT_HOLD;ceiling-estimates-expire-when-the-tip-moves=HELD;feedback-rollout-gate-length-must-match-production=HELD
direction_id: oasis-residual-launch-config-and-copy-elision
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: Both levers measured in situ total 1.185 ms/frame (4.22%) against a 1.405 ms 5% bar, so the direction cannot clear it; lever A (residual BLK=512/warps=4) merges as a bit-identical default-ON ENABLE at 0.753 ms/frame (2.68%), lever B (v.contiguous elision) is parked because eliding the copy makes torch.zeros_like allocate the persistent temporal V cache T-major instead of contiguous.
direction_evidence: RESULT.md,runs/oasis-residual-launch-config-and-copy-elision/fourarm-ab.json,runs/oasis-residual-launch-config-and-copy-elision/paired-ab.json,runs/oasis-residual-launch-config-and-copy-elision/residual-exactness.json,runs/oasis-residual-launch-config-and-copy-elision/copy-exactness.json,runs/oasis-residual-launch-config-and-copy-elision/arm-audit.json
direction_reopen_trigger:
summary: Residual launch config 512/4 merged bit-identical at -0.753 ms/frame (2.68%, below the 5% bar as dispatched); the v.contiguous elision is worth 0.490 ms/frame but re-lays-out the persistent K/V cache and is parked OFF.
---

# Two measured bit-exact levers — one merges, one is parked on a layout finding

**Verdict: ENABLE.** Not a WIN, and the TASK said so before I started: the two
levers together were sized at 4.06% against a 5% bar. They measured 4.22%. The
half that ships measures **2.68%**.

The one thing here that was not already known: **TASK §3's flagged risk was
real.** It asked me to check whether `torch.zeros_like(v)` keeps the persistent
temporal cache contiguous once `v` is a strided view, said "that is my reading,
not a measurement", and said that if the layout shifts, lever B is dead as
written. It shifts. Lever B is parked.

## 1. Baseline — measured, and one contract ambiguity

**My tip: `ms_per_frame_saturated = 28.106`** (median of 5, arm
`graph_norescfg`, span 0.027 ms). The census measured 28.1902. The gap is
**0.30%**, inside the 2% noise budget, so this is agreement and I use mine.
Re-deriving the bar against it (`ceiling-estimates-expire-when-the-tip-moves`):
**5% = 1.4053 ms/frame.**

**Contract ambiguity, recorded as the directive asks.** The benchmark command in
`.task-contract.json` —
`python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2`
— names no `--path`, and `bench_oasis` defaults `--path` to **`oracle`**. Run
literally it measures the eager reference, not the tip. I ran it that way first:

```
oracle  ms_per_frame_saturated  736.35  median of 5 (min 730.63 / max 740.01, span 9.38)  NOISE OK
```

That is the correct output of that command and it is not the 28.19 the TASK is
sized against. Every number below therefore comes from the same command with the
arm named explicitly (`--ab ...`), which is how the census must have produced
28.1902. Log: `runs/.../baseline-tip.log`.

## 2. Evidence — where the time is, before touching anything

`bench_oasis --profile` at the saturated shape, arm `graph_norescfg`
(`runs/.../profile-A-vs-B.log`). Wall 36.32 ms/frame, GPU busy 28.55, host gap
7.77, **5790 launches/frame**. Top kernels, ms/frame:

| kernel | ms/frame | launches/fwd |
|---|---:|---:|
| `vectorized_layer_norm_kernel` | 3.045 | 65 |
| `elementwise_kernel<128,4,…nocast>` | 2.635 | 68 |
| `nvjet_sm100_hsh_24x64_…_TNN` | 2.377 | 29 |
| **`residual_kernel`** | **2.373** | **64** |
| `modulate_scale_kernel` | 2.196 | 65 |
| `rope_kernel` | 2.018 | 64 |
| `…sdpa_sm80_flash_fprop_wmma…` | 1.873 | 14 |

`residual_kernel` at 2.373 ms/frame reproduces the census's 2.3759 gross to
0.1%. That is the lever-A target and it is the 4th-largest kernel in the tip.

## 3. Lever A — `residual_kernel` at `BLK=512 / num_warps=4`

### 3.1 The exactness gate, run before any benchmark (TASK §2)

`runs/.../probe_residual_exactness.py` → `residual-exactness.json`. Both
outputs, both captured body shapes, plus `_FusedOp.scalar_ptx()`:

| body | config | elem/thread | `torch.equal(o16)` | `torch.equal(o32)` | PTX scan clean | differing |
|---|---|---:|---|---|---|---:|
| fill T=32 | 256/8 | 1 | True | True | True | 0 / 4,718,592 |
| fill T=32 | **512/4** | **4** | **True** | **True** | **True** | **0 / 4,718,592** |
| incr T=1 | 256/8 | 1 | True | True | True | 0 / 147,456 |
| incr T=1 | **512/4** | **4** | **True** | **True** | **True** | **0 / 147,456** |

**The control convicts.** The same widening applied to `modulate_scale_kernel`,
whose fp32 arithmetic *does* contain an unrounded mul→add pair, fails both
gates — PTX scan dirty, 666/4,718,592 elements differing at `fill` and
27/147,456 at `incr`. So the checker is not vacuous, and the census's mechanism
(ptxas 12.8 contracts a *pair*; `residual`'s mandatory fp16 rounding between its
mul and add means no pair exists) is reproduced in-repo rather than inherited.

### 3.2 The trap: verdicts dumped, fused path proven ACTIVE

TASK §2 is right that an inexact config shows up as "no speedup", not as a gate
failure. `runs/.../probe_arms_in_engine.py` → `arm-audit.json`, per arm, after
warmup:

```
graph   residual 512/4 (4 elem/thread)   32/32 shape verdicts True   fused/fallback = 38912/0
```

All 32 shapes (T=1 and T=2..32) verdict `True`, **zero fallbacks**. The timing
below is a fused-path timing.

### 3.3 In-situ result

Kernel GPU time, same profile run, arm A → arm B:

| | arm A `graph_norescfg` | arm B `graph` | Δ |
|---|---:|---:|---:|
| `residual_kernel` | 2.373 ms/frame | **1.537 ms/frame** | **−0.836** |
| launches/frame | 5790 | 5790 | 0 |
| GPU busy | 28.55 ms/frame | 27.74 ms/frame | −0.81 |

The e2e delta is **0.753 ms/frame**, i.e. 90% of the kernel-level saving lands.
The ledger closes: nothing unexplained.

## 4. Lever B — the `v.contiguous()`, and why it does not ship

### 4.1 The elision itself is bit-identical — reproduced

`runs/.../probe_velide.py` → `copy-exactness.json`, at each body's real geometry:

| body | destination `torch.equal` | max abs Δ | incumbent | direct | saved |
|---|---|---:|---:|---:|---:|
| `incr` scatter | True | 0.000e+00 | 22.624 µs | 9.575 µs | 13.049 µs |
| `fill` scatter | True | 0.000e+00 | 21.711 µs | 11.552 µs | 10.159 µs |
| `fill` SDPA on raw pitch-3072 `v` | True | 0.000e+00 | 67.994 µs | 68.023 µs | 0 (same kernel) |

That is the census's table, reproduced. Nothing here is wrong.

### 4.2 The cache layout — the check the census did not run

`_TemporalSlot.ensure` allocates with `torch.zeros_like(v)`.
`memory_format=torch.preserve_format` was expected to fall back to contiguous
for a non-dense input. **It does not.** It preserves the stride *permutation*
and re-densifies:

| | `v.stride()` | `zeros_like(v).stride()` | `is_contiguous()` |
|---|---|---|---|
| `fill` incumbent (dense `v`) | `[32768, 2048, 64, 1]` | `[32768, 2048, 64, 1]` | True |
| `fill` elided (strided `v`) | `[3072, 64, 442368, 1]` | **`[1024, 64, 147456, 1]`** | **False** |
| `incr` elided (strided `v`) | `[3072, 64, 64, 1]` | `[1024, 64, 64, 1]` | True |

Confirmed **in the engine**, not just standalone (`arm-audit.json`): arms
`graph_norescfg` / `graph` carry `cache V stride [32768, 2048, 64, 1]`
contiguous; arms `graph_velide_only` / `graph_velide` carry
`[1024, 64, 147456, 1]`, **contiguous False**. The FILL cache becomes T-major.

Note the trap inside the trap: at the INCR shape `T=1` the permutation is
degenerate and `zeros_like` *does* return contiguous. A probe that only looked
at the incremental body would have reported this lever clean.

That buffer is not an implementation detail — both captured bodies bake pointers
to it, the incremental body reads all of `V` through SDPA on every DDIM step,
and `ensure`'s reuse test keys on `k`'s shape alone so nothing would ever
reallocate it. TASK §3: *"If the cache layout does shift, lever B is dead as
written and you should say so rather than repairing it with a second change."*
I did not repair it. `_TemporalSlot.ensure` is in a file I own, so an explicit
`memory_format=torch.contiguous_format` was one line away; that is a different
decision, owned by a task dispatched to make it.

### 4.3 It is bit-identical and 0.490 ms/frame anyway — reported, not claimed

Being honest in the direction that does not help my disposition: all four arms
produce **`torch.equal` latents over the full 200-frame rollout**, max abs Δ
0.000e+00 (`arm-audit.json`), T-major cache included. And lever B measures
0.490 ms/frame (1.74%). So the layout shift is not *presently* observable as
either an error or a regression. It is still a change the lever does not
advertise, in a buffer two CUDA graphs hold pointers into, and 1.74% does not
buy that. It ships **default OFF**, kept as `graph_velide` /
`graph_velide_only` / `OMOE_OASIS_VELIDE=1`, with the reopen trigger in
`oasis_context._VELIDE_VERDICT`.

## 5. The four-arm A/B (TASK §4)

One process, one model load, one baseline, round-blocked, 5 rounds, medians.
`runs/.../fourarm-ab.json`.

| arm | levers | median | min | max | span | Δ vs A | Δ% | per-round Δ% | 5/5 same sign |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| A `graph_norescfg` | neither | 28.106 | 28.095 | 28.123 | 0.027 | — | — | — | — |
| B `graph` | rescfg | **27.353** | 27.334 | 27.377 | 0.043 | **0.753** | **2.68%** | +2.68 +2.72 +2.74 +2.60 +2.71 | yes |
| C `graph_velide_only` | velide | 27.616 | 27.605 | 27.706 | 0.101 | 0.490 | 1.74% | +1.74 +1.80 +1.64 +1.79 +1.39 | yes |
| D `graph_velide` | both | 26.921 | 26.916 | 26.965 | 0.049 | 1.185 | 4.22% | +4.06 +4.26 +4.29 +4.22 +4.16 | yes |

Noise: budget is `max(2% of 28.106, 5 ms) = 5.000 ms`; the largest observed
per-arm span is **0.101 ms**, 50× inside it. Every arm NOISE OK.

**Additivity holds.** B + C = 0.753 + 0.490 = 1.243 vs D = 1.185; residual
+0.058 ms = 0.21% of tip, far inside noise. They touch different kernels and
they compose, as expected.

**Against the bar.** Shipped lever A = 0.753 ms = 2.68% of my own tip, against
1.4053 ms / 5%. **Below the bar. This is not a WIN and is not reported as one.**
Both levers together would still be 4.22%, also below — which is the arithmetic
the census did before this dispatch was spent, and it was right.

## 6. Discounting the projection — it went the other way (TASK §5)

TASK §5 predicted 0.7–1.1 ms/frame in situ against 1.1438 projected, on the
`captured-body-hoist-armed-slot-value-keyed` precedent of a 35% shortfall. That
did not happen:

| | projected ceiling | delivered | ratio |
|---|---:|---:|---:|
| lever A | 0.7339 | 0.753 | 103% |
| lever B | 0.4099 | 0.490 | 120% |
| both | 1.1438 | 1.185 | 104% |

**Why, and this is the part worth carrying.** The precedent's shortfall was 93%
accounted for by *post-sync eager dispatch at 10–12 µs per op* — and the recipe
says plainly that the hoist **ADDS ~22 eager launches/frame**. That is the
mechanism, and neither lever here triggers it: both are substitutions *inside*
an already-captured body, and the profile confirms **5790 launches/frame in both
arms, unchanged**. A projection discount derived from added eager dispatch does
not transfer to a change that adds none. This is the one recipe I score
`DID_NOT_HOLD`, and the reason is more useful than the score.

## 7. Acceptance

| check | result |
|---|---|
| `python -m omoe.smoke` | PASS (before and after every edit) |
| `python -m omoe.gate_oasis` (200 frames, variant `graph`) | **GATE PASS**, rel-L2 **0.000e+00** |
| `python -m omoe.gate_oasis --negative-control` | **CONTROL PASS** — convicts at rel-L2 7.354e-01 |
| `python -m orchestrate.guard task/... --warnings-as-errors` | PASS — judges and oracle untouched |
| cross-arm `torch.equal` latents, 200 frames, all 4 arms | True, max abs Δ 0.000e+00 |
| tip regression | none — arm A is bit-for-bit the dispatch tip and measures 28.106 |

The gate in full (`runs/.../gate-and-ab.log`), variant `graph`, 200 frames:

```
[1] PASS  candidate(graph) vs oracle latents: rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000 (bar 0.999)
[2] PASS  worst single-frame rel-L2 0.000e+00 at frame 0 (bar 8.000e-03)
[3] PASS  decoded uint8 frames: 0/138240000 bytes differ (0.0000%), rel-L2 0.000e+00
[4] PASS  oracle rerun is bit-identical (rel-L2 0.000e+00)
[5] PASS  candidate seam left all 302 parameter tensors untouched
[6] PASS  exercised 169 saturated-window frames (i >= 31) of 200
GATE PASS
```

TASK §6 asks for **exactly** 0.000e+00, not merely under the 8e-3 bar, on the
grounds that a small-but-nonzero rel-L2 would mean a lever is not what it
claims. It is exactly 0.000e+00, including the worst single frame and all
138,240,000 decoded bytes.

Negative control: `rel-L2 7.354e-01, cosine 0.715705, worst single frame
1.008e+00 at frame 52 — correctly REJECTED`. The gate can still convict.

**Independent replication of the headline.** A separate 2-arm round-blocked run
in its own process (`runs/.../paired-ab.json`) measured
`graph_norescfg -> graph  27.98 -> 27.28 ms/frame, +2.47%`, median of per-round
deltas +2.47%, consistent sign True (5/5). That session's baseline sat 0.45%
below the four-arm session's (27.98 vs 28.106) — inside noise — and the lever
reproduces at **+2.47% vs +2.68%**. I report the four-arm number as the headline
because it is the protocol TASK §4 specifies; the honest range for lever A is
**0.70–0.75 ms/frame, 2.47–2.68%**, and both ends are below the 5% bar.

## 8. What shipped

Default path (`graph`), both files inside the declared
`source_change_paths`:

* `omoe/oasis_glue.py` — `_FusedResidual` takes its launch config from a
  `wide` flag (`WIDE = (512, 4)`, `NARROW = (256, 8)`); `_RESIDUAL_LAUNCH_EXACTNESS`
  records why 4 elem/thread is exact for *this* kernel and not for `modulate`.
  Kill switch `OMOE_OASIS_RESCFG=0` or the `graph_norescfg` arm.
* `omoe/oasis_context.py` — `_temporal_forward(velide=False)`, default OFF, with
  `_VELIDE_VERDICT` carrying the cache-layout finding and the reopen trigger.
* Arm registry for the A/B: `graph_norescfg` (A), `graph` (B, default),
  `graph_velide_only` (C), `graph_velide` (D).

**One design note worth flagging to the manager.** `model_oasis.enable_candidate`
calls `build_context_runtime` and `build_glue_shadows` *without* the arm name,
and `model_oasis.py` is outside this task's declared source boundary. So
`oasis_glue.base_variant` — the single point where the arm name reaches either
layer, called once per shadow build immediately before both builders — records
it in a module global that `active_variant()` reads. It is exact here and the
docstring says to delete it the moment `model_oasis` passes the arm down
explicitly, but it is a coupling a future task should retire rather than build
on.

## 9. Recipes

* `single-launch-bytes-set-the-bandwidth-roofline` — **HELD**, and it caught a
  live error. My first timing of the launch configs was eager and reported
  ~20 µs at *both* body shapes despite a 32× size difference — host dispatch and
  two `torch.empty`s, not the kernel, exactly the wrong-probe failure mode the
  recipe names. Re-timed under CUDA-graph replay (the production execution mode)
  the ratios became `fill` 2.194× / `incr` 1.088×, against the census's 2.120× /
  1.082×. The eager measurement would have reported 1.103× / 1.013× and killed
  the lever.
* `autoregressive-rollout-compounds-fusion-drift` — **HELD**. Bit-identity, not
  accuracy, was the axis: the `modulate` control differs by only 666 of 4.7 M
  elements and would pass any relative-error bar, and it is exactly the class of
  per-op rounding change this recipe records failing at rel-L2 4.296e-01 over a
  200-frame rollout.
* `captured-body-hoist-armed-slot-value-keyed` — **DID_NOT_HOLD**. See §6: the
  35% in-graph shortfall does not transfer, because it came from added eager
  launches and these levers add none. Delivered 103–120% of projection.
* `ceiling-estimates-expire-when-the-tip-moves` — **HELD**. Measured my own tip
  (28.106 vs the cited 28.1902) and re-derived the 5% bar against it before
  judging anything.
* `feedback-rollout-gate-length-must-match-production` — **HELD**. The
  cross-arm equality check runs at 200 frames, not the 36 that would reach
  saturation, and the gate's default is already 200. This mattered more than it
  looks: lever B changes a *layout* that a captured SDPA reads every step, which
  is the "different kernel, input-dependent agreement" class the recipe warns
  about.

No new recipe is filed. The transferable finding here — *`preserve_format`
preserves the stride permutation, it does not fall back to contiguous, so
eliding a `.contiguous()` upstream of a `zeros_like` silently re-lays-out the
allocation* — deserves one, but `recipes/` is outside this task's declared
`source_change_paths` and the handoff enforces that boundary. It is recorded in
`oasis_context._VELIDE_VERDICT` and flagged here for the manager to file.

## 10. Judgement

**ENABLE, merged, default-ON with a kill switch.** Lever A is bit-identical by
three independent checks, delivers 0.753 ms/frame (2.68%) with 5/5 same-sign
rounds and a closed kernel-level ledger, and does not regress the tip.

**Lever B: STOP, kept and parked OFF.** Reopen when either holds: (a)
`_TemporalSlot.ensure` is changed by a task that owns that decision to allocate
with an explicit `memory_format=torch.contiguous_format`, which makes the
elision a pure copy deletion and puts 0.490 ms/frame back on the table; or (b)
the T-major cache is deliberately adjudicated — it is already measured
bit-identical at 200 frames and 1.74% faster, so a task willing to own a
persistent-buffer layout change could take it as-is. Arms `graph_velide` and
`graph_velide_only` exist so that measurement is one flag away.

**The direction as a whole is `TESTED_STOP / CEILING_BELOW_BAR`**: 1.185
ms/frame measured against a 1.405 ms bar. The census called that before the
dispatch was spent and the measurement agrees to 4%.

TASK-DONE oasis-residual-launch-config-and-copy-elision

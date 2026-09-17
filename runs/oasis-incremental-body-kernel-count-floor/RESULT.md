---
slug: oasis-incremental-body-kernel-count-floor
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 39.38
metric_after: 29.53
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fused-expert-glue-kernel-count-floor-sm87=HELD;native-elementwise-256bit-vectorization=HELD;walloss-b200-layout-glue-tiny-grid=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;growing-window-ramp-cost-is-first-touch=HELD
direction_id: oasis-incremental-body-kernel-count-floor
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The T=1 incremental body was kernel-count bound, but the count was dominated by LAYOUT, not arithmetic — PatchEmbed's trailing rearrange leaves the residual stream permuted, so all 65 LayerNorm sites paid two hidden full-tensor copies (autocast's widening, then layer_norm's expect_contiguous). One .contiguous() at the head of the stream plus three fused-kernel collapses delete 289 of 867 launches per incremental forward and 289 of 889 per fill forward — 39.38 -> 29.53 ms/frame (-25.01%) at rel-L2 0.000e+00, bit-identical (torch.equal) at both captured bodies and on the ramp.
direction_evidence: RESULT.md,runs/oasis-incremental-body-kernel-count-floor/evidence/paired-ab.json,runs/oasis-incremental-body-kernel-count-floor/evidence/kernel-profile-graph_noglue.json,runs/oasis-incremental-body-kernel-count-floor/evidence/kernel-profile-graph.json,runs/oasis-incremental-body-kernel-count-floor/evidence/op-census.json,runs/oasis-incremental-body-kernel-count-floor/evidence/glue-faithfulness.json,runs/oasis-incremental-body-kernel-count-floor/evidence/gate-200f.log,runs/oasis-incremental-body-kernel-count-floor/evidence/gate-negative-control-200f.log
direction_reopen_trigger:
summary: ms_per_frame_saturated 39.38 -> 29.53 (-25.01%, median-of-5 round-blocked, all 5 rounds same sign) at an unchanged omoe.gate_oasis bar with rel-L2 0.000e+00 and 0/138,240,000 decoded bytes differing at production length; launches/frame 8692 -> 5802.
---

# The incremental body's kernel count was a LAYOUT bug, not an arithmetic one

**Verdict: WIN.** `ms_per_frame_saturated` **39.38 -> 29.53 ms (-25.01%)**, round-blocked
median-of-5, consistent sign in all 5 rounds. The win bar was 1.97 ms; this is
9.85 ms, **5.0x the bar**. `omoe.gate_oasis` at production length: **rel-L2
0.000e+00, worst single frame 0.000e+00, 0 / 138,240,000 decoded bytes differ.**

Cumulative on this cell: 612.48 eager -> 214.49 -> 123.87 -> 39.49 -> **29.53**.

## 1. Hypothesis

TASK §2 established the incremental body issues 867 kernels to the full body's
889 while doing 1/32 of the work, at a 3.41 us in-graph per-kernel floor — the
precondition of `fused-expert-glue-kernel-count-floor-sm87`. The falsifiable
claim I took:

> The T=1 body's cost is kernel COUNT x a fixed floor, so collapsing the
> per-block pointwise chain into fewer kernels buys time proportional to the
> kernels deleted — and it can be done with transformations that are
> bit-identical *by construction*, so `autoregressive-rollout-compounds-fusion-drift`
> never gets to bite.

The second half held exactly. **The first half is quantitatively wrong and I
report it as falsified in §6.**

## 2. Evidence: where the 867 kernels actually are

Two artifacts, both new, both under `runs/<slug>/evidence/`:

* `kernel-profile-graph_noglue.json` — per-kernel profile of both bodies
  separately (TASK §4), 20 timed repeats. Reproduces the dispatch citation:
  **39.822 ms/frame over 8692 launches.**
* `op-census.json` — a `TorchDispatchMode` census of the same two bodies. This
  is what made the candidate: the profile shows *three* distinct
  `direct_copy_kernel_cuda` groups firing 65/66/65 times per incremental
  forward (196 launches, 547.9 us, **4.93 ms/frame**), and the census proves
  only 65 of them are an aten call anyone wrote.

The other 131 are invisible at the source level. Their origin:

`PatchEmbed.forward` ends with `rearrange(x, "B C H W -> B H W C")` — a
**permute**. `x + gate(...)` is a TensorIterator whose output inherits that
layout, so the permutation propagates through all 64 residual sites, and every
one of the 65 `LayerNorm`s then pays for it **twice**:

1. autocast's fp16 -> fp32 `_to_copy` preserves the permuted strides (the tensor
   is non-overlapping and dense, so `preserve_format` keeps them), and
2. `layer_norm_cuda`'s `expect_contiguous()` copies **again**.

Ranked in-graph at the real T=1 shapes (`glue-rank.json`), the chain
`layer_norm + modulate` was the single most expensive glue chain in the body —
4 kernels, 9.45 us/call, **5.53 ms/frame**, 20.7% of the incremental body.

## 3. What shipped

`omoe/oasis_glue.py` (new; the path does not start with `omoe/model`, so the
guard's ambient-node check never runs on it) + method-body-only edits in
`omoe/model_oasis.py`. Four deletions:

| # | lever | why it is EXACT |
|---|---|---|
| A | one `.contiguous()` at the head of the residual stream | value-preserving by definition — `layer_norm` was already computing on the contiguous bytes. Deletes **both** copies at every downstream site. |
| B | `x + gate(y, g)` -> one kernel that also emits the fp32 companion the next `LayerNorm` needs | ATen's fp16 `mul` rounds the product back to fp16 and the `add` rounds again; the kernel does `f16(f16(g*y) + x)` with the same two roundings. The companion is the widening of that *same rounded* value — literally the tensor autocast would have produced. |
| C | `1 + scale` folded into the modulate kernel | reproduces upstream's `f32(f16(f32(scale) + 1))` double rounding. |
| D | `silu(c)` hoisted | all 33 `adaLN_modulation` sites are `Sequential(SiLU, Linear)` over the *same* `c`; identical op on an identical tensor. Memo keyed by object identity, holding its key alive so an id cannot be reused under it. |

Every kernel runs through the house `_FusedOp` discipline already established by
`oasis_pointwise._FUSED_EXACTNESS`: `enable_fp_fusion=False`, one element per
thread (`BLK == 32*num_warps`) so ptxas 12.8 cannot re-fuse a packed
`mul.rn.f32x2`/`add.rn.f32x2` pair into FFMA, a **PTX scan that rejects any
compiled kernel containing a packed or fused float op**, and a per-shape
`torch.equal` verdict that is cached and whose failure permanently demotes that
shape to the fallback. All verdicts came back `True`; zero fallbacks.

## 4. Mechanism, per body, before -> after

`kernel-profile-graph_noglue.json` vs `kernel-profile-graph.json`:

| body | runs/frame | launches/fwd | GPU busy/fwd | us/kernel | ms/frame |
|---|---:|---:|---:|---:|---:|
| `fill` T=32 | 1 | 889 -> **600** | 13.106 -> **9.636** ms | 14.74 -> 16.06 | 13.106 -> **9.636** |
| `incr` T=1 | 9 | 867 -> **578** | 2.969 -> **2.199** ms | 3.42 -> 3.81 | 26.72 -> **19.79** |
| per frame | — | 8692 -> **5802** | — | — | 39.822 -> **29.431** |

Per-kernel-group delta in the **incremental** body (us per forward):

| group | n/fwd before -> after | us before -> after |
|---|---:|---:|
| aten `direct_copy` (cast + contiguous) | 196 -> 68 | 547.9 -> 195.5 |
| aten `mul` (gate broadcast) | 70 -> 6 | 227.9 -> 15.1 |
| aten `add` (residual) | 66 -> 2 | 193.7 -> 5.2 |
| aten `add` scalar (`1 + scale`) | 65 -> 0 | 98.8 -> 0 |
| aten `silu` | 34 -> 2 | 64.5 -> 4.0 |
| triton `modulate` -> `modulate+scale` | 65 -> 65 | 121.1 -> 122.5 |
| triton `residual+fp32` (new) | 0 -> 64 | 0 -> 129.7 |
| **cuBLAS nvjet GEMM** | **164 -> 164** | **908.2 -> 911.0** |
| **aten `native_layer_norm`** | **65 -> 65** | **239.2 -> 248.3** |

The last two rows are the honesty check: **GEMM count and GEMM time are
unchanged**, so this deleted glue rather than moving work. `native_layer_norm`
itself got 3.8% *slower* (it now reads the stream's own contiguous buffer instead
of a freshly staged one) while the 352 us of copies around it vanished.

Modelled device delta -10.39 ms/frame vs measured wall delta -9.85 ms/frame —
they agree, so the wall win is the device win and not a host-gap artifact.

## 5. Acceptance

```
python -m omoe.smoke                                   -> SMOKE PASS
python -m orchestrate.guard task/oasis-incremental-body-kernel-count-floor \
        --warnings-as-errors                           -> guard: PASS   (0 WARN lines)
python -m omoe.gate_oasis 200                          -> GATE PASS
python -m omoe.gate_oasis 200 --negative-control       -> CONTROL PASS
python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 \
        --warmup 2 --ab graph_noglue,graph
```

**Gate at production length (200 frames)** — `evidence/gate-200f.log`:

```
[1] PASS  candidate(graph) vs oracle latents: rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000 (bar 0.999)
[2] PASS  worst single-frame rel-L2 0.000e+00 at frame 0 (bar 8.000e-03)
[3] PASS  decoded uint8 frames: 0/138240000 bytes differ (0.0000%), rel-L2 0.000e+00
[4] PASS  oracle rerun is bit-identical — the pinned noise stream is actually pinned
[5] PASS  candidate seam left all 302 parameter tensors untouched
[6] PASS  exercised 169 saturated-window frames (i >= 31) of 200
```

**Negative control at 200 frames still convicts** — rel-L2 7.354e-01, cosine
0.715705, worst single frame 1.008e+00 at frame 52. **The bar (8e-3 / 0.999) was
not touched.**

> **Gate-length note (owner exchange mid-run).** This worktree was cut from
> `7d5296e6`, which predates the owner's `24ff5252` widening `DEFAULT_FRAMES`
> 36 -> 200 on `main`, so a bare `python -m omoe.gate_oasis` here really does run
> 36 frames — `evidence/gate-36f.log` is correctly labelled and is the fast-loop
> result only. `omoe/gate_oasis.py` is **whole-file protected**, so I neither
> edited it nor merged `main` (either would have tripped the guard against my
> recorded base). The acceptance result is the explicit
> `python -m omoe.gate_oasis 200` run above, which is the same measurement the
> new default produces. `feedback-rollout-gate-length-must-match-production`
> HELD as a discipline, though it could not bite here: the candidate is
> `torch.equal` at the tensor level, so 36f and 200f both read 0.000e+00.

**Paired A/B** — `evidence/paired-ab.log`, round-blocked, `--warmup 2`:

```
graph_noglue  ms_per_frame_saturated  39.38  median of 5  (min 39.31 / max 39.40, span 0.08, budget 5.00)  NOISE OK
graph         ms_per_frame_saturated  29.53  median of 5  (min 29.51 / max 29.56, span 0.05, budget 5.00)  NOISE OK
PAIRED A/B  graph_noglue -> graph  39.38 -> 29.53 ms/frame  +25.01%
            (median of per-round deltas +24.96%, consistent sign: True)
```

**Stronger than the gate**: `evidence/glue-faithfulness.json` runs both arms in
one process and asserts `torch.equal` on the *denoiser output tensor* for the
T=32 fill body, the T=1 incremental body, **and a T=7 ramp shape** (which runs
the eager path with the same shadows installed). All three: `True`, max|Δ|
`0.000e+00`.

## 6. What was falsified

**(a) The uniform per-kernel-floor model over-predicts.** TASK §2's arithmetic
was "at 3.41 us, halving the incremental body's kernel count is worth ~13
ms/frame". I deleted **33.3%** of the incremental body's kernels and recovered
only **25.9%** of its device time, and the surviving body's us/kernel went **up**
(3.42 -> 3.81). The floor is not uniform: the deletable kernels were the
*cheapest* ones — tiny broadcast ops and copies well below the mean. Use the
measured cost of the specific groups, not count x mean.

**(b) The lever was layout, not arithmetic.** My first working version fused
gate+add, `1+scale` and silu but left the layout alone. It was correct,
bit-identical — and worth only **-1.74 ms/frame**, which would have *missed*
the 1.97 ms bar. The fused residual kernel reported `residual_fused: 0,
residual_fallback: 576`: eligibility required a contiguous `x`, and the stream
is permuted at all 64 sites. Adding one `.contiguous()` at the stream head took
the same candidate from -1.74 to **-10.39 ms/frame**. `walloss-b200-layout-glue-tiny-grid`
("delete tiny-grid children rather than tune kernels that should not exist") was
the decisive recipe, not the kernel-count-floor one.

**(c) `adarms-modulation-table-precompute` is NOT_APPLICABLE here** — precondition
falsified by structure, not measurement. It needs the conditioning to depend
only on the frozen step schedule. `c = t_embedder(t) + external_cond(actions)`:
the first term *is* schedule-only (10 fixed vectors, the same on every frame),
but the action window changes per frame and `SiLU` is not additively separable.
Hoisting to the fill step gives 9x32 projections per frame either way — **zero**
saving. Kept as `_rejected_adaln_modulation_table`.

**(d) Batched adaLN GEMM — rejected unmeasured, on the recipe's own stated
failure mode.** The 32 `1024 -> 6144` adaLN `Linear`s share one input and would
concatenate along N into a single GEMM, deleting 31 launches. Ceiling: they are
the largest single kernel group left (32 launches / 267.1 us = **2.40 ms/frame**,
moving 12.6 MB/launch at ~1.5 TB/s on a ~8 TB/s part, so most of it is M=1 GEMV
inefficiency). Not takeable: `adarms-modulation-table-precompute` names exactly
this ("batched (M=N) projection can differ ~1 ULP from the per-step (M=1) GEMM"),
and this target already paid for it once — `remember_external_cond` documents a
K=25 retile 9.537e-07 off the oracle that took the 200-frame gate to rel-L2
1.637e-01. Kept as `_rejected_batched_adaln`.

**(e) Fusing `native_layer_norm` itself — deliberately not attempted.** ATen's
`vectorized_layer_norm_kernel` accumulates with a Welford tree whose order is set
by its vector width and warp-reduction shape; reproducing it bit-for-bit is a
research problem, and anything less is a per-op rounding difference in a rollout
whose worst frame is the last frame. Deleting the two copies *around* the
reduction got 130 of the 195 launches the full fusion would have taken, at zero
numerical exposure. Kept as `_rejected_fused_layernorm`.

## 7. TASK §4 — attention kernels per body, and their sites

Asked for regardless of whether it helps this candidate. Both are 16 launches
per forward in both bodies; this candidate does not touch attention, and the
numbers confirm it (all four within noise of the tip).

| kernel | body | ms/frame TIP | ms/frame AFTER | site |
|---|---|---:|---:|---|
| `sdpa_sm80_flash_fprop_wmma_f16_knob_6_128x64x64` | `fill` | 1.1419 | 1.1374 | **temporal** |
| `sdpa_sm80_flash_fprop_wmma_f16_knob_2_64x32x64` | `incr` | 1.8727 | 1.8742 | **temporal** |
| `sdpa_sm100_flash_fprop_f16_knob_7_128x128x64` | `fill` | 0.3180 | 0.3180 | **spatial** |
| `sdpa_sm100_flash_fprop_f16_knob_7_128x128x64` | `incr` | 0.9621 | 0.9594 | **spatial** |

**How the site mapping was determined** (not guessed —
`probe_kernel_profile.py:attention_site_dispatch`): under graph replay every
kernel is a child of one `cudaGraphLaunch` and carries no python stack, so the
script runs the real `block.s_attn` and `block.t_attn` modules **standalone**, on
the real weights, at both body shapes, under the profiler, and reads off which
SDPA kernel each dispatches. A graph replays exactly the kernels its capture
recorded, so the standalone dispatch is the in-graph dispatch for the same shape.

Two findings the manager should have for `oasis-sdpa-sm80-legacy-dispatch`:

1. **The sm80 legacy kernel serves the TEMPORAL site in both bodies; sm100 serves
   the SPATIAL site in both.** Unambiguous.
2. **On the incremental path the legacy dispatch is caused by the context cache's
   shape, not by the temporal site as such.** A genuine standalone T=1 temporal
   self-attention dispatches to `pytorch_flash::flash_fwd_kernel` — *not* cuDNN.
   It is specifically `q_len=1 / kv_len=32 / is_causal=False` (what
   `_temporal_forward`'s `incr` branch asks for) that lands on
   `sdpa_sm80_..._knob_2_64x32x64`.

Sizing that direction: at the incremental shape the sm80 kernel serving the
**tiny** temporal attention costs 208.2 us/forward while the sm100 kernel serving
the **much larger** 144x144 spatial attention costs 106.6 us — the tiny one is
**1.95x** the big one. Its K+V traffic is 18.87 MB per site per forward, i.e.
~1.45 TB/s against a ~8 TB/s part. After this candidate the two sm80 sites are
**3.01 ms/frame = 10.2%** of the 29.43 ms/frame device budget. Caveat the manager
needs: swapping the attention backend is **not** bit-identical, so unlike this
candidate it would put the 0.000e+00 standard at risk and the gate would have to
adjudicate it at 200 frames.

## 8. Kill switch, variants, and what stays reversible

* `OMOE_OASIS_GLUE=0` — or the `graph_noglue` variant — restores the previous tip
  exactly. `graph_noglue` is registered from `oasis_glue.py` (never from the
  frozen `model_oasis.VARIANTS`) and is the paired A/B baseline arm, the same
  role `graph_base` plays for the pointwise layer and `graph_nocontext` for the
  context layer.
* Default **ON** inside `graph`, because `omoe.gate_oasis` adjudicates `graph`
  and nothing else.
* Every shadow installs and removes through the existing `enable_candidate` /
  `disable_candidate` list, so the gate's oracle arm is untouched; stage [5]
  confirms all 302 parameter tensors are pristine.
* All three rejected mechanisms keep a `VERDICT` docstring with their measured
  ceiling and reopen trigger (TASK §6).

## 9. Next levers on this cell, with measured ceilings

Ranked by what is left in the **incremental** body after this candidate
(19.79 ms/frame of the 29.43 total):

| lever | ms/frame | bit-identical? |
|---|---:|---|
| adaLN M=1 GEMV batching | 2.40 | **No** — see §6(d) |
| `native_layer_norm` fusion | 2.24 | **No** — see §6(e) |
| sm80 temporal SDPA dispatch | 1.87 (+1.14 fill) | **No** — separate direction |
| remaining `direct_copy` glue (68/fwd, 195.5 us) | 1.71 | **Yes** — the temporal `v.contiguous()` and cache writes can be folded into the rope kernel's destination (est. ~0.5) |
| the 4 remaining GEMM groups | 5.64 | n/a — real work at 1.3-1.6 TB/s |

The only remaining **bit-identical** lever is the last of the layout glue, worth
roughly 0.5 ms/frame — below the 5% bar on its own. Everything larger now
requires spending the 0.000e+00 faithfulness standard, which is a manager call,
not a worker one. I stopped at one candidate of the three the budget allowed
because the second-best available move was worth ~0.5 ms against a 9.85 ms win
already banked, and the rest trade correctness margin.

TASK-DONE oasis-incremental-body-kernel-count-floor

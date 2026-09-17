---
slug: oasis-adaln-mstack-frame-hoist
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 28.628
metric_after: 28.092
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: adarms-modulation-table-precompute=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;vendor-gemm-reshape-problem-not-substitute-kernel=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;feedback-rollout-gate-length-must-match-production=HELD
direction_id: oasis-adaln-mstack-frame-hoist
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The frame-level M-stack of the adaLN step table is bit-identical (torch.equal on the whole 198,656-wide row at M=5 and M=9, and under a poisoned schedule) and ships default-ON at +1.87%, above the 1.80% the dispatch cited but below the 5% bar the task pre-registered as unreachable; the residual is a 0.294 ms/frame host tax that a direct 200-rep timing accounts for to 93% (0.274 ms), because eager work issued after the reuse key's device->host drain is exposed serial dispatch at 10.7-11.6 us/op regardless of its bytes.
direction_evidence: RESULT.md,runs/oasis-adaln-mstack-frame-hoist/evidence/paired-ab-c2.json,runs/oasis-adaln-mstack-frame-hoist/evidence/host-tax.json,runs/oasis-adaln-mstack-frame-hoist/evidence/hoist-exactness.json,runs/oasis-adaln-mstack-frame-hoist/evidence/fallback-probe.json,runs/oasis-adaln-mstack-frame-hoist/evidence/kernel-profile-graph_nomstack-graph.json,runs/oasis-adaln-mstack-frame-hoist/evidence/glue-kernel-floor.json
direction_reopen_trigger:
summary: The adaLN step table hoisted to the frame is bit-identical and worth +1.87% e2e default-ON; separately, the campaign's last untested direction (LayerNorm fuse) measures 4.06-4.37% against a 5% bar and is closed below it.
---

# Read the 388 MiB adaLN table once per frame, not nine times

**This is an ENABLE, not a WIN, and it was dispatched as one.** The lever was
pre-measured at 0.516 ms/frame = 1.80% against a 5% / 1.434 ms bar. Delivered:
**28.63 → 28.09 ms/frame, +1.87%**, median-of-5 round-blocked, consistent sign
5/5, at `GATE PASS` with rel-L2 exactly **0.000e+00**. `win_bar_met: false`.

Two things came out of the run that the manager did not have:

1. The hoist also makes `c` **dead** inside the captured `T=1` body, so
   `t_embedder` and its whole `cos`/`sin`/`cat`/2-GEMM/`silu` chain leave with
   it. In-graph that is 0.830 ms/frame, not the 0.516 ms cited — but only
   0.536 ms lands, because **eager work issued after the reuse key's sync is
   exposed serial dispatch at 10.7–11.6 µs/op** whatever its bytes — the single
   largest item is nine `torch.where` probes on one-element tensors, not the
   `M=9` GEMM. That accounting (§5) is the general
   result, and it is what took the candidate from +1.59% to +1.87%.
2. §4's measurement **closes the campaign's last untested direction below the
   bar**: fusing `vectorized_layer_norm_kernel` into the modulate kernel can
   recover 1.139–1.228 ms/frame = **4.06–4.37%** against 1.434 ms / 5%.

---

## 1. Acceptance (all commands run on the leased `CUDA_VISIBLE_DEVICES=0`)

```
$ python -m orchestrate.guard task/oasis-adaln-mstack-frame-hoist
guard: PASS — judges and oracle untouched by this branch.
```
**Zero WARN lines** (`grep -c WARN` → 0; `evidence/guard.log`).

```
$ python -m omoe.smoke
SMOKE PASS — everything imports and the op harness runs.
```

```
$ python -m omoe.gate_oasis                       # 200 frames, variant=graph
  [1] PASS  candidate(graph) vs oracle latents: rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000 (bar 0.999)
  [2] PASS  worst single-frame rel-L2 0.000e+00 at frame 0 (bar 8.000e-03)
  [3] PASS  decoded uint8 frames: 0/138240000 bytes differ (0.0000%), rel-L2 0.000e+00
  [4] PASS  oracle rerun is bit-identical (rel-L2 0.000e+00)
  [5] PASS  candidate seam left all 302 parameter tensors untouched
  [6] PASS  exercised 169 saturated-window frames (i >= 31) of 200
GATE PASS — eligible for acceptance.
```
**Stage 2, as the task asks explicitly: worst single frame 0.000e+00.** Not a
trajectory norm hiding a bad frame — there is no bad frame.

```
$ python -m omoe.gate_oasis --negative-control
  [1] off-by-one rotary control: gate said FAIL — correctly REJECTED
      (rel-L2 7.354e-01, cosine 0.715705; worst single frame 1.008e+00 at frame 52)
CONTROL PASS — the gate convicts a broken denoiser.
```

## 2. The metric

```
$ python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 \
      --warmup 2 --ab graph_nomstack,graph
  graph_nomstack  28.63 ms/frame  median of 5 (min 28.62 / max 28.79, span 0.17, budget 5.00)  NOISE OK
  graph           28.09 ms/frame  median of 5 (min 28.08 / max 28.31, span 0.23, budget 5.00)  NOISE OK
  PAIRED A/B  graph_nomstack -> graph   28.63 -> 28.09 ms/frame   +1.87%
              (median of per-round deltas +1.86%, consistent sign: True)
```

| | before | after | Δ |
|---|---:|---:|---:|
| `ms_per_frame_saturated` (median of 5) | **28.628** | **28.092** | **+1.87%** |
| per-round deltas (median +1.86%) | | | +1.655 / +1.881 / +1.854 / +1.857 / +1.900 % |
| `ms_per_denoiser_forward` | 2.86 | 2.81 | |
| `ms_per_frame_ramp` | 247.45 | 245.19 | unchanged within noise |

`graph_nomstack` is the dispatch tip (28.689 ms merged `a6e5095f`) reproduced in
this session at 28.63; `--warmup 2` was used as required.

Both candidates, same harness, same session shape:

| candidate | e2e | note |
|---|---:|---|
| C1 hoist only | 28.83 → 28.37 = **+1.59%** | `evidence/paired-ab.json` |
| C2 + memoized `t_embedder(t_stack)` | 28.63 → 28.09 = **+1.87%** | `evidence/paired-ab-c2.json` |

## 3. Evidence — what was attacked

`evidence/kernel-profile-graph.json`, both captured bodies replayed directly (30
timed repeats), which is the only way to get `fill` and `incr` apart.

At the tip the largest single kernel group in the `T=1` incremental body is the
batched adaLN GEMM:

| kernel | /fwd | µs/launch | ms/frame |
|---|---:|---:|---:|
| `nvjet_sm100_hsh_192x8_64x8_2x1_v_bz_bias_TNT` (the adaLN GEMM) | 1 | 66.72 | **0.600** |
| `t_embedder` chain (2 MLP GEMMs, cos, sin, cat, `+= cond`, `silu`, casts) | ~10 | ~2.1 | ~0.23 |

Nine incremental forwards per frame ⇒ the 388 MiB fp16 weight table is read
**nine times per frame**. Within a frame those nine steps share the action
window (the reuse key proves it on every call) and differ only in `t`, so all
nine conditioning vectors are determined at the fill step.

**After** (`evidence/kernel-profile-graph_nomstack-graph.json`, per body):

| body | arm | GPU busy /run | runs/frame | ms/frame | launches/fwd |
|---|---|---:|---:|---:|---:|
| `fill` (T=32) | `graph_nomstack` | 9.531 | 1 | 9.531 | 552 |
| `fill` (T=32) | `graph` | 9.530 | 1 | 9.530 | 552 |
| `incr` (T=1) | `graph_nomstack` | 2.057 | 9 | 18.511 | 533 |
| `incr` (T=1) | **`graph`** | **1.965** | 9 | **17.681** | **522** |
| **total in-graph device** | `graph_nomstack` → `graph` | | | **28.041 → 27.211** | 5349 → 5250 |

−0.830 ms/frame and −11 launches/forward, entirely in the incremental body; the
fill is untouched to three decimal places, which is the check that the hoist did
not quietly move work sideways.

## 4. The measurement the manager asked for — the LayerNorm-fuse ceiling

Method: in-graph µs/launch from direct graph replay; DRAM traffic from `ncu`
(`--metrics dram__bytes_{read,write}.sum`) over one replay of the `T=1` body.
**ncu is used only for traffic** — it serializes and flushes L2, so its
durations are not in-graph durations. Floor is
`recipes/single-launch-bytes-set-the-bandwidth-roofline`'s
`µs ≈ 2.10 + 0.167 × traffic_MiB`. ncu launch counts match the profiler's
exactly (66/65/65/64/64). `evidence/glue-kernel-floor.json`.

| kernel | n/fwd | in-graph µs/launch | DRAM MiB/launch | floor µs | measured/floor | ms/frame | fixed term ms/frame | % of tip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vectorized_layer_norm_kernel` | 65 | 3.77 | 0.585 | 2.20 | **1.71** | 2.203 | 1.228 | 4.37% |
| `elementwise_kernel<128,4,…nocast>` | 66 | 2.87 | 0.300 | 2.15 | 1.33 | 1.702 | 1.247 | 4.44% |
| `rope_kernel` | 64 | 2.11 | 0.338 | 2.16 | **0.98** | 1.215 | 1.210 | 4.31% |
| `residual_kernel` | 64 | 2.01 | 0.568 | 2.19 | **0.91** | 1.155 | 1.210 | 4.31% |
| `modulate_scale_kernel` | 65 | 1.95 | 0.570 | 2.20 | **0.89** | 1.139 | 1.228 | 4.37% |
| | | | | | | **7.414 gross** | **6.124** | 21.80% |

**Three of the five run BELOW the recipe's floor** (ratio 0.89–0.98). That is
not an error in the recipe — it was measured on an *isolated cold-L2 launch*,
and back-to-back replay inside a captured graph overlaps the launch term such a
probe pays in full. So the honest in-graph fixed term is **1.95 µs** (the
cheapest pointwise launch measured here) with 2.10 as the generous end.

**The answer.** Fusing `vectorized_layer_norm_kernel` into the modulate kernel
deletes 65 launches/forward. It cannot delete the work: the Welford reduction
still runs inside the receiving kernel. It cannot delete traffic either — the
intermediate is **L2-resident**, not DRAM: LayerNorm's fp32 in+out at the `T=1`
shape is 1.125 MiB of logical bytes but only **0.585 MiB/launch reaches DRAM**.
So a fusion recovers the fixed term and nothing else:

> **1.139 – 1.228 ms/frame = 4.06 – 4.37% of tip, against a 1.434 ms / 5% bar
> — BELOW THE BAR.**

The gross exposure the campaign had been carrying (2.203 ms/frame at this tip;
the task quoted 3.098 ms from a staler kernel mix) is, exactly as the task
suspected, meaningless until expressed against that floor. **This closes the
campaign's final direction on a measurement rather than a research problem** —
and it does so without anyone having to solve the actual hard part, which is
reproducing ATen's Welford order bit-for-bit (`_rejected_fused_layernorm`).

## 5. The mechanism, and the one number that generalizes

The difficulty the task named is real: the `T=1` body is captured on the first
saturated frame, so a 9-row table must exist at a fixed address with the gather
baked in *before* that capture. I took the **arm-before-capture** route. No
re-capture, so nothing lands in the measured region — confirmed by the per-frame
series (§7).

The design point that matters is that **arming is unconditional**. The captured
body always reads one fixed-address row buffer; *how that buffer gets filled* is
a host decision made fresh on every step. So the capture never waits for the
schedule to be known, and — the load-bearing part — **the schedule is not
load-bearing**:

- the row is selected by the step's **actual `t`**, looked up in a host dict;
- a `t` the table does not carry takes `direct`, the per-step chain, eager,
  bit-identical to the tip by construction;
- `t` is read in the **same single device→host drain the reuse key already
  paid**: `where(same, t[:, -1], -1).item()` — `-1` is unreachable for a
  diffusion index, so one `.item()` carries both the reuse verdict and the
  selector. Host scalar reads per frame: **30 before, 30 after.**

The schedule itself is learned from the ramp, which exposes 10 calls/frame at a
growing window for 30 frames before saturation. It comes out
`[899, 799, …, 99]` — `noise_range[9..1]`, as predicted.

### The host tax — the general result

In-graph saving 0.830 ms/frame; delivered 0.536 ms. The gap is not mysterious
(`evidence/host-ledger.json`, `--profile --profile-at saturated`, both arms):

| | `graph_nomstack` | `graph` | Δ |
|---|---:|---:|---:|
| GPU busy | 29.26 ms/frame | 28.64 | **−0.62** |
| wall − busy (host gap) | 7.11 ms/frame | 7.46 | **+0.35** |
| launches | 5866 /frame | 5799 | −67 |
| host scalar reads | 30 /frame | 30 | 0 |

(Absolute numbers are profiler-inflated; the deltas are the point.) Every eager
op the hoist adds is issued **after** the reuse key's device→host drain and
**before** the replay, so its cost is serial — `max(device, host)`, not the
overlap of the two. Timed directly on a settled engine, 200 reps
(`evidence/host-tax.json`):

| added op | device µs | host µs | **serial µs** | n/frame | ms/frame |
|---|---:|---:|---:|---:|---:|
| `build` (chain + `M=9` projection) | 73.99 | 40.79 | **73.99** | 1 | 0.074 |
| ↳ of which `silu(t_emb + cond)` | 20.89 | 20.79 | | | |
| `select` (one 388 KiB row copy) | 10.69 | 10.42 | **10.69** | 9 | 0.096 |
| `probe` (`where(same, t, −1)`) | 11.55 | 11.24 | **11.55** | 9 | 0.104 |
| | | | | | **0.274** |

**The ledger closes: 0.274 ms/frame accounted against a 0.294 ms gap (93%).**

The shape of it is the finding. These are 1-element and 388 KiB operations whose
cost is *entirely* dispatch — 10–12 µs each, not the ~2 µs their bytes would
predict on the roofline. The single largest item is not the `M=9` GEMM but the
**nine `torch.where` probes** (0.104 ms/frame), one elementwise op on a
one-element tensor. Post-sync eager dispatch, not bandwidth, is what this hoist
pays with.

**That is why candidate 2 exists.** `c = t_embedder(t) + external_cond(actions)`
splits: the second term slides every frame, but the first is nine fixed vectors
for the life of the run. Memoizing `t_embedder(t_stack)` across frames cut the
per-frame rebuild from ~12 eager launches to three (`+ cond`, `silu`, the GEMM)
and moved the result **+1.59% → +1.87%** — a third of the delivered gain, from
deleting nine host launches per frame.

## 6. Exactness — verified, not argued

`recipes/autoregressive-rollout-compounds-fusion-drift` (ANTI, written on this
target) forbids "close enough": frame *i*'s latent is frame *i+1*'s initial
condition, and this target has already taken a 200-frame gate to rel-L2
1.637e-01 on a 9.537e-07 retile. Everything below is `torch.equal`.

**Runtime, per shape, cached, demoting.** `_MStackAdaLN._verify` recomputes the
*entire* per-step chain at `M=1` — `t_embedder`, `+= external_cond` row, `silu`,
the projection — and compares the whole 198,656-wide row. One check at the end
of the chain covers the two `t_embedder` MLP GEMMs (also M-stacked) as well as
the big one. Verdict `(9, float16) = True`, `(5, float16) = True`.

**End to end** (`evidence/hoist-exactness.json`, 48 frames, one process):

```
latents graph_nomstack vs graph: torch.equal=True  rel-L2=0.000e+00  0/442368 elements differ
```

**The falsification test** (`evidence/fallback-probe.json`). The claim "a
mis-learned schedule costs time and never bits" is about a path the happy case
never takes, so it was forced:

| ddim_steps | case | `torch.equal` | rel-L2 | table hits | `direct` | M |
|---|---|---|---:|---:|---:|---:|
| 10 | hoist | **True** | 0.000e+00 | 170 | 0 | 9 |
| 10 | **poisoned** (`row_for → −1`) | **True** | 0.000e+00 | 17 | **153** | 9 |
| 6 | hoist | **True** | 0.000e+00 | 102 | 0 | 5 |
| 6 | **poisoned** | **True** | 0.000e+00 | 17 | **85** | 5 |

Every incremental step driven through the fallback, at two different step
counts, still bit-identical.

**Kill switch** (`evidence/killswitch-off.json`): `OMOE_OASIS_MSTACK=0` makes
`graph` behave identically to `graph_nomstack` — same `adaln_batched=10164`,
`adaln_hoisted=0`, latents `torch.equal`.

### Why `c` may be left uninitialized

Once the 33 sites read a slice of the armed row, `c` has **no consumer** in the
`T=1` body — `_block_forward` and `_final_layer_forward` pass it to
`GlueRuntime.adaln`, which returns a slice without reading it. `DiT.forward` is
upstream's frozen body and still computes `c = t_embedder(t)`, so
`_t_embedder_forward` returns an uninitialized tensor of the right shape/dtype
while the hoist serves: 0 launches, the allocation comes from the graph's own
pool. Deliberately uninitialized rather than zeroed — a zero fill would be one
more kernel and would make the value look plausible. `hoisting()` is False for
the `T=32` fill, for every ramp shape, and for `graph_nomstack`. If it were ever
read, stage 2 of a 200-frame gate would convict; it reports 0.000e+00.

## 7. No re-capture, and the series is flat

I did not take the re-capture route, so the task's conditional requirement does
not apply — but the check that would have caught it was run anyway. Per-frame
times over the saturated region, all 5 rounds (845 frames/arm):

| | `graph_nomstack` | `graph` |
|---|---:|---:|
| frame 31 (first saturated — where both arms capture the `T=1` body) | 29.07–29.38 | **28.56–28.77** |
| median over i > 31 | 28.62 | **28.09** |
| frames > median + 1 ms | 0 | 8 of 845 (0.9%) |

Frame 31 is elevated in **both** arms (it is the capture, which predates this
task) and the candidate is *faster* there — so arming + the first table build +
the one-time `_verify` cost less than the capture they sit next to. The
candidate's 8 outliers are non-periodic (64–68 consecutive, then 142, 146, 166),
i.e. a transient co-tenant rather than a per-frame mechanism; they inflate the
candidate's arm mean, so **+1.87% is if anything conservative**.

## 8. Recipes consulted — did each hold?

| recipe | outcome | what it changed |
|---|---|---|
| `adarms-modulation-table-precompute` | **HELD** | The recipe this task exists to dispose of. **Adopted** — §9. Two corrections appended to its `transfer:` line. |
| `single-launch-bytes-set-the-bandwidth-roofline` | **HELD** | Gave §4 its floor and the discipline of never quoting gross exposure. Corrected in-graph: its 2.10 µs fixed term is an *isolated-launch* number and three kernels beat it under replay. `transfer:` appended. |
| `vendor-gemm-reshape-problem-not-substitute-kernel` | **HELD** | "The operative variable is BYTES PER LAUNCH, not CTA count" is exactly why this lever is real: the M-stack changes no launch count in the frame's accounting, it changes 9×388 MiB to 1×388 MiB. |
| `autoregressive-rollout-compounds-fusion-drift` | **HELD** | Set the bar at `torch.equal` rather than 8e-3, and motivated the poisoning test in §6. Delivered 0.000e+00. |
| `feedback-rollout-gate-length-must-match-production` | **HELD** | Acceptance at 200 frames, stage 2 reported, not only the trajectory norm. Short runs (36/48 frames) used for iteration only. |

## 9. §6 of the task — dispose of `adarms-modulation-table-precompute`

**ADOPTED**, with the delivered gain at an unchanged gate: **+1.87%,
`ms_per_frame_saturated` 28.63 → 28.09, rel-L2 0.000e+00, 200-frame `GATE
PASS`.** Not a hedge.

Two corrections went into its `transfer:` line, because the recipe as written
would have talked the next worker out of this:

1. Its `failure-modes` says *"batched (M=N) projection can differ ~1 ULP from
   the per-step (M=1) GEMM — build the table at M=1 to stay bit-identical."*
   **It did not fire on this shape family**, at M=5 or M=9, including both
   `t_embedder` MLP GEMMs. Treat it as a hypothesis to verify per shape, not a
   law: what perturbs the bits is changing the **batching axis**
   (`bmm`/`baddbmm`/`grouped_mm` over stacked weights disagree on ~24.7% of
   elements) — not widening M.
2. Its precondition *"cond is a deterministic function of the step schedule"*
   can hold for **part** of `cond`. Here `c = t_embedder(t) +
   external_cond(actions)`: hoisting the schedule-only term across frames while
   rebuilding only the action-dependent remainder per frame is a third of the
   delivered gain.

`_rejected_adaln_modulation_table`'s STOP docstring is updated in place, as the
task asked. Its argument — *"9 × 32 projections computed once per frame is
exactly the 9 × 32 the loop already does. Zero saving"* — was a **launch-count**
argument, written before `_BatchedAdaLN` made the 33 sites one GEMM. Once they
are one GEMM the cost is the 388 MiB that GEMM reads, and eight ninths of that
traffic simply disappears. The half of it that was right (hoisting *across*
frames is blocked by the sliding action window) is kept, with its reopen
trigger.

New recipe drafted: **`recipes/captured-body-hoist-armed-slot-value-keyed`** —
arm a fixed-address slot before the capture and unconditionally; key the row on
an observed value, not a step counter; read that value in a drain you already
pay; and count added *eager* launches against deleted *in-graph* ones before
believing the in-graph delta.

## 10. Variants (§7 of the task — every one, with a reopen trigger)

| variant / class | verdict | where |
|---|---|---|
| `_MStackAdaLN` | **ENABLE**, shipped in `graph`, default ON | `omoe/oasis_glue.py` |
| `graph_nomstack` / `OMOE_OASIS_MSTACK=0` | baseline arm (the kill switch) | `omoe/oasis_glue.py` |
| `_rejected_adaln_modulation_table` | **SUPERSEDED** — half right; docstring rewritten | `omoe/oasis_glue.py` |
| `_rejected_batched_adaln` | SUPERSEDED (predecessor) | unchanged |
| `_rejected_fused_layernorm` | **STOP, now with a number**: §4 puts its ceiling at 4.06–4.37% < 5% | unchanged |
| `_BatchedAdaLN`, `_FusedResidual`, `_FusedModulateScale` | WIN (predecessors) | unchanged |

**Reopen trigger for `_MStackAdaLN`.** The residual on this group is now one
`M=9` GEMM of 65.8 µs/frame reading 388 MiB — there is no launch-count or M-axis
lever left on it. Reopen **only** on a weight encoding whose dequantized product
is `torch.equal` to the fp16 one (a lossless exponent/mantissa split the
epilogue recombines), **not** on fp8/int8, which is a per-op rounding difference
and is what this target's ANTI recipe forbids. Do **not** reopen hoisting
further out: the action window changes every frame.

**Reopen trigger for the host tax — costed, not guessed.** 0.294 ms/frame of the
0.830 ms in-graph saving is lost to exposed eager dispatch, itemized in §5.
Budget allowed three candidates and two were spent; the third was **specified
and measured but deliberately not built**, because it changes no decision the
manager makes about this cell (the bar is unreachable either way) and it is
worth more as a costed option than as a rushed edit. In priority order:

1. **Delete the `where` probe — 0.104 ms/frame, +0.37%.** Replace
   `(t[:, :-1] == t_ctx).all()` with `(t == t_full[step]).all()`, where
   `t_full[k] = cat(t_ctx, schedule[k])` is built once (both terms are
   run-constant). Identical kernel count to the tip, so the probe's 11.55 µs
   disappears entirely. **The safety condition is precise and is met: a counter
   may select the row iff the device-side key you compare INCLUDES the value the
   counter selected** — here the last column of `t_full[step]` is exactly table
   row `step`'s `t`, so a match still proves the row is right and a mismatch
   still degrades to a fill. What it costs is performance robustness, not
   correctness: a desync makes the rest of that frame fills. Gate it on "the
   previous frame hit all `S` steps" to bound that to one frame.
2. **Fold the 9 row copies into an in-graph `index_select` — 0.096 ms/frame
   gross, but ≈ net zero.** It trades 9 exposed eager launches (10.69 µs) for
   ~27 in-graph ones (~2 µs each) plus the index update. Measured, not assumed:
   `select` via a **precomputed** row view is 10.82 µs, no better than the 10.69
   µs slicing version, which says the cost is dispatch and not the slice — so
   shaving Python off this path is a dead end and only moving it in-graph helps.

Reopen (1) if a session ever measures exposed eager dispatch materially below
~10 µs, which would shrink it below noise, or take it as-is for +0.37%.

## 11. Delivery

Worker-owned and committed: `omoe/oasis_glue.py`, `omoe/oasis_context.py`,
`omoe/model_oasis.py` (the three `source_change_paths`),
`recipes/captured-body-hoist-armed-slot-value-keyed.md`, `recipes/INDEX.md`,
and the two `transfer:` appends. `RESULT.md` and `runs/**` left untracked for
the orchestrator. No vendor or `site-packages` edits; no `pip install`. Only
`CUDA_VISIBLE_DEVICES=0` per `.gpu-lease`.

Guard-clean per the task's §3 constraint: `omoe/model_oasis.py` changed only
inside non-frozen method bodies (`forward_candidate`, `enable_candidate`) — no
new module-level import, assignment, class, or `__init__` change. Every new
class and constant lives in `omoe/oasis_glue.py` / `omoe/oasis_context.py`,
reached by function-local import. `python -m orchestrate.guard` prints zero WARN
lines.

TASK-DONE oasis-adaln-mstack-frame-hoist

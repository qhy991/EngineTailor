---
slug: clef-295-layer-timing
verdict: PROBE DELIVERED
gate: n/a
default_on: false
win_bar_met: n/a
strategic_merge: false
regressions: none; no source changed and no frontier rebuilt
metric_name: mlp_window_ms_per_layer
metric_before: 38.77
metric_after: 27.56
metric_direction: lower
metric_level: L1
cell: clef-flash9b-4bit-m4-text-b1-4k-v1
gate_module: n/a
precision: int8-per-channel plus fp16 tier
recipe_ids: ane-offload-marginal-trade-and-engine-contention,ane-byte-guard-misses-neural-engine-misexecution
recipe_outcomes: CONFIRMED,APPLIED
direction_id: clef-w1-extension
direction_outcome: PROBED_GO
direction_reason_code: MARGINAL_TRADE_POSITIVE_BELOW_MEASURED_CLIFF
direction_reason: At ANE 8416 of 12288 the MLP critical path falls 28.6 to 29.5 percent at every registered shape with the Engine still the hidden arm by 15 to 27 percent, census PASS against a CPU_ONLY twin of the identical package; at 9440 the Engine rate collapses and the same layer is 14 to 20 percent slower.
direction_evidence: RESULT.md,devlocal/clef-295-layer-timing/reports/findings.md,devlocal/clef-295-layer-timing/results/timing-r1.json,devlocal/clef-295-layer-timing/results/marginal-i7168.json,devlocal/clef-295-layer-timing/results/marginal-i7168-shapes.json,devlocal/clef-295-layer-timing/results/marginal-m1.json,devlocal/clef-295-layer-timing/results/marginal-i6144.json
direction_reopen_trigger: n/a for W1, which proceeds to the bounded plan. W2 reopens only if post-extension exposed_ane_ms exceeds 5 percent of the MLP window at any registered shape.
summary: Per-layer timing on the shipped m4a012 frontier shows the Engine predict already fully hidden inside the GPU window, so W2 has at most 0.93 percent to recover and stops; the marginal column finds a large W1 win at ANE 8416 and a rate cliff just past it, so 294's 78 percent paper target is on the wrong side of the cliff.
---

# The Engine share should grow to 68.5%, not 78%, and the wavefront should stop

Probe only. No source changed, no frontier rebuilt, nothing admitted.
Shipped `m4a012` at `2d7667fe` on Apple M4, 16 GiB.

## The two answers #295 asked for

**W1 extension: GO.** Moving the split from 6880 to **8416 of 12288** Engine
neurons cuts the MLP critical path by **28.6% to 29.5%**, and it does so at
every shape the registered load admits — T = 512, 1024, 2048 and 4096 — not at
one convenient length. The Engine remains the hidden arm throughout, by 27% at
T=512 falling to 15% at T=4096.

**W2 inter-layer wavefront: STOP.** A wavefront exists to hide an exposed
Engine tail. There is none: `insitu − (handoff + gpu + merge)` is **≤ 0 in 26
of 28 rows**, and the single worst row exposes **0.93% of the MLP window**.
The W1 extension does not create a tail either. W2 would restructure the whole
forward to recover under one percent.

The owner's double-STOP rule required *marginal <3%* **and** *no W2 room*.
The second holds; the first does not, by an order of magnitude.

## The number that was wrong, and why

#294's paper plan targeted ~78% of the intermediate width on the Engine. At
that share — ANE 9440, a 131.4 MB program — the same layer is **14% to 20%
slower**. The Engine predict goes 22.3 ms at 8416 to **44.2 ms** at 9440 for
12% more neurons, the limiter flips from GPU to Engine, and the whole predict,
not the marginal part, starts setting the layer.

The GPU share scales linearly in neuron count. The Engine does not. The paper
arithmetic assumed a constant Engine rate; R1 exists to refuse exactly that
assumption, and this is the measurement that refuses it. **The cliff sits
between a 118.8 MB and a 131.4 MB program.** That bracket is measured; no cause
is claimed for it here.

Two comments in the tree (`m4a012.py:2530`, `a04.py:2458`) cite
`ane.LAYER_WEIGHT_BUDGET` as the bound the shipped 99.92 MB sits within. That
constant no longer exists in `ane.py`. The shipped split is sized against a
guard that is now only a comment.

## Evidence

| Check | Result |
|---|---|
| Column 1, shipped frontier | 28 rows, T × 7 layers, GDN and attention |
| Exposed Engine tail | ≤ 0 in 26 of 28 rows; worst +0.562 ms = 0.93% of the MLP window |
| Engine contention tax | **0**, measured — in-situ never exceeds the serial sum |
| Column 3, marginal shares | 4 shares; 6 of 8 (share, T) points faster |
| G1 census, isfinite first | 24 of 24 rows PASS, 0 non-finite |
| warm_cpu audit | identical `.mlpackage` reopened `CPU_ONLY`; worst corr 0.9953 |
| Swapout growth, column 3 | **0** on all four runs |
| Free after load | 0.249 GiB, within the host's usual band |
| Dual Metal locks | held on every device run |
| Source changed | **none** |

Timings are medians over 5 repeats after 2 warmups, on synthetic activations.
The three columns are the frontier's **own** closure callables, pulled out of
`create_mlp`'s returned `run`, so they are what a request invokes; the probe
raises if that closure ever changes shape.

**No quality claim is made from any timing here and none may be read out of
it.** The census establishes that an extended program computes what its own
CPU twin computes. End-to-end answer quality is what the gate and semantic
review in the implementation plan are for.

## Residency, which usually decides these

Growing the Engine share *shrinks* resident memory, because MLX holds the GPU
share's decoded weights in FP16 while Core ML holds the Engine's in int8:
MLX **−0.92 GB** over 32 layers against Core ML **+0.60 GB**, a net
**−0.31 GB**. That is arithmetic, not a measurement, and the #289/#291 lesson
is that residency is settled on the real path — which is gate 2 of the plan.

## What is not measured

One layer (15) carries the marginal column; the single-layer probe had one
layer's programs resident where the real stack has 32. The 8 attention layers'
non-MLP window is absent — `self_attn(h, None, None)` needs a mask and cache
the probe does not build — so the whole-forward figure of **−13%** is
extrapolated from the 24 GDN layers and is labelled as such. It lands inside
#294's paper band of −12% to −17%, which is the one part of that plan the
measurement confirms.

The bounded implementation plan, its six ordered gates and its fixed abort
conditions are in `devlocal/clef-295-layer-timing/reports/findings.md`.

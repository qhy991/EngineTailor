---
slug: jev-m4-lane-probe
verdict: TESTED — three measured facts; two levers re-ranked
gate: n/a (measurement-only, no source change)
metric: n/a
---

# jev-m4-lane-probe — in-forward decomposition of the Jev ANE wavefront on M4

Measurement-only task (no source change). The worker instrumented a faithful copy of
`enginetailor.models.jev.ane._wavefront_forward` (verified **bit-exact against the production engine**:
max |dp| = 0.0, same argmax, on row 655) and ran three probes under both Metal locks. Probe scripts and
raw JSONs: `runs/jev-m4-lane-probe/probe/`, `p1-wavefront.json`, `p1b-wavefront.json`, `p1b-wavefront-2.json`,
`p2-pad-cost.json`, `p3-census.json`, `p3-sizes.json`.

## Probe 1 — per-unit phase decomposition, row 655 (T=2786), 48 units

| phase | p1 sum (ms) | p1b sum (ms) | note |
|---|---:|---:|---|
| ANE `predict` wall (48 units) | **1368.1** | **1426.2** | median ~29.5–30.0 ms/unit; the dominant term |
| GPU→host `np.asarray(feed)` (t_down) | 430.3 | **1703.0** | attribution differs between probe revisions — see below |
| host→GPU join (t_up) | 50.9 | 48.5 | |
| feed build + transpose + zero-pad | 3.2 | 12.5 | |
| post-attn layernorm | 1.3 | 1.3 | |
| async mixer submission | 12.3 | 17.1 | |
| mixer graph submit | 0.4 | 0.2 | |
| instrumented total | 1866.5 | 3240.8 | |

The two probe revisions attribute the GPU-side wait differently: p1 times the asarray *after* the mixer
is already materialised (feed-only wait, ~0.43 s), p1b times it *including* the lazy mixer build (so most of
the GPU lane lands inside t_down, ~1.70 s). The robust, attribution-independent facts:

1. **The ANE predict lane is ~1.37–1.43 s per long row — the single dominant term** (~42–44 % of the full
   3.24 s request; the GPU mixer lane is several hundred ms smaller and largely overlapped).
2. The GPU→host feed path (mixer wait + one `[1, 2048, 1, 1408]` fp16 copy per unit) plus the join is a
   several-hundred-ms second term — reducible with persistent buffers / avoiding the per-unit numpy copy.
3. Feed build, layernorms, mixer submission, and the join are each ≤ ~50 ms — not levers.

## Probe 2 — synthetic `predict` cost vs PAD (lane economics)

| PAD | median ms (5 samples) |
|---:|---:|
| 704 | 9.44 |
| 1408 | 18.37 |
| 2816 | 34.29 (on-demand compile 0.6 s) |

Per-column cost ≈ 13 µs/column with negligible fixed cost — the ANE lane is compute-bound and linear in
columns. Consequence: K choice is nearly invariant (matches the M1 Pro k-sweep's padded-column-invariance);
a 2816 single-chunk family would save only ~24 round-trip overheads, not a lever.

## Probe 3 — program-set footprint

- 24 programs, 72 MB disk each → **1.73 GB on disk**.
- The wired-memory census (`vm_stat` around `_ensure_programs`) measured a +4.43 GB wired delta, but that
  window includes the 4.4 GB BF16 model load (engine init 4.9 s) — it is **conflated**, not a per-program
  wired figure. A clean per-program wired census (model already resident) remains open.

## Re-ranked levers (updates `OPTIMIZATION-ANALYSIS.md`)

1. **int8 ANE MLP programs — now the top lever.** The predict lane is confirmed on the critical path
   (~1.4 s/row, 42–44 % of the request) and scales linearly with columns; if ANE int8 is ~2× fp16 the lane
   halves to ~0.7 s → long-row request ≈ −0.7 s, suite ≈ **−15 to −18 %**. Preconditions: Jev-specific
   semantics-first probe (MiniCPM5's probe-7 failure is a warning, not a verdict for this program), per-channel
   int8 with calibrated input scale, then `gate_final` + control. Reopen trigger satisfied: the lane is on the
   critical path and the gate's error budget is generous (current candidate 0.048× stock KL vs the 1.5× budget).
2. **Host feed-path reduction** — recover part of the several-hundred-ms GPU→host chain (persistent buffers,
   avoid the per-unit `np.asarray` copy, fuse transpose+pad). Second lever after int8.
3. K/family choice — not a lever (column-linear, fixed ≈ 0).
4. Residency — the current 24-program set fits today; any larger fused/vision-tower set needs the clean
   wired census first.

## What this task deliberately did not do

- No source change anywhere (measurement-only); no int8 build; no vision-tower Core ML conversion (that is
  the separate `jev-m4-vision-ane-probe` task).
- The wired census is not clean (model-load conflation) — recorded as the one unresolved measurement.

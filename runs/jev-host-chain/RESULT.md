---
slug: jev-host-chain
verdict: FALSIFIER-DONE — copies free (unified memory); the join's strided GPU transpose (402 ms/row) is the exposed chain cost; lever = transpose on ANE inside the program
gate: n/a yet (falsifier stage, probe-side only)
metric: n/a yet
---

# jev-host-chain — QUEUE #2: host-chain reduction on the wavefront

## Step 1 — falsifier probe: pure copy vs mixer wait (DONE, 2 runs)

`runs/jev-host-chain/falsifier_probe.py` — instrumented copy of
`_wavefront_forward` (row 655, T=2786, 48 units, fp16 arm) with per-phase
timers separating what the lane-probe's p1/p1b conflated. Correctness: the
instrumented pass is bit-identical to `Engine.predict` (**max |dp| = 0.0**,
both runs). Receipts: `falsifier.json`, `falsifier2.json`.

| phase | run1 sum (ms) | run2 sum (ms) | note |
|---|---:|---:|---|
| predict (48) | 1300.4 | 1374.1 | fp16 arm (26-29 ms/unit); ANE lane |
| **join (48)** | **579.1** | **450.4** | the chain residue |
|   join_submit | — | 48.6 | host→GPU copy of the strided view (0.87 ms/unit) |
|   join_eval | — | **401.9** | GPU materialization of `mx.array(arr[0,:,0,:tlen].T)` (8.2 ms/unit) |
| mixer_eval (unit 0 only) | 1357.3 | — | first-unit mixer; later units overlap predict |
| feed_eval (48) | 85.6 | — | feed build completion (transpose+pad on GPU) |
| **copy_down (48)** | **0.8** | **1.0** | **pure GPU→host copy: FREE (0.02 ms/unit)** |
| **copy_up (48)** | **0.2** | **0.3** | **predict output read: FREE** |
| mixer_build (48) | 15.0 | 11.4 | python graph submission |
| feed_build (48) | 3.2 | 7.2 | submission only |

**Falsifier verdict (against the QUEUE.md premise)**: the per-unit
`np.asarray` copies are NOT the cost — unified memory makes both directions
free (≤1 ms total per row each way). The chain cost the lane-probe saw (p1
430 ms) is real but it is NOT copies: ~400 ms of it is the JOIN's strided GPU
transpose+materialization, and the probe's copy_down ≈ 0 (vs p1's 430 ms)
proves p1 was measuring the mixer/feed wait, not a copy. The GPU mixer lane
itself overlaps the predict lane (only unit 0's mixer ever blocks, 1.36 s
once; with int8 the predict lane is already 85% hidden per QUEUE #1's ABBA).

**The lever (revised)**: make the MLP program output token-major
`[1, tlen→PAD, 2048]` directly — one `transpose` op appended to the MIL body
(ANE-side, free-ish at these sizes) — so the host join is a contiguous
`[:tlen]` slice with no GPU transpose. Expected: −~400 ms GPU transpose per
long row + ~50 ms submit. Risk: the transpose may not place on the ANE or may
add predict time; a unit A/B (step 2) prices it before any engine change.

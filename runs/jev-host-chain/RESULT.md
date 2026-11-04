---
slug: jev-host-chain
verdict: STOP (measured falsifier) — copies free (unified memory); ANE-side transpose free but join_eval unmoved; deferred join relocates cost into feed_eval with zero net gain. Host chain is forced per-unit GPU work, not a lever.
gate: n/a (no gain to admit; v3 change semantically exact max|dp|=0.0 but not merged)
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

## Step 2 — ANE-side transpose unit A/B (DONE)

`transpose_probe.py` (both locks): layer-0 fp16 MLP program, channel-major (A)
vs token-major (B, `mb.transpose(x=y, perm=[0,2,3,1])` appended). Receipt
`transpose.json`:

- B output `[1, 1, 1408, 2048]`; A `[1, 2048, 1, 1408]`. Equality: undoing B's
  transpose reproduces A exactly (**max-abs 0.0**).
- Placement: B = 11/11 compute ops on `MLNeuralEngineComputeDevice` (the
  transpose included), no GPU/CPU preference — same as A (10/10).
- Predict: A 17.44 ms, B 17.32 ms (**overhead −0.12 ms — free**); disk
  75,503,045 vs 75,502,771 B (+274 B).

## Step 3 — v3 integration + the join_eval finding (DONE; lever DOES NOT PAY)

Source change committed at `f93e24f48` (FORMAT→`jev-ane-mlp-v3`,
INT8_FORMAT→`jev-ane-mlp-int8-v2`; program emits token-major; host join becomes
`mx.array(arr[0, 0, :tlen])[None]`, a contiguous slice). Old v2/int8-v1 caches
moved aside. Semantics verified two ways:

- **False alarm, root-caused**: the first v3 free-running probe reported
  max|dp| = 0.208 — because `falsifier_probe.py` still had the V2 join line
  (`arr[0,:,0,:tlen].T`) which misreads the token-major output. The ENGINE was
  never wrong: `localize_break.py` (same v3 engine, per-unit capture) gives
  **max|dp| = 0.0 vs the warmed reference and all 24 units' k=0 outputs exactly
  the v2 reference (0.0)**. With the probe's join fixed to token-major:
  max|dp| = 0.0 (receipt `v3_check3.json`).

- **The timing result (the real finding)**: with the correct token-major join,
  `join_submit` collapsed 48.6→53.4 ms (no change in substance) and
  **`join_eval` is 533.1 ms — NOT reduced** (v2 was 401.9–579.1 ms across runs;
  same range). The transpose on the ANE is free (predict 25.5 ms/unit ≈ v2's
  26–29 ms), the layout is exact, but the contiguous slice's GPU
  materialization costs the same as the strided one. **join_eval is intrinsic
  MLX deferred-graph materialization (unary elementwise + residual-add graph),
  not transpose/copy overhead** — moving the transpose to the ANE did not
  remove any GPU work, it only relocated where the (free) transpose happens.

**Verdict on the lever**: the ANE-side transpose does NOT pay. The ~400–580 ms
join_eval is the GPU-side realization of the per-unit output graph, which the
v3 change leaves untouched. The falsifier's promise (−~400 ms) is not
achievable by output-layout changes. The v3 code is semantically exact
(max|dp| 0.0) but delivers no measured wall-clock gain, so it is NOT a win;
kept on this branch as a documented dead end rather than merged.

## Step 4 — deferred/batched join realization (DONE; also does not pay)

`join_batch_probe.py` (both locks) A/B on the committed v3 engine, row 655:

| mode | t_text (s) | max|dp| | join_eval (ms) | feed_eval (ms) |
|---|---:|---:|---:|---:|
| baseline (per-unit realize, n=48) | 3.340 | 0.0 | 432.5 | 238.4 |
| deferred (realize at end, n=1) | 3.324 | 0.0 | **2.4** | **638.7** |

Receipts: `join_baseline.json`, `join_deferred.json`.

The deferred variant's join_eval collapses (432 → 2.4 ms; the per-realization
fixed overhead × 48 was the whole of the measured join_eval), but the GPU work
**moves into feed_eval** (238 → 639 ms): the next unit's `mx.eval(feed)` must
realize the lazy residual `hks[k] = hm + ymx` anyway, because the ANE needs a
materialized feed. End-to-end the two are identical (3.340 vs 3.324 s; the
small delta is noise / marginal fusion). **The join_eval is intrinsic per-unit
GPU realization of ~5.7 MB that the dependency chain forces once per unit,
independent of where it is scheduled** — not removable overhead.

## Verdict: **STOP (measured falsifier)**

The host chain is not a wall-clock lever on this schedule:

1. The per-unit copies are free (unified memory; copy_down ≤ 1 ms, copy_up
   ≤ 0.3 ms per row — falsifier step 1). The QUEUE.md premise (recover the
   copies) is falsified as written.
2. The ANE-side output transpose is free and exact but does not reduce the
   join (step 3): join_eval unchanged (~400–580 ms across runs).
3. Deferring the join realization relocates it into feed_eval with zero
   end-to-end change (step 4). The ~430 ms is forced per-unit GPU work.
4. The GPU mixer lane already overlaps the ANE predict lane (only unit 0's
   mixer ever blocks; QUEUE #1's ABBA showed the int8 lane win is ~85%
   hidden). What remains exposed on the long-row critical path after
   predict+mixer overlap is exactly this forced per-unit realization, and it
   is compute, not chain overhead.

The v3 source change (`f93e24f48`) is semantically exact (max|dp| = 0.0) but
delivers no measured gain; per AGENTS.md it is NOT merged — this branch
records the falsifier and the two priced dead ends. Suite timing is therefore
not claimed; no gate/bench run (nothing to admit).

What this task did NOT do: touch short rows (wavefront never engages there);
try GPU-kernel changes (QUEUE §4 closed GPU GEMM/kernel work); try avoiding
the host round-trip entirely for same-layer chunk pairs (would need the
next chunk's feed built from a GPU-resident y — a different decomposition,
left as the one structurally-different idea, unpriced).


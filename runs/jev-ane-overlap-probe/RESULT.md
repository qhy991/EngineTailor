---
slug: jev-ane-overlap-probe
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 20266.6
metric_after: 20266.6
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-ane-overlap
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: All three bridge variants beat the FP16-tip GPU MLP per layer in isolation (B: 46.3 vs 61.2 ms at T2786, 46.5 vs 50.2 at T2288 — the r3 pipe/tobytes bridge cost is gone in-process, np.asarray is a zero-copy view), but every wiring of the bridge into the real forward is falsified by a new measured blocker: the wired MLP must materialize its input, and the first mx.eval inside a layer drains the entire lazy upstream graph — eval(x) alone costs 4.9 s at layer 12 of the row-655 forward (vs 0.2 ms to build the feed from an already-evaluated x), so the wired row 655 is 4.3-5.1 s vs stock 3.97 s and all three variants regress 9-30 % end to end.
direction_evidence: RESULT.md,runs/jev-ane-overlap-probe/stage1-fp16-gpu-mlp.json,runs/jev-ane-overlap-probe/variant-b-wired.json,runs/jev-ane-overlap-probe/variant-a-wired.json,runs/jev-ane-overlap-probe/variant-c-sweep.json,runs/jev-ane-overlap-probe/variant-b-row-medians.json,runs/jev-ane-overlap-probe/inforward-decompose.json
direction_reopen_trigger: a mid-forward device boundary that does not force host materialization of the lazy graph — e.g. an IOSurface/MTLBuffer-backed Core ML input written by an MLX kernel (zero host sync), an MLX custom-op/C++ extension that calls the ANE from inside the graph, or an engine restructuring that materializes activations at every layer boundary anyway (making the drained graph a sunk cost shared with the stock path); the ANE compute itself is now 45.3 ms/layer in-process with a 0.05 ms bridge, so only the lazy-eval boundary remains.
summary: Isolated per-layer GO for in-process Core ML (46 vs 61 ms), but the in-forward falsifier is the lazy-graph drain: the first in-layer eval pays the whole upstream forward (4.9 s at row 655), so no variant wins end to end; NO-GO with the measured per-variant SLA tables.
---

# RESULT — jev-ane-overlap-probe: three ways to hide the ANE bridge cost against the FP16 tip (STOP, MEASURED_STOP)

Read-only probe, `integration_policy: archive_only`, no source change — dispatch
HEAD `f87fc87` unchanged, tree clean. Every measurement ran under both Metal
locks via `orchestrate.lock_run`, one model process at a time, MLX buffer cache
capped at 1 GiB (matching `enginetailor.models.jev.bench`), `vm.swapusage`
censused before/after every pass. 1 warmup + 5 timed samples per cell (3 for
row medians), medians and min/max spreads reported.

## Ordering rule honored

The registered gate and bench ran BEFORE anything was written under
`runs/jev-ane-overlap-probe/` (outputs staged in /tmp, then copied in):

- `python -m enginetailor.models.jev.gate_final` → **GATE PASS** on the
  unchanged FP16 tip (72 cases, mean KL 1.35e-5 = 0.084 x stock, worst 0.0104 =
  0.42 x stock, repeatable; receipt `runs/jev-ane-overlap-probe/gate.json`).
- Registered bench (stock arm, 8 timing rows, 5 repeats):
  `runs/jev-ane-overlap-probe/tip-bench.json` — row medians 457.3 / 462.0 /
  903.1 / 466.6 / 3967.0 / 5870.9 / 3999.7 / 4122.7 ms; suite mean
  **20266.6 ms** (the FP16-tip class; the 20261101e registered 12-block twin
  mean was 20252.0, twin spread 0.10 %). Contended desktop, as calibrated.

Jev CPU smoke PASS before any measurement (the repo-wide `enginetailor.smoke`
FAIL is the documented pre-existing `qwen35_dlite`/`mlx_lm` environment gap,
present at the dispatch base, unfixable under the immutable-venv policy).

## Knowledge sources used

- Skills: `.claude/skills/apple-ane/SKILL.md` + `references/lessons.md`
  (L6 overlap, L11 tanh-SiLU, L14 resident cap, L15 CPU handoff, L16
  transpose-on-GPU — all applied through the r3 program design, not re-measured);
  `skills/enginetailor-profiling/SKILL.md` (altitude ladder: this is a
  wall-vs-GPU-boundary question, and the evidence below shows exactly that);
  `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`
  (timed unit = the production call, census per block, lock discipline);
  `skills/metal-profile-report/SKILL.md` (attribution discipline).
- Metal KernelWiki (`mwiki query`, CPU-only): "Core ML predict blocks host
  thread ANE completion" → `metal-capabilities`, `mlx-rope-qk`, `msl-optimization`,
  `msl-softmax`, `quantization` reviewed; no page covers the Core ML host-blocking
  or MLX lazy-eval interaction (the decisive mechanisms here), consistent with
  r3/handoff-probe findings.
- Recipes: `ane-resident-mlp-gain-needs-unified-memory-headroom` (HELD),
  `ceiling-estimates-expire-when-the-tip-moves` (HELD) — outcomes below.
- Prior evidence consumed as instructed: r3 RESULT + its `ane.py` source
  (git `fa0cbc3`), handoff-probe RESULT, `runs/jev-fp16-compute/RESULT.md`,
  `targets/.../ANE-REUSE.md`, both owner amendments.

## Stage 1 — the GPU MLP to beat (same process, real activations)

FP16 tip (`JEV_FP16_COMPUTE` default on), real captured row-655 (T2786) and
row-1177 (T2288) MLP inputs, stock `Qwen3_5MLP` call with one `mx.eval`
(`stage1-fp16-gpu-mlp.json`):

| row | T | GPU MLP median (layers 0/6/12/18/23) |
|---|---|---|
| 655 | 2786 | **61.0-61.5 ms** (spread ≈ 0.4-4.4) |
| 1177 | 2288 | **49.8-50.6 ms** (spread ≈ 0.3-3.0) |

The TASK's ~60 ms estimate held. **No-cast finding**: on the FP16 tip the MLP
input arrives already FP16, so the BF16→FP16 cast r3 paid is gone by
construction (feed build 0.03-1.0 ms including pad+transpose; dtype verified
`float16` at capture). Bridge pieces on this tip: `np.asarray(feed).tobytes()`
8.8 ms at T2786 / 0.3 ms at T2288 (first-touch page-in), `np.copyto` into a
pre-allocated buffer 9.0 ms / 0.25 ms, host→GPU join 0.7 / 0.5 ms.

## Variant B — in-process Core ML (the r3 reopen trigger #1, measured)

Interpreter `minicpm-ocr-env-coreml` (coremltools 9.0, MLX 0.32.4, numpy 2.5.4
— same versions as the Jev venv plus coremltools). The r3 cached fixed-T2786
packages load by their content-addressed digest (24/24 resolved; 13.9 s; swap
census clean, resident 1.69 GB class, free disk 46 GB throughout).

**API surface** (`variant-b-api.json`): input/output are `multiArrayType`;
`MLModel` has **no `predict_data`** and no IOSurface/backed-array path in the
installed coremltools — `predict` takes a dict of numpy arrays and returns
`numpy.ndarray` directly (the Python-path conversion happens inside predict).
No zero-copy IOSurface option is exposed; what IS available is that `predict`
accepts any numpy view — and `np.asarray` of an evaluated MLX array is a
**zero-copy view** (unified memory), so the r3 9.5 ms GPU→host piece and the
11.9 ms pipe piece both vanish.

**Per-layer wired SLA** (`variant-b-wired.json`; feed build + zero-copy view +
predict + output→numpy + host→GPU + transpose/slice/eval):

| row | GPU MLP | B wired | gain | B spread | rel-RMSE (L0→L23) |
|---|---:|---:|---:|---|---|
| 655 (T2786) | 61.0-61.5 | **46.1-47.8** | **+13.7 to +15.2** | 0.6-9.2 | 0.0166 → 0.0003 |
| 1177 (T2288) | 49.8-50.6 | **46.2-47.8** | **+2.4 to +4.0** | 2.2-4.0 | 0.0155 → 0.0003 |

Per-piece (row 655, all layers): feed build 0.05, GPU→host **0.00** (zero-copy
view), predict **45.3** (the whole cost — matches r3's isolated 41.1 ms plus
in-process conversion overhead), host→GPU join 0.05 ms. The bridge is no longer
the boundary; the ANE predict wall is.

## Variant A — shared-memory child (measured)

Persistent ANE-venv child, `multiprocessing.shared_memory` payload, 5-byte pipe
header (`variant-a-wired.json`):

| row | GPU MLP | A wired | A spread | child predict |
|---|---:|---:|---|---:|
| 655 | 60.8-61.4 | 55.5-60.2 | 2.4-8.1 | 44.5-47.2 |
| 1177 | 50.3-50.7 | 47.6-50.7 | 2.2-3.2 | 44.4-46.4 |

Per-piece (row 655): feed 0.05, GPU→shared `np.copyto` **7.9-11.7 ms** (the
copy is real here — a distinct shared-memory destination), signal+predict
45.6-46.1, shared→GPU join 0.6-0.7 ms. **A is strictly dominated by B**: same
predict wall plus an 8-12 ms copy that B's zero-copy view eliminates. The pipe
transport r3 measured at 11.9 ms is indeed gone (the header round-trip is
inside the 45.6 ms signal+predict cell), but the shared-memory copy replaces
one cost with another. Falsifier for A: the 8-12 ms `np.copyto` into the shared
segment, which has no in-process counterpart.

Note: this run's program-load pass grew swap by ~0.9 GB (census 1768→2694 MB
total, no swapouts delta recorded as growth-attributable; swapins are idle
desktop noise per metal.md) — the 12 GB process guard was never approached and
free disk stayed ≥ 45 GB, but the resident-set census under A is materially
worse than B's, reinforcing B as the better base.

## Variant C — sequence-split overlap on B (measured)

GPU computes the first (1-f)T MLP rows (`mx.async_eval`), host thread runs the
zero-padded fixed-T2786 predict on the last fT rows, concat on GPU. Layer 12,
real activations (`variant-c-sweep.json`):

| f | row 655 split wired | row 1177 split wired |
|---|---:|---:|
| 0.3 | 51.2 | 51.0 |
| 0.4 | 49.5 | 48.8 |
| 0.5 | 49.0 | 51.4 |
| 0.6 | **48.5** | 52.4 |
| 0.7 | 48.5 | 54.6 |

Best f = 0.6 at T2786 (48.5 ms vs GPU 61.5) but the split is **worse than
plain B (46.3) at both shapes** and worse than the GPU at T2288 for f ≥ 0.5.
Mechanism (measured): the predict wall is shape-independent (~45-48 ms padded),
and the GPU share slows under overlap — eval-after-predict of the async GPU
share costs 47-59 ms regardless of the share's alone-time (16-44 ms), i.e. the
overlapped GPU work does not finish before the predict returns; at T2288 the
interference grows with f (57.6-59.0 ms at f ≥ 0.5 vs 36.3 alone at f=0.3).
The handoff probe's blocking-dispatch finding extends: even with the GPU share
submitted first, the host-blocking predict collides with the still-running GPU
share, and the join then waits for both. **C is dominated by B at both shapes;
its falsifier is the measured GPU-share slowdown under overlap (up to 3.5x its
alone-time at T2288 f=0.7).**

## The in-forward falsifier (the decisive measurement)

All numbers above are per-layer calls on captured activations with an otherwise
idle engine. Wired into the real row-655 forward (24 layers, crossover 1600),
every variant regresses (`variant-b-row-medians.json`,
`variant-b2-row-medians.json`, `variant-c-inforward.json`; stock anchor
re-measured under identical current conditions: 3972.9-3994.6 ms,
`stock-anchor-row655.json`):

| wiring | row 655 wall | vs stock 3.97 s |
|---|---:|---:|
| stock FP16 tip (off) | 3972.9-3994.6 | — |
| B wired (per-call feed buffer) | 4839.9 | +21.8 % |
| B2 wired (persistent feed buffer) | 4425.8 | +11.4 % |
| C wired (f=0.6 split) | 5201.9 | +30.9 % |
| row 1177 ON / OFF | 4853.3 / 3978.6 | +22.0 % |
| row 673 ON(x0) / OFF | 2459.2 / 459.1 | short rows must keep the GPU path |

Per-layer instrumentation inside the real forward (`variant-b-inforward-pieces2.json`,
`inforward-decompose.json`) locates the cost precisely:

- The bridge pieces are unchanged (predict ≈ 45-67 ms, join ≈ 1 ms) — but the
  **feed build costs 57-127 ms/layer in-forward** vs 0.03-1.0 ms on an
  already-materialized input.
- Decomposition at layer 12 (`inforward-decompose.json`): **`mx.eval(x)` alone
  costs 4899.6 ms** the first time it is forced inside the forward, while the
  feed build from the already-evaluated `x` costs **0.2 ms**. The stock forward
  is one lazy graph evaluated once at the end; the wired MLP is the first
  operation in the request that must see actual bytes, so its first eval drains
  the entire upstream graph (tower, embeddings, all previous layers' attention
  and norms) on the spot. The GPU-empty control (`gpu-empty-feed-check.json`)
  confirms the same expression costs 46 ms/layer when the input has no upstream
  graph, and a stock-MLP-with-forced-in-layer-sync control costs 4937 ms for
  ONE layer — the drain, not the ANE, is the in-forward cost.
- Every wiring variant that avoids the drain was tried and fails for the same
  reason (`variant-b-feed-variants*.json`): CPU transpose (5195 ms wall),
  GPU-concat (4323), joint `eval([x2, feed])` (4290, the best — it drains the
  graph once per layer and overlaps the predict's host block with nothing),
  persistent buffers (B2, 4426). The floor is set by "how much upstream graph
  must be drained at the first in-layer eval", not by the bridge.

This is the measured falsifier for the whole probe: **the boundary that matters
moved from the process/pipe (r3) to the lazy-eval graph.** In-process Core ML
solved r3's bridge exactly as its reopen trigger predicted — and uncovered the
next one behind it.

## Verdict against the win bar

The registered SLA: "GO when one variant is faster than the FP16 GPU MLP per
layer by more than its spread at both shapes" — **variant B clears this in
isolation at both shapes** (T2786: +14.5 ms vs 0.6-9.2 spread; T2288: +2.4 to
+4.0 ms vs 2.2-4.0 spread — marginal but positive). But the same SLA requires
the warm row medians and the projected suite gain, and every wired row is
9-31 % slower with the offload on. Projected suite effect with crossover 1600
(four long rows offloaded at the measured ON/OFF ratios): ≈ **+7.9 % (worse)**.
**NO-GO.** The per-layer GO does not survive the forward, and the mechanism is
measured, not speculative.

No admission is claimed (read-only probe; the tip's registered bench and gate
receipts above are the unchanged-tip evidence; `default_on` unchanged; the
stock path was restored and re-verified after every wiring).

## What would reopen the direction (for the candidate task)

1. **A device-side boundary that never forces host materialization**: the
   predict input written by an MLX kernel into an IOSurface/MTLBuffer-backed
   Core ML input. The installed coremltools 9.0 exposes no such backing
   (`predict` is numpy-dict only, no `predict_data`), so this needs either a
   newer coremltools with `MLTensor`/IOSurface predict paths, a Swift/Objective-C
   helper owning the ANE model with an IOSurface input, or an MLX custom op
   (C++/Metal) that calls into Core ML from inside the graph — the last would
   also remove the in-layer eval entirely.
2. **An engine that materializes activations per layer anyway**: if the forward
   were restructured to eval at every layer boundary (e.g. for a cross-layer
   GPU/ANE pipeline — the TASK's optional wavefront), the drain becomes a sunk
   cost shared with the GPU path, and variant B's 46 vs 61 ms/layer would then
   be the honest comparison. The optional cross-layer wavefront was not built
   (budget); from the measured per-chunk timings it would need exactly this
   per-layer materialization plus GDN-state and causal-attention carry across
   chunks — the GDN recurrence (`gated_delta.py`) is sequential in T, so a
   chunked wavefront must carry its recurrent state at every chunk boundary;
   priced from the r2b attribution (GDN + attention ≈ 35 % of the request on
   row 655 alongside the MLP's 35 %), the wavefront's ceiling is bounded by the
   same drain unless (1) holds.
3. The ANE compute itself is now fully proven in-process: 45.3 ms/layer
   (T2786), zero-copy feed, 0.05 ms join, swap-clean 1.69 GB resident set
   beside the loaded model, rel-RMSE 0.0003-0.0166 vs the FP16 GPU path
   (in the r3-measured 0.002-0.022 class).

## Recipe outcomes (contract recipe_ids)

- `ane-resident-mlp-gain-needs-unified-memory-headroom` — **HELD**: the
  memory precondition stayed satisfied in every pass (24-program 1.69 GB set
  resident, no swapouts attributable, free disk ≥ 45 GB, process under the
  12 GB guard), and the recipe's warning that the per-layer ANE advantage does
  not multiply into an end-to-end win held again — this time through the
  lazy-graph drain rather than the pipe.
- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: r3's wired-path
  ceiling (72.9 ms, "lost to the bridge") expired the moment the bridge moved
  in-process (46.3 ms); the new measured wired-in-forward ceiling
  (row 655 ≈ 4.4-4.8 s vs 3.97 s stock) supersedes both and is itself pinned
  to this tip's single-eval forward structure.

## Evidence inventory (all untracked, orchestrator-owned)

`runs/jev-ane-overlap-probe/`: `tip-bench.json` (registered stock bench),
`gate.json` + `candidate-1/2.json` (GATE PASS receipts), `stage1-fp16-gpu-mlp.json`
(GPU MLP baseline + bridge pieces), `variant-b-api.json`, `variant-b-wired.json`,
`variant-a-wired.json`, `variant-c-sweep.json`, `variant-b-row-medians.json`,
`variant-b2-row-medians.json`, `variant-c-inforward.json`,
`variant-b-inforward-pieces.json`, `variant-b-inforward-pieces2.json`,
`variant-b-feed-variants.json` … `variant-b-feed-variants4.json`,
`gpu-empty-feed-check.json`, `idle-vs-forward-bridge.json`,
`inforward-decompose.json`, `sync-only-control.json`,
`stock-anchor-row655.json`, and the probe sources under `probe/`
(`common.py`, `stage1_baseline.py`, `variant_a.py`, `variant_b.py`,
`variant_c.py`, `row_projection.py`, `ane_r3.py` — the r3 source preserved via
`git show fa0cbc3`). Compiled packages stay in the host cache
(`~/.claude/cache/enginetailor-jev-ane-mlp/`) outside the evidence tree;
temporary activation captures (1.4 GB) were deleted after measurement.

## Deviations / notes

- Variant B (and C, and the row projections) run under
  `minicpm-ocr-env-coreml` per the TASK's interpreter table; the registered
  gate/bench and stage 1 ran under the immutable Jev venv. All GO/NO-GO
  comparisons are same-process pairs, so ratios are interpreter-insensitive;
  the stock row-655 anchor was re-measured under the coreml venv too
  (3972.9-3994.6 ms — same class as the Jev-venv bench median 3999.7).
- The first row-projection run lacked the 1 GiB MLX buffer-cache cap (an
  oversight); it was re-run with the cap (`mx.set_cache_limit(1 << 30)`,
  matching the registered bench) and the capped numbers are the ones reported.
  The uncapped run's swap growth (to 8.8 GB) is retained as a negative control
  demonstrating why the cap is mandatory for any bridge that allocates
  per-call feeds.
- The optional cross-layer wavefront was priced from existing measurements
  rather than built, per the TASK's "only if time remains" clause and the
  drain finding above (it cannot win without reopen trigger #1 or #2).
- `mwiki` queries returned no page covering the two decisive mechanisms (Core
  ML host-blocking predict under MLX async_eval; MLX lazy-graph drain at a
  forced in-layer eval) — recorded as a knowledge-library gap, not a blocker.

## Owner correction: the in-forward falsifier is serialization, not a lazy-graph drain

Owner-side re-measurement, 2026-11-01, haiyan-mac (M1 Pro), FP16 tip `0671a83` code, interpreter
`minicpm-ocr-env-coreml`, both Metal locks, MLX buffer cache 1 GiB, one process, row 655 (T2786),
1 warmup + 3 samples per arm. Swap 2.0-2.9 GB throughout. Script and receipt (host-only):
`runs/jev-ane-overlap-probe/evidence/owner-rootcause/{rootcause.py,rootcause.json}`, SHA-256
`a034e8234cdf5de855a904399753ef5522393c48827ed76a1b0b94ad9103b853` and
`f17a508efe088ade4299225f51a3949a0bf031e278975f6a0ea49feb102d31a2`.

| arm | row 655 median wall | vs stock |
|---|---:|---:|
| E1 stock FP16 tip | 3991.7 ms (3979.6-3997.6) | — |
| E0 cold first call of the process | 4058.1 ms | +1.7 % |
| E2 `mx.eval(x)` forced at every MLP input, GPU MLP kept | 4020.7 ms (4020.0-4032.6) | +0.7 % |
| E4 `mx.eval(x)` forced at layer 12 only | 3964.4 ms (3960.0-3975.8) | -0.7 % |
| E3 E2 plus a 45 ms host sleep per layer (GPU idle, no ANE) | 5377.3 ms | +34.7 % |
| E5 in-process Core ML MLP at every layer (variant B wiring) | 4129.3 ms (4091.7-4520.6) | +3.4 % |

What this changes in the RESULT above:

1. **The "lazy-graph drain" is attribution, not cost.** At layer 12, `eval(x)` takes 2685 ms, but
   the row wall does not move (E4). Those 2.7 s are the vision tower plus layers 0-11, which the
   stock forward pays anyway. Forcing one eval per layer costs +0.7 % (E2), so graph splitting,
   lost fusion and lost async submission are not the mechanism. The first-call trace costs
   +1.7 % (E0).
2. **The mechanism is serialization on the layer dependency chain.** The mixer of layer L+1
   needs the MLP output of layer L. While a host-blocking Core ML predict runs, the GPU has no
   queued work. E3 shows the price: 45 ms of GPU idle per layer adds 1.39 s. The ANE therefore
   wins only if its MLP beats the GPU MLP inside the forward, and it does not.
   - GPU MLP inside the forward: about 51 ms per layer. This is the E2 per-layer eval segment
     minus the E5 segment (108 vs 57 ms), and it is lower than the isolated 61 ms.
   - ANE predict inside the forward: 51-57 ms per layer (median about 52.5), against 43-47 ms
     back to back in isolation.
   - An ANE predict issued after 130 ms of ANE idle takes 73-88 ms (E6). The ANE pays a wake
     or ramp cost after idle gaps of the length the GPU mixer creates.
3. **The worker's +11-31 % rows and its 6.4 s sync-only control are not reproduced.** Here B
   wiring is +3.4 %, and a forced in-layer eval is free. That process also held two rows of
   24-layer captures next to 24 resident programs (swap 4.4 GB, footprint 9.5 GB at the time),
   so its absolute in-forward walls are paging-contaminated. This attribution is inferred, not
   re-measured.
4. **The reopen trigger in RESULT.md is aimed at the wrong boundary.** A zero-copy or in-graph
   ANE call removes about 1.5 ms per layer, but it leaves the serialization in place. What can
   reopen the ANE MLP is GPU work that runs during the ANE predict. A sequence-chunked
   wavefront across layers does this (`tasks/jev-ane-wavefront-probe.md`): the GPU runs the
   mixer of chunk k+1 while the ANE runs the MLP of chunk k.

Caveats: 3 samples per arm, no ABBA; differences below about 1 % are not resolved. The probe
held the Metal locks while the jev-profile-r3 worker was in its window, so label it contended.

TASK-DONE jev-ane-overlap-probe

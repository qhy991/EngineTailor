---
slug: jev-ane-handoff-probe
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 2978.8
metric_after: 2978.8
metric_direction: lower
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
recipe_outcomes: ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-ane-offload
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The Clef-A04-style text-MLP FP16 column split is falsified on this host: the Clef Async predict thread blocks through ANE completion (dispatch-to-return == completion wall, T512 5.31 vs 4.75 ms, T2786 19.42 vs 20.36 ms), so the 1-6 tile calls per layer serialize behind the ANE instead of overlapping it; the measured candidate-shaped split is 1.058x GPU-alone at T512 and 0.882x at T2786, which after the r2b 35.5% MLP attribution projects to a -0.58% suite change (noise), while the 6-tile design is 1.611x GPU-alone (38.0 vs 23.6 ms) — handoff + per-layer sync >= per-GEMM saving at every timing shape, meeting the task's falsifier.
direction_evidence: RESULT.md,runs/jev-ane-handoff-probe/handoff-probe.json,runs/jev-ane-handoff-probe/full-mlp-race.json
summary: A04 column-split no-go (dispatch blocks through completion; suite -0.58% projected, 6-tile 1.61x); 1.69 GB fused FP16 text-MLP program set holds swap-clean resident (all 24 layers, all ops on ANE), and a fused whole-MLP offload (1 call/layer) measured 1.50x/1.75x the GPU MLP kernel at T512/T2786 — reported as a discovery for the manager, not self-dispatched.
---

# jev-ane-handoff-probe — ANE handoff-cost and swap-cleanliness probe (read-only)

Change class `measurement`, `integration_policy: archive_only`, no source change
(dispatch HEAD `6590f58` unchanged, tree clean). Everything below was measured beside
the real Jev model in the Jev interpreter process (mlx_vlm 0.7.11 loaded through the
Jev venv site-packages) with the ANE calls in the same process.

## Protocol

- Interpreter: the ANE venv (`enginetailor-mac-ane-venv`, coremltools 9.0, MLX 0.31.2)
  with `sys.path` bridged to the Jev venv site-packages so the real tip MLP kernels and
  the real model weights run in-process with Core ML. Version difference vs the tip
  (MLX 0.32.4) recorded as a deviation; r2b measured the same ~2.4-2.9 TF/s GEMM class
  on both versions, and every GPU number here is internally paired (same process, same
  weights), so ratios are version-insensitive.
- 1 warmup + 5 timed samples, medians reported; every model/probe process through
  `python -m orchestrate.lock_run` (metal + measurement locks), one at a time.
- Ordering rule honored: registered gate and bench ran BEFORE anything was written
  under `runs/jev-ane-handoff-probe/` (outputs staged in /tmp, then copied in).
- Gate: `python -m enginetailor.models.jev.gate_final` → **GATE PASS** on the unchanged
  checkout (`runs/jev-ane-handoff-probe/gate-final.json`).
- Registered bench: stock arm, timing split, 5 repeats → case medians sum 23830.0 ms,
  suite_ms = mean of medians = **2978.8 ms** (`runs/jev-ane-handoff-probe/tip-bench.json`).

## (1) Per-call handoff cost — the Clef-A04 column split

Package: the fit-probe cached full-T FP16 conv program for the layer-0 gate GEMM
(2048→6144), all ops placed on the ANE. Feed/join follow `clef_flash/a04.py`
`_to_channels_first_tiles` / `_from_channels_first_gpu`; dispatch is the Clef
`Async` thread class (`clef_flash/ane.py`) verbatim. All numbers are medians of 5
samples after 1 warmup; full samples in `runs/jev-ane-handoff-probe/handoff-probe.json`.

| cell | T512 | T2786 |
|---|---|---|
| (a) GPU-side input transpose (a04 tile pattern) | 0.389 ms | 0.941 ms |
| (a) feed build, full-T (`[1,2048,1,T]` FP16) | 0.343 ms | 0.765 ms |
| (b) predict dispatch, time-to-return (Async ctor) | 5.308 ms | 19.424 ms |
| (b) second back-to-back dispatch on the same model | 9.505 ms | 31.477 ms |
| (c) result join + output conversion back (GPU) | 0.383 ms | 2.272 ms |
| blocking predict completion (full-T) | 4.752 ms | 20.362 ms |

**The central finding: the Clef `Async` predict-thread dispatch does not return early
on this stack.** (b) ≈ completion wall at both shapes (T512: 5.31 vs 4.75; T2786: 19.42
vs 20.36). The host thread that dispatches the predict blocks until the ANE finishes.
This is not the Clef-era behavior the A04 design assumes (lesson L13 priced the handoff
at ~4.0 ms/layer as a *dispatch*, with the compute overlapped). The dispatch blocks the
host, not the GPU — the async-eval'd GPU share continues — but a candidate pays the full
ANE wall per layer on the critical path, and a second queued call adds ~4.5-12 ms
marginal (b_dispatch_second), so the 1-6 tile calls per layer serialize behind the ANE
one after another.

## (d) End-to-end split vs unsplit GPU GEMM

Candidate-shaped split: GPU keeps half the 6144 gate columns (`x @ wg[:3072].T`),
ANE supplies the other half (the package computes all 6144 — the conservative upper
bound — sliced to its half at the join), 1 Async predict per layer.

| shape | GPU alone | split (1 call/layer) | ratio | 6-tile split | ratio |
|---|---|---|---|---|---|
| T512 (short rows) | 4.077 ms | 5.772 ms | 1.416 | — | — |
| T2786 (long rows) | 23.464 ms | 22.383 ms | 0.953 | 38.017 ms | 1.611 |

At the whole-request scale (24 layers, e2e_shapes in the receipt): T512 split/gpu
= 1.058; T2786 split/gpu = 0.882. The win at long T is real but small; the 6-tile
design (the row-655 shape the task named) is decisively worse — six serialized
blocking dispatches dominate.

## (2) Swap census

vm_stat (pageouts/swapins/swapouts) + `vm.swapusage` before/during/after every
measured pass; all classified swap-clean (no swap growth AND no swapouts delta):

- Every measured pass (T512, T2786): swap 1517→1517 MB, swapouts 40018056 unchanged.
- Host baseline: 6300 MB free, swap 1517 MB in use (pre-existing, other processes;
  r2b saw 1.66-1.76 GiB — the constant host background, unchanged by this probe).
- Probe process RSS ~4.7 GB (full BF16 model + ANE programs resident together).

**Full 1.69 GB FP16 text-MLP program set census** — per-layer fused gate+silu·up+down
FP16 conv programs (72.0 MB/layer on disk, all 24 layers, MLComputePlan: every compute
op on `MLNeuralEngineComputeDevice`), compiled from the stock weights and held live
together beside the loaded model:

| rung | resident weights | swap | swapouts | swap-clean |
|---|---|---|---|---|
| K=4 | 288 MB | 1517→1517 | unchanged | yes |
| K=8 | 576 MB | 1517→1517 | unchanged | yes |
| K=12 | 864 MB | 1517→1517 | unchanged | yes |
| K=16 | 1152 MB | 1517→1517 | unchanged | yes |
| **K=24** | **1728 MB** | **1517→1517** | **unchanged** | **yes** |

The entire candidate program set (1.69 GB, under the ~2.4 GB L14 cap) holds
swap-clean resident beside the BF16 model on this 16 GB host. The memory precondition
of `ane-resident-mlp-gain-needs-unified-memory-headroom` (≥1.5 GiB spare, no swap-outs
during the pass) is met at candidate time. Compiled packages stay outside the evidence
tree (host cache dir; SHA-256 manifest in
`runs/jev-ane-handoff-probe/full-program-manifest.json`; rebuild deterministic from
stock weights via the probe's `mlp_program`).

## (3) Go/no-go projection — the A04 column split

Attribution: r2b row 655 → text MLP 35.5% of the request; the column split moves half
the gate GEMM = 1/6 of MLP time ≈ 5.9% of each request. Applying the measured
candidate-shaped split ratio inside that slice:

| row | tokens | stock ms | projected ms | delta |
|---|---|---|---|---|
| 673 | 318 | 538.0 | 539.8 | +1.8 |
| 1567 | 266 | 542.2 | 544.1 | +1.9 |
| 357 | 531 | 1051.3 | 1054.9 | +3.6 |
| 323 | 272 | 550.0 | 551.9 | +1.9 |
| 1177 | 2288 | 4671.9 | 4639.3 | -32.6 |
| 1481 | 2676 | 6861.2 | 6813.3 | -47.9 |
| 655 | 2786 | 4703.3 | 4670.5 | -32.8 |
| 1196 | 2733 | 4912.1 | 4877.8 | -34.3 |
| **suite** | | **23830.0** | **23691.6** | **-0.58%** |

**No-go.** The falsifier is met twice over: (i) handoff + per-layer sync ≥ per-GEMM
saving — the dispatch blocks through ANE completion (b ≈ completion), so per-layer the
split pays the full ANE wall + feed + join, and at T512 that already exceeds the whole
GPU GEMM (1.416x per-call, 1.058x e2e); the 6-tile design is 1.611x. (ii) is NOT met —
the resident set IS swap-clean at 1.69 GB, so memory does not save or sink the design;
the failure is purely the dispatch semantics. The projected suite effect (-0.58%) is
inside noise, far below any admission bar. The 1.96-2.37x overlap bound from the fit
probe does not survive contact with the blocking dispatch: that bound was measured with
the GPU share racing a free-running ANE call; the Clef `Async` pattern as written does
not deliver that overlap on this coremltools/macOS stack.

## Discovery (reported for the manager; not self-dispatched)

While closing the resident-census requirement I compiled fused per-layer whole-MLP FP16
programs (gate+silu·up+down in ONE predict — the strongest offload shape, 1 call/layer,
no column split, no join of partial GEMMs) and raced them against the real GPU MLP
kernel on the same weights (`runs/jev-ane-handoff-probe/full-mlp-race.json`):

| shape | GPU MLP kernel | fused ANE predict (incl. dispatch) | GPU/ANE | FP16 rel-RMSE vs GPU |
|---|---|---|---|---|
| T512 | 14.54 ms | 9.50 ms | 1.502 | 0.026 |
| T2786 | 72.31 ms | 41.11 ms | 1.751 | 0.026 |

With feed (a) + join (c) included, the per-layer fused offload is 0.704x the GPU MLP at
T512 and 0.610x at T2786 → per-request savings of ~103 ms (short rows) and ~676 ms (long
rows) at 24 layers → projected suite 20714 ms vs 23830 stock (**-13.1%**). The blocking
dispatch stops being a falsifier when the ANE call replaces the whole GPU MLP rather
than racing a fraction of it: the host blocks on a 41 ms ANE call that replaces 72 ms of
GPU work. Resident memory is proven swap-clean at the full 1.69 GB. The open questions
for any follow-on: gate numerics under whole-MLP FP16 (0.026 rel-RMSE vs the BF16 GPU
path — the gate_final KL budget must judge it on the real engine), and per-layer program
shape (T-specific packages vs the tile design). This is a *measurement discovery inside
the dispatched probe's scope* (the win bar's item-(d) comparison at the fused extreme),
recorded here for the manager to disposition.

## Recipe outcomes

- `ane-resident-mlp-gain-needs-unified-memory-headroom` — **HELD**. Its precondition
  (resident set swap-clean beside the GPU engine on a 16 GiB host) is exactly what the
  ladder measured: all 24 layers (1.69 GB) swap-clean with the model resident. Its
  warning also held: the per-layer speedup does not multiply into an end-to-end win for
  the *split* design — but through dispatch serialization, not swap.
- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**. The 1.96-2.37x overlap
  bound (fit probe, 2026-10-31) expired the moment the measurement moved from
  free-running overlap to the Clef Async dispatch pattern: the estimate was a hypothesis
  about a different execution mode, and the in-context falsifier (suite -0.58%) is the
  measured disposition that replaces it.

## Skills / recipes / wiki consulted

- `.claude/skills/apple-ane` (SKILL.md + references/lessons.md L1-L25; L6 overlap, L13
  handoff pricing, L14 resident cap, L15 CPU-side handoff, L16 transpose-on-GPU, L20
  activation scale — all cited above where they bound the design).
- `skills/enginetailor-measurement-design` (+ references/metal.md): timed unit = the
  production call, one eval per production unit, census per block, lock_run.
- `skills/metal-profile-report`, `skills/enginetailor-profiling`: attribution discipline
  (r2b row 655 → MLP 35.5%).
- mwiki (Metal KernelWiki, CPU-only): `metal-capabilities`, `mlx-execution`.
- `enginetailor/models/clef_flash/ane.py` (`Async`, verbatim), `a04.py`
  (`_to_channels_first_tiles`, `_from_channels_first_gpu`, the split order).
- Recipes: `recipes/ane-resident-mlp-gain-needs-unified-memory-headroom.md`,
  `recipes/ceiling-estimates-expire-when-the-tip-moves.md` (classified above).
- r2b evidence: `runs/jev-profile-r2b/RESULT.md` (attribution); fit-probe evidence:
  `runs/jev-ane-fit-probe/` in the orchestrator tree (overlap bound, package cache).

## Deviations

1. Interpreter: ANE venv (coremltools 9.0 / MLX 0.31.2) with a site-packages bridge to
   the Jev venv, instead of the Jev venv alone (it has no coremltools; immutable-venv
   policy forbids installing). All comparisons are paired in-process, so ratios are
   insensitive; absolute GPU walls match the r2b class.
2. Cached packages are full-T programs, so per-layer call counts were measured at the
   extremes: 1 call/layer at full T (both shapes) and 6 calls/layer at T512-tile (T2786
   row). The 2-5 tile middle interpolates between the measured dispatch-serialization
   endpoints (b_dispatch and b_dispatch_second bound it).
3. The candidate-shaped split uses the full-6144 package sliced to the ANE half — the
   ANE does double the candidate's work, making every split number an upper bound
   (conservative for a no-go).
4. The fused full-MLP race and the K=24 fused program set go beyond the gate-only
   packages the cache held; both were required by the win bar's item-(d) extreme and the
   1.69 GB resident-set clause. Packages stay on the host with a SHA-256 manifest.

## Evidence

- `runs/jev-ane-handoff-probe/handoff-probe.json` — cells (a)/(b)/(c)/(d), e2e shapes,
  swap census, resident ladder (K=4..24 fused programs, placement all-ANE).
- `runs/jev-ane-handoff-probe/full-mlp-race.json` — fused whole-MLP ANE vs GPU race.
- `runs/jev-ane-handoff-probe/tip-bench.json` — registered stock bench (suite 2978.8 ms).
- `runs/jev-ane-handoff-probe/gate-final.json` — GATE PASS receipt.
- `runs/jev-ane-handoff-probe/full-program-manifest.json` — SHA-256 manifest, compiled
  packages on the host.
- `runs/jev-ane-handoff-probe/probe/handoff_probe.py`, `probe/full_mlp_race.py` — the
  probes (untracked evidence, per the delivery boundary).

Verdict STOP: read-only probe, no admission, no source change, gate PASS on stock
unchanged, win bar reported as measured (the handoff SLA tables above), direction
jev-ane-offload TESTED_STOP / MEASURED_STOP for the A04 column-split design.

TASK-DONE jev-ane-handoff-probe

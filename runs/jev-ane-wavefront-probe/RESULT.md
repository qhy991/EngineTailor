---
slug: jev-ane-wavefront-probe
verdict: STOP
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 2546.4
metric_after: 2212.0
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-ane-wavefront
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Read-only GO — a K=2 GPU/ANE diagonal wavefront (ANE MLP(L,k) overlapped with GPU mixer(L,k+1), chunks zero-padded to T=1408) beats the unchunked FP16 tip by 10.0-17.9% (median, 10 samples/arm, ABBA) on all four long rows with projected suite gain 13.1% and max |dp| <= 0.0073; no source changed, gate PASS on the tip unchanged.
direction_evidence: RESULT.md,runs/jev-ane-wavefront-probe/stage34-wavefront.json,runs/jev-ane-wavefront-probe/stage2-gpu-chunked.json,runs/jev-ane-wavefront-probe/stage1-aneside.json,runs/jev-ane-wavefront-probe/gate.json
direction_reopen_trigger:
summary: GO — wavefront K=2 PAD=1408 beats the FP16 tip on all four long rows (10.0-17.9%, suite -13.1%, max|dp| 0.0073, gate PASS unchanged); read-only probe, integration is the follow-up candidate task.
---

# Jev GPU/ANE wavefront probe — RESULT

Read-only measurement task at dispatch HEAD `f87fc87` (branch
`task/jev-ane-wavefront-probe`, worktree clean; `integration_policy:
archive_only` — no source changed, verdict STOP in the WIN/STOP sense is not
applicable, this is the read-only SLA with a **GO** recommendation for the
follow-up candidate task per the owner amendment
`campaigns/jev-m1pro-20261101f/amendments/OWNER-ANE-WAVEFRONT-20261101.md`).

## Verdict: GO (win bar met, read-only)

The contract `win_bar`: *"GO when the wavefront beats the unchunked FP16 tip by
more than its spread on all four long rows with a projected suite gain >= 2 %
and max |dp| within the stock-vs-oracle scale of the registered gate, else
NO-GO with the measured falsifier; no source change; GATE PASS on the tip
unchanged."*

All four conditions are met (rows 655/1481/1196/1177, one process,
interpreter `minicpm-ocr-env-coreml`, ABBA OFF-ON-ON-OFF, 5 samples per
block = 10 per arm, both Metal locks held, MLX buffer cache 1 GiB):

| row | T  | OFF median ms | ON median ms | gain % | OFF spread (min..max, in-window) | max \|dp\| |
|-----|----|---------------|--------------|--------|----------------------------------|-----------|
| 655  | 2786 | 3976.9 | 3265.1 | **17.9** | 3957.1..3992.2 (±0.4%) | 0.0012 |
| 1481 | 2676 | 5820.8 | 5235.8 | **10.0** | 5785.5..5889.8 (±0.9%) | 2.6e-05 |
| 1196 | 2733 | 4134.6 | 3466.9 | **16.2** | 4115.1..4202.2 (±1.1%) | 0.0011 |
| 1177 | 2288 | 3969.5 | 3430.8 | **13.6** | 3950.1..4008.3 (±0.7%) | 0.0073 |

- Every gain (10.0–17.9%) exceeds its arm spread by an order of magnitude.
- Guard row 673 (T=318, stock path in the ON arm): OFF 461.2 / ON 456.2 ms,
  max |dp| = **0.0** (bit-exact — short rows take the stock path unchanged).
- Suite projection (8-row equal weights, tip bench medians): 2546.4 →
  **2212.0 ms = −13.13 %** (bar: ≥ 2 %).
- max |dp| ≤ 0.0073 vs the registered gate's stock-vs-oracle scale
  (worst_stock_error 0.0249, worst_candidate_error 0.0104) — the wavefront's
  probability drift is within the same class (largest component is the FP16
  chunked-attention reordering, itself ≤ 7.5e-4 in stage 2; the ANE MLP adds
  ~0.007 on row 1177).
- `GATE PASS` on the unchanged tip: 72 cases, mean candidate KL 1.35e-5
  (0.084× stock), worst candidate error 0.0104 (0.42× stock), repeatable
  (receipts: `runs/jev-ane-wavefront-probe/gate.json`,
  `gate-candidate-1.json`).
- No source change; worktree clean at `f87fc87`; runs/** and RESULT.md
  untracked.

## The measured mechanism (what the follow-up candidate should build)

**Schedule** (probe `runs/jev-ane-wavefront-probe/probe/stage3_wavefront.py`):
units (L, k) for L in 0..23, k in 0..K−1 in layer-major diagonal order. Per
unit: build mixer(L,k) on the GPU (GDN or attention, stock modules, real
per-layer caches carried across chunks); `h = h + r`; build the ANE feed
([1, 2048, 1, 1408] conv-layout zero-padded transpose); pre-build the NEXT
unit's mixer graph and `mx.async_eval` it so the GPU is busy; block on
`progs[L].predict(feed)`; transpose the [2048, 1408] output back and add.
K = 2, PAD = 1408, per-shape content-addressed r3 packages
(`jev-ane-mlp-v2`, iOS18, CPU_AND_NE). Rows T ≤ 1600 take the stock path.

**Why it works where the layer-serial overlap probe failed**: the CORRECTION.md
falsifier was that an in-forward ANE predict (51–57 ms at T2786) serializes
against the 51 ms GPU MLP while the GPU idles. Chunking to T=1408 makes the
ANE predict 26.5 ms b2b / 28.5 ms under GPU load (stage 1 table), and the
diagonal schedule always has the next mixer's graph already submitted when the
host blocks on predict — the GPU never idles during a predict, and the ANE
never idles during a mixer. The residual serialization is the unavoidable
host bridge (GPU→host feed copy + predict dispatch + host→GPU join), which
stage 1 pieces price at ~1.5–3 ms per unit at T1408.

## Stage evidence

### Stage 1 — chunk-shape pricing (`stage1-aneside.json`, `stage1b-compile.json`, `stage1c-gpu-pieces.json`, `stage1c-gpu-mlp-reverify.json`)

ANE fused-MLP predict per shape (median ms, 1 warmup + 5 samples):

| T | b2b | after 60 ms idle | while GPU mixer work |
|---|-----|------------------|----------------------|
| 512  | 9.40  | 88.66  | 11.32 |
| 704  | 12.81 | 98.15  | 15.55 |
| 1024 | 19.06 | 98.81  | 20.54 |
| 1408 | 26.52 | 119.91 | 28.48 |

- Per-shape programs DO scale with T (the r3 fixed-T2786 padded calls did
  not). The after-idle penalty (4–10×) is why the wavefront keeps predicts
  back-to-back.
- Concurrent GPU mixer work costs the predict only ~10–20% — the two lanes
  genuinely overlap.
- GPU MLP per chunk (re-verified with a materialized contiguous input;
  `stage1c-gpu-pieces.json`'s flat ~61 ms table was a **measurement artifact**
  — the captured input was a lazy graph re-evaluated per call; corrected
  table in `stage1c-gpu-mlp-reverify.json`): T512 11.4 / T704 15.9 / T1024
  23.8 / T1408 31.2 / T2786 61.5 ms. The corrected numbers restore the
  roofline scaling and are what make K=2 arithmetic work: at T1408 the ANE
  predict (26.5) vs GPU MLP (31.2) is a ~4.7 ms/unit lane saving *before*
  overlap; the overlap itself removes the GPU idle during predicts.
- EnumeratedShapes (one program, many shapes): FAILED on the installed
  coremltools 9.0 API surface (`ImportError: cannot import name 'DataType'`
  from the documented top-level path). Each shape keeps its own weight copy;
  the 24-layer T1408 resident set is ~1.7–2 GB — within the L14 ~2.4 GB ANE
  resident limit for ONE shape family. A multi-shape-family runtime (e.g.
  1408 + 704 for K=4) would need the L14 budget re-checked.

### Stage 2 — GPU-only chunked forward (`stage2-gpu-chunked.json`)

K=2 / K=4 with stock `ArraysCache`(GDN) + `KVCache`(attention) carried across
chunks, `mx.eval` at boundaries, 3D MRoPE position slicing, full-T
concatenated output:

| row | stock med ms | K=2 med ms | K=4 med ms | max \|dp\| K=2 / K=4 |
|-----|--------------|------------|------------|----------------------|
| 655  | 3984.0 | 4022.9 | 4035.5 | 1.8e-4 / 5.3e-5 |
| 1481 | 5824.1 | 5855.6 | 5985.8 | 6.1e-4 / 7.5e-4 |
| 1196 | 4129.5 | 4221.3 | 4250.3 | 5.6e-5 / 1.5e-4 |
| 1177 | 3958.0 | 4008.9 | 4018.8 | 2.7e-4 / 6.5e-4 |

Chunking alone costs +1.0–2.2% wall (K=2) — the state handoff is exact
(unit-tested: GDN layer full-vs-chunked max diff 0.0039 FP16 noise, final
recurrent state diff 1.7e-6; attention layer same class; the only real
numerics effect is chunked-SDPA reduction-order change, ≤ 7.5e-4 in dp).

**Debug note for the follow-up task** (this cost ~40 min of the budget): the
naive chunked forward has three traps. (1) `cache=None` stock prefill means
every GDN layer starts from zero state over full T — the chunked path MUST
create real per-layer caches or chunk 1's GDN diverges (max |dp| 0.38). (2)
position_ids must stay 3D `(3, B, Lk)` when sliced — reshaping to 2D makes
the fused MRoPE kernel treat it as plain RoPE on axis 0. (3) the classifier
pools `hidden[..., input_T-1]`, so the chunked model must return the
full-T concatenated output, not the last chunk (out-of-range pooling
silently yields zero logits → p=[0.5, 0.5]).

### Stage 3+4 — wavefront prototype, ON vs OFF ABBA (`stage34-wavefront.json`)

See the GO table above. 24 programs loaded in 22.1 s (one-time, outside the
timed region). vm.swapusage census clean through every stage: swap 1600–1954
MB flat, no swapouts, thermal 0, free disk ≥ 20.2 GB (guards: swap growth
< 4 GB, process < 12 GB, disk > 8 GB — all satisfied). The first ABBA block
on row 655 shows one cold outlier (6565.7 OFF / 5264.5 ON, ANE program
first-touch); all in-window samples are tight (±1%) and the medians use the
10-sample pools.

## Wall share context (FP16 tip, from runs/jev-profile-r3)

Row 655 request: MLP 36.1%, vision 34.2%, GDN 20.4%, attention 6.9%. The
wavefront attacks the MLP share on long rows only; the vision tower (34%) is
untouched, which is why the row-level ceiling (~−27% per CORRECTION.md) is
not reached — the measured 17.9% on row 655 reflects the remaining serialized
mixer + bridge time, in line with the max(57, 52)→~57 per-layer bound minus
chunking overhead.

## Recipes and knowledge used

- Skills: `apple-ane/SKILL.md` (lessons L4–L18, esp. L6 GPU/ANE overlap, L14
  ~2.4 GB ANE resident limit, L16 transposes on GPU), 
  `enginetailor-measurement-design` + `references/metal.md` (1 warmup + ≥5
  samples, median + spread, census per block, ABBA, both locks),
  `enginetailor-profiling`, `metal-profile-report`.
- Wiki (mwiki, CPU-only): `runtime-measurement`, `metal-profiling`,
  `llamacpp-metal-tuning`, `metal-capabilities`, `fusion`.
- Recipes: `ane-resident-mlp-gain-needs-unified-memory-headroom` — **HELD**
  (the resident 24-program set at one shape fits the ANE budget and the
  predicts do run concurrent with GPU work; the unified-memory bridge is the
  residual cost the wavefront minimizes). `ceiling-estimates-expire-when-the-
  tip-moves` — **HELD** (the CORRECTION.md −27% row-655 ceiling was derived
  against the pre-FP16-tip stack; against the current FP16 tip the measured
  wavefront gain is 17.9% on row 655).
- Prior evidence reused (not re-measured): r3 package cache + builder
  (`runs/jev-ane-overlap-probe/evidence/probe/`), CORRECTION.md serialization
  falsifier, profile-r3 FP16 attribution.

## Parameters for the follow-up candidate task (≥ 240 min)

- Chunk count K=2; chunk shapes zero-padded to PAD=1408 (rows 655/1481/1196:
  chunks 1365–1393 tokens; row 1177: 1144); rows T ≤ 1600 stock.
- Schedule: two-lane diagonal, layer-major units (L,k), next-unit mixer
  pre-submitted with `mx.async_eval` before each blocking predict.
- Interpreter: `minicpm-ocr-env-coreml` (absolute path; its activate script
  is broken) for the Core ML path; the stock interpreter for pure-GPU arms.
- Packages: `~/.claude/cache/enginetailor-jev-ane-mlp/1408.mlpackage/<digest>`
  (r3 content-addressed, already compiled; recompile ~1–2 s/layer if absent).
- Not yet tried (candidate headroom): load-balanced variant (GPU keeps the
  MLP of chunk 0 to fill the pipeline start); K=4 with a second shape family
  (needs the L14 resident-budget recheck); overlapping the vision tower with
  the first text chunks.

TASK-DONE jev-ane-wavefront-probe

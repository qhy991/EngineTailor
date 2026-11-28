---
slug: vae-decode-ceiling-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: c_meas_m4_pct
metric_before: 0
metric_after: 6.608
metric_direction: higher
sla_target:
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: small-levers-bundle
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "At the exact production shapes the video VAE decoder runs FP32 MPSGraph linears/SDPA at 21.5-28.4 TF/s (0.755-0.997 of the measured 28.50 TF/s FP32 MPSGraph 8192^3 peak) and every decoder op is 1.5-3.9x faster in BF16, so the measured BF16-route ceiling is S_meas=36.29 s at m4 = C_meas(m4)=6.608% of the 549.17 s run (C_peak=7.892%) and 2.696%/3.220% at p362; the pre-registered rule's go/no-go therefore reads 'report to the owner and discuss a gate' (bar 2.0%), no candidate is built and none is dispatched, and validity V passed (G_hat(m4)=57.100 s vs G=53.240 s, ratio 1.0725, inside +-10%)."
direction_evidence: RESULT.md,runs/vae-decode-ceiling-a/results.json
direction_reopen_trigger: "Only the owner's ruling on the gate; a re-measurement is warranted if the m4 decoder GPU wait G_m4 is re-profiled (a >10% change reopens V), or if the engine gains a non-MPSGraph BF16 path whose measured per-op time beats this probe's t16 (in which case C_meas moves, not C_peak)."
summary: "Read-only op probe (no candidate, no kernel, no judge request): the video VAE decoder's FP32 MPSGraph ops at the exact production shapes (rows=2805) measured 1.09-6.63 ms/call in FP32 and 0.47-1.74 ms/call in BF16; a BF16 MPSGraph route would save 36.29 s of the m4 run, i.e. C_meas(m4)=6.61% (C_peak 7.89%) against the owner's 2.0% bar, so the rule returns 'report to the owner and discuss a gate'."
---

# RESULT vae-decode-ceiling-a — video VAE decode ceiling and attribution, op-level FP32 vs BF16 MPSGraph

**Read-only diagnostic.** `change_class: measurement`, `integration_policy: archive_only`. No kernel was
written, no source under `enginetailor/` was touched, no candidate was built, **no judge trial was
requested**, and **no decision was applied**: the rule in `VAE-CEILING-RULE-20261128.md` is applied exactly as
pre-registered and its own go/no-go sentence is quoted as the outcome.

**Verdict: STOP** — the TASK-declared terminal verdict for a read-only measurement ("win bar: read-only
diagnostic (archive_only, verdict STOP, no judge request, no candidate, no kernel)"). `gate: FAIL` is the
declared front-matter value because there is no candidate to run the gate on. `git status --porcelain --
enginetailor/` is empty; HEAD is the dispatch base `4cab5503`.

## 0. Answer first — the rule table

Every input and its source. Rule constants (W, G, H, the +2.303 s glue, the 125 TF peak) are copied from the
rule; only `t32_op`/`t16_op` come from this probe.

| quantity | value | source |
|---|---:|---|
| **G_m4** (decoder GPU wait) | **53.240 s** | profile, `census-m4-off-r1` (rule table) |
| **Ĝ_m4** = Σ n·t32 + 2.303 s | **57.100 s** | this probe + rule glue |
| **V** = Ĝ_m4 / G_m4 | **1.0725** → **PASS** (±10%) | rule §Validity |
| **S_meas(m4)** | **36.291 s** | Σ n_op·max(0, t32−t16) |
| **S_peak(m4)** | **43.342 s** | Σ n_op·max(0, t32 − FLOP/125 TF) |
| **C_meas(m4)** | **6.608 %** | S_meas / W_m4 |
| **C_peak(m4)** | **7.892 %** | S_peak / W_m4 |
| **S_meas(p362)** | **127.018 s** | same, p362 call counts |
| **S_peak(p362)** | **151.698 s** | same |
| **C_meas(p362)** | **2.696 %** | S_meas / W_p362 |
| **C_peak(p362)** | **3.220 %** | S_peak / W_p362 |
| **Host share m4** | 4.968 s / 549.17 s = **0.905 %** | rule H_m4, W_m4 |
| **Host share p362** | 4.103 s / 4711.57 s = **0.087 %** | rule H_p362, W_p362 |
| **Trigger 2** | **not fired** | judge host 1.292 s per 896×512 cell < 2.5 s trigger (rule) |
| **Go/no-go on C_meas(m4)** | **6.608 % ≥ 2.0 % → report to the owner and discuss a gate** | rule "Go/no-go" |

Supporting checks: `G_p362` check only — Ĝ_p362 = 194.091 s vs G = 186.545 s, ratio **1.0405** (within ±10%;
the same 2.303 s glue is used for p362, which is conservative — scaling the glue by the 3.5× pass count gives
Ĝ_p362 = 199.85 s, ratio 1.071, still inside the band). An engine-faithful variant of Ĝ_m4 that amortizes the
per-call submission cost (below) is **52.573 s**, ratio **0.9875** — i.e. the reconstruction brackets the
profile's GPU wait from both sides, and V is not a marginal pass.

**Sanity ordering holds:** S_peak > S_meas at both shapes (43.342 > 36.291; 151.698 > 127.018), as it must,
since C_peak credits BF16 at the 125 TF hardware peak while C_meas credits the slower *measured* BF16 rates.

## 1. Where the time actually is (evidence, top shares)

The decoder is a minority of the run but a pure-FP32 one:

- **Wall share at m4:** the video VAE decoder is `D = 58.208 s` of the **549.17 s** m4 run = **10.6 %**
  (`census-m4-off-r1`); of that, GPU wait `G = 53.240 s` and host `H = 4.968 s`. At p362 the decoder is
  190.648 s of 4711.57 s (4.0 %), GPU wait 186.545 s.
- **Inside the m4 VAE window** (census CPU re-analysis): 95.7 % MPSGraph linear+SDPA spans (51.80 s),
  2.303 s direct dispatches (glue: QK-norm/RoPE 1.08, SwiGLU 0.77, scale-add 0.26, RMSNorm 0.19), idle ≈ 0.
  Adjacent MPSGraph calls have no sampled encoder between them, so linear and SDPA spans cannot be separated
  by the census — which is exactly why this task probes them standalone.
- **Top kernels at m4 (the whole denoise step, for context, from `m4-kernel-census-a`):**
  `h3_fc1_swiglu_int8_nax_r128_full_k5376` 10.19 %, `h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4`
  7.25 %, `h3_linear_int8_grouped_local_nax_r128x64` 6.26 % — the DiT, not the VAE. The VAE's own ops never
  appear in that census as kernels because they are MPSGraph-authored.
- **This probe's share table (m4):** S_meas is dominated by the MLP, `ff1` alone is **15.84 s of 36.29 s
  (43.7 %)**; then `ff2` 9.31 s, SDPA 5.05 s, `qkv` 4.79 s, `out` 1.22 s, output projection 0.09 s.

**Hypothesis tested (falsifiable).** "Every video-VAE decoder op is FP32 MPSGraph; an MPSGraph BF16 route at the
same shapes removes `Σ n·(t32−t16)` from the m4 run, and that is either below the owner's 2 % bar (close the
campaign) or clearly above it (bring the owner a gate)." *Result: the claim holds and lands at 6.61 %, 3.3×
above the bar* — so the rule's "report to the owner" branch fires.

## 2. Shape table (derived from the code, then checked against the profiles)

`run_block` (`h3_video_vae.c:423-452`) runs `rows = vae->sequence = vae->patches + SUFFIX(5)` per pass;
`vae->patches = CHUNK_LATENT_TIME(7) × latent_h × latent_w` and `latent_h = latent_w = tile_pixels/16`
(`tile_axis_build`). `configured_tile_pixels` minimises `tiles × pixels²` over pixels ∈ {256..320 step 16}.

| shape | pixel canvas | tile_px | tiles | latent | patches | **rows** | chunks | passes |
|---|---|---:|---:|---|---:|---:|---:|---:|
| s2 (896×512×22) | 896×512 | 288 | 4×2 = 8 | 18×18 | 2268 | 2273 | 1 | 8 |
| **m4 (1344×768×107)** | 1344×768 | 320 | 5×3 = **15** | 20×20 | 2800 | **2805** | **6** | **90** |
| **p362 (1344×768×362)** | 1344×768 | 320 | 5×3 = **15** | 20×20 | 2800 | **2805** | **21** | **315** |

**One distinct `rows` value per shape, 2805** — the tile geometry is fixed at load time, so the first chunk
(22 frames), every full chunk and any partial last chunk all run 15 identical 2805-row passes; only the chunk
count changes (6 → 90 passes at m4, 21 → 315 at p362). There is no partial last chunk at either shape
(`chunks = (latent_time−2)/5`, `output_frames = 17·chunks+5`: 6·17+5 = 107 ✓, 21·17+5 = 362 ✓).

**Count checks — all three match the profile lines exactly:**

| check | computed | profile | |
|---|---:|---:|---|
| m4 passes × (36·4+1) = passes × 145 | 90·145 = **13050** | 13050 | ✓ |
| m4 passes × 36 (attention) | 90·36 = **3240** | 3240 | ✓ |
| p362 passes × 145 | 315·145 = **45675** | 45675 | ✓ |
| p362 passes × 36 | 315·36 = **11340** | 11340 | ✓ |
| s2 passes × 145 | 8·145 = **1160** | 1160 | ✓ |
| s2 passes × 36 | 8·36 = **288** | 288 | ✓ |

**The 5 linear shapes** (`run_block` linears + the decoder's output projection), all with bias, all
`[1, rows, K] × [1, N, K]ᵀ + [1, 1, N]`:

| name | rows | K | N | call count m4 | call count p362 |
|---|---:|---:|---:|---:|---:|
| `qkv` (h3_gpu_linear_f32, HIDDEN→INNER·3) | 2805 | 2048 | 6144 | 36·90 = 3240 | 11340 |
| `out` (attention output) | 2805 | 2048 | 2048 | 3240 | 11340 |
| `ff1` (MLP input, FFN·2) | 2805 | 2048 | 16384 | 3240 | 11340 |
| `ff2` (MLP output) | 2805 | 8192 | 2048 | 3240 | 11340 |
| `output_proj` (decoder output) | 2805 | 2048 | 3072 | **90** (1/pass) | **315** |

All five route through `h3_gpu_linear_mps(..., MPSDataTypeFloat32)` (rows ≥ 32, dims ≥ 256), i.e. the same
MPSGraph the probe rebuilds. **SDPA shape:** `h3_gpu_sdpa_f32` → `h3_gpu_sdpa(batch=1, sequence=2805, heads=32,
head_dim=64, scale=1/8, causal=0, outputHeadMajor=0)`; for F32 `headMajor` is NO, so inputs are **row-major
`[1, 2805, 32, 64]`**, each transposed to head-major, `scaledDotProductAttention` **with no mask**, transposed
back — 36 calls per pass = 3240 / 11340.

## 3. Op table (5 repeats × median-of-≥9/≥13 per run; per-run medians in `results.json`)

`t32`/`t16` are the median over 5 probe runs of each run's own median. FP32 peak = the measured 8192³
MPSGraph matmul below (28.50 TF/s), not a datasheet number.

| op | t32 (ms) | t16 (ms) | BF16/FP32 speedup | FP32 TF/s | FP32 ÷ measured peak | rel-L2 (BF16 vs FP32) |
|---|---:|---:|---:|---:|---:|---:|
| `qkv` | 2.6610 | 1.1829 | 2.25× | 26.53 | 0.931 | 0.00572 |
| `out` | 1.0930 | 0.7180 | 1.52× | 21.53 | 0.755 | 0.00572 |
| `ff1` | 6.6290 | 1.7409 | 3.81× | 28.40 | **0.997** | 0.00572 |
| `ff2` | 3.8530 | 0.9810 | 3.93× | 24.43 | 0.857 | 0.00572 |
| `output_proj` | 1.4600 | 0.4650 | 3.14× | 24.18 | 0.848 | 0.00572 |
| `sdpa` | 2.6360 | 1.0760 | 2.45× | 24.45 | 0.858 | 0.00451 |

Readings:

- **The FP32 route is close to the FP32 MPSGraph ceiling**: `ff1` runs at 99.7 % of the 8192³ FP32 MPSGraph
  peak and `qkv` at 93.1 %. The MPSGraph FP32 path is not leaving a large fixed inefficiency on the table —
  this is why a *precision* change, not a tuning change, is the only lever with real size here.
- The BF16 speedups (1.5–3.9×) are what the BF16 MPSGraph route would buy; the ones below 2× (`out` 1.52×,
  `qkv` 2.25×) are the low-arithmetic-intensity shapes (small N or K), which is where MPSGraph BF16 gains least.
- **BF16 error diagnostic (not a gate):** rel-L2 = 0.572 % for every linear and 0.451 % for SDPA. This sits
  exactly in the band the measurement-design reference gives for BF16 vs an FP32 oracle on a full transformer
  block (**0.4–0.6 % relative RMSE**, `skills/enginetailor-measurement-design/references/metal.md`), which is
  independent corroboration that the probe's BF16 arm is a real BF16 computation and not a mislabeled FP32 one.
- Run-to-run spread is reported per op in `results.json` (`fp32_min/max_ms_per_run`). The paced ops are tight
  (`qkv` 2.640–2.669, `sdpa` 2.623–2.647 over 5 processes); the small `out` linear is the widest
  (1.037–1.304 ms, ±12 %), worth ±0.3 s of a 53 s wait — immaterial to the verdict. Thermal pressure was
  nominal (`notifyutil -g com.apple.system.thermalpressurelevel` = 0) during the collection.

## 4. Reference peaks and the batched check

| point | median | min–max | throughput | of 125 TF |
|---|---:|---|---:|---:|
| FP32 MPSGraph matmul 8192×8192×8192 | 38.65 ms | 38.585–38.713 | **28.50 TF/s** | 0.228 |
| BF16 MPSGraph matmul 8192×8192×8192 | 9.05 ms | 9.035–9.092 | **120.93 TF/s** | **0.967** |

The BF16 peak reproduces the metal skill's "MPP bf16 125 TF" (`references/m5-neural-accelerators.md`) to 3 %,
and the FP32 number matches its "MPS f32 28.1 TF at 8192³" to 1.4 % — the two peaks are the skill's own
figures, re-measured on this box.

**Batched-vs-single-call check** (`36 × 4` linears encoded back to back in **one** FP32 command buffer, as the
engine's tiled path does — `reuseMPSCommandDefault = YES`, `h3_gpu.m:337`, so one `MPSCommandBuffer` carries a
whole tile):

| | value |
|---|---:|
| 144 linears, one command buffer, total | 475.7 ms |
| per-call (batched) | 3.303 ms |
| per-call (isolated single-call median sum / 4) | 3.66 ms |
| **ratio batched/single** | **0.917** (median of 5 runs; 0.79–0.94) |

**Batching costs nothing** — the engine's one-buffer encoding is ~8 % *faster* per call than isolated calls,
so the registered per-call probe is, if anything, a conservative (slightly high) estimate of t32. This is what
the engine-faithful Ĝ_m4 = 52.573 s above quantifies: correcting the isolated times by this ratio moves
Ĝ_m4 from 57.100 s (1.073 of G) to 52.573 s (0.988 of G). The rule's V is computed on the **registered**
per-call method, as pre-registered; the batched number is reported as the corroborating check, not substituted.

## 5. Probe, raw outputs, log

- Probe source: `runs/vae-decode-ceiling-a/probe/vae_probe.m` (ObjC + MPSGraph; rebuilt with
  `clang -fobjc-arc -O2 … -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph`).
  It rebuilds `h3_gpu_linear_graph` and `h3_gpu_sdpa_graph` verbatim (`transpose(.,1,2)` → matmul → `+bias` → cast;
  SDPA row-major in/out, no mask), `MTLResourceStorageModeShared` as the engine uses (`h3_gpu.m:559`), one
  command buffer per call, **wall clock around commit → `waitUntilCompleted`** because
  `MTLCommandBuffer.GPUStartTime/GPUEndTime` read 0 on this device (census worker-RESULT §1b) —
  the same timer as `m4-kernel-census-a/sweep.m`. Deterministic LCG inputs from a fixed seed.
- Analysis: `runs/vae-decode-ceiling-a/probe/analyze.py` → `runs/vae-decode-ceiling-a/results.json` (the rule
  table, the shape table with count checks, the op table, the peaks, the batched check, the V variants).
- Raw probe output: `runs/vae-decode-ceiling-a/probe/all-{1..5}.out` (±`points-1.out`); stderr in `*.err`.
- GPU log: `runs/vae-decode-ceiling-a/gpu-log.jsonl` — **10 invocations, 45.7 s of GPU wall total (0.76 min)**
  against the 45 min GPU budget and the 40 min stop-launching line. Three early invocations are logged as
  `aborted` (see §7) so the log is the complete audit of device use.

## 6. Skills, wiki pages, and recipe ids used

- `skills/metal-profile-report/SKILL.md` + `~/.claude/skills/metal-profile-report/references/m5-neural-accelerators.md`
  — cited for the FP32/BF16 peak figures (MPS f32 28.1 TF @8192³; MPP bf16 125 TF) that this probe re-measured,
  and for the rule that a capture/replay measurement cannot by itself establish an end-to-end gain (so the
  ceiling is reported against `--profile` walls and the frozen capture, exactly as the census did).
- `skills/enginetailor-profiling/SKILL.md` — the altitude ladder: this task sits at "which op role eats
  GPU-busy + roofline headroom", so the probe is per-op with a 8192³ peak anchor, not a timeline capture.
- `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` — taken for the BF16-vs-FP32 oracle
  error band (0.4–0.6 % relative RMSE) used as an independent cross-check of the measured rel-L2, the
  "hold the lock during timing" rule, and the thermal/paging contamination discipline (`thermalpressurelevel`
  read as 0; peak footprints stay far below the engine's 9 GiB resident set, no swap).
- Metal KernelWiki (`mwiki query`, pages cited as hypotheses, never as acceptance):
  `mlx-float32-precision` (separate storage dtype from internal precision and from task tolerance — the basis
  for confirming the FP32 arm computes in FP32: 28.50 TF/s ≈ ½ of the BF16 120.93 TF/s is what a genuine FP32
  datapath gives, and neither figure is a storage-only artefact); `msl-matrix` (SIMD-group/tail/tile behaviour
  of the F32 matrix paths); `quantized-matmul-validation` (keep kernel error separate from quantisation error —
  the reason the rel-L2 diagnostic is reported as a diagnostic, not folded into the ceiling).
- `recipe_ids` is empty in the compiled contract (`policy.recipe_ids: []`), so no recipe outcome is
  classifiable and `recipe_outcomes:` is left empty rather than inventing ids.

## 7. Variants, verdicts, and environment caveats

**VERDICT docstrings (no candidate exists; the two arms are the probe's comparison).**

- **`vae_probe --all` (FP32 arm, incumbent)** — *VERDICT: reference.* Rebuilds the shipped FP32 MPSGraph
  graphs. Reproduces the profile's GPU wait to +7.3 % (V PASS). Measured t32: 1.093–6.629 ms/op.
- **`vae_probe --all` (BF16 arm, hypothetical route)** — *VERDICT: diagnostic only, NOT a candidate.* Not
  implemented in the engine and not proposed for implementation by this task; measured t16 against t32 gives
  S_meas and therefore C_meas. Its rel-L2 (0.45–0.57 %) is reported, not gated.
- **`vae_probe --all` batched block** — *VERDICT: corroborating check.* 144 linears in one command buffer;
  0.917× the isolated per-call time, so the isolated t32 does not overstate the engine's cost.
- **`vae_probe --peaks`** — *VERDICT: accepted reference.* 8192³ in FP32 and BF16, no drift across 5 runs.

**Caveats, stated so the numbers are not over-read.**

1. **`python -m enginetailor.smoke` does not pass in this frozen venv, before or after this task** — the
   torch-dependent modules report `ModuleNotFoundError: No module named 'torch'` and `_check_ops` then dies
   importing `torch`; `torch` is absent from the pinned venv and installing it is forbidden in a worker. This
   is identical to stage 1's and `m4-kernel-census-a`'s observation on the same base. The lane gate this task
   owns, **`python -m enginetailor.models.minimax_h3.smoke`, PASSES**: `SMOKE PASS: minimax_h3 lane
   cells=… vendored=67 deviations=1 capture=frozen source_digest=b0be1b59d943`. No edit was made after it.
2. **`Failed to import MPS module`** is printed twice per probe invocation on this host (the
   MetalPerformanceShaders runtime loader), and is benign: the MPSGraph framework loads and every point
   encodes and completes. Recorded so it is not mistaken for a failed point.
3. **Three probe invocations aborted during development** (logged `aborted` in `gpu-log.jsonl`, ~2 s each,
   ~14 ms of device work each — sorted before the accepted runs). Cause: `MPSGraph` splits its
   `MPSCommandBuffer` internally, so both "one wrapper per op across a raw-root commit" and "commit the raw
   root" assert (`addScheduledHandler:` after commit / "commit an already committed command buffer"). The
   accepted runs commit the `MPSCommandBuffer` itself, which is the pattern the engine's own
   `h3_gpu_mps_command`/`reuseMPSCommandDefault = YES` uses for a whole tile.
4. `W_p362 = 4711.57 s` is the **stock** pricing wall, which the rule notes is ~16 s longer than the tip —
   conservative, and it only shrinks C_meas(p362) if corrected.
5. This task does **not** establish an achievable end-to-end gain: S_meas credits no casts, no weight
   conversion and no glue, and the DiT remains 89 % of the m4 run. C_meas is an optimistic bound for an
   MPSGraph BF16 route, as the rule states.

## 8. Decision

Per the pre-registered rule, `C_meas(m4) = 6.608 % ≥ 2.0 %` → **report to the owner, discuss a gate; nothing
is dispatched**. No candidate, no judge request, no source change was made by this task. The measurement stops
here; whether to open the gate is the owner's call, not this worker's.

TASK-DONE vae-decode-ceiling-a

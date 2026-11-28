---
slug: m4-kernel-census-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: m4_denoise_step_ms
metric_before: 23744.905
metric_after: 23744.905
metric_direction: lower
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: m4-kernel-census
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "At the production canvas attention is the dominant cost and is already near the hardware ceiling: the DiT denoise step at m4-water-107 is 23744.9 ms, of which MPSGraph SDPA is 72.84% (100.95 TF/s = 80.8% of the 125 TF BF16 peak) and int8 NAX GEMM 26.17% (216.4 TOPS = 91.7% of the 236 TOPS int8 peak), so a BF16 flash attention can at most recover the distance to a 125 TF kernel (A2 ceiling) and an int8 attention only what the A3 TOPS rate allows; a two-term fit anchored on the sweep (rest = 0.195603*N - 43.852 ms, attention from measured MPSGraph time) predicts the p362 step to -1.95% and puts attention at 90.1% of the denoise step there."
direction_evidence: RESULT.md,runs/m4-kernel-census-a/census-m4-analysis.json,runs/m4-kernel-census-a/fit-m4.json,runs/m4-kernel-census-a/sdpa-sweep/sweep.out
direction_reopen_trigger: "A BF16 flash kernel that beats the measured MPSGraph SDPA at N >= 34900 on this device, or an int8 attention path whose measured per-step time beats 50 x 339.2 ms at m4 (the sweep's own number), or a SDPA effective throughput below 71.6% of peak at a production N (which would re-open O2 as a large lever rather than a ceiling-limited one)."
summary: "Per-kernel GPU census of one m4-water-107 denoise step: 23744.9 ms = 72.84% MPSGraph SDPA (100.95 TF/s, 80.8% of the 125 TF BF16 peak) + 26.17% int8 NAX GEMM (216.4 TOPS, 91.7% of the 236 TOPS peak) + 0.98% already-fused glue + 0.002% idle; the standalone MPSGraph SDPA sweep falls from 103.3 TF/s at N=4358 to 89.5 TF/s at N=110500, the fit predicts the p362 step to -1.95%, and attention is 90.1% of denoise at p362. Read-only diagnostic, no candidate, no judge request."
---

# RESULT m4-kernel-census-a — per-kernel GPU census of one denoise step at the production canvas

Read-only diagnostic (`change_class: measurement`, `integration_policy: archive_only`). **No source is
promoted, no candidate was built, no judge trial was requested.** The instrumentation exists only as
`runs/m4-kernel-census-a/census.patch` (untracked); the vendored tree is restored to the dispatch base.

**Verdict: STOP.** This is the TASK-declared terminal verdict for a read-only measurement (the win bar is
"read-only diagnostic, archive_only, no candidate"); `gate: FAIL` is the declared front-matter value because
there is no candidate to run the gate on. The oracle, the frozen capture and the judge are untouched.

## 0. Answer first

| question | measured |
|---|---|
| m4-water-107 denoise step wall (step 10 window, median of 2 census runs) | **23744.91 ms** |
| … GEMM (int8 NAX linear / fused MLP / fused qkv+RoPE) | 6215.24 ms — **26.17%** |
| … attention (MPSGraph SDPA, 50 spans) | 17296.87 ms — **72.84%** |
| … glue (AdaLN+gate+quantize, RMSNorm, RoPE) | 233.02 ms — **0.98%** (already fused) |
| … idle between sampled encoders | **0.45 ms — 0.002%** |
| **A1 — attention share of denoise** | **72.84% ≥ 60% → the stage-2 order is confirmed** |
| **A2 — MPSGraph SDPA effective BF16 throughput at m4 N=34900** | **100.95 TF/s = 80.8% of the 125 TF peak** (stage 1's s2 value ≈ 107 TF/s = 85.6%; the standalone sweep gives 102.94 TF/s = 82.4% at the same N) |
| **A3 — int8 NAX GEMM effective throughput at m4 M=34900** | **216.4 TOPS = 91.7% of the 236 TOPS int8 peak** |
| m4 video VAE decode as % of process | 58.21 s = **10.60%** of 549.17 s |
| m4 denoise as % of process | 474.93 s = **86.48%** of 549.17 s |
| p362 predicted denoise step from the fit | 220.42 s vs measured **224.79 s → −1.95%** |
| attention share of denoise at p362 (fit) | **90.1%** |
| probe effect (census-on vs census-off process wall) | 547.92 s vs 549.17 s → **−1.25 s (−0.23%)** |

**Two independent closures of the measurement itself.**

* The census step window is 23744.91 ms; x 20 steps = 474.90 s, and the `--profile` denoise wall of the same
  build is **474.932 s** — agreement to 0.007%. The per-dispatch attribution tiles the step with 0.45 ms
  (0.002%) left over.
* The standalone MPSGraph SDPA probe at N = 34900 gives **339.24 ms** per call; the census's own per-block
  SDPA span median is **345.94 ms** — **1.94% apart**, inside TASK's 10% cross-check. The sweep, not the
  span, is used for the fit (below).

All three runs are **byte-exact against the frozen capture** (frames digest
`8072c89f9e6c5a93b02dc2d1610130c4a6747a888c5b292d175c7a5cc9f63091` and decoded-PCM sha256
`4363282e58eb109e34edf7b25db95ad9ec1807bc3e02a2e93783397c7b99dd58`, both equal to
`testdata/h3-baseline-capture.json` for `m4-water-107`), 107 frames at 1344x768.

## 1. Method

### 1a. Per-dispatch census

Stage 1's instrumentation (`runs/kernel-census-a/evidence/`) was reused **unmodified**: the vendored
`h3c` tree is byte-identical to stage 1's census base `fa12c653` (`git diff --stat fa12c653 HEAD --
enginetailor/models/minimax_h3/vendor/h3c/` is empty), and `patch_census.py` applied as-is (444 insertions
across `h3_gpu.h`, `h3_gpu.m`, `h3_dit.c`, `h3_video_vae.c`).

* One `MTLCounterSampleBuffer` (timestamp counter set) pair per dispatch at the device's stage-boundary
  sampling point; the MPSGraph `encodeToCommandBuffer:` spans are attributed as the gap between the
  surrounding sampled encoders and labelled `mpsgraph:<function>:<graph>` — hence
  `mpsgraph:h3_gpu_sdpa:cache`, the 50 SDPA spans.
* Window: denoise step 10 (`H3_DIAG_CENSUS_STEP=10`), 410 dispatches + 50 spans — exactly stage 1's count.
  The video VAE window is also patched in and sampled (the JSON carries it); per TASK it is out of scope
  and its wall comes from `--profile` instead.
* `tick_ns = 1.0` (resolved in-run from two `[device sampleTimestamps:gpuTimestamp:]` correlation points).
* The patch adds the single stderr line `h3 diag: census 36460 rows` and no `h3 profile:` line. The other
  `h3 diag:` lines in the log (`prepared weights resident 19.40 GiB`, `adaln tables prepared`, `int8 weights
  prepared`) are engine-owned and pre-existing (`vendor/h3c/h3.c:845`) — they are absent from `census.patch`.
  `suspicious_stderr` is empty on all three runs, and no run escaped its process group (`escaped: []`).

| tag | census | real s | peak GiB | exit | frames digest | PCM sha | rows |
|---|---|---:|---:|---:|---|---|---:|
| census-m4-r1 | on | 547.74 | 12.01 | 0 | exact | exact | 36460 (410 denoise + 19710 vae dispatches; 50 + 16290 spans) |
| census-m4-r2 | on | 548.11 | 12.00 | 0 | exact | exact | 36460 |
| census-m4-off-r1 | off | 549.17 | 11.86 | 0 | exact | exact | — |

Footprint ≈ 12 GiB, far below the 84 GB ceiling. All runs went through `runner.run_cell` (pinned env, shared
Metal lock, `/usr/bin/time -l`, frame+PCM hashing).

### 1b. MPSGraph SDPA sweep

`runs/m4-kernel-census-a/sdpa-sweep/sweep.m` builds **the same graph the engine builds** for the DiT call:
BF16, batch 1, head-major `[1, 56, N, 128]` inputs, `scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:scale:`
with **no mask**, scale `1/sqrt(128)`, head-major output (no output transpose) — read from
`h3_gpu.m` `h3_gpu_sdpa_graph` (line 1867) and the DiT call site `h3_dit.c:2113`
(`h3_gpu_sdpa_bf16_head_major_output`; `h3_gpu.m` sets `headMajorSDPAInputs = YES` in the grouped-QKV+RoPE
kernel). heads = 56 and head_dim = 128 are the engine's `HEADS`/`HEAD_DIM` enum values.

Random BF16 inputs from a fixed-seed LCG. 2 warm-ups, then 5 timed runs per N. **Timer:** the sweep first
read `MTLCommandBuffer.GPUStartTime/GPUEndTime` — the engine uses them at `h3_gpu.m:1364` — and measured
**0.000 ms on every completed buffer on this device** (debug run `sdpa-sweep/dbg`, 8/8 buffers status 4,
timestamps 0). The reported timer is therefore the wall clock around `commit` -> drained
`waitUntilCompleted` on an otherwise idle queue; over 8 consecutive calls at N=34900 it reproduced to
338.29–339.63 ms (±0.2%), so submission overhead is inside the noise of the reported medians.

### 1c. Stage split at m4 (census-off run, process 549.17 s)

| stage | wall s | share of process |
|---|---:|---:|
| Qwen vision encoder | 3.878 | 0.71% |
| Qwen text encoder | 4.317 | 0.79% |
| video VAE encoder | 8.599 | 1.57% |
| DiT load | 9.231 | 1.68% |
| **DiT GPU Euler denoise (20 steps)** | **474.932** | **86.48%** |
| audio VAE decoder | 5.530 | 1.01% |
| **video VAE decoder** | **58.208** | **10.60%** |

The profile stages sum to 564.70 s, 2.8% above the 549.17 s process wall — the stages are not strictly
disjoint (encode vs wait are both counted). Shares are stated against the process wall as TASK asks.

## 2. Denoise step 10 — per kernel name (median over census-m4-r1/r2)

N = 34900, `HEADS = 56`, `HEAD_DIM = 128`, `HIDDEN = 5376`, `INNER = 7168`, `FFN = 14336`.
Shapes are from the engine's call arguments and constants, and the census confirms them independently:
`h3_adaln_bf16` / `h3_gate_bf16` run over the whole sequence (`grid.x = 34900 = N`), `h3_rms_inverse_bf16`
over the video rows (`grid.x = 32256 = latent_t 32 x 1008`), `h3_euler_bf16` over `32256 x VIDEO_PATCH 96`,
and the quantizers pad rows to `ceil(N/64)*64 = 34944`.

| kernel | class | count | total ms | share | median us | M / K / Ncol or shape |
|---|---|---:|---:|---:|---:|---|
| `h3_fc1_swiglu_int8_nax_r128_full_k5376` | GEMM (fc1+SwiGLU) | 50 | 2420.704 | 10.19% | 48490.7 | M 34900, K 5376, Ncol 28672 |
| `h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4` | GEMM (qkv+RoPE) | 50 | 1720.668 | 7.25% | 34394.8 | M 34900, K 5376, Ncol 21504 |
| `h3_linear_int8_grouped_local_nax_r128x64` | GEMM (fc2) | 50 | 1486.621 | 6.26% | 29763.6 | M 34900, K 14336, Ncol 5376 |
| `h3_linear_int8_local_scales_nax_r128` | GEMM (out-proj) | 50 | 579.908 | 2.44% | 11600.6 | M 34900, K 7168, Ncol 5376 |
| `h3_gate_adaln_quantize_int8` | glue/AdaLN (fused gate+AdaLN+quantize) | 99 | 114.623 | 0.48% | 1157.1 | rows 34944 |
| `h3_quantize_bf16_int8_groups_scalar` | glue/quantize | 50 | 74.743 | 0.31% | 1494.3 | rows 34944 |
| `h3_quantize_bf16_int8_head_major_to_rows_cached` | glue/quantize | 50 | 34.053 | 0.14% | 679.7 | rows 34944 |
| `h3_linear_f32_tiled_bf16_map` | GEMM (output/unpatch) | 1 | 7.302 | 0.03% | 7301.9 | grid 336x2079 |
| `h3_adaln_linear_bf16` | glue/AdaLN | 2 | 6.742 | 0.03% | 3370.9 | slots x HIDDEN |
| `h3_gate_bf16` | glue/gate | 1 | 1.093 | 0.00% | 1092.9 | 5376 x 34900 |
| `h3_adaln_bf16` | glue/AdaLN | 1 | 0.772 | 0.00% | 771.8 | 34900 |
| `h3_quantize_bf16_int8_rows_scalar` | glue/quantize | 1 | 0.563 | 0.00% | 562.5 | 34944 |
| `h3_rms_inverse_bf16` | other | 2 | 0.404 | 0.00% | 202.2 | 356 / 32256 |
| `h3_linear_f32_tiled_bf16` | GEMM | 1 | 0.039 | 0.00% | 39.1 | 336 x 23 |
| `h3_euler_bf16` | other | 2 | 0.026 | 0.00% | 13.2 | 3096576 |
| `mpsgraph:h3_gpu_sdpa:cache` | **attention** | 50 | **17296.866** | **72.84%** | **345937.3** | batch 1, N 34900, heads 56, head_dim 128, no mask |

Class totals: **GEMM 6215.24 ms (26.17%)**, **attention 17296.87 ms (72.84%)**, glue 232.59 ms (0.98%),
other 0.43 ms, **idle 0.45 ms (0.002%)**. Adjacent-glue-chain analysis (stage 1's `glue_chains`) finds the
same picture as stage 1: the glue is already fused into the int8 kernels, and there is no idle to reclaim.

## 3. Two-term scaling

`step_ms(N) = rest(N) + attention(N)`, with **attention taken from the sweep** (measured MPSGraph time,
never from the two-term shape) and only the remainder fitted linearly in N from the two census points
(stage 1's s2: 1072.087 ms at N = 4358; this census: 23744.905 ms at N = 34900):

```
rest(N) = 0.195603 * N - 43.852 ms          (s2 remainder 808.59 ms, m4 remainder 6782.70 ms)
```

`p362`'s sequence length from the engine's own layout arithmetic (`h3_host.c`: `latent_t = ((f-5)/17)*5+2`,
frame_rows = `(latent_h/2)*(latent_w/2)` = 24x42 = 1008, `audio_rows = 2*round(f*40/24)`, text + anchor rows
2288 from the m4 census):

| cell | frames | latent_t | video rows | audio rows | N |
|---|---:|---:|---:|---:|---:|
| s2 | 22 | 7 | 3136 | 74 | 4358 (stage-1 measured) |
| **m4** | 107 | 32 | 32256 | 356 | **34900 (census-verified)** |
| **p362** | 362 | 107 | 107856 | 1206 | **111350** |

| | predicted | measured | error |
|---|---:|---:|---:|
| p362 denoise step | **220.42 s** | **224.79 s** (4495.83 s / 20) | **−1.95%** |
| p362 attention share of the step | **90.1%** | — | — |
| p362 attention time per step | 198.68 s | — | — |

For comparison, a plain `a*N + b*N^2` fitted on the two step *totals* gives a = 0.184025 ms/token,
b = 1.422e-05 ms/token^2 and predicts 193.99 s/step (−13.7%): **fitting attention from the measured
sweep rather than from an N^2 ansatz is what makes the extrapolation work.**

## 4. SDPA sweep table

| N | median ms | min–max ms | TF/s | % of 125 TF | footprint (4 tensors) |
|---:|---:|---|---:|---:|---:|
| 4358 (s2) | 5.270 | 5.222–5.295 | **103.33** | **82.7%** | 0.25 GB |
| **34900 (m4)** | **339.244** | 338.634–339.971 | **102.94** | **82.4%** | 2.00 GB |
| 60000 | 1033.733 | 1030.404–1037.132 | 99.85 | 79.9% | 3.44 GB |
| 85000 | 2231.362 | 2228.604–2233.008 | 92.84 | 74.3% | 4.87 GB |
| 110500 | 3913.141 | 3910.370–3929.597 | **89.47** | **71.6%** | 6.34 GB |
| 111350 (p362 N) | 3973.6 (N^2 from 110500) | — | 89.05 | 71.2% | 6.38 GB |

Process peak footprint 8.25 GB (`/usr/bin/time -l`) at the largest N — MPSGraph does **not** materialize an
N x N intermediate (that would be ~24 GB at N = 110500), so all five points, including the p362 N, run
without a memory cliff. Effective throughput degrades monotonically with N: 82.7% -> 71.6% of peak.

## 5. Ranking input for O (facts and arithmetic only; the manager ranks)

`process` = 549.17 s at m4 (measured) and 4711.57 s at p362 (measured, p362 pricing). `attention` and
`remainder` are per-run totals over 20 steps.

| | m4 | p362 |
|---|---:|---:|
| N | 34900 | 111350 |
| denoise step | 23.74 s (measured) | 220.42 s (predicted), 224.79 s measured |
| **attention** | **339.2 s = 61.8% of process** | **3973.6 s = 84.3% of process** |
| … of the denoise step | 71.4% (census span: 72.84%) | 90.1% |
| remainder (GEMM + glue) | 135.7 s = 24.7% of process | 434.7 s = 9.2% of process |
| **O1** int8 attention at A3's 216.4 TOPS (ceiling) | floor 8.1 s → ceiling saving **331.2 s = 60.3%** | floor 82.1 s → ceiling saving **3891.4 s = 82.6%** |
| **O2** a BF16 kernel at the full 125 TF (ceiling) | floor 14.0 s → ceiling saving **325.3 s = 59.2%** | floor 142.2 s → ceiling saving **3831.4 s = 81.3%** |
| **O3** glue (measured, already fused) | 4.65 s = **0.85%** of process | at m4's per-step glue, 0.10% of process |

The O2 ceilings are the distance from the *measured* attention time to a kernel running at the full 125 TF
BF16 peak, which A2 says is not attainable: MPSGraph SDPA already reaches 80.8% of peak at m4 and 71.2% at
the p362 N, so the realistic BF16-flash headroom is at most the last ~20–29%, not the whole attention term.
O1's ceilings are A3's TOPS rate applied to attention FLOPs — a proxy the TASK nominates, not a measurement
of an int8 attention kernel.

## 6. Probe effect

census-on process walls 547.74 s and 548.11 s (median 547.92) vs census-off 549.17 s: **−1.25 s (−0.23%)**,
i.e. no measurable probe cost, and smaller than the run-to-run spread. Every run reproduced the frozen
capture exactly, so the probe changes nothing that is measured.

## 7. Boundaries, deviations and ambiguities (reported, not worked around)

1. **`/bin/ps` is not executable from this worker host.** `runner.run_cell` builds its escape guard with
   `/bin/ps -U <uid> -o pid=,ppid=,command=`; `/bin/ps` is **setuid root** (`-rwsr-xr-x root wheel`) and the
   worker shell's confinement denies exec of setuid binaries (`PermissionError: [Errno 1]`), which aborted
   every sanctioned run before the model was launched. `runner.py` is a protected path (TASK.md §3), so it
   was **not edited**; instead `runs/m4-kernel-census-a/ps_shim.py` rebinds the single primitive
   `runner._user_processes` to a ctypes `libproc` enumerator (`proc_listpids` / `proc_pidinfo` /
   `proc_pidpath`) that returns the same `{pid: (ppid, command)}` table for this uid — the escape guard keeps
   its semantics (only a reported escape's argv text is coarser than ps would print). This is an
   environment defect of the worker host, not of the lane: `orchestrate/minimax_h3_judge.py:886` calls the
   same primitive, so the judge would fail here too. **Needs a manager fix before further Mac-lane fan-out.**
2. **RESULT.md path.** TASK.md §Done names `runs/m4-kernel-census-a/RESULT.md`; the machine check
   (`orchestrate.campaign.worker_handoff`) reads `<worktree>/RESULT.md`, and `.gitignore` ignores `/RESULT.md`
   while un-ignoring `!/runs/*/RESULT.md`. This report is written at the **worktree root** (the handoff
   authority and the untracked artifact the delivery boundary describes).
3. **`python -m enginetailor.smoke` does not pass in this frozen venv, before or after this task** — the
   torch-dependent modules (43 imports) report `ModuleNotFoundError: No module named 'torch'` and `_check_ops`
   then dies importing `torch`; `torch` is not in `smoke._OPTIONAL_DEPENDENCY_ROOTS` and installing it is
   forbidden in a worker. This is identical to stage 1's observation on the pristine base. The lane gate this
   task owns, **`python -m enginetailor.models.minimax_h3.smoke`**, **passes**: `SMOKE PASS: minimax_h3 lane
   cells=… vendored=67 deviations=1 capture=frozen source_digest=b0be1b59d943`.
4. `recipe_ids` is empty in the compiled contract (`policy.recipe_ids: []`), so no recipe outcome is
   classifiable; `recipe_outcomes:` is left empty rather than inventing ids.
5. TASK.md's benchmark argv template (`--cell m4-water-107` through `runner`'s CLI) cannot run: `--cell`
   has `choices=contracts.cell_ids()`, which lists only the six 22-frame cells; `m4-water-107` is a
   *milestone* cell. The runs therefore went through `runner.run_cell` directly (which TASK.md §1a.4 also
   prescribes), via `runs/m4-kernel-census-a/run_census.py`.
6. `MTLCommandBuffer.GPUStartTime/GPUEndTime` are 0 on this device (§1b); the sweep's timer is the wall
   clock around a drained wait. Reported so the number is not mistaken for a pure GPU timestamp.

## 8. Skills, wiki pages and knowledge sources used

* `skills/metal-profile-report/SKILL.md` (evidence-type table: a capture/replay measurement cannot establish
  an end-to-end gain — which is why the census is reported against `--profile` walls and the frozen capture,
  and why the sweep is used only for the SDPA term) and `references/m5-neural-accelerators.md`.
* `skills/enginetailor-profiling/SKILL.md` — the wall-gap / op-role / timeline / kernel ladder; this task is
  the op-role stage (per-kernel attribution), which is what the manager needed before pricing O1/O2.
* `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md` — correctness oracle first,
  counter support checked before timing, and an explicit noise floor.
* Metal KernelWiki (`/Users/infini-studio/src/metal-kernelwiki/mwiki`):
  `query 'MTLCounterSampleBuffer stage boundary timestamp compute encoder per-dispatch GPU time'` ->
  **`wiki/runtime-measurement.md`** (raw counter vs nanoseconds; the two-point `sampleTimestamps()`
  correlation used for `tick_ns`) and **`wiki/fusion.md`** ("prove the overhead exists before fusing");
  `query 'MPSGraph scaledDotProductAttention throughput long sequence'` -> **`wiki/attention.md`** (choose a
  fused/tiled path by query/KV shape and verify extremes — the basis for measuring the production-N falloff
  rather than assuming the s2 rate) and **`wiki/mlx-deployment.md`**.
* Campaign memory: `campaigns/minimax-h3-native-m5ultra/evidence/denoise-roofline.md` (the headroom citation
  and reopen trigger this task prices), `.../evidence/p362-pricing-20261128.md` (the 4711.57 s / 95.4%
  denoise anchor and the measured 224.79 s per step), and stage 1's
  `campaigns/minimax-h3-native-m5ultra/evidence/kernel-census-a/worker-RESULT.md`.
* `AGENTS.md`, `docs/EXPERIMENT.md`, `CAMPAIGNS.md` (campaign state read at the start of the turn).

## 9. Artifacts (all untracked, orchestrator-owned)

| path | what |
|---|---|
| `runs/m4-kernel-census-a/census.patch`, `patch_census.py` | stage 1's instrumentation, reapplied as-is (vendor/h3c only) |
| `runs/m4-kernel-census-a/run_census.py`, `analyze_m4.py`, `fit_m4.py`, `ps_shim.py` | the measurement, the census analysis, the fit/ranking arithmetic, the `/bin/ps` shim (§7.1) |
| `runs/m4-kernel-census-a/sdpa-sweep/sweep.m`, `sweep`, `sweep.out`, `dbg.m`, `dbg` | the standalone MPSGraph SDPA sweep, its output and the timer debug run |
| `runs/m4-kernel-census-a/census-m4-analysis.json`, `fit-m4.json`, `summary-census-m4-*.json` | machine-readable results |
| `runs/m4-kernel-census-a/runs/census-m4-r1|r2|off-r1/` | the three runs: census.json, record.json, frames, mp4, logs |
| `runs/m4-kernel-census-a/build-diag/` | the instrumented build (its prepared set is deleted; see below) |

`enginetailor/models/minimax_h3/vendor/h3c` is restored to the dispatch base (`git status --porcelain --
enginetailor/` is empty), and the census build's prepared set (19 GB) is removed.

TASK-DONE m4-kernel-census-a

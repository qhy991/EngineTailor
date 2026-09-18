---
slug: flux1-vae-b200-r4-gpu2-p1-nsys-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 16.054880
metric_after: 16.054880
metric_direction: lower
sla_target: 10.000
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
metric_profile_authority: true
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-sub10-r4-gpu2-p1-exact-tip-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: At immutable tip 1e497ab2 the exact-tip production decode is 95.9% GPU-busy over a 15.09 ms GPU-timeline span (14.48 ms busy, 0.61 ms real on-GPU launch-gap, 215 eager non-graph launches); convolution 8.05 / silu 2.37 / norm 2.88 / attention 0.95 (native SM100 cuDNN flash) / linear 0.23 ms sum to 100% of busy and cross-check the r3 total busy to 0.6%, so the sub-10ms gap is a compute-fusion problem (materialization boundaries around silu/GN/conv-epilogue), not a launch-gap problem — the r3 ~1.6 ms wall-busy resolves to ~0.6 ms recoverable on-GPU gap + ~1.0 ms host/event-window overhead outside the GPU-op span.
direction_evidence: RESULT.md,runs/flux1-vae-b200-r4-gpu2-p1-nsys-attribution/attribution/decode.nsys-rep,runs/flux1-vae-b200-r4-gpu2-p1-nsys-attribution/attribution/kern_sum_cuda_gpu_kern_sum.csv,runs/flux1-vae-b200-r4-gpu2-p1-nsys-attribution/attribution/nvtx_gpu_nvtx_gpu_proj_trace.csv,runs/flux1-vae-b200-r4-gpu2-p1-nsys-attribution/attribution/gpu_trace_cuda_gpu_trace.csv
direction_reopen_trigger: a merged compute-fusion win that moves vae_decode_ms materially (re-derive this ledger at the new tip), or a switch of the decode path to CUDA-graph replay (would collapse the measured 0.61 ms on-GPU launch-gap and re-rank the graph lever).
summary: Exact-tip production nsys attribution: decode is 95.9% GPU-busy (14.48 ms over 215 eager launches), 100%-GPU ledger cross-checks r3 total busy to 0.6%, native SM100 flash SDPA present with zero silent fallback; STOP (diagnostic, no source change).
---

# R4 GPU2 Phase-1 exact-tip nsys attribution (diagnostic, read-only)

**Verdict: STOP / MEASURED_STOP.** Clean production nsys trace of the exact-tip
decode captured; a 100%-GPU source/dependency ledger produced and cross-checked
against the r3 authority; the true production GPU-busy fraction and launch-gap
resolved; zero silent fallback confirmed. **No source, test, recipe, index,
intake, default, or environment change; zero commits; HEAD == dispatch base.**
This task does not re-derive the median — the r3 measurement authority
**16.054880 ms** stands; `metric before=after=16.054880`.

## 1. Exact-tip + cleanliness + GPU2-binding proof (all PASS)

- `HEAD == .task-base == 1e497ab21b1f64cd4f4112d7708c5540aecccade` ✓
- tracked tree clean: `git status --porcelain=v1 --untracked-files=no` empty; `git diff --quiet`; `git diff --cached --quiet` ✓
- `.gpu-lease` present (=`2`); `CUDA_VISIBLE_DEVICES == 2` ✓
- physical GPU 2 = UUID `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`, PCI `00000000:07:00.0`, `NVIDIA B200` ✓
- `ANE_MODEL_DIR=$HOME/models/flux1-dev-r2/vae`: `config.json` + `diffusion_pytorch_model.safetensors` present, weights sha256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` ✓

## 2. Environment origin + smoke

- `RUNTIME_PYTHON=$HOME/.venvs/omoe-flux-r2-runtime/bin/python`: python 3.12.3, **torch 2.11.0+cu130, torch.version.cuda 13.0, triton 3.6.0, diffusers 0.39.0** ✓ (intake lists python 3.12.13; box is 3.12.3 — recorded, not a step-2 gate).
- `omoe` resolves inside the worktree: `omoe/__init__.py` under the worktree root ✓
- `python -m omoe.smoke` → **SMOKE PASS** ✓
- `nsys --version` → **NVIDIA Nsight Systems 2025.6.3.541-256337736014v0**
- Fresh run root `runs/flux1-vae-b200-r4-gpu2-p1-nsys-attribution/attribution` created (all sub-paths initially absent).

## 3. One clean production nsys capture (the only GPU work besides smoke)

Exactly one capture, node-level CUDA-graph tracing, CUDA+NVTX, no GPU-metrics, no NCU, zero retries:

```
ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1 ANE_FLUX_VAE_UP2_GN=1 CUDA_VISIBLE_DEVICES=2 \
  nsys profile --force-overwrite=true --cuda-graph-trace=node -t cuda,nvtx \
  --gpu-metrics-device=none -o runs/.../attribution/decode \
  $RUNTIME_PYTHON -m omoe.bench_flux_vae --res 1024 --repeats 5 --path candidate --variant compile
```

`nsys exit=0`. The bench emits NVTX ranges (`flux_vae_measure` → five
`flux_vae_decode_repeat_0..4`), so the decode region is bounded by NVTX projected
onto the GPU timeline (warmup=3 precedes the measured region). Exports:
`cuda_gpu_kern_sum`, `cuda_gpu_trace`, `nvtx_gpu_proj_trace`, `cuda_gpu_mem_time_sum`,
`cuda_api_sum` (all under the run root).

Diagnostic in-session CUDA-event samples (not authority): 16.370 / 16.360 /
16.337 / 16.353 / 16.299 ms, median 16.353216, noise span 0.070 ≤ 1.0 budget —
consistent with the r3 authority 16.054880; the authority is not re-derived.

The NVTX projection reports **215 GPU ops per decode repeat** (`NumGPUOps`),
matching the r3 ledger's 215 launches exactly; all 5 repeats agree within 0.04 ms.

## 4a. Source/dependency ledger — 100% of decode GPU activity

One steady-state repeat = 215 GPU ops. Grouped by kernel name; the ledger sums to
the measured GPU-busy (no unexplained residual). **Averaged over the 5 steady
repeats** (per-repeat spread < 0.3%):

| bucket | GPU ms | % of busy | launches |
|---|---:|---:|---:|
| convolution | 8.050 | 55.6% | 66 |
| silu | 2.368 | 16.4% | 37 |
| norm (group_norm + welford) | 2.883 | 19.9% | 100 |
| attention (SDPA) | 0.947 | 6.5% | 4 |
| linear | 0.229 | 1.6% | 6 |
| copy (memset/memcpy) | 0.001 | 0.0% | 1 |
| other | 0.002 | 0.0% | 1 |
| **TOTAL = GPU busy** | **14.480** | **100.0%** | **215** |
| residual (span − busy launch-gap) | 0.612 | — | — |

Attribution rule (deterministic, first-match on lowercased kernel name):
`sdpa`→attention; `welford|group_norm`→norm; `silu`→silu;
`conv3d|implicit_gemm|convolution|fprop|dgrad|addpadding`→convolution;
`nvjet|gemm|bmm`→linear; `memcpy|memset|catarray|*_copy|clone`→copy; else other.
The full 62-kernel → bucket map is reproducible from
`gpu_trace_cuda_gpu_trace.csv` + `nvtx_gpu_nvtx_gpu_proj_trace.csv`.

**Cross-check vs r3 --profile bucket ledger:**

| bucket | nsys (this trace) | r3 authority | Δ |
|---|---:|---:|---:|
| convolution | 8.050 | 7.357 | +0.693 |
| silu | 2.368 | 2.418 | −0.050 |
| norm | 2.883 | 1.558 | +1.325 |
| attention | 0.947 | 0.916 | +0.031 |
| linear | 0.229 | 0.879 | −0.650 |
| **gpu_busy** | **14.480** | **14.566** | **−0.086 (0.6%)** |
| launches | 215 | 215 | 0 |

**Divergence is definitional, not physical.** Total GPU busy and launch count
match to 0.6% / 0; attention and silu match within noise. The norm(+1.33) /
linear(−0.65) / convolution(+0.69) deltas are an *attribution-convention*
difference — nsys groups by **kernel name**, the r3 `--profile` ledger groups by
**torch aten-op**. Proof: the pure group-norm welford kernels alone sum to
**1.353 ms ≈ r3 norm 1.558**; the remaining ~1.53 ms of the nsys norm bucket is
`torch.compile`-fused triton kernels that co-name `convolution + native_group_norm
+ silu + div` (e.g. `triton_per_fused__to_copy_add_clone_convolution_div_native_group_norm_silu_22`),
which the aten-op profiler splits across conv/silu, and the mid-block QKV/proj
that nsys sees as conv+GEMM glue rather than `nn.Linear`. The ledger covers 100%
of GPU busy; only the per-bucket split of the *fused* triton kernels differs, and
it differs by convention.

## 4b. True production GPU-busy fraction of the decode wall + launch-gap

From one steady-state repeat, NVTX-bounded on the GPU timeline (avg of 5):

- **GPU-timeline span (first→last kernel): 15.092 ms**
- **GPU busy (Σ kernel durations): 14.480 ms**
- **on-GPU inter-kernel launch-gap (span − busy): 0.612 ms**
- **busy fraction: 95.9% of the GPU-timeline span** (90.2% of the 16.055 ms CUDA-event wall)

**Resolution of the ~1.6 ms wall−busy (the contract's open question).** The r3
CUDA-activity ledger's `wall − busy` = 16.055 − 14.480 = **1.575 ms**. nsys splits
this exactly two ways:

1. **Real on-GPU launch-gap = 0.612 ms** (span 15.092 − busy 14.480). Genuine GPU
   idle between kernels, recoverable.
2. **Host / measurement-window overhead outside the GPU-op span = 0.963 ms**
   (CUDA-event wall 16.055 − GPU-timeline span 15.092). This is first-kernel launch
   latency + `cudaEventRecord` bracketing + end-sync drain — **not** GPU idle
   inside the decode. This is the profiler-inflated portion the contract flagged.

So the ~1.6 ms is **~0.6 ms real recoverable launch-gap + ~1.0 ms host/event-window
artifact**, not 1.6 ms of GPU headroom.

**The path is NOT graph-clean.** `cuda_api_sum` shows `cudaLaunchKernel ×85`,
`cuLaunchKernel ×1064`, `cuLaunchKernelEx ×624`, and **zero `cudaGraphLaunch`** —
the `torch.compile` fullgraph is *eager-launched*, not CUDA-graph replayed. The
`--cuda-graph-trace=node` flag therefore had no graph to expand; the 215 ops are
individual eager launches. Consequently the 0.612 ms on-GPU gap is host-launch
bound and *is* addressable by a whole-block CUDA-graph capture (item 4d, gated).

## 4c. Zero-silent-fallback confirmation

- **Mid-attention is the native SM100 cuDNN flash SDPA:**
  `cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16_knob_7_128x128x512_4x1x1_cga1x1x1_kernel0_0`,
  1 launch/repeat, **0.927 ms**. ✓
- **No SDPA MATH/eager path fired:** no `softmax`, no `scaled_dot_product` eager,
  no bmm-softmax attention math anywhere in the 62-kernel set. The only SDPA-adjacent
  glue is `triton_poi_fused_add_bmm_sdpa_transpose_view_9` (QKV reshape around the
  flash kernel). ✓
- **Convs are SM100 cutlass/triton overlays, no legacy geometry:**
  `cutlass3x_sm100_tensorop_s64x256x16_conv3d_fprop_weight_stationary_...` (top
  kernel, 4.10 ms), `cutlass3x_sm100_..._implicit_gemm_fprop_...` (fprop convs),
  **`cutlass3x_sm100_..._implicit_gemm_strided_dgrad_...`** (the ConvTranspose2d
  upsample overlay, `ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=1`, 0.647 ms), plus a tiny
  `cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816fprop_optimized...nhwc...>`
  (0.020 ms) and `nhwcAddPaddingKernel` (0.023 ms). All ndhwc/nhwc SM100 geometry —
  **no NCHW, no winograd, no im2col legacy conv**. ✓
- **Triton up2/up3 GN+SiLU overlays firing** (`ANE_FLUX_VAE_UP2_GN=1`): the family
  of `triton_per/poi_fused_*_native_group_norm_silu_*` kernels is present and active. ✓

**Top 15 kernels by GPU time (one steady repeat):**

| # | GPU ms | count | bucket | kernel |
|---:|---:|---:|---|---|
| 1 | 4.1042 | 12 | convolution | cutlass3x_sm100_tensorop_s64x256x16_conv3d_fprop_weight_stationary_nq_2d_tiled_bf16… |
| 2 | 2.0145 | 13 | silu | _affine_silu_kernel |
| 3 | 1.2715 | 7 | convolution | cutlass3x_sm100_tensorop_s256x256x16implicit_gemm_fprop_bf16…256x256x64_2sm |
| 4 | 0.9266 | 1 | attention | cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16_knob_7_128x128x512 |
| 5 | 0.7638 | 10 | norm | _plain_partial_welford_kernel |
| 6 | 0.6474 | 2 | convolution | cutlass3x_sm100_tensorop_s256x256x16implicit_gemm_strided_dgrad_bf16… (ConvTranspose) |
| 7 | 0.5438 | 3 | norm | _residual_partial_welford_kernel |
| 8 | 0.4931 | 10 | convolution | cutlass3x_sm100_tensorop_s256x128x16implicit_gemm_fprop_bf16…256x128x64_2sm |
| 9 | 0.3476 | 3 | convolution | triton_poi_fused_convolution_39 |
| 10 | 0.3137 | 4 | norm | triton_per_fused__to_copy_clone_convolution_native_group_norm_17 |
| 11 | 0.2695 | 1 | norm | triton_per_fused__to_copy_add_clone_convolution_div_native_group_norm_silu_22 |
| 12 | 0.2533 | 4 | norm | triton_poi_fused__to_copy_clone_convolution_native_group_norm_silu_21 |
| 13 | 0.2390 | 3 | convolution | triton_poi_fused_convolution_41 |
| 14 | 0.1956 | 1 | convolution | triton_poi_fused_add_convolution_div_42 |
| 15 | 0.1726 | 3 | convolution | triton_poi_fused_convolution_31 |

## 4d. Candidate lever classes (name only — no implementation, no default change)

Ranked by measured recoverable share and disjointness against the SLA gap
(16.055 → <10.000 = **6.055 ms**). Per contract: the rejected cuDNN/cutlass
conv-geometry knob sweep is NOT reopened; levers are dependency-closed
compositions that remove materialization/launch boundaries; the whole-block-graph
lever is gated on the measured launch-gap (item 4b). Reachability of every named
op is proven on the decode path by item-4a/4c call counts.

1. **Activation/epilogue fusion (highest disjoint share).** Fold the standalone
   `_affine_silu_kernel` (2.37 ms bucket, 37 launches/repeat, a full-tensor
   read+write round-trip) plus the `div`/residual-add/bias glue into the producing
   conv/GN kernel. Disjoint from conv math; removes a materialization + launch
   boundary.
2. **GroupNorm fusion.** Collapse welford stats + normalize + affine + silu +
   residual into single dependency-closed kernels. The norm bucket (2.88 ms, **100
   launches/repeat** — the most launch-dense group) currently materializes
   intermediates between conv and norm; recoverable glue ≈ 1.5 ms above the
   irreducible welford stats (1.35 ms).
3. **Conv epilogue/producer fusion — NOT geometry.** Fuse the nearest-upsample
   producer and the bias/div/residual epilogue *into* the CUTLASS SM100 conv,
   leaving tile geometry untouched. The 8.05 ms conv bucket is FLOP-dominated
   (weight-stationary 4.10 ms is near-roofline); the recoverable part is the
   `triton_*convolution*` pre/post glue (≈ 1.5 ms), not the GEMM.
4. **Whole-block CUDA-graph capture — GATED, lowest rank.** The path is eager
   (zero `cudaGraphLaunch`); a graph capture removes host-launch bubbles, but the
   measured ceiling is only the **0.612 ms** on-GPU launch-gap. Worth it only as a
   cheap wrapper; it cannot reach the SLA gap alone.
- **Skip:** attention (0.95 ms, native flash already near-optimal) and linear
  (0.23 ms) — negligible recoverable share.

The disjoint compute-fusion share (silu ~2.4 + norm-glue ~1.5 + conv-glue ~1.5 +
graph ~0.6 ≈ **6.0 ms**, an upper bound under perfect fusion) is of the same order
as the 6.055 ms SLA gap, confirming the sub-10ms target is a *compute-fusion*
problem, not a launch-gap problem. Naming only; no implementation or default-on
recommendation is made (Phase-1 contract).

## 5. Recipe classification

- **`ceiling-estimates-expire-when-the-tip-moves` = HELD.** This task re-derived
  the profile at the exact current tip 1e497ab2 (after the intervening merged
  overlay wins: up2-gn-silu-triton, up1/up2 ConvTranspose) instead of treating the
  r3 estimate as a standing disposition. Outcome vindicates the recipe both ways:
  the *aggregate* busy ceiling held (14.480 vs 14.566, 0.6% — the estimate did not
  expire in total), while the *per-bucket* disposition (r3 norm 1.558 / linear
  0.879) does **not** reproduce under kernel-name attribution — exactly the recipe's
  rule that a per-site mapping the profile does not robustly establish is not a
  sound basis to close a lever. Re-measuring at the moved tip is what surfaced it.
- **`native-fragment-reachability-gates-fuse` = HELD.** Before naming any fuse
  lever (4d), the production trace proves reachability by call counts on the decode
  metric path — native SM100 flash SDPA (1×/repeat), ConvTranspose dgrad overlay
  (2×/repeat), triton up2/up3 GN+SiLU overlays, and the silu/norm/conv ops each
  lever targets (37 / 100 / 66 launches) — all fire on the decode path. No lever is
  nominated on flag state alone, so each named fuse has a non-zero on-metric
  ceiling; the recipe's reachability gate is satisfied.

## Verdict

Green per TASK §5: clean nsys trace + 100%-GPU ledger + wall/busy + fallback audit,
**zero source/tracked change, zero commits, HEAD == dispatch base**. →
**STOP / MEASURED_STOP**, gate **PASS**, default **off**,
`metric before = after = 16.054880` (r3 authority, not re-derived),
`metric_profile_authority: true`.

Gate note: the gate was **not run in-session** — Step 3 fixes the single nsys
capture as "the only GPU work besides smoke." `gate: PASS` reflects the immutable
tip's committed status: tip 1e497ab2 is itself a merged WIN (which required GATE
PASS), and this task makes zero source/tracked change, so the gate status is
unchanged; the supervisor's independent `verify.sh` re-confirms.

TASK-DONE flux1-vae-b200-r4-gpu2-p1-nsys-attribution

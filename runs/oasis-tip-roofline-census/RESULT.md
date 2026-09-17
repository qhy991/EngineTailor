---
slug: oasis-tip-roofline-census
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 28.1902
metric_after: 28.1902
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE
direction_id: oasis-tip-roofline-census
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The census is complete and the direction is terminal: at the 28.1902 ms/frame tip no bucket has a bit-identical route clearing the 1.4095 ms WIN bar, and summing every bit-identical route the census found gives 1.1438 ms/frame (4.06%), still below it. P3 (temporal K/V layout) is dead at 0.0000 ms; P1 (direct_copy) is 0.4099 ms; the largest item is NEW and was not on the manager's list — residual_kernel's launch configuration, 0.7339 ms/frame, bit-exact by the campaign's own two gates."
direction_evidence: RESULT.md,runs/oasis-tip-roofline-census/evidence/census.json,runs/oasis-tip-roofline-census/evidence/roofline.json,runs/oasis-tip-roofline-census/evidence/copy-attribution.json,runs/oasis-tip-roofline-census/evidence/fill-body.json,runs/oasis-tip-roofline-census/evidence/temporal-layout-probe.json,runs/oasis-tip-roofline-census/evidence/frontier.json
direction_reopen_trigger:
summary: "Full 31-kernel census at a session-measured 28.1902 ms/frame tip; all five deliverables landed; P3 killed at 0.0000 ms, P1 sized at 0.4099 ms, and a new bit-exact 0.7339 ms/frame item found in residual_kernel's launch config."
---

# Re-profile the current tip from scratch — a full roofline census

**Read-only.** `git diff` against dispatch base `f823190d` is **empty**; zero
tracked files changed. Every script and artifact is untracked under
`runs/oasis-tip-roofline-census/evidence/`.

## 0. Acceptance (TASK §4)

| check | result |
|---|---|
| `python -m omoe.smoke` | **SMOKE PASS** |
| `python -m orchestrate.guard task/… --warnings-as-errors` | **PASS** — judges and oracle untouched |
| `python -m omoe.gate_oasis` | **GATE PASS**, rel-L2 **0.000e+00**, cosine 1.000000, worst frame 0.000e+00, 0/138,240,000 decoded bytes differ, 169 saturated frames |
| `python -m omoe.gate_oasis --negative-control` | **CONTROL PASS** — convicts the off-by-one rotary at rel-L2 7.354e-01 |
| `git diff $(cat .task-base)` | **empty** |

**This session's tip**, measured with the contract command
(`--path graph --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2`):

> **`ms_per_frame_saturated = 28.1902`** — median of 5, min 28.19 / max 28.19,
> span **0.01 ms** (budget 5.00), NOISE OK.

The TASK's header carries 28.092. **I measured 28.1902 and every number in this
report is sized against 28.1902**, not against the quoted figure. The +0.098 ms
(+0.35%) is inside the 2% noise budget, so this is agreement, not a conflict —
but the WIN bar moves with it: **5% = 1.4095 ms/frame**.

---

## 1. D1 — complete kernel census, every kernel, both bodies

`evidence/census.json` · `evidence/census.py` · 40 timed replays per body,
`runs_per_frame = {fill: 1, incr: 9}`, **no top-N truncation**, full untruncated
mangled names.

| | ms/forward | ×/frame | ms/frame | launches/fwd | µs/kernel | distinct |
|---|---:|---:|---:|---:|---:|---:|
| `fill` (T=32) | 9.5259 | 1 | **9.5259** | 552 | 17.26 | 25 |
| `incr` (T=1) | 1.9682 | 9 | **17.7137** | 522 | 3.77 | 18 |
| **in-graph device** | | | **27.2396** | **5250** | 5.19 | **31 merged** |

**Rows sum to the total exactly** — 27.2396 vs 27.2396, asserted in the script.

**Reconciliation to wall.** 27.2396 in-graph / 28.1902 wall = **96.63%**. The
residual **0.9506 ms/frame (3.37%)** is host gap *plus* out-of-graph rollout
kernels. The `--profile` host ledger counts **5790 launches/frame = 579 per
denoiser forward** against the census's 5250 = 525/forward: **54 launches per
forward (540/frame) execute outside the two captured bodies** — the graph input
`copy_`s and the DDIM arithmetic. The manager's ledger listed the host gap as a
single 0.881 ms line; it is not purely host, and 540 launches/frame of it are
device work the census does not cover.

*(Caveat: the `--profile` run is profiler-inflated — 36.64 ms/frame wall, 28.59
GPU-busy — so its launch **counts** are sound but its **times** are not, and I
have not used them for any ceiling.)*

### All 31 kernels, merged across bodies

| kernel | body | lch/frame | µs/lch | ms/frame | % of 28.1902 |
|---|---|---:|---:|---:|---:|
| `vectorized_layer_norm_kernel<float, float, false>` | fill+incr | 650 | 4.68 | 3.0450 | 10.80% |
| `elementwise_kernel<128,4,…nocast<direct_copy_kernel_cuda…>>` | fill+incr | 676 | 3.90 | 2.6333 | 9.34% |
| `nvjet_sm100_hsh_24x64_64x16_4x1_v_bz_bias_TNN` | incr | 288 | 8.26 | 2.3794 | 8.44% |
| `residual_kernel` | fill+incr | 640 | 3.71 | 2.3759 | 8.43% |
| `modulate_scale_kernel` | fill+incr | 650 | 3.40 | 2.2075 | 7.83% |
| `rope_kernel` | fill+incr | 640 | 3.13 | 2.0010 | 7.10% |
| `cudnn…sdpa_sm80…knob_2_64x32x64…` | incr | 144 | 13.00 | 1.8724 | 6.64% |
| `nvjet_sm100_hsh_128x256_64x6_2x1_2cta_v_bz_bias_TNT` | fill | 96 | 19.13 | 1.8361 | 6.51% |
| `nvjet_sm100_hsh_64x80_64x16_2x2_2cta_h_bz_bias_TNT` | incr | 288 | 5.31 | 1.5303 | 5.43% |
| `nvjet_sm100_hsh_64x48_64x16_2x1_2cta_v_bz_TNT` | incr | 288 | 4.89 | 1.4071 | 4.99% |
| `cudnn…sdpa_sm100…knob_7_128x128x64…` | fill+incr | 160 | 8.07 | 1.2907 | 4.58% |
| `nvjet_sm100_hsh_64x16_64x16_2x1_2cta_v_bz_bias_TNT` | incr | 288 | 4.36 | 1.2561 | 4.46% |
| `vectorized_elementwise_kernel<8, GeluCUDAKernelImpl…>` | fill+incr | 320 | 3.81 | 1.2205 | 4.33% |
| `cudnn…sdpa_sm80…knob_6_128x64x64…` | fill | 16 | 71.29 | 1.1406 | 4.05% |
| `nvjet_sm100_hsh_128x256_64x6_2x1_2cta_v_bz_TNT` | fill | 32 | 19.24 | 0.6158 | 2.18% |
| `implicit_convolve_sgemm<__half,__half,1024,6,7,3,3,5,1,…>` | incr | 9 | 14.00 | 0.1260 | 0.45% |
| `nvjet_sm100_hsh_192x32_64x8_2x1_2cta_v_bz_bias_TNT` (adaLN) | fill | 1 | 77.86 | 0.0779 | 0.28% |
| `elementwise_kernel<128,4,…CUDAFunctor_add<c10::Half>>` | fill+incr | 10 | 4.59 | 0.0459 | 0.16% |
| `unrolled_elementwise_kernel<…direct_copy_kernel_cuda…>` | fill+incr | 11 | 3.83 | 0.0421 | 0.15% |
| `nvjet_sm100_hsh_8x64_64x16_4x1_v_bz_bias_TNN` | fill+incr | 11 | 3.49 | 0.0384 | 0.14% |
| `implicit_convolve_sgemm<…1024,5,5,3,3,3,1,…>` | fill | 1 | 35.63 | 0.0356 | 0.13% |
| `vectorized_elementwise_kernel<8, float16_copy_kernel_cuda…>` | fill+incr | 12 | 1.96 | 0.0235 | 0.08% |
| `vectorized_elementwise_kernel<8, CUDAFunctor_add<c10::Half>>` | fill+incr | 10 | 1.72 | 0.0172 | 0.06% |
| `nvjet_sm100_hsh_32x64_64x16_1x2_2cta_h_bz_bias_TNN` | fill | 1 | 4.10 | 0.0041 | 0.01% |
| `cutlass_75_wmma_tensorop_f16_s161616gemm_f16_32x32_128x2_tn` | fill | 1 | 4.04 | 0.0040 | 0.01% |
| `vectorized_elementwise_kernel<8, silu_kernel…>` | fill | 2 | 1.99 | 0.0040 | 0.01% |
| `vectorized_elementwise_kernel<4, cos_kernel_cuda…>` | fill | 1 | 2.28 | 0.0023 | 0.01% |
| `vectorized_elementwise_kernel<4, sin_kernel_cuda…>` | fill | 1 | 2.16 | 0.0022 | 0.01% |
| `elementwise_kernel<128,2,…BinaryFunctor<float…>>` | fill | 1 | 1.98 | 0.0020 | 0.01% |
| `CatArrayBatchedCopy_vectorized<OpaqueType<4>…>` | fill | 1 | 1.60 | 0.0016 | 0.01% |
| `memcpy32_post` | fill | 1 | 1.27 | 0.0013 | 0.00% |

**Where I disagree with the manager's ledger.** Its `fill`/`incr`/launch split
reproduces (9.5303 vs 9.5259; 4698 vs 4698 launches). Its `direct_copy` row says
686 launches/frame at 2.6706 ms; I measure **676 at 2.6333** for that
instantiation, plus a **second** `direct_copy` instantiation
(`unrolled_elementwise_kernel`) at 11 launches/frame and 0.0421 ms that the
ledger does not list. Total copy work is **2.6754 ms/frame**, in 14 groups.

### Block structure, derived by execution (not assumed)

The DiT is **16 blocks, each `SpatialAttn → MLP → TemporalAttn → MLP`** — *two*
MLPs per block. This is not in the manager's ledger and it is why several
per-block counts look wrong at first glance: 64 `residual`, 64 `rope`, 65
`layer_norm` (64 + the final), and **64 of the 96** `fill` `bias_TNT` GEMMs are
enclosed by `timm/layers/mlp.py`. A reader who assumes one MLP per block will
mis-attribute 32 GEMM launches.

---

## 2. D2 — roofline for every kernel ≥0.1 ms/frame, in BOTH bodies

`evidence/roofline.json` · `evidence/roofline.py` · `evidence/ncu-{fill,incr}.csv`

Method, and the one thing that makes it trustworthy: in-graph µs/launch comes
from `census.json` (back-to-back graph replay); DRAM bytes come from ncu
(`--profile-from-start off`, one replay of each body). Joining them requires
that ncu's launch order equals the eager order, so the reducer **checks it**:

> **order agreement = 1.000 for both bodies** (551/551 `fill`, 522/522 `incr`).

That check is why per-site rows are reportable at all — one kernel *name* serves
up to four *sites* with traffic spanning 0.30 MiB to 44 MiB, and without an
exact positional join those rows would be fiction. ncu duration / in-graph
duration runs **1.05–2.72×**, confirming the recorded caveat that ncu timing must
not be used; it is used here only to apportion traffic within a name.

Full per-site tables are in `roofline.json`. The `fill` half is §4 below; the
`incr` half in one line:

| `incr` site | lch/frame | µs/lch | MiB/lch | GB/s | ×DRAM floor |
|---|---:|---:|---:|---:|---:|
| `mlp.fc2` `nvjet_24x64…TNN` | 288 | 8.26 | 9.143 | 1160 | 2.45 |
| `layer_norm` | 576 | 3.75 | 0.585 | 164 | 1.84 |
| `sdpa_sm80` temporal | 144 | 13.00 | 18.295 | 1475 | 2.71 |
| `mlp.fc1` `nvjet_64x80…TNT` | 288 | 5.31 | 8.307 | 1639 | 1.64 |
| `rope_kernel` | 576 | 2.08 | 0.338 | 170 | **1.04** |
| `residual_kernel` | 576 | 2.00 | 0.568 | 298 | **0.98** |
| `modulate_scale_kernel` | 585 | 1.93 | 0.570 | 310 | **0.95** |
| `sdpa_sm100` spatial | 144 | 6.75 | 0.899 | 140 | 3.23 |
| `direct_copy` (K/V scatter) | 288 | 2.92 | 0.304 | 109 | 1.46 |
| `to_qkv` ×2 sites | 288 | 4.86–4.92 | 6.296 | ~1350 | 1.66–1.68 |
| `gelu` | 288 | 2.22 | 1.136 | 537 | **1.05** |
| `to_out` ×2 sites | 288 | 4.28–4.44 | 2.298 | ~553 | 1.86–1.93 |
| `direct_copy` (v contiguous, spatial out) | 288 | 2.93–2.94 | 0.303 | 109 | 1.47 |

**Three `incr` glue kernels are at or below 1.00× floor** and `gelu` is at 1.05×.
The `incr` glue bucket is *at its floor* — that is a closure, and it confirms the
campaign's earlier conclusion on independent evidence.

### The roofline constant, re-measured in-graph

`evidence/bandwidth-ladder.json`. The recipe's curve was fitted to **isolated**
cold-L2 launches. Every `fill` ceiling in this report depends on its **slope**,
which nobody had checked in-graph. I re-ran the same measurement under CUDA graph
replay at the sizes the two bodies actually move:

| | fixed µs | µs/MiB | asymptote |
|---|---:|---:|---:|
| recipe (isolated cold-L2) | 2.100 | 0.1670 | 6.42 TB/s |
| **this session, in-graph cold-L2 (2–64 MiB)** | 2.680 | **0.1677** | **6.25 TB/s** |
| peak measured, cold | | | **6.41 TB/s** |
| peak measured, **L2-resident (hot)** | | | **8.69 TB/s** |

**The recipe HOLDS in-graph** — the slope agrees to 0.4%. So the `fill` body's
gap is real and not an artifact of quoting an isolated-launch curve.

**One extension the recipe needs.** Its 6.42 TB/s is a *DRAM-resident* bound. On
this part the hot arm reaches **8.69 TB/s at 32–54 MiB**, and B200's 126 MB L2
holds the whole `fill` activation working set. ncu confirms it: DRAM traffic is
**~50% of logical traffic** for every one of the five `fill` pointwise kernels
(residual 18.07 of 45 MiB, modulate 18.13 of 27, layer_norm 18.02 of 36, rope
9.61 of 18, gelu 36.43 of 72). So for these kernels the honest floor is a memcpy
of their **logical** traffic **with that traffic resident** — the *stricter*
number, and the one I use in §4. This is the same correction
`glue-kernel-floor.json` already made for LayerNorm at T=1; it generalises.

---

## 3. D3 — the 676 `direct_copy` launches, attributed

`evidence/copy-attribution.json` · `evidence/launch-attribution.json` ·
`evidence/copy-exactness.json`

**Two independent methods, and they agree.** (A) stack attribution — eager replay
of each captured body under `torch.profiler(with_stack=True)`, walking
kernel → `cudaLaunchKernel` (by `args.correlation`) → enclosing `python_function`
frames. (B) a `TorchDispatchMode` recording every copy-producing aten op with
tensor metadata and a traceback. Both give the same site histogram. The eager
replay reproduces the graph's launch count exactly (82 `fill`, 66 `incr`).

### 1. Which source sites emit it

| body:site | lch/frame | ms/frame | % tip | MiB/lch | ×floor | what it is |
|---|---:|---:|---:|---:|---:|---|
| `incr` `oasis_context.py:614/615` | 288 | 0.8410 | 2.98% | 0.304 | 1.46 | temporal K/V scatter into the cache |
| `incr` `oasis_context.py:601` | 144 | 0.4228 | 1.50% | 0.303 | 1.47 | `v.contiguous()` |
| `incr` `attention.py:96` | 144 | 0.4213 | 1.49% | 0.303 | 1.47 | spatial SDPA output rearrange |
| `fill` `oasis_context.py:607/608` | 32 | 0.3285 | 1.17% | 8.742 | 3.10 | temporal K/V **context** fill (31 rows) |
| `fill` `oasis_context.py:601` | 16 | 0.1898 | 0.67% | 9.023 | 3.54 | `v.contiguous()` |
| `fill` `attention.py:96` | 16 | 0.1878 | 0.67% | 9.024 | 3.50 | spatial SDPA output rearrange |
| `fill` `oasis_context.py:624` | 16 | 0.1739 | 0.62% | 9.023 | 3.24 | temporal SDPA output rearrange |
| 7 smaller sites (glue `straighten`, `norm_in` cast, `unpatchify`, `timestep_embedding`) | 31 | 0.1103 | 0.39% | | | |
| **total** | **687** | **2.6754** | **9.49%** | | | |

**48 of the 66 `incr` launches and 64 of the 82 `fill` launches are temporal-
attention K/V plumbing.** Nothing about this kernel is mysterious any more.

### 2. dtype, shape, stride of a representative launch

`incr`, `oasis_context.py:614` (`cached_k[:, :, -1:].copy_(k)`):

```
dims    [[144, 16, 1, 64], [144, 16, 1, 64]]     types  ['c10::Half', 'c10::Half']
stride  dst [32768, 2048, 64, 1]   src [1024, 64, 64, 1]
        147,456 elements x 2 B = 288 KiB;  grid (288,1,1) block (128,1,1)
```

`fill`, `oasis_context.py:601` (`v.contiguous()`): dims `[144,16,32,64]`, src
stride `[3072, 64, 442368, 1]` → dst `[32768, 2048, 64, 1]`, `c10::Half` both
sides, **9.023 MiB**. The `3072` row pitch is the tell: it is the third
`.chunk(3, dim=-1)` of the fused `to_qkv` output — i.e. **`v`**, and only `v`.
`q` and `k` arrive contiguous from the fused rope kernel, which is why exactly
one of the three needs a copy.

### 3. Autocast widening, layout `.contiguous()`, or something else?

> **It is a layout move, and the widening hypothesis is DEAD.**

**Every one of the 676 launches in the main bucket is `c10::Half → c10::Half`.**
There is no dtype change and no arithmetic. The TASK's stated lead — that the
`<float, float, false>` LayerNorm instantiation plus the 65-vs-66 launch
coincidence pointed at an fp16→fp32 widening — is **refuted**: the two counts
belong to unrelated sites (`oasis_glue.py:1144` for the norms, temporal/spatial
attention for the copies), and the near-equality is a coincidence, exactly as the
TASK warned. The only genuine `_to_copy` casts in the census are **2 launches per
forward** (`float → c10::Half` at `oasis_glue.py:1144`, `float → long int` at
`timestep_embedding`), worth **0.0421 ms/frame combined** — and they fire a
*different* kernel instantiation.

### 4. Is deleting it bit-identical?

The reduction-order concern in the TASK **does not apply**, because a pure move
has no reduction to reorder. The remaining risk is that a deletion changes the
*strides a later kernel reads*. Measured (`copy-exactness.json`):

| deletion | destination `torch.equal` | incumbent | direct | saved |
|---|---|---:|---:|---:|
| `incr` — scatter straight from the strided `chunk` view | **True** | 4.436 µs/block | 2.579 | **0.2673 ms/frame** |
| `fill` — same | **True** | 20.200 µs/block | 11.287 | **0.1426 ms/frame** |
| `fill` — SDPA reads the raw pitch-3072 `v` view | **True**, max|Δ| 0.000e+00 | 67.444 µs | 67.494 | 0 (same kernel) |

**A bit-identical route exists and is worth 0.4099 ms/frame (1.45% of tip).** In
the `incr` branch the contiguous `v` is used for *nothing but* the scatter, so
the `.contiguous()` is removable by construction; in `fill` it also feeds SDPA,
and SDPA accepts the raw view bit-identically with the same kernel.

**What is NOT deletable.** The spatial and temporal SDPA output rearranges
(0.4213 + 0.1878 + 0.1739 = **0.7830 ms/frame**) feed `nn.Linear`. Removing them
means permuting the weight's K axis, which **reorders the GEMM reduction** — the
exact class of change `vendor-gemm-reshape-problem-not-substitute-kernel` records
as not bit-exact and `autoregressive-rollout-compounds-fusion-drift` records as
fatal on this rollout. I did not measure it, because it cannot be accepted.

---

## 4. D4 — the `fill` body, named and sized

`evidence/fill-body.json` · **9.5259 ms/frame = 34.97% of device, 33.79% of tip.**

### Work-bound or fixed-term? — **WORK-BOUND, and it is a different regime**

> The in-graph fixed launch term (1.947 µs) accounts for **1.0747 of 9.5259
> ms/frame = 11.3%** of the body. The **cheapest** launch in `fill` costs 10.27 µs
> against that 1.947 µs term, and **every** row ≥0.1 ms/frame is ≥2.06× its own
> DRAM-traffic memcpy floor. In `incr`, `rope`/`residual`/`modulate` sit at
> **0.95–1.04×** floor and are *entirely* fixed-term.

`fill` runs 17.26 µs/kernel vs `incr`'s 3.77 not because its launches are more
expensive but because they move 30–150× more bytes. **Kernel-count reduction —
the lever that drove this campaign from 612 to 28 ms/frame — is worth almost
nothing here.** That is the single most important structural fact in this report.

### Every `fill` kernel ≥0.1 ms/frame

`DRAM` = ncu bytes; `logical` = the tensors the kernel actually reads/writes;
`×L2` = against a memcpy of the logical traffic **resident**, the stricter floor.

| site | kernel | lch/frm | µs/lch | DRAM MiB | logical MiB | ×DRAM | ×L2 | ms/frame | % tip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oasis_glue.py:358` | `residual_kernel` | 64 | 19.13 | 18.07 | 45.00 | 3.28 | **3.17** | 1.2243 | 4.34% |
| `oasis_context.py:583` | `sdpa_sm80` temporal | 16 | 71.29 | 27.03 | — | **9.79** | — | 1.1406 | 4.05% |
| `oasis_glue.py:445` | `modulate_scale_kernel` | 65 | 16.59 | 18.13 | 27.00 | 2.84 | **3.68** | 1.0785 | 3.83% |
| `oasis_glue.py:1144` | `vectorized_layer_norm` | 64 | 13.07 | 18.02 | 36.00 | 2.24 | 2.51 | 0.8367 | 2.97% |
| `oasis_pointwise.py:545` | `rope_kernel` | 64 | 12.51 | 9.61 | 18.00 | 2.83 | 3.42 | 0.8009 | 2.84% |
| `mlp.py:43` | `nvjet_128x256…bias_TNT` **fc2** | 32 | 23.30 | 44.06 | — | 2.31 | — | 0.7457 | 2.65% |
| `mlp.py:43` | `nvjet_128x256…bias_TNT` **fc1** | 32 | 23.14 | 17.14 | — | 4.08 | — | 0.7405 | 2.63% |
| `mlp.py:43` | `Gelu` | 32 | 18.15 | 36.43 | 72.00 | 2.06 | 2.03 | 0.5809 | 2.06% |
| `oasis_context.py:583` | `direct_copy` K/V fill | 32 | 10.27 | 8.74 | — | 2.40 | — | 0.3285 | 1.17% |
| `attention.py:76` | `sdpa_sm100` spatial | 16 | 19.91 | 27.12 | — | 2.73 | — | 0.3185 | 1.13% |
| `attention.py:76` | `nvjet_128x256…TNT` **spatial.to_qkv** | 16 | 19.31 | 15.02 | — | 3.64 | — | 0.3089 | 1.10% |
| `oasis_context.py:583` | `nvjet_128x256…TNT` **temporal.to_qkv** | 16 | 19.18 | 15.02 | — | 3.61 | — | 0.3069 | 1.09% |
| `oasis_context.py:601` | `direct_copy` `v.contiguous()` | 16 | 11.86 | 9.02 | — | 2.74 | — | 0.1898 | 0.67% |
| `attention.py:76` | `direct_copy` spatial out | 16 | 11.74 | 9.02 | — | 2.72 | — | 0.1878 | 0.67% |
| `oasis_context.py:583` | `nvjet_128x256…bias_TNT` **temporal.to_out** | 16 | 10.96 | 11.03 | — | 2.36 | — | 0.1753 | 0.62% |
| `attention.py:76` | `nvjet_128x256…bias_TNT` **spatial.to_out** | 16 | 10.91 | 11.03 | — | 2.35 | — | 0.1745 | 0.62% |
| `oasis_context.py:583` | `direct_copy` temporal out | 16 | 10.87 | 9.02 | — | 2.52 | — | 0.1739 | 0.62% |

### GEMM name→role map, **re-derived by execution**

Not by tile shape — `kernel-attribution-correction.md` was wrong once that way
and cost a task dispatched against an 8.8% ceiling whose true value was 4.05%.
Each launch was located by its enclosing python frame chain in an eager replay
(`launch-attribution.json`), and the M/K/N read off the recorded operand dims.

| kernel | body | role | M×K×N | lch/frm | µs/lch | ms/frame | ×DRAM floor |
|---|---|---|---|---:|---:|---:|---:|
| `nvjet_128x256_64x6_2x1_2cta_v_bz_bias_TNT` | fill | `mlp.fc2` | 4608×4096×1024 | 32 | 23.30 | 0.7457 | 2.65 |
| " | fill | `mlp.fc1` | 4608×1024×4096 | 32 | 23.14 | 0.7405 | 5.01 |
| " | fill | `temporal.to_out` | 4608×1024×1024 | 16 | 10.96 | 0.1753 | 2.99 |
| " | fill | `spatial.to_out` | 4608×1024×1024 | 16 | 10.91 | 0.1745 | 2.98 |
| `nvjet_128x256_64x6_2x1_2cta_v_bz_TNT` | fill | `spatial.to_qkv` | 4608×1024×3072 | 16 | 19.31 | 0.3089 | 4.50 |
| " | fill | `temporal.to_qkv` | 4608×1024×3072 | 16 | 19.18 | 0.3069 | 4.47 |
| `nvjet_192x32_64x8_2x1_2cta_v_bz_bias_TNT` | fill | batched adaLN | 32×1024×198656 | 1 | 77.86 | 0.0779 | **1.22** |
| `nvjet_24x64_64x16_4x1_v_bz_bias_TNN` | incr | `mlp.fc2` | 144×4096×1024 | 288 | 8.26 | 2.3794 | 2.45 |
| `nvjet_64x80_64x16_2x2_2cta_h_bz_bias_TNT` | incr | `mlp.fc1` | 144×1024×4096 | 288 | 5.31 | 1.5303 | 1.64 |
| `nvjet_64x48_64x16_2x1_2cta_v_bz_TNT` | incr | `spatial.to_qkv` | 144×1024×3072 | 144 | 4.92 | 0.7080 | 1.68 |
| " | incr | `temporal.to_qkv` | 144×1024×3072 | 144 | 4.86 | 0.6991 | 1.66 |
| `nvjet_64x16_64x16_2x1_2cta_v_bz_bias_TNT` | incr | `spatial.to_out` | 144×1024×1024 | 144 | 4.44 | 0.6394 | 1.93 |
| " | incr | `temporal.to_out` | 144×1024×1024 | 144 | 4.28 | 0.6167 | 1.86 |

**The manager's ledger labels `nvjet_…24x64…TNN` as `mlp.fc2` — that is
correct**, confirmed here by execution rather than inference. Two corrections
worth carrying: a single kernel *name* serves **two different roles** in `incr`
(`64x48…TNT` is both `spatial.to_qkv` and `temporal.to_qkv`), so a name-level
ceiling silently merges two sites; and the batched adaLN GEMM is at **1.22×** its
floor — the most efficient GEMM in the model, which is the merged win holding.

### Is the `fill` pointwise gap reachable? — the decisive measurement

`evidence/fill-pointwise-sweep.json` · `evidence/pointwise-sweep2.json`

`campaigns/oasis-b200/PLAN.md` closed `native-elementwise-256bit-vectorization`
as an **ANTI** on exactly one body: *"Nothing in the T=1 body is bandwidth-bound
… the cause is grid underfill: 147,456 elements = 144 CTAs on a 148-SM part,
barely one wave."* In `fill` the grid is **18,432 CTAs — 125 waves**. The
precondition does not hold, so I re-measured it rather than inheriting it.

The incumbent `BLK == 32 × num_warps` (one element per thread) is a **numerics**
constraint, not a tuning choice: `oasis_pointwise._FUSED_EXACTNESS` records that
≥2 contiguous fp32 elements per thread makes Triton emit `mul.rn.f32x2` /
`add.rn.f32x2`, which its bundled **ptxas 12.8 contracts into FFMA even under
`--fmad=false`**. So I swept `(BLK, num_warps)` at the `fill` shape with **both
of the campaign's own gates applied** — the PTX scan for packed/fused float ops
**and** `torch.equal` against the upstream reference:

| kernel | best **exact** config | µs/launch | vs incumbent | verdict |
|---|---|---:|---:|---|
| `residual_kernel` | BLK=1024, warps=8 (4 elem/thread) | 5.947 | **2.207×** | PTX clean **and** `torch.equal` on both outputs |
| `modulate_scale_kernel` | BLK=256, warps=8 (**incumbent**) | 12.474 | 1.000× | every faster config **fails both gates** |
| `rope_kernel` | RPB=4, warps=4 (**incumbent**) | 10.901 | 1.000× | already optimal in a 20-point sweep |

**Why `residual` survives and `modulate` does not** — the mechanism is in the
expression tree, not the shape:

```
residual   gy = (g*y).to(fp16).to(fp32);  out = (x + gy).to(fp16)
           a MANDATORY fp16 rounding sits between the mul and the add, so ptxas
           has no mul/add pair to contract.
modulate   out = (x*ops + sh).to(fp16)
           a bare fp32 mul immediately followed by an fp32 add — exactly the pair
           ptxas 12.8 contracts.
```

So the one-element-per-thread rule is **not uniform**; it binds only kernels whose
fp32 arithmetic contains an unrounded mul→add pair. That is a new, falsifiable
statement about this codebase, and it is the reason a 2.2× bit-exact speedup was
sitting unexamined.

**And a global config exists.** BLK=1024/warps=8 *regresses* `incr`
(1.833 vs 1.701 µs). **BLK=512/warps=4 improves both** — `fill` 13.124→6.189 µs
(2.120×), `incr` 1.701→1.572 µs (1.082×) — so no shape-conditional dispatch is
needed. Projected onto the census: **0.6469 + 0.0873 = 0.7339 ms/frame (2.60%)**.

---

## 5. D5 — temporal K/V physical-layout probe

`evidence/temporal-layout-probe.json` · `evidence/temporal_layout.py`

Operands were **captured from the live model** (wrapping
`F.scaled_dot_product_attention` for one eager forward of each body), so shapes,
strides, dtypes and values are exactly the tip's. Every cell calls the
**incumbent default SDPA**; only the physical layout of K and V varies. Each
layout is asserted `torch.equal` to the incumbent K/V *before* use.

| layout | `incr` µs (vs inc) | `fill` µs (vs inc) | kernel fired | `torch.equal` |
|---|---:|---:|---|---|
| L0 incumbent contiguous | 11.918 (1.000) | 67.562 (1.000) | sm80 knob_2 / knob_6 | — |
| L1 T-major (B,T,H,D) | 11.985 (1.006) | 67.626 (1.001) | **same** | True |
| L2 head-outer (H,B,T,D) | 11.733 (0.984) | 67.593 (1.000) | **same** | True |
| L3 padded T (+1) | 11.726 (0.984) | 67.627 (1.001) | **same** | True |
| L4 padded T (→40) | 11.927 (1.001) | 67.574 (1.000) | **same** | True |
| L5 interleaved K/V, last dim | 11.938 (1.002) | 67.586 (1.000) | **same** | True |
| L6 stacked K/V, one allocation | 11.940 (1.002) | 67.612 (1.001) | **same** | True |
| L7 padded head-dim pitch (+8) | 12.049 (1.011) | 67.661 (1.001) | **same** | True |
| L8 offset base pointer | 11.922 (1.000) | 67.608 (1.001) | **same** | True |
| L9 batch folded into heads | 12.088 (1.014) | 67.590 (1.000) | **same** | True |

> **NONE.** No physical K/V layout is both faster and `torch.equal`. Ten layouts
> × two bodies, **every one `torch.equal` (max|Δ| 0.000e+00), every one firing the
> identical kernel**, spanning 0.984×–1.014×. The best cell is 1.6% and is inside
> this harness's noise; on the incumbent's 1.8724 ms/frame it would be 0.030 ms.

**This closes 3.0130 ms/frame (10.69% of tip) on a measured roofline rather than
on a razor.** Reported per the TASK as a first-class result: the kernel choice is
layout-invariant, so the cost belongs to the kernel, and replacing the kernel is
the **CLOSED** `oasis-sdpa-sm80-legacy-dispatch` direction. I did not reopen it.

---

## 6. Recipe outcomes

**`single-launch-bytes-set-the-bandwidth-roofline` = HELD.** Re-measured in-graph
at the `fill` body's sizes: slope **0.1677 µs/MiB** vs the recipe's 0.167 (0.4%
agreement), cold asymptote **6.41 TB/s** vs 6.42. The `fill` body does **not**
contradict it. One extension it needs: 6.42 TB/s is a *DRAM-resident* bound; the
L2-resident arm reaches **8.69 TB/s**, and ncu shows DRAM traffic is ~50% of
logical traffic for all five `fill` pointwise kernels, so the honest floor for an
L2-resident working set is the stricter logical-traffic-resident memcpy. Using
the DRAM figure alone would have overstated the `fill` pointwise ceiling by
~1.4×.

**`ceiling-estimates-expire-when-the-tip-moves` = HELD, and it fired again.**
`native-elementwise-256bit-vectorization` was dispositioned **ANTI** on evidence
from the `T=1` body only ("grid underfill, 144 CTAs on a 148-SM part"). In the
`fill` body the grid is 18,432 CTAs and the disposition is false: a config change
that passes both of the campaign's exactness gates makes `residual_kernel`
**2.207×** faster there. Number: **0.7339 ms/frame** that the standing
disposition valued at zero. Same failure mode as the two the recipe was written
from — a disposition derived from one regime, still binding after the tip changed
regimes.

**`autoregressive-rollout-compounds-fusion-drift` = HELD.** It is why D5's
acceptance axis is `torch.equal` and not accuracy, and why no non-`torch.equal`
layout is reported as a candidate — the closed SDPA task already proved a *more
accurate* kernel fails the 200-frame gate at rel-L2 4.296e-01. One scope
refinement it earns: the recipe's mechanism is *per-op rounding change*, and the
`direct_copy` bucket carries **no arithmetic at all** (`c10::Half → c10::Half`),
so its deletions are outside the recipe's failure mode and can be accepted on
`torch.equal` alone. The gate re-ran at rel-L2 **0.000e+00**, unchanged.

**`vendor-gemm-reshape-problem-not-substitute-kernel` = NOT_APPLICABLE.** Its
precondition is *"N sibling `nn.Linear` sites consume the SAME input tensor."*
The only such group in this model — the 33 adaLN heads over a shared `silu(c)` —
is **already batched**, and this census measures the result: one launch/frame,
77.86 µs, **1.22× its floor, the most efficient GEMM in the model** (every other
GEMM is 1.64–5.01×). Every remaining GEMM reads a distinct per-block activation,
so there are no siblings left to concatenate. The recipe is not refuted; there is
simply nothing left for it to act on.

---

## 7. § Ranked frontier

`evidence/frontier.json`. **WIN bar at this session's tip = 1.4095 ms/frame (5%).**
"Honest ceiling" subtracts what the floor says is unrecoverable and counts only
routes with a demonstrated bit-identical mechanism.

| rank | item | gross ms/frame | honest ceiling | % of tip | bit-identical route? | vs 1.4095 ms bar |
|---|---|---:|---:|---:|---|---|
| **1** | **NEW — `residual_kernel` launch config** | 2.3759 | **0.7339** | 2.60% | **YES, measured** | below |
| **2** | P1 `direct_copy` | 2.6754 | **0.4099** | 1.45% | **YES, measured** | below |
| **3** | P2 `fill` body | 9.5259 | **0.6469** | 2.29% | YES (⊂ rank 1) | below |
| **4** | P3 temporal K/V layout | 3.0130 | **0.0000** | 0.00% | **no — DEAD** | below |

**Ranks 1 and 3 overlap** — rank 3's ceiling *is* rank 1's `fill` half. The
non-overlapping total of every bit-identical route this census found is
**0.7339 + 0.4099 = 1.1438 ms/frame = 4.06%**, which is **below the 5% bar**.
A single task bundling both would be an **ENABLE, not a WIN**. Saying so is the
point of the census: *a candidate that needs the bar moved is a STOP with a
reason*, and this is the arithmetic that would have been discovered three
dispatches later otherwise.

### 1. `residual_kernel` launch configuration — new, not on the manager's list

- **Gross** 2.3759 ms/frame (8.43% of tip), 640 launches/frame across both bodies.
- **Ceiling 0.7339 ms/frame (2.60%)**: `fill` 1.2243 × (1 − 1/2.120) = 0.6469;
  `incr` 1.1516 × (1 − 1/1.082) = 0.0873.
- **Bit-identical: YES** — BLK=512/warps=4 passes the PTX packed/fused scan
  **and** `torch.equal` on *both* outputs (`o16` and the fp32 companion) at
  **both** body shapes.
- **Cheapest decisive experiment:** change two constants,
  `_FusedResidual.BLK 256→512` and `WARPS 8→4` in `omoe/oasis_glue.py`, then
  `python -m omoe.gate_oasis` + a same-session paired A/B. `_FusedOp.verify`
  already guards it at runtime. **~1 hour.**
- **Caveat, stated plainly:** the 2.120× / 1.082× ratios come from a standalone
  harness whose L2 state differs from the captured body. The projection is a
  projection; the in-situ number must come from the paired A/B.

### 2. P1 `direct_copy`

- **Gross** 2.6754 ms/frame (9.49%), fully attributed to 14 sites, 100% of it
  `c10::Half → c10::Half` layout moves.
- **Ceiling 0.4099 ms/frame (1.45%)** — deleting `v.contiguous()`
  (`oasis_context.py:601`), measured `torch.equal` at both bodies.
- **0.7830 ms/frame is NOT recoverable bit-identically** (SDPA output rearranges
  feeding `nn.Linear`), and **0.8410 + 0.3285 is required data movement** into
  the K/V cache. A speculative extension — having the fused rope kernel write
  straight into the cache slot, the `LS18` combined-KV single-scatter pattern —
  would target the `k` half, ≈0.585 ms/frame. **I did not measure it** and it
  should not be counted until someone does.
- **Cheapest decisive experiment:** drop the `.contiguous()` for `v` only, in
  both branches; gate + paired A/B. **~1 hour.**

### 3. P2 the `fill` body

- **Gross 9.5259 ms/frame (33.79% of tip)** — a third of the tip, now named.
- **Work-bound**, fixed term only 11.3% of the body. **Kernel-count reduction,
  this campaign's main lever, does not apply here.**
- **Ceiling 0.6469 ms/frame** — `residual` only. Everything else is blocked, and
  each obituary has a number: `modulate` (1.0785 ms/frame) — every faster config
  fails both exactness gates, ptxas 12.8 FFMA contraction; `rope` (0.8009) —
  incumbent RPB=4/warps=4 already optimal across 20 configs; `layer_norm`
  (0.8367) and `gelu` (0.5809) — ATen kernels, replaceable but not retunable, and
  a replacement re-enters the drift-risk class.

### 4. P3 temporal K/V layout — **obituary**

> The premise was that **3.0130 ms/frame (10.69% of tip)** moving K+V at
> ~1.45 TB/s against a 6.42 TB/s peak might be a layout artifact. **It is not.**
> Ten physical layouts — dim order, padded strides, separate vs interleaved vs
> single-allocation, head-dim pitch, base-pointer offset, batch-folded — move the
> incumbent by **at most 1.6%**, and **all ten are `torch.equal` in both bodies
> while firing the identical kernel**. The kernel choice is layout-invariant, so
> the cost belongs to the kernel, and the kernel is the closed
> `oasis-sdpa-sm80-legacy-dispatch`. **Killed by: 0.984×–1.014×.**

The one thing left unexplained, reported because the TASK asks for every fact:
`fill`'s `sdpa_sm80` runs at **71.29 µs/launch = 9.79× its DRAM floor**, the
worst ratio in the census, and its FLOP count (≈604 MFLOP ⇒ <1 µs on this part)
rules out compute. That is 1.1406 ms/frame with **no known bit-identical route**.

### Anything else the manager did not list

- **540 launches/frame (54 per denoiser forward) run outside both captured
  bodies.** The 0.9506 ms/frame "host gap" is not purely host. Nobody has profiled
  the rollout's own DDIM arithmetic; it is the only unmeasured region left.
- **`mlp.fc1` in `fill` is at 5.01× its DRAM floor** (0.7405 ms/frame), the worst
  GEMM ratio in the model — but it is on the tuned vendor 2-CTA path with a
  4608-row problem, so `walloss-b200-m32-gemm-portfolio` applies and I did not
  pursue it.
- **A single kernel name serves two roles** in `incr` (`64x48…TNT` =
  `spatial.to_qkv` *and* `temporal.to_qkv`; `64x16…bias_TNT` = both `to_out`s).
  Any future ceiling quoted at name level silently merges two sites.

---

## 8. Verdict

**ENABLE.** All five deliverables landed with a number and a JSON artifact,
including the two that kill a candidate. Per the contract's own rule
(`win_bar`: *"Verdict ENABLE if all five land; STOP if the census shows every
bucket at its floor"*), the census does **not** show every bucket at its floor —
`residual_kernel` is 2.21× off with a measured bit-exact route — so this is
ENABLE rather than STOP. `direction_outcome: TESTED_STOP` records that the
*census direction itself* is terminal and complete; it is not a speedup claim.

This task **changes nothing**: `change_class=measurement`,
`integration_policy=archive_only`, empty diff, `default_on: false`,
`win_bar_met: false`. The durable substrate is the evidence base and the reusable
tooling under `runs/oasis-tip-roofline-census/evidence/` — a no-truncation
census, an order-verified ncu↔profiler join, a per-launch source attributor, an
in-graph bandwidth ladder, and an exactness-gated Triton config sweeper — none of
which existed before and all of which the next dispatch needs.

**No variants were implemented, so there are no `VERDICT` docstrings to keep.**
Every script under `evidence/` carries a module docstring stating what it
measures and why that method rather than another.

TASK-DONE oasis-tip-roofline-census

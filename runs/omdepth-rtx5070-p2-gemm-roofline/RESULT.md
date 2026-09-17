---
slug: omdepth-rtx5070-p2-gemm-roofline
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: median_latency_ms_per_pair@1280
metric_before: 271.2
metric_after: 271.2
metric_direction: lower
sla_target:
metric_level: L1
cell: omdepth-rtx5070-latency
gate_module: omoe.gate_omdepth
precision: fp16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: omdepth-sm120-gemm-kernels
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: The dominant fp16 ViT-L GEMMs (cutlass_80_tensorop_f16_s16816gemm) run at 82-102% of the MEASURED attainable fp16 tensor-core peak (33.5 TFLOP/s sustained), which is set by a 75W power cap (SM throttled 3090->~1.87GHz), so no tile/algo change is gate-safe; the whole-ceiling (unattainable) recovery is <3% e2e, below the 5% bar.
direction_evidence: RESULT.md,runs/omdepth-rtx5070-p2-gemm-roofline/evidence/gemm_attn_roofline.json,runs/omdepth-rtx5070-p2-gemm-roofline/evidence/roofline_probe.json,runs/omdepth-rtx5070-p2-gemm-roofline/evidence/torch_profile.json,runs/omdepth-rtx5070-p2-gemm-roofline/evidence/clocks_dense_forward.json
direction_reopen_trigger: raise the RTX-5070-Laptop power cap above 75W (default 50/max 115) OR ship low-bit ViT-L weight quant (omdepth-vitl-weight-quant) that cuts Joules/FLOP under the power envelope; then re-run runs/omdepth-rtx5070-p2-gemm-roofline/gemm_attn_roofline.py and re-check MFU headroom.
summary: fp16 tip is at its power-limited compute floor — ViT-L GEMM 82-102% MFU and flash-attention is the best sm_120 backend; no gate-safe GEMM/attention headroom remains.
---

# OMDepth P2 — GEMM + ViT-L-attention roofline (compute-floor decision)

**Measurement / archive_only.** No source edits, no default-path change (source tree ==
dispatch base `b7d0d324`). All probe scripts + evidence are untracked under
`runs/omdepth-rtx5070-p2-gemm-roofline/`. This converts "max-autotune buys only noise"
into a **hardware mechanism**: the fp16 tip is at its **power-limited compute floor**.

## Method (WSL2 ncu-counter fallback — STATED per TASK deliverable #1)

`ncu` HW counters are **restricted on this box** (`ERR_NVGPUCTRPERM`, WSL2). Per the TASK's
declared fallback, the roofline is **analytic + empirical**: per-kernel/per-shape times from
CUDA events + `torch.profiler` + `nsys`, FLOPs from the exact `(M,N,K)` the default path runs,
and the **attainable** fp16 peak / HBM bandwidth **measured on this exact part** (recipe
discipline `single-launch-bytes-set-the-bandwidth-roofline` / `vendor-gemm-reshape...`:
compare to a measured ceiling, never the datasheet). `nsys` (a tracer, no counters) supplied
the timeline. Probes: `roofline_probe.py`, `dump_shapes.py`, `gemm_attn_roofline.py`,
`torch_profile.py`, `forward_only.py` (+ nsys sqlite reducer).

## The hardware ceiling (measured, this part)

RTX 5070 Laptop GPU, `sm_120`, 36 SMs, 7.96 GiB, driver 595.95, torch 2.13.0+cu130, cuda 13.0.

- **Power cap = 75 W** (default 50 W, max 115 W). Under sustained fp16 tensor-core load the
  driver reports **`SW Power Capping` actively throttling**; SM clock drops **3090 MHz →
  1.25–1.92 GHz**. During the *real dense forward* SM clock median **1867 MHz** at **~60–70 W**
  (`clocks_dense_forward.json`) — the workload runs in this throttled state, not at boost.
- **Attainable fp16 tensor-core peak = 33.5 TFLOP/s sustained** (43.6 cold-burst). Tensor cores
  ARE engaged: fp16 : tf32 : fp32 = **43.6 : 21.0 : 10.6 ≈ 2 : 1 : 0.5×** (the exact
  tensor-core ladder). The low absolute number is the 75 W envelope, not a bad kernel path.
- **Attainable HBM ≈ 300–320 GB/s** for out-of-L2 transfers (L2 spike 1036 GB/s at 8 MiB).
- **Ridge point** = 33.5e12 / 310e9 ≈ **108 FLOP/byte**. All ViT-L GEMMs have AI **448–667**
  ≫ 108 → **firmly compute-bound** (not bandwidth-bound; the memory roofline is not the limiter).

## Evidence — top kernels / wall share (`torch_profile.json`, `nsys_omdepth`)

Real default-path forward @720×1280 fp16: **wall 283.9 ms, device-busy 261.9 ms, GPU-busy ~92.2%.**
Dominant device kernels (nsys `cuda_gpu_kern_sum`, confirms the headroom citation exactly):

| kernel | share | role |
|---|---:|---|
| `cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_tn_align8` | 12.7% | **ViT-L GEMM** |
| `pytorch_flash::flash_fwd_kernel<64,128,128,4>` | 8.5% | **ViT-L attention** |
| `cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x128_32x3` | 4.7% | ViT-L GEMM |
| `sm80_xmma_fprop_implicit_gemm_f16…` + `*_convolve_*` | ~15% | stereo conv (implicit-GEMM) |
| gelu / layernorm / add / upsample (elementwise) | ~17% | pointwise |

The `_80` in `cutlass_80_…` is CUTLASS's **tile/arch tag**; `s16816` is the fp16 **m16n8k16
tensor-core MMA**. It is *not* a degraded `sm_120→sm_80` compute fallback — see the MFU below.

## Deliverable #1 — GEMM roofline (`gemm_attn_roofline.py` → `gemm_attn_roofline.json`)

Dominant fp16 GEMMs are the **mono DINOv2 ViT-L** (M=3601 = CLS + 60×60 patches, 24 blocks) =
**2175 GF/fwd = 74% of all 2947 GF Linear FLOPs** (matches "mono ViT-L 53.8%"). Each shape
microbenched at its exact `(M,K,N)` in a **sustained loop** (matching the power-throttled
forward), as a fraction of the measured 33.5 TFLOP/s attainable peak:

| ViT-L GEMM | (M, K→N) | sustained TFLOP/s | **MFU** | AI | ms/fwd (×24) |
|---|---|---:|---:|---:|---:|
| qkv  | 3601, 1024→3072 | 34.4 | **102.5%** | 633 | 15.8 |
| proj | 3601, 1024→1024 | 31.0 | **92.6%**  | 448 | 5.8 |
| fc2 (mlp down) | 3601, 4096→1024 | 30.6 | **91.1%** | 667 | 23.7 |
| fc1 (mlp up)   | 3601, 1024→4096 | 27.6 | **82.3%** | 667 | 26.3 |
| *(tiny-K)* align_1 | 57600, 128→512 | 23.8 | 70.9% | 102 | 3.2 |

**FLOPs-weighted ViT-L MFU ≈ 91%.** qkv exceeds the square-GEMM reference (>100%), i.e. the
cutlass_80 kernel is at least as efficient as the best square GEMM for this shape. Only the
tiny-K stereo/align linears (AI≈102, small FLOP share) sit at 71–79%, which is their
small-shape efficiency limit. **Whole-ceiling (unattainable) recovery** — making every ViT-L
GEMM hit 100% MFU — is **≈7 ms = 2.6% of 271 ms**, and the realistic recovery is ~0.

**Verdict (GEMM): compute-bound NEAR PEAK — no gate-safe headroom.** The mechanism is a **75 W
power cap**: every kernel, incumbent or hypothetical-optimal, runs at the same throttled
~1.87 GHz, so a different tile family or cuBLASLt algo cannot recover wall time (the binding
constraint is Joules, not tile scheduling). Consistent with `cublaslt-jit-algos-unreachable-by-
explicit-enumeration` (ANTI: explicit enum loses to the heuristic torch.mm already uses) and
`ceiling-estimates-expire-when-the-tip-moves` (this ceiling is reproducible — re-run the probe
if the tip/power cap moves).

## Deliverable #2 — ViT-L flash-attention efficiency (`gemm_attn_roofline.json`)

ViT-L SDPA shape `[B=1, H=16, S=3601, D=64]` ×24. Same-shape backend A/B (CUDA-event GPU-time,
per `attn-backend-gputime-under-graph`):

| backend | ms/call | rel. to best |
|---|---:|---:|
| **flash** (`flash_fwd_kernel`) | **1.482** | **1.00×** |
| cuDNN | 1.534 | 1.03× |
| mem-efficient | 2.770 | 1.87× |
| math | 26.826 | 18.1× |

**Verdict (attention): flash is the BEST available backend on sm_120** (cuDNN ties within 3.4%
noise; FA3 not present in this pinned env). `flash/best = 1.000`. **No measurably faster path.**
This resolves the `omdepth-vit-attention-backend` park trigger ("is there a faster path than
flash at this shape?") → **NO reopen**.

## Deliverable #3 — no scheduling headroom (`timeline.json`, `nsys_omdepth`)

Over the 3-forward NVTX region (875.7 ms): **1 CUDA stream** (id 7), **GPU-busy 92.8%**, idle
7.2%. The idle is distributed launch-latency (261 gaps >10 µs + three ~1 ms per-forward
boundaries), **not stream-overlap** — with a single stream there is nothing to overlap. Any
launch-gap lever is the **already-closed cudagraph direction** (P1: "cudagraph capture is
flat"), not the GEMM/attention ceiling. So the near-peak claim is **not hiding overlap headroom**.

## Deliverable #4 — compute-floor decision (prose)

- **GEMM (`omdepth-sm120-gemm-kernels`): at the compute floor. NEAR-PEAK (ViT-L 91% MFU
  FLOPs-weighted, dominant kernels 82–102%).** Ceiling = 33.5 TFLOP/s = the 75 W power
  envelope, not kernel efficiency. → **TESTED_STOP / CEILING_BELOW_BAR** (abandon the GEMM
  tile/algo optimization direction).
- **ViT-L attention (`omdepth-vit-attention-backend`): near-optimal.** flash is the best sm_120
  backend; no faster path measured. → **park confirmed, no reopen.**
- **Both near their ceilings ⇒ the fp16 tip is at its compute floor.** Because the binding
  constraint is a **power envelope**, the only lever that could move it is one that reduces
  **energy/data per inference**: out-of-scope **low-bit ViT-L weight quant**
  (`omdepth-vitl-weight-quant`, deferred) — which cuts bytes/FLOP the power cap has to pay for,
  not tile efficiency. A tile/algo/attention-backend swap cannot.

## Acceptance (all green, same session)

- **GATE PASS** (`omoe.gate_omdepth`): oracle self-consistency Δ=0.000e+00; candidate vs oracle
  **EPE=0.0138, D1=0.03%** (bars EPE≤0.05, D1≤1.0); shape/finite OK.
- **CONTROL PASS** (`--negative-control`): broken `break_stereo` convicted (EPE=49.2, D1=100%).
- **GUARDRAIL PASS** (`check_disp_regression`): mean **EPE=0.7729, D1=0.59%** (bars 0.95 / 1.5).
- **Benchmark** (contract command, 3 repeats): median **271.20 / 271.58 / 271.00 ms/pair**
  @1280 fp16 (spread 0.2% ≪ 5% budget), peak 1286 MiB. This is the measured reference tip; no
  optimization was attempted (before == after, measurement task).
- **`omoe.smoke` PASS** before and after (no source edits).

## Variants (VERDICT docstrings)

- `roofline_probe.py` — **VERDICT: KEEP.** Attainable fp16 peak (33.5 sust / 43.6 burst) + HBM
  ladder; establishes the datasheet is unreachable and the ceiling is a 75 W power cap.
- `dump_shapes.py` — **VERDICT: KEEP.** Exact default-path Linear + SDPA shapes; ViT-L is 74%
  of GEMM FLOPs; attention is `[1,16,3601,64]×24`.
- `gemm_attn_roofline.py` — **VERDICT: KEEP.** Per-shape MFU (82–102%) + attention backend A/B
  (flash best). The load-bearing measurement for the compute-floor decision.
- `torch_profile.py` / `forward_only.py` — **VERDICT: KEEP.** Kernel-name confirmation
  (`cutlass_80_s16816gemm`, `flash_fwd_kernel`) + single-stream 92.8%-busy timeline.

## Newly observed (not self-dispatched — for the manager)

The ceiling is a **power cap**, so the productive direction is energy-per-inference, i.e.
`omdepth-vitl-weight-quant` (INT8/FP8/INT4 ViT-L weights) — deferred/out-of-scope here. On an
8 GB WSL2 box the fp16 tip is compute-floored; GEMM tile/algo and attention-backend directions
are exhausted.

TASK-DONE omdepth-rtx5070-p2-gemm-roofline

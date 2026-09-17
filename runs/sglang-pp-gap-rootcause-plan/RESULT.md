---
slug: sglang-pp-gap-rootcause-plan
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 7822.1
metric_after: 8426.8
metric_direction: higher
sla_target: 16134
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr: declared prefill-fp8-mask board (ANE_QWEN35_PREFILL_GEMM=fp8, ANE_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS=0-14,16-23, ANE_FP8_GEMM=rowwise); bf16 is the default + gate reference
summary: PP@4k residual vs SGL fp8 is 1.91x (omoe fp8-mask 8427 vs SGL 16134); ~40% still-bf16 projections + ~13% missing fused act-quant + ~10% rowwise MFU gap, because deep_gemm and sgl_kernel are absent from ane; declared fp8 env footgun craters PP to 416 t/s on 8GB.
---

# RESULT — sglang-pp-gap-rootcause-plan (cell 7, C4)

**Date:** 2026-07-25 · **Tip:** `dfa9c6e` · **Box:** RTX 5070 Laptop 8GB WSL2 sm_120,
`CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`) · **Verdict:** **ENABLE (design)** — this
TASK does not ship a speed win; it names the residual and files the next
optimization sequence. GPU under `flock /tmp/ane-rtx5070-gpu.lock`; omoe in conda
`ane`, SGLang 0.5.15 in `ane-anchors`; unload between stacks.

**Strategic-merge rationale (one sentence):** it lands the dual scoreboard, a
named-kernel residual attribution, a corrected declared-board recipe (the 416
prompt_tps footgun), and 3 dispatchable ≥5% TASK drafts (C5/C6/C7) — durable
campaign substrate with no default-path change.

## Decision protocol trail

1. **MEMORY** — recipes `prefill-fp8-role-layer-mask-razor-recovery` (C3),
   `prefill-pp-gap-is-fp8-gemm-bitwidth-not-topology` (C1); EXPERIENCE/PLAN say
   the gap is fp8-GEMM-bitwidth, SGL runs prefill eager and still wins ~1.9x.
2. **EVIDENCE** — skill `omoe-profiling`: kineto the graph-prefill path (bucket by
   kernel), nsys the SGL eager-prefill path. Named top kernels below.
3. **HYPOTHESIS** — the residual is dominated by (i) still-bf16 projection GEMMs
   after gate_up-only fp8 and (iii) a missing fused act-quant, both because tip
   fp8 kernels are absent from `ane`. **Falsifiable:** if true, omoe's rowwise
   fp8 helps only the square gate_up GEMM and SGL runs *all* projections in one
   fp8 GEMM class. Confirmed (below).
4. **TRY** — measured 3 boards + 2 kineto + 1 nsys; smoke PASS before/after.
5. **JUDGE** — ENABLE (design): attribution + PLAN + C5/C6/C7 drafts. No legal
   ≥5% *default* win exists on this box without an env change, but ≥3 legal ≥5%
   *dispatchable* paths do (C5/C6/C7).

## A. Same-day residual scoreboard (median-of-3, unload between)

| stack | env | PP@4k prompt_tps (3 runs → median) | gen guard | prefill wall |
|---|---|---|---:|---:|
| omoe graph | tip bf16 | 7834.6 / **7822.1** / 7626.8 | 78.7 | 486 ms |
| omoe graph | fp8-mask **rowwise** | 8350.5 / **8426.8** / 8478.0 (**1.077× bf16**) | 76.7 | 486 ms |
| omoe graph | fp8-mask **declared env (deepgemm default)** | 414.7 / **416.1** / 416.7 (**0.05×** — VRAM thrash) | 71.4 | 9.8 s |
| SGLang fp8 | `--quantization fp8` mem=0.5 | 15819 / **16134** / 16391 | 68.1* | 254 ms |

*SGL gen is a short out=16 guardrail sample, not comparable to omoe's out=64.

- **Residual (best omoe fp8 board):** 8426.8 / 16134 = **0.522× → SGL 1.914×**.
  bf16: 7822 / 16134 = 0.485× (SGL 2.06×). Consistent with C1 (1.93×) and the C3
  recipe (1.82×).
- **Footgun (new):** the declared env exactly as written in the C3 recipe leaves
  `ANE_FP8_GEMM` at its **default `deepgemm`**; `deep_gemm` is ModuleNotFound in
  `ane`, but the `dg_requested()` path still runs the **+4 GB block-scaled
  weight-prep** in `Qwen35.__init__`, OOM-thrashing the 8 GB card → **416
  prompt_tps** (20× collapse). Pinning `ANE_FP8_GEMM=rowwise` restores 8427.
  → filed as **C5** and corrected in the recipe.
- SGLang confirms prefill **CUDA graph disabled** (eager) yet wins 1.9× ⇒ not a
  topology/launch gap.

## B. Residual attribution (why ~1.91×)

### B.1 Named kernel table @4k (kineto omoe · nsys SGL)

**omoe bf16 prefill** (kineto self-CUDA total 493.7 ms):

| bucket | ms | % | dtype |
|---|---:|---:|---|
| **gemm.cutlass** (one `cutlass_80_tensorop_bf16_s16816gemm`) | 310.9 | **63.0%** | bf16 |
| other elementwise/copy/reduce | 103.2 | 20.9% | bf16 |
| attn (flash_fwd 14.7 + FullyFusedDeltaRule sm120 13.4) | 31.1 | 6.3% | bf16 |
| gdn.conv1d (conv_depthwise2d) | 27.0 | 5.5% | bf16 |
| swiglu (silu) | 17.4 | 3.5% | bf16 |

**omoe fp8-mask prefill** (kineto total 449.3 ms):

| bucket | ms | % | dtype |
|---|---:|---:|---|
| gemm.cutlass bf16 `s16816` (still-bf16 q/o/down/GDN + 1 masked gate_up) | 174.3 | 38.8% | bf16 |
| **gemm.cutlass fp8** (`enable_3x_kernel_for_sm10_or_later`, gate_up ×23) | 63.8 | 14.2% | **fp8** |
| act-quant + elementwise (torch fallback, no sgl_kernel) | 82.4 | 18.3% | mixed |
| other elementwise/copy | 45.7 | 10.2% | bf16 |
| attn | 29.5 | 6.6% | bf16 |
| gdn.conv1d | 29.1 | 6.5% | bf16 |
| swiglu | 19.0 | 4.2% | bf16 |

**SGLang fp8 prefill** (nsys `cuda_gpu_kern_sum`, prefill-dominated):

| kernel | GPU-busy % | class / dtype |
|---|---:|---|
| `cutlass::device_kernel<GemmUniversal ... sm10>` | **57.7%** | **fp8** GEMM, ALL projections |
| `per_token_quant_fp8_kernel<bf16,e4m3>` | 4.7% | **fused** act-quant |
| `flashinfer::BatchPrefillWithPagedKVCache` | 4.6% | full-attn prefill |
| `act_and_mul_kernel` | 4.4% | fused swiglu |
| `per_token_group_quant_8bit_kernel` | 3.3% | block/group quant |
| `FusedAddRMSNormKernel` | 3.3% | fused norm |
| `fused_qkvzba_split` / `causal_conv1d_fwd` / `chunk_gated_delta_rule_*` | ~14% | GDN (triton) |

**Read:** SGL runs **every** projection in one fp8 CUTLASS GemmUniversal (57.7%)
with a **fused** per-token fp8 quant (4.7%). omoe (best fp8 board) fp8s **only**
gate_up (14.2%), leaves 38.8% bf16, and pays an unfused **+30 ms** torch act-quant
tax (51.7 → 82.4 ms). gate_up itself: bf16 136.5 ms → fp8 63.8 ms = **2.14×** on
that GEMM. Non-GEMM (attn/GDN/norm/swiglu) is comparable in kind across stacks.

### B.2 Fraction of the 232 ms residual (486 → 254 ms)

| # | class | share of residual | basis |
|---|---|---:|---|
| (i) | **still-bf16 projection GEMMs** (q/o/down/GDN + 1 gate_up layer) | **~40% (~93 ms)** | 174 ms bf16 GEMM; at SGL fp8 MFU (2.14×) → ~81 ms ⇒ ~93 ms recoverable |
| (ii) | **rowwise `_scaled_mm` MFU gap** vs SGL W8A8/block-scaled | ~10% (~23 ms) | omoe fp8 gate_up 63.8 ms vs SGL's tighter fp8 class |
| (iii-a) | **missing fused act-quant** (`sgl_kernel` absent → torch fallback) | ~13% (~30 ms) | kineto act-quant 51.7 → 82.4 ms; SGL fused kernel is 4.7% |
| (iii-b) | non-GEMM / graph glue (omoe `other.elementwise` 45.7 ms) | ~10% (~23 ms) | copy/reduce/cat overhead above SGL's fused kernels |
| — | attn/GDN kernel-efficiency diff + measurement noise | ~27% | residual |

**Crux:** widening the *current* rowwise fp8 to q/o/down/GDN is a **STOP** — C3
microbench @M=4096 shows rowwise `_scaled_mm` is **0.72–0.88× bf16 (slower)** on
those skinny shapes (only 1.54× on the square gate_up). Recovering (i) requires a
*faster* sm_120-legal fp8 GEMM (→ C7), not more masking.

### B.3 Blocked-unlock inventory (exact error + one reopen each)

| unlock | exact error (this box) | reopen condition |
|---|---|---|
| DeepGEMM fp8 GEMM | `ModuleNotFoundError: No module named 'deep_gemm'` in `ane` (historically "Unsupported architecture" sm_120); its +4 GB block-scaled weight-prep OOMs 8 GB even when requested | an sm_120 DeepGEMM build, or a vendored block-scaled kernel under `vendor/`, or a >8 GB box |
| sgl-kernel fused act-quant | `ModuleNotFoundError: No module named 'sgl_kernel'` in `ane` | install in `ane` (env escalation) **or** vendor a Triton per-token quant (→ **C6**, no NVRTC needed) |
| libnvrtc.so.12 (sgl-kernel NVRTC JIT) | `libnvrtc.so.12: cannot open shared object file` (only unversioned `libnvrtc.so` present) | provide the versioned lib (env escalation) |
| FA4 D=256 prefill attn | prior ANTI: FA4 "1.5×" is eager launch mirage; ties cuDNN under graph; attn <7% share | attn ≥5% wall under graph with a measured GPU-time win |

## C. Optimization PLAN (filed)

`campaigns/qwen35-2b-rtx5070-beat-sglang/PLAN.md` ranked GO list updated (post-C4
authority). Ranked cheapest-evidence-first:

| Rank | Lever | Expected PP@4k Δ | Risk | Next TASK slug |
|---:|---|---|---|---|
| 1 | Kill DeepGEMM-default footgun (force rowwise / skip +4 GB prep when `deep_gemm` absent) | 416→8427 = **restore +7.7% vs bf16** | low (gate-safe) | `prefill-fp8-board-pin-rowwise-guard` (C5) |
| 2 | Triton fused per-token fp8 act-quant (no sgl-kernel) | **~6% PP** on fp8 board | low-med | `prefill-fp8-triton-fused-act-quant` (C6) |
| 3 | Vendor sm_120-legal fast fp8 GEMM → widen roles | **+8–40%** toward SGL | high | `prefill-fp8-gemm-vendor-sm120` (C7) |
| 4 | sgl-kernel/NVRTC unlock (exists) | ~6% (dup of #2) | blocked env | `prefill-sgl-kernel-nvrtc` (C2) |
| — | widen **rowwise** fp8 to q/o/down/GDN | **NEGATIVE** | STOP | — |

**≥3 dispatchable v1 TASK drafts written** (each win_bar ≥5% PP or SLA toward SGL
×0.95): `prefill-fp8-board-pin-rowwise-guard.md` (C5),
`prefill-fp8-triton-fused-act-quant.md` (C6), `prefill-fp8-gemm-vendor-sm120.md`
(C7), under `campaigns/qwen35-2b-rtx5070-beat-sglang/tasks/`.

## Correctness / guardrails

| check | result |
|---|---|
| `omoe.smoke` (pre + post edits) | **PASS** |
| `omoe.gate_qwen35 128` (default bf16 = acceptance authority) | **GATE PASS** — top-1 127/128 = 99.2%, "Paris" PASS |
| `omoe.gate_qwen35 128 --negative-control` | **CONTROL PASS** — convicts 111/128 = 86.7% |
| default path / oracle / gate | untouched (measurement + docs + TASK drafts only) |

## Forbidden-list compliance

No Board-B WIN claimed; no silent tip default-on (fp8 stays opt-in, footgun filed
as a fix not enabled); no STOP lever reopened without new error-flip evidence
(role-widen reopens only *behind* a faster fp8 GEMM, C7); single GPU0 lease under
flock; no oracle/gate edits.

## Artifacts (`runs/qwen35-2b-rtx5070-sglang-pp-gap-rootcause-plan/`)

`A1_omoe_bf16_4k.log`, `A1b_omoe_bf16_4k.log`, `A2_omoe_fp8mask_4k.log` (footgun),
`A2b/A2c_omoe_fp8mask_rowwise_4k.log`, `A3_sgl_fp8_try{1,2,3}.log`,
`kineto_omoe_bf16.log`, `kineto_omoe_fp8mask.log`, `profile_prefill_kineto.py`,
`nsys_sgl_fp8.nsys-rep`, `blocked_unlocks.txt`, `gate128.log`, `gate_control.log`.

## Cost

~35 min GPU (3 boards ×3 + 2 kineto + 1 nsys + gate + control), within the ≤4 h
measurement budget; 1 microbench campaign (kineto), no engine speedups.

TASK-DONE sglang-pp-gap-rootcause-plan

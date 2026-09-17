# RESULT — qwen3-4b-b200-add-norm-vendor-deepen

**VERDICT: STOP** (bandwidth-saturated + PDL has no overlap partner). Tip path
left unchanged; the vendored deepen is kept opt-in (`ANE_BP_SGL_ADD_NORM_DEEP`,
default OFF) with a byte-identical, gate-clean kernel for reproducibility.

## Target
Deepen the SGLang JIT `fused_add_rmsnorm` (bf16 batched-prefill residual norms,
`ANE_BP_SGL_ADD_NORM`, default-on) via a same-library header vendorize — NOT a
new norm, NOT an add→GEMM prologue (both prior STOPs). Model Qwen3-4B tip, B200,
primary bf16 B16×512. WIN bar: e2e ≥ **0.40 ms** vs tip (gate PASS), OR microbench
≥ **1.12×** current SGL JIT at N=8192,H=2560 **and** e2e ≥0.30 ms.

## 1. MEMORY
- `residual-add-norm-fusion` (CONDITIONAL): launch-count cuts pay sub-linearly
  under a graph.
- `header-jit-source-fusion` (WIN method): prefer same-lib `.cuh` edits over
  black-box calls; SGL `jit_kernel` is NVRTC-editable.
- Prior add_norm STOPs: standalone Triton extract (can't match SGL BW),
  down-proj epilogue fold (TMEM N-tile ≤512 < 2560), add→GEMM prologue (DeepGEMM
  loses body). The remaining tier-A lever was the header itself.

## 2. EVIDENCE (bottleneck)
Stock SGL `fused_add_rmsnorm.cuh` is **memory-bound and already near-optimal**:
- Per token it reads input + residual **once** (held in registers), writes the
  new residual and the normed output — the minimal **4·N·H·2 B = 167.8 MB** at
  N=8192,H=2560. No re-reads, no intermediate.
- Microbench (`scratch/bench_add_rmsnorm_deep.py`, N=8192): **0.0257 ms ≈ 6.5 TB/s
  physical ≈ 80–85 % of the B200 ~8 TB/s HBM roofline.**
- On Blackwell the vec width is already maxed (`kMaxVecBytes=32` → 32-B loads,
  inner_loop=8); there is no wider load and no traffic to delete.

**Key structural find:** stock `fused_add_rmsnorm` is the **only** elementwise SGL
kernel hardcoding `enable_pdl(false)`; every sibling (rmsnorm, qknorm, rope,
activation, kvcache) threads `kUsePDL` + griddepcontrol. That gap was the
hypothesis.

## 3. HYPOTHESIS
Vendorize the header and (H1) restore **PDL** so the residual norm overlaps its
launch/tail with graph neighbors; (H2) optionally make it a **persistent
grid-stride** kernel (siblings do; stock launches 8192 per-token CTAs ≈ 55 waves)
to trim CTA launch / wave-quantization. Both are byte-identical (PDL & grid shape
touch no arithmetic), so gate risk ≈ 0. Falsifiable claim: ≥0.40 ms e2e OR ≥1.12×
micro.

## 4. TRY (3 header variants; all byte-identical to stock, maxabs 0.0)
`omoe/kernels/add_rmsnorm/fused_add_rmsnorm_deep.cuh` (+ backend
`omoe/backends/sgl_add_rmsnorm_deep.py`, model flag `ANE_BP_SGL_ADD_NORM_DEEP`).

Microbench (isolated, N=8192, median; PDL overlap invisible here):

| variant           | ms/call | GB/s | vs stock |
|-------------------|---------|------|----------|
| stock SGL JIT     | 0.02571 | 6525 | —        |
| PDL               | 0.02533 | 6624 | −1.5% (tie) |
| PDL + grid-stride | 0.02645 | 6343 | +2.9%    |
| grid-stride only  | 0.02645 | 6343 | +2.9%    |

e2e B16×512, interleaved median-of-5 (each = median-of-9), idle GPU
(`scratch/ab_add_norm_deep.py`, `/tmp/ab_gridstride.py`):

| config              | ms     | Δ vs stock |
|---------------------|--------|------------|
| stock SGL add_norm  | 49.459 | —          |
| **PDL (deep)**      | 50.241 | **+0.782** |
| grid-stride (deep)  | 49.873 | −0.123 (noise) |

## 5. JUDGE — STOP
Neither WIN bar met (need e2e ≤ −0.40 or micro ≥1.12×):
- **Bandwidth ceiling:** the stock kernel already does minimal traffic at ~80–85 %
  of HBM peak. The vendored copy is byte-identical and cannot beat it — the best
  variant merely **ties** isolated; grid-stride is **+2.9 % slower** (fewer, larger
  CTAs hide latency worse on this small memory-bound kernel).
- **PDL has no overlap partner:** `fused_add_rmsnorm` sits **between cuBLAS
  GEMMs** (non-PDL) in the batched-prefill graph, so its `griddepcontrol.wait`
  falls back to full-completion of the primary and the wait/trigger is pure
  overhead → **+0.78 ms e2e**. This is exactly why SGL enables PDL on the
  elementwise-neighbored siblings but hardcodes `enable_pdl(false)` here — the
  stock choice is correct for this kernel's graph position.

**What would reopen it:** (a) the add_norm's graph neighbors become PDL-capable
(e.g. a DeepGEMM/CuteDSL down_proj or o_proj that emits `launch_dependents`),
letting PDL actually overlap; (b) a cross-op **fusion** into a neighbor (residual
add folded into the previous GEMM's epilogue on a backend that can own the full
H=2560 RMS reduction — the down-epilogue STOP's blocker) — that changes traffic,
which the header alone cannot. Both are out of this task's scope (header-only,
no add→GEMM prologue).

## Gate
- `python -m omoe.smoke` → PASS (before and after every edit).
- `ANE_BP_SGL_ADD_NORM_DEEP=1 python -m omoe.gate` → **GATE PASS** (variant is
  byte-identical → faithful class preserved; confirms the opt-in path is
  gate-clean even though it is a perf STOP). Tip path (flag OFF) is unchanged
  from the committed default and needs no re-gate.

## Files (kept, opt-in, VERDICT-documented)
- `omoe/kernels/add_rmsnorm/fused_add_rmsnorm_deep.cuh` — vendored deepen kernel.
- `omoe/backends/sgl_add_rmsnorm_deep.py` — JIT wrapper.
- `omoe/model.py` — `fused_add_rmsnorm_sgl_deep` + `_bp_sgl_add_norm_deep` flag
  (default OFF) + dispatch branch.
- `scratch/bench_add_rmsnorm_deep.py`, `scratch/ab_add_norm_deep.py` — benches.

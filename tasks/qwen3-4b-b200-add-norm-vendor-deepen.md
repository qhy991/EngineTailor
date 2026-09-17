# TASK: Vendor-deepen SGL `fused_add_rmsnorm` (B3 residual) — Qwen3-4B / B200

> After qknorm-fuse WIN, remaining non-GEMM includes **`fused_add_rmsnorm`
> ~1.81 ms** (72 calls/prefill at B16×512). Path already uses SGL JIT twin
> (`ANE_BP_SGL_ADD_NORM`, default-on) which beat FlashInfer (~0.37 ms/prefill
> in gemm-tail). Standalone Triton extract + GEMM-prologue fold **STOP'd**
> (B16). Next lever is **same-lib header deepen** on
> `jit_kernel/csrc/elementwise/fused_add_rmsnorm.cuh` (tier A), not a new norm.

## 1. Target
- Model: Qwen3-4B tip `origin/main`.
- Hardware: idle B200 + flock.
- Primary: bf16 B16×512 (also B16×128). fp8 keeps FlashInfer residual stack
  (EXPERIENCE — do not default-on SGL add_norm under fp8).

### WIN
1. Vendorized deepen of `fused_add_rmsnorm` improves B16×512 by ≥ **0.40 ms**
   same-session vs tip + `gate 128` PASS, OR
2. Microbench ≥ **1.12×** current SGL JIT add_norm at N=8192, H=2560 **and**
   e2e ≥0.30 ms with gate PASS.

### STOP
- Header edits cannot beat stock JIT (PDL/vectorization already saturated) —
  document SASS / bandwidth ceiling; leave tip path unchanged.
- Do not retry add→GEMM prologue (B16 STOP) unless DeepGEMM/CuteDSL body
  becomes faster than cuBLAS on o_proj/q (cite CuteDSL probe if concurrent).

- Headroom: ~0.3–0.8 ms realistic; full 1.8 ms only if fused into neighbors.
- Budget: ≤4h, ≤3 header variants.
- Out of scope: fp8 residual swap; decode graph norms unless free.

## 2. Levers
1. Read stock `fused_add_rmsnorm.cuh` + `norm.py` JIT wrapper; vendor copy under
   `omoe/kernels/` (same pattern as `qknorm_rope_store`).
2. Try: PDL griddepcontrol, vector width, CTA sizing for H=2560, cast path
   flags (`cast_x_before_out_mul`), persistent soft-pipelining if present.
3. Measure vs stock SGL JIT (not vs FlashInfer — that win is already merged).
4. Env kill switch `ANE_BP_SGL_ADD_NORM_DEEP=0`; default-ON only after gate.

## 3. Rules
- No oracle edits. Faithful class: residual bit-exact preferred; normed ≤1 bf16 ULP.
- RESULT.md + commit + `TASK-DONE qwen3-4b-b200-add-norm-vendor-deepen`.

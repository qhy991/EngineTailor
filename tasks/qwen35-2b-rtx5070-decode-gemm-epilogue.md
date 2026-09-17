# TASK: Decode GEMM epilogue / act-quant fusion (sm_120) — Qwen3.5-2B / RTX 5070

> fp8 decode GEMMs pay **act quant + mm**. On this box `sgl_kernel` is
> **missing**, so `fp8_gemm.quantize_act` uses slow torch amax/div/cast — known
> B200 lesson: naive quant can erase fp8 wins. Deep-optimize the **epilogue
> around GEMM**: fused act-quant (Triton/FlashInfer), shared-input quant reuse
> across q/gate projections, optional SwiGLU↔down scheduling — without new
> attention code.

## 1. Target (fixed)
- Model / HW / flock / env / gate: same as sibling GEMM tasks.
- Primary WIN (any):
  1. Fused act-quant (or FlashInfer `rmsnorm_quant` / related reuse) makes a
     decode fp8 role’s **e2e** gen ≥ **1.03×** vs tip **or** recovers ≥1.15×
     microbench on a role that previously lost to quant overhead, with gate PASS.
  2. Or STOP with before/after quant-overhead table proving torch quant is /
     isn’t the limiter on sm_120 M=1.
- Stretch: share one act-quant across multiple consumers per layer in
  `forward_static` (graph-safe).
- Out of scope: writing a full custom Tensor-Core GEMM from scratch if
  FlashInfer/Cutlass reuse exists; oracle edits; prefill-only work.

## 2. Ground rules
- REUSE FIRST: `flashinfer` quant helpers, `fp8_gemm.py`, Triton.
- Keep CUDA-graph capturability for anything on the generate path.
- Do not fight `decode-gemm-flashinfer` for the mm kernel itself — you own
  quant/epilogue; they own mm backend. Share numbers.

## 3. Loop
1. Microbench: quant-only cost vs mm cost for lm_head + mlp.gate_up + attn.q.
2. ONE fused quant candidate → gate → e2e.
3. Else STOP with overhead ledger.

## 4. Done
`RESULT.md`, commit, `TASK-DONE qwen35-2b-rtx5070-decode-gemm-epilogue`.

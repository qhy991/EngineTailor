# TASK: Probe DeepGEMM SwiGLU epilogue transfer → sm_120 / Qwen3.5

> **CLOSED-STOP (2026-07-22 inventory).** `deep_gemm` `Unsupported architecture` on sm_120; SWIGLU_N=19456≠12288.
>

> B200 WIN: SOURCE-fused DeepGEMM gate_up→SwiGLU (`dg_swiglu`, default-on bf16
> batched + B=1 PP port). **Likely STOP on 5070**: `deep_gemm` absent in `ane`;
> kernel is SM100 TMEM/epilogue. This arm exists to **close the door with
> evidence** and point to FI `silu_and_mul` / CUTLASS alternatives if any.

## 1. Target (fixed)
- WIN = either:
  1. Working opt-in SwiGLU-in-GEMM (or equal) on Qwen3.5 prefill with gate PASS
     + ≥1.03× PP — **OR**
  2. Written STOP: import/arch/JIT failure + measured
     `ANE_QWEN35_PREFILL_SWIGLU=1` (FlashInfer silu_and_mul) A/B vs tip.
- Out of scope: rewriting DeepGEMM for Blackwell from scratch in this cycle;
  fp8 MXFP8 FI epilogues incompatible with omoe per-token scales (B200 note).

## 2. Loop
1. `import deep_gemm` / `dg_swiglu.available()` under flock.
2. If unavailable → STOP after FI SwiGLU A/B (already env-gated).
3. If available → shape_ok for Qwen3.5 intermediate, gate, PP A/B.
4. RESULT.md, `TASK-DONE qwen35-2b-rtx5070-migrate-swiglu-epilogue`.

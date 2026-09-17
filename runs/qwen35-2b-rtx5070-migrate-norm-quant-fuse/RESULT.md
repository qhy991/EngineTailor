# RESULT — qwen35-2b-rtx5070-migrate-norm-quant-fuse

**Date:** 2026-07-22  
**Tip:** `8cf7816`  
**Verdict:** **STOP / N/A** — B27 norm→UE8M0 fold has **no consumer** on Qwen3.5 tip (rowwise `fp8_gemm` / `_scaled_mm`); DeepGEMM scale contract missing on sm_120.

## Evidence

| check | result |
|---|---|
| Tip prefill fp8 | weight-only rowwise via `omoe/backends/fp8_gemm.py` |
| B27 kernel | `fused_add_rmsnorm_quant` (group-128 UE8M0) needs DeepGEMM A-scale packing |
| `deep_gemm` run on sm_120 | **Unsupported architecture** (inventory + swiglu arm) |
| Task gate | “Do not spawn until JIT+fp8 stack GO **and** prefill uses group-128 quant” — **not met** |

JIT `can_use` may compile in `ane-anchors`, but wiring would be dead code without a UE8M0 GEMM path.

## Decision
Close door. Reopen only if tip adopts DeepGEMM/UE8M0 (or equivalent) on sm_120.

`TASK-DONE qwen35-2b-rtx5070-migrate-norm-quant-fuse`

# TASK: Migrate B27 norm→quant fold → Qwen3.5 (WAIT / P3)

> B200 MERGED-PARTIAL: fold group-128 UE8M0 act-quant into fused_add_rmsnorm
> (`omoe/kernels/fused_add_rmsnorm_quant/`). Needs SGLang `load_jit` + DeepGEMM
> scale contract. **Do not spawn until** inventory shows JIT+fp8 stack GO on
> sm_120 and a prefill fp8 path actually uses group-128 quant.

## 1. Target
- WIN: opt-in fold on Qwen3.5 prefill fp8 path, gate PASS, measurable cut —
  or STOP (N/A contract on this model/backend).
- Out of scope: forcing UE8M0 onto rowwise-only tip.

## 2. Done
`TASK-DONE qwen35-2b-rtx5070-migrate-norm-quant-fuse` when closed.

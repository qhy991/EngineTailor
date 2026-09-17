# TASK: FA4/Cute attn bakeoff on Qwen3.5 full-attn (B200 method port)

> B200: FA4 default for **source visibility** when GPU-time ≈ cuDNN
> (`attn-backend-gputime-under-graph` ANTI on wall-only claims). Port the
> **measurement discipline** + optional backend to Qwen3.5 **full_attention**
> prefill (GDN unchanged).

## 1. Target
- WIN: documented GPU-time + e2e A/B; opt-in `ANE_QWEN35_PREFILL_ATTN=fa4|sdpa`
  if gate PASS and not slower; or STOP keep current backend with numbers.
- Measure CUDA-event GPU-time under graph/capture path, not eager wall only.

## 2. Done
`TASK-DONE qwen35-2b-rtx5070-migrate-fa4-attn`.

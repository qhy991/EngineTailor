# TASK: Batched/long prefill non-GEMM fusion — close residual vs SGLang — Qwen3-4B / B200

> After fp8, best-of gap at B16×512 is still ~5 ms (44.6 vs SGLang fp8 39.5). Fair
> bf16 gap is similar (~5 ms: 54 vs 49). GEMMs were already ~99% bf16 MFU before
> fp8; the residual is **non-GEMM** (norm / rope / SwiGLU tail / attn+KV write).
> Attack that slice under BOTH bf16 and fp8.

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main**.
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Primary WIN (need ≥1 of A/B, prefer both):
  A. **Fair**: B=16×512 bf16 prefill ≤ **51.0 ms** (close toward SGLang bf16 49.0)
     without regressing B16×128 >3% or B=1 short prefill >3%.
  B. **Best-of**: with `ANE_PREFILL_GEMM=fp8`, B=16×512 ≤ **41.0 ms** (toward
     SGLang fp8 39.5) without regressing B16×128 fp8 >3%.
  Plus: `python -m omoe.gate 128` PASS (bf16); if shipping fp8 interaction,
  `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` PASS.
- Stretch: absolute ≤ SGLang same-day on either board.
- Out of scope: new from-scratch attention megakernel; multi-GPU; decode-only work.

## 2. Ground rules
- Work only in this worktree. Never edit reference oracle `forward` / `_attn`.
- REUSE FIRST: FlashInfer / sgl_kernel / existing fused norm/rope/swiglu paths.
- Prior LOSERS to respect (do not re-try blindly):
  - flashinfer ragged prefill attn slower than cudnn SDPA on these shapes
  - sgl fused_qk_norm_rope precision-dead on prefill k head
  - KV side-stream overlap unreliable
- Profile first under B16×512 (bf16 and optionally fp8) to name the top non-GEMM
  kernels before coding.
- Env-gate any new fusion (`ANE_BP_*`); default ON only after gate + numbers.

## 3. Loop
1. Baseline + nsys/torch profile → ranked non-GEMM list with ms.
2. One fusion candidate → smoke → gate → bench vs SGLang (bf16 and/or fp8).
3. Second candidate only if #1 partial; else STOP with updated roofline.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-prefill-nongemm-fuse`.

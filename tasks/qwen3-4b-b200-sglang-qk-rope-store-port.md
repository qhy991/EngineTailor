# TASK: port SGLang QK norm + RoPE/KV store — Qwen3-4B / B200

## Target

- Board: fair bf16 first, then verify best-of fp8 transfer if fair passes.
- Primary metric: B16x512 batched prefill median-of-5.
- Bar: `python -m omoe.gate 128` PASS and either B16x512 bf16 <=51.0 ms or >=4% faster than same-day bf16 baseline. No B16x128 or B=1 short prefill regression >3%.

## Source-Grounded Candidates

1. `sglang.srt.models.utils.apply_qk_norm` path: directly import `sglang.jit_kernel.norm.fused_inplace_qknorm` (`sglang/jit_kernel/norm.py:113`) and apply to omoe q/k `[N,H,128]` views.
2. `sglang.jit_kernel.rope.apply_rope_inplace_with_kvcache` (`sglang/jit_kernel/rope.py:140`) with SGLang-format float32 cos/sin cache, flattened omoe k/v caches, and computed out_loc.
3. Fallback: `sglang.jit_kernel.kvcache.store_cache` (`sglang/jit_kernel/kvcache.py:50`) after omoe/FlashInfer RoPE if fused RoPE+store is gate-red.

## Falsifiable Claim

At B16x512, replacing FlashInfer q/k RMSNorm + FlashInfer RoPE + two cache copies with SGLang JIT qknorm plus JIT RoPE/store recovers at least 3% e2e bf16 latency and remains above 98% teacher-forced top-1.

## Reopen / STOP Criteria

- STOP if the combined port is gate-red or <3% e2e faster.
- Reopen if a source-level adapter fixes a demonstrated layout bug or if a profile shows the JIT kernels launched but did not replace the intended kernels.
- Keep each variant env-gated with a VERDICT docstring.

## Estimated GPU Hours

3-5 hours.

# TASK: SGLang packed-QKV retile after QK port — Qwen3-4B / B200

## Target

- **Prerequisite DONE**: `sglang-qk-rope-store-port` merged on main (`1194899`).
  - bf16: SGL MODE=`full` default-on
  - fp8: auto `rope_store` (FI qknorm + SGL RoPE+KV-store); dual gate 100%
- Board: **fair bf16** (primary). Also report fp8 B16x512 (should not regress).
- Primary metric: B16x512 batched prefill median-of-5.
- Bar: `python -m omoe.gate 128` PASS and **>=2% e2e** faster than tip baseline, with B16x128 no >3% regression.

## Tip baseline (main `1194899`, re-measure in worktree)

| cell | omoe tip | SGLang anchor |
|------|----------|---------------|
| bf16 B16x512 | ~53.3 ms | ~49.0 ms |
| bf16 B16x128 | ~13.4 ms | ~14.8 ms |
| fp8 B16x512 | ~39.0 ms | ~39.5 ms |

Kernel diff (tip-20260718): SGLang merged-QKV GEMM tiling ≈ **−2.4 ms** vs omoe split q/k/v. That is the claim of this task.

## Source-Grounded Candidates

1. Reproduce SGLang `QKVParallelLinear` layout from `sglang/srt/models/qwen3.py` and the split contract into contiguous q/k/v for JIT qknorm.
2. Reuse omoe row-concatenated `qkv_w` only if SGL `fused_inplace_qknorm` gets contiguous (N,H,D) / (N,n_kv,D) **without** a strided-copy tax (the old split-QKV merge reason).
3. A/B the isolated qkv+qknorm block before e2e: packed qkv must beat split q/k/v by **>=1.5 ms** at N=8192 (B16x512).
4. Env gate: `ANE_BP_PACKED_QKV=1` (or similar); default-off until gate+bench decide; bf16 first, then check fp8.

## Falsifiable Claim

Once QK normalization is on the SGLang-compatible JIT path (merged), packed qkv recovers the measured ~2.4 ms GEMM-layout delta without bringing back the previous norm-copy regression.

## STOP Criteria

STOP if packed qkv reintroduces a q/k norm copy, fails gate, or gives <2% e2e. Do not weaken the gate. Record EXPERIENCE line either way.

## Estimated GPU Hours

3-4 hours.

# TASK: Migrate B200 merged-QKV (+ add_norm) → Qwen3.5 full-attn

> B200 `bf16-gemm-tail`: merged QKV GEMM feeding SGL prelude **strided** views
> (no `.contiguous()`) + optional SGL `fused_add_rmsnorm`. Premise: layout is
> owned by the **consumer** — only worth it after SGL prelude/fuse is on the
> path. Alone vs FlashInfer reshape consumers it can regress.

## 1. Target (fixed)
- Depends on: `migrate-sgl-prelude` GO (or proven stride-generic consumer).
- WIN: opt-in merged QKV on full-attn prefill with gate PASS + measurable PP
  win (≥1.02×) or STOP proving merge flat/regress on sm_120 shapes.
- Out of scope: forcing merge under FI consumers that reshape; GDN packed QKV
  rewrite; cluster-pin CUTLASS heroics (B200 STOP).

## 2. Ground rules
- Kill switches mirror B200: `ANE_QWEN35_MERGED_QKV`, `ANE_QWEN35_SGL_ADD_NORM`.
- Profile: copy cost of `.contiguous()` must not eat the merge.
- fp8 path: keep safer FI residuals unless inventory says otherwise.

## 3. Loop
1. Microbench split vs merged GEMM at Qwen3.5 head dims.
2. Wire only with SGL consumer; gate; PP A/B.
3. RESULT.md, commit, `TASK-DONE qwen35-2b-rtx5070-migrate-merged-qkv`.

# TASK: Batched prefill residual — close B=16 vs SGLang non-GEMM gap — Qwen3-4B / B200

> Prior `batched-prefill` replaced the pathological per-row loop with true
> batched CUDA-graph prefill (8–34× vs main). Still behind SGLang on
> **B=16×512 (~17%)** and near-parity on B=16×128 (~3%). GEMMs already at
> 94–99% MFU; residual attributed to SGLang's tighter **non-GEMM** fusion.
> Reopen that residual only — do not redo the batched path itself.

## 1. Target (fixed)
- Model / env: Qwen3-4B bf16, `ANE_MODEL_DIR=...`, exclusive B200 + flock.
- Start from commit `853f8be` (batched prefill) + preferably full integrate
  (`01e4828`, `eaef8dd`).
- Primary WIN:
  - `B=16, T=512` prefill wall ≤ SGLang same-day (median-of-≥5).
  - `B=16, T=128` ≤ SGLang (already ~parity — must not regress).
- Stretch: keep B=64×128 lead (≥2× vs SGLang).
- No-regress: B=1 graph prefill @64/128/256 ≤ +3%; `gate 128` PASS; decode
  floor ≤ +3%.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward`.
- REUSE FIRST: FlashInfer prefill, sgl-kernel fused norms/SwiGLU, cudnn flash,
  existing `forward_prefill_batched`. Custom megakernel only with measured gap.
- Profile **non-GEMM** share of B=16×512 wall before writing kernels.
- Exclusive GPU; RESULT.md with MFU / time breakdown.

## 3. Loop
1. Baseline batched path vs SGLang on B=16/{128,512} + B=64/128.
2. Breakdown: GEMM vs attn vs norm/RoPE vs epilogue vs graph/host.
3. One fusion candidate at a time → gate → scoreboard.
4. WIN or STOP with closed non-GEMM roofline (what remains out of reuse).

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-batched-prefill-residual`.

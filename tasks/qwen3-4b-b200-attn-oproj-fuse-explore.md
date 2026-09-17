# TASK: Explore attention → O-proj fusion (producer/consumer) — Qwen3-4B / B200

> Highest-risk direction from the fusion framework: keep attention accumulators
> on-chip / in a producer pipeline into O-proj to skip bf16 O HBM write/read
> (~64 MB/layer at N=8192×4096). cuDNN SDPA is a black box — this is an
> **exploration** task; WIN only if a real backend enables it without losing
> the cudnn roofline.

## 1. Target
- Model: Qwen3-4B tip `main`.
- Hardware: idle B200 + flock.
- Primary: bf16 B16×512 and/or B=1 PP@8k.

### WIN (strict)
1. E2E ≥ **1.5%** wall win vs tip on primary board + gate PASS, **and**
2. Mechanism proof: attention output path avoids a full `[N,4096]` store
   (profile / ncu), not just a faster standalone attn.

Otherwise **STOP** with backend survey table (required deliverable).

- Headroom: optimistic 1–2 ms; confidence low.
- Budget: ≤5h, ≤3 backends. Do not spend budget rewriting FA from scratch.
- Out of scope: decode; fp8 (unless free); changing GEMM libraries unrelated to O.

## 2. Levers
1. Survey SM100 attn APIs with epilogue / callback / fused proj (CUTLASS FMHA,
   FI, SGL FA4, ThunderVision, …).
2. Microbench attn→O vs cudnn+cuBLAS O at M=8192.
3. Wire only if microbench clears ≥1.05× combined baseline.

## 3. Rules
- No oracle edits. Exploration STOP is success if survey is complete.
- RESULT.md + commit + `TASK-DONE qwen3-4b-b200-attn-oproj-fuse-explore`.

# TASK: Better fp8 GEMM backend for prefill — Qwen3-4B / B200

> Widen closed Linear *coverage*; B16×512 profile still shows **~70% GPU time in
> fp8 CUTLASS GEMMs** via `torch._scaled_mm`. Explore whether a different
> installed backend (sgl_kernel / FlashInfer / DeepGEMM / CUTLASS wrappers
> already on the box) beats `_scaled_mm` for the Qwen3-4B prefill shapes.

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main** (includes fp8-widen).
- Hardware: 1× B200 exclusive + flock.
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Primary WIN (any):
  1. Under `ANE_PREFILL_GEMM=fp8`, B=16×512 ≤ **41.5 ms** (clear step vs ~43.1), OR
  2. Isolated GEMM microbench ≥ **1.15×** vs current `_scaled_mm` on the four
     hot shapes (q / o / gate_up / down at N=B*T for B16×512) AND e2e ≥ **2%**
     with gate PASS → ship as opt-in `ANE_FP8_GEMM_BACKEND=...` defaulting to
     the winner when available.
  Plus: fp8 + bf16 `omoe.gate 128` PASS; no B16×128 regress >3%.
- Stretch: B16×512 ≤ SGLang fp8 same-day.
- Out of scope: writing a new CUDA kernel from scratch unless reuse is proven
  impossible; changing bf16 path; decode fp8 (already STOP).

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_attn`.
- Inventory what is importable first (`sgl_kernel`, flashinfer, deep_gemm, …).
- Keep `torch._scaled_mm` as the fallback; new path behind env.
- Prior TinyGEMM/int8/fp8 decode probes were losers for *decode M=1* — this is
  *prefill M≫1*; do not assume transfer without numbers.
- Exclusive GPU; RESULT with microbench table + e2e scoreboard.

## 3. Loop
1. Baseline e2e + isolate current `_scaled_mm` times for hot GEMMs.
2. Probe ≥2 alternate backends on same shapes → pick winner or STOP.
3. Wire winner into `fp8_gemm.py` / model call sites → gate → e2e bench.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-fp8-gemm-backend`.

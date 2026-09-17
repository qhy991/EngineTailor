# TASK: Fair-board bf16 batched prefill close vs SGLang — Qwen3-4B / B200

> Dual scoreboard: **Fair board** is omoe bf16 vs SGLang bf16. B16×512 still
> ~**54 vs 49 ms** (~10% behind) with GEMMs already ~99% bf16 MFU. Close the
> **non-GEMM** residual without using fp8 (fp8 belongs on the best-of board).

## 1. Target (fixed)
- Model: Qwen3-4B, **origin/main**.
- Hardware: 1× B200 exclusive + flock.
- Env: `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Primary WIN (any):
  1. Default bf16 B=16×512 prefill ≤ **51.0 ms** (toward SGLang ~49), OR
  2. ≥ **4%** vs same-day omoe bf16 baseline with gate PASS → merge default-on.
  Plus: `python -m omoe.gate 128` PASS; B16×128 / B=1 short (64/128/256) no
  regress >3%; decode ms/tok no regress >2%.
- Stretch: B16×512 ≤ SGLang bf16 same-day; B64×128 also improves.
- Out of scope: `ANE_PREFILL_GEMM=fp8` (do not use fp8 to “win” this task);
  multi-GPU; decode-only work.

## 2. Ground rules
- Work only in this worktree. Never edit oracle `forward` / `_attn`.
- REUSE FIRST: FlashInfer / sgl_kernel / existing fused norm/rope/swiglu.
- Known LOSERS (do not re-try blindly): flashinfer ragged prefill attn slower
  than cudnn SDPA here; sgl fused_qk_norm_rope precision-dead on prefill k;
  KV side-stream overlap unreliable.
- Profile B16×512 bf16 first; name top non-GEMM kernels before coding.
- Env-gate new fusion; default ON only after gate + numbers.

## 3. Loop
1. Same-day omoe bf16 + SGLang bf16 baselines (B16/{128,512}, B64/128).
2. Profile → one fusion candidate → smoke → gate → bench.
3. Second candidate only if #1 partial; else STOP with updated roofline.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-fair-bf16-prefill`.

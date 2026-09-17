# TASK: Batched prefill fp8 — close B=16×512 vs SGLang — Qwen3-4B / B200

> After `batched-prefill` + `batched-prefill-residual`, B=16×512 is still
> **~9% behind SGLang** (55.5 vs 50.8 ms) with GEMMs at 93–99% **bf16** MFU.
> B=1 already won absolutely via `ANE_PREFILL_GEMM=fp8` (PP@4k/8k −12–14% vs
> SGLang). Extend the **same opt-in fp8 projection GEMMs** to
> `forward_prefill_batched` and close the B>1 residual.

## 1. Target (fixed)
- Model: Qwen3-4B, start from **origin/main** (`af137fe` or newer) which already
  has fp8 B=1 + batched split-QKV.
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`
- Primary WIN (all):
  1. `B=16, T=512` prefill wall **≤ SGLang** same-day (median-of-≥5).
  2. `B=16, T=128` ≤ SGLang (parity OK; no regress >2%).
  3. B=1 graph prefill @64/128/256 no regress >3% under default bf16.
  4. `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` → GATE PASS (≥98%).
  5. Default bf16 path stays gate-green; fp8 remains env/auto opt-in unless
     measured-safe to widen `auto` threshold to cover B>1.
- Stretch: B=64×128 ≤ SGLang.
- Out of scope: rewriting attention megakernels from scratch; multi-GPU.

## 2. Ground rules
- Work only in this worktree. Never edit reference oracle `forward` / `_attn`.
- REUSE the existing B=1 fp8 path (`ANE_PREFILL_GEMM`) — port to batched, do not
  fork a second quant scheme without numbers.
- Exclusive GPU; RESULT.md with MFU + scoreboard vs SGLang.

## 3. Loop
1. Baseline bf16 batched + SGLang on B=16/{128,512} (+ B=64/128).
2. Wire fp8 GEMMs into `forward_prefill_batched` → smoke → gate(fp8) → bench.
3. If still behind: profile non-GEMM share under fp8; one more fusion or STOP
   with updated roofline under fp8 bitwidth.
4. Document `auto` dispatch rule for B>1 if shipping.

## 4. Done
`RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-batched-prefill-fp8`.

# TASK: Rescore upstream SGL JIT `fused_qknorm_rope` (drop-in) — Qwen3-4B / B200

> Inventory finding: `sglang.jit_kernel.fused_qknorm_rope` +
> `csrc/elementwise/fused_qknorm_rope.cuh` already exist. Old
> `sgl_kernel.fused_qk_norm_rope` prefill STOP still stands until **this** JIT
> entry is gate-proven. Sister task `bf16-qknorm-rope-store-fuse` may write a
> custom three-way fuse — **this task only drop-ins the stock JIT API**
> (QKNorm+RoPE), keeps KV-store as today, measures A/B.

## 1. Target
- Model: Qwen3-4B tip `main`.
- Hardware: idle B200 + flock.
- Primary: bf16 B16×512 wall; secondary B16×128.

### WIN
1. Stock JIT fused qknorm+rope default-on: B16×512 **≤ tip − 0.5 ms** (same session)
   **and** `gate 128` PASS (stage-4 ≥98%).
2. Shared float32 cos/sin (or documented equivalent) — no FI/SGL RoPE ULP split.
3. Works with **merged-QKV strided** views (or document that packed layout is
   required and STOP if it forces `.contiguous()` that eats the win).
4. fp8 path untouched / gate PASS.

- Headroom: part of qknorm 2.08 + rope 1.38; docs/library-source-fusion.md §3.
- Budget: ≤3h, ≤3 wiring variants. Precision fail → STOP (do not weaken gate).
- Out of scope: writing new `.cuh`; fusing KV-store (other task); fp8 SGL qknorm.

## 2. Levers
1. Wire `fused_qk_norm_rope` / `fused_qknorm_rope_out` on packed or strided QKV.
2. A/B vs tip `fused_inplace_qknorm` + `apply_rope_inplace_with_kvcache`.
3. If packed-only: measure contiguous tax; STOP if net ≤0.

## 3. Rules
- No oracle edits. `ANE_BP_SGL_FUSED_QKNORM_ROPE=1` kill switch.
- RESULT.md + commit + `TASK-DONE qwen3-4b-b200-sgl-fused-qknorm-rope-rescore`.

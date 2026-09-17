# TASK: down_proj epilogue + residual add + next RMSNorm — Qwen3-4B / B200

> Aggressive non-GEMM fusion: after MLP down_proj, fold `residual+=delta` and
> next-layer RMSNorm so the next QKV does not reread a full hidden from a
> separate add_norm kernel. Research-grade; STOP is expected if reduction
> cannot live in the GEMM store pipeline.

## 1. Target
- Model: Qwen3-4B tip `main`.
- Hardware: idle B200 + flock.
- Primary: bf16 B16×512.

### WIN
1. B16×512 **≤ tip − 0.8 ms** same-session + gate PASS, OR
2. Clear STOP with: SASS/roofline showing why RMS reduction cannot sit in
   down_proj epilogue, plus a measured best-effort PARTIAL (<0.3 ms) if any.

- Headroom: fusion-scout ~0.5–1.0 ms ceiling; add_norm share of ~8.4 ms tail.
- Budget: ≤6h, ≤3 designs (Triton persistent / CUTLASS epilogue / two-phase).
- Out of scope: changing MLP GEMM peak; fp8; decode.

## 2. Levers
1. Triton: down_proj as gemm (keep cuBLAS) + fused epilogue kernel that
   consumes C tiles — likely **not** true fusion; measure anyway as baseline.
2. CUTLASS/DeepGEMM custom epilogue with CTA-coop RMS (hard).
3. Software pipeline: overlap next-layer norm with unrelated work (document).

## 3. Rules
- No oracle edits. Residual bf16 rounding order must stay gate-faithful.
- RESULT.md + commit + `TASK-DONE qwen3-4b-b200-down-epilogue-add-norm`.

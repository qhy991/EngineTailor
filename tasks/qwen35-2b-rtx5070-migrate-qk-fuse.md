# TASK: Migrate B200 FusedQKNormRopeStore → Qwen3.5 full-attn

> B200 WIN: one-kernel `FusedQKNormRopeStoreKernel` (vendored
> `omoe/kernels/qknorm_rope_store/`, backend `sgl_fused_qknorm_rope_store.py`)
> collapsed qknorm+rope_store (~−3% B16×512). explore-8 still lists **B=1 port**
> as the top reopen candidate on B200 (~1.5–3.3 ms @8k class).
>
> On 5070: same kernel if SGL `load_jit` works on sm_120; apply to Qwen3.5
> **full_attention** only. Prefer after or with `migrate-sgl-prelude`.

## 1. Target (fixed)
- Same box / gate / flock as migrate siblings.
- Primary WIN:
  1. Opt-in fuse on full-attn prefill with gate PASS + same-session PP ≥1.03×
     @4k or @8k vs tip (or ≥1.02× if profile shows prelude collapsed and PP
     noisy) — **OR**
  2. STOP: JIT fail / slower than two-kernel / gate drift.
- Out of scope: fusing GDN; DeepGEMM; decode-only unless graph capture proves safe.

## 2. Ground rules
- Copy B200 pattern: shared float32 cos/sin cache; stride-generic q/k/v;
  kill `ANE_QWEN35_SGL_QK_FUSE=0`.
- Numeric class: ≤1 bf16 ULP on q/k vs two-kernel; gate-neutral preferred.
- Measure idle GPU (`nvidia-smi --query-compute-apps`); interleaved A/B.

## 3. Loop
1. Microbench fuse vs two-kernel on a full-attn layer shape.
2. Wire + gate + PP/TG A/B.
3. RESULT.md, commit, `TASK-DONE qwen35-2b-rtx5070-migrate-qk-fuse`.

## 4. Done
Draft recipe only if sm_120 transfer holds with a new failure mode.

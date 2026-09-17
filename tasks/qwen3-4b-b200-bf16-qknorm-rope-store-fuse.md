# TASK: Fuse SGL QKNorm + RoPE+KV-store on bf16 batched prefill — Qwen3-4B / B200

> Post-merge tip (2026-07-20, `66b33dc`): SwiGLU epilogue default-on, SGL add_norm +
> merged-QKV landed. B16×512 wall **50.115 ms**. Remaining non-GEMM tail:
> `fused_qknorm_warp` **2.081 ms** + `fused_rope_store` **1.382 ms** (still TWO
> kernels). Fuse them into ONE stride-generic kernel; do not reopen GEMM tiling.

## 1. Target (fixed)

- Model: Qwen3-4B tip `main` (post `bf16-gemm-tail` merge).
- Hardware: 1× B200 exclusive + `flock /tmp/ane-b200-gpu-$N.lock`.
  **Verify GPU is idle** (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`)
  before baselining — contended GPUs falsify ±0.7 ms.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.
- **Primary board: bf16 only.** Do **not** default-on SGL qknorm under fp8
  (`docs/fp8-sgl-flashinfer-numerics.md`; EXPERIENCE 2026-07-20 STOP).
- Primary metric: **batched prefill B16×512** median wall ms
  (interleaved A/B, median-of-5 rounds × median-of-9 reps).
- Secondary: B16×128 must not regress >3% vs same-session tip baseline.

### Acceptance (WIN)

All required:

1. Same-session **bf16 B16×512 ≤ 49.2 ms** (stretch ≤ 48.8), vs tip baseline
   measured in the same session (record both). Estimated headroom 0.7–1.2 ms.
2. `python -m omoe.smoke` PASS; `python -m omoe.gate 128` PASS on the **new
   default** (no extra env beyond what you merge).
3. RESULT includes a **post-change profile** top-kernel table
   (`scratch/profile_batched_prefill.py`) showing qknorm + rope_store collapsed
   (or naming the single replacement kernel).
4. `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` PASS — fp8 path must stay on
   FlashInfer qknorm + rope_store (byte-identical stage-4 to tip if possible).

STOP/PARTIAL valid with clear numbers; do not claim WIN without the wall bar.

- Headroom: ~1.0 ms of the ~8.4 ms non-GEMM residual at B16×512
  (`runs/qwen3-4b-b200-bf16-gemm-tail/RESULT.md` §4–5; BACKLOG **B3**).
- Budget: one worker session, ≤6h wall, ≤4 candidates. Miss → STOP + BACKLOG.
- Out of scope: whole-layer megakernel; SDPA→o_proj fusion; DeepGEMM body re-tune;
  decode-only work; fp8 SGL full/qknorm default-on.

## 2. Evidence (why this task)

Post-gemm-tail profile (B16×512 bf16, idle GPU):

| kernel | ms/prefill |
|---|---:|
| SGL `fused_qknorm_warp` | 2.081 |
| SGL `fused_rope_store_kernel` | 1.382 |
| SGL `fused_add_rmsnorm` | 1.850 |
| cudnn sdpa | 3.110 |
| real GEMM (~83%) | ~42.6 |

Current call site in `forward_prefill_batched` (`omoe/model.py`):

```text
fused_inplace_qknorm(q,k,...)     # kernel 1 — writes Q/K
apply_rope_inplace_with_kvcache    # kernel 2 — re-reads Q/K, writes KV
```

Eliminating the Q/K intermediate write/reread (~6 GB across 36 layers at
N=8192) is the mechanism. Launch-count alone is NOT enough (CUDA Graph;
layer-megakernel STOP: −368 kernels, +1% wall).

Prior art: SGLang `#19059` / `#21654` fused_qknorm_rope JIT; omoe already has
stride-generic SGL pieces + shared float32 cos/sin cache.

## 3. Hypothesis queue (try in order)

1. **Extend SGL JIT into one `fused_qknorm_rope_kvstore`** (preferred)
   Single kernel: inplace q/k RMSNorm → NeoX RoPE → write K/V cache slots.
   Must accept **independent symbolic q/k/v strides** (merged-QKV views —
   `qknorm.cuh` already pre-offsets k). Env: `ANE_BP_SGL_QK_FUSE=1` (or
   fold into MODE=full). Keep kill switch to today's two-kernel path.

2. **Triton prototype** only if (1) is blocked on JIT plumbing — same contract,
   measure vs SGL CUDA before promoting default.

3. Do **not** fold QKV GEMM epilogue into this fusion in this task (separate,
   high-risk BACKLOG item). Do **not** retry old `sgl_kernel.fused_qk_norm_rope`
   prefill path (precision-dead on k head, EXPERIENCE STOP).

## 4. Ground rules

- Never edit oracle `forward` / `_attn` / `_cos_sin` / `linear` / gate judges.
- Preserve shared float32 cos/sin cache bit-exactness with FlashInfer RoPE.
- bf16 may default-on after gate; fp8 stays `rope_store` (FI qknorm).
- Smoke after every edit; gate is acceptance authority.
- Reuse SGL JIT headers under vendor/materialize pattern if source-editing.

## 5. Loop

1. MEMORY: EXPERIENCE `sglang-qk-rope-store-port`, `bf16-gemm-tail`,
   `layer-megakernel` STOP, `fp8-sgl-flashinfer-numerics.md`.
2. EVIDENCE: same-session tip baseline + profile top-20 on idle GPU.
3. HYPOTHESIS: one lever from §3 with falsifiable ms claim.
4. TRY: microbench → opt-in wire → smoke → gate → interleaved wall.
5. JUDGE: WIN / PARTIAL / STOP + reopen evidence.

## 6. Report

- `RESULT.md` + commit. Print `TASK-DONE qwen3-4b-b200-bf16-qknorm-rope-store-fuse`.

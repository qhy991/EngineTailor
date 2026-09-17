# RESULT — qwen3-4b-b200-bf16-qknorm-rope-store-fuse

**VERDICT: WIN (MERGED-PARTIAL scope: bf16 batched-prefill default).**
Fuse the two-kernel SGL prelude (`fused_inplace_qknorm` + fused `rope+KV-store`)
into ONE stride-generic kernel. Same-session interleaved wall clears both the WIN
(≤49.2 ms) and the STRETCH (≤48.8 ms) bar; gate + fp8 gate PASS; fp8 path
untouched.

Model Qwen3-4B (36 layers, n_heads 32, n_kv 8, head_dim 128, NeoX RoPE), 1× B200
sm_100, `conda activate sglang`, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`.

---

## 1. Decision protocol

**MEMORY.** EXPERIENCE `sglang-qk-rope-store-port` (2026-07-19/20) merged the two
SGL kernels back-to-back and fixed the fp8 numerics by sharing a float32 cos/sin
cache; `bf16-gemm-tail` (2026-07-20) landed merged-QKV + SGL add_norm and left the
non-GEMM tail (qknorm 2.081 + rope_store 1.382 + add_norm 1.850 + sdpa 3.110 ≈
8.4 ms) as BACKLOG **B3**. STOP notes honored: fp8 SGL qknorm stays off
(`fp8-sgl-flashinfer-numerics`), no layer-megakernel, no old
`sgl_kernel.fused_qk_norm_rope` prefill path.

**EVIDENCE.** Post-gemm-tail profile still ran TWO kernels for the q/k prelude:
`fused_qknorm_warp` 2.081 + `fused_rope_store_kernel` 1.382 ms/prefill, with the
normalized Q/K written to bf16 and re-read by the rope kernel (~6 GB of avoidable
HBM traffic across 36 layers at N=8192).

**HYPOTHESIS (falsifiable).** Collapsing qknorm INTO the rope+store kernel removes
the Q/K intermediate write+reread and one launch/layer; claim ≥0.7 ms/prefill at
B16×512, landing ≤49.2 ms. Mechanism confirmed: microbench two-kernel 72.7 µs →
fused 38.9 µs = **−33.8 µs/layer × 36 = −1.22 ms/prefill** predicted.

**LEVER.** Extend the SGL JIT (hypothesis §3.1). New repo-vendored kernel
`FusedQKNormRopeStoreKernel` = a near-verbatim copy of SGL `fused_rope_store_kernel`
(`rope.cuh`) with the RMSNorm reduction + weight multiply folded in right after the
head is loaded, before the rotation. Keeps the **shared float32 cos/sin cache**
(byte-exact rope) and the accepted fp32 rotate; only difference vs the two-kernel
path is the normalized q/k are NOT round-tripped through bf16 before rotating —
strictly toward the fp32 reference, the same ≤1-ULP faithful class the gate accepts.
Takes independent symbolic q/k/v strides, so it consumes the merged-QKV strided
views for free (no `.contiguous()`).

---

## 2. Numbers (before → after)

### Primary — bf16 B16×512 median wall, same-session interleaved A/B (median-of-5 rounds × median-of-9 reps), verified-idle GPU 0 (0 %, 4 MiB pre-check)

| config | median ms | Δ vs tip | rounds |
|---|---:|---:|---|
| tip two-kernel | **50.040** | +0.000 | 49.73, 50.13, 49.39, 50.07, 50.04 |
| **fused single** | **48.461** | **−1.579 / −3.16 %** | 48.82, 48.46, 48.46, 48.46, 48.83 |

**48.461 ms ≤ 49.2 (WIN) and ≤ 48.8 (STRETCH).** Same-session tip 50.040 ms matches
the recorded 50.115 ms tip. (A first A/B read tip 51.38 / fused 50.08 — a foreign
process landed on the GPU mid-run; the clean idle re-run above is authoritative.
`nvidia-smi --query-compute-apps` before every wall A/B — EXPERIENCE measurement trap.)

### Secondary — bf16 B16×128 (verified-idle GPU 3, 0 % pre/post)

| config | median ms | Δ vs tip |
|---|---:|---:|
| tip two-kernel | 13.698 | +0.000 |
| **fused single** | **13.268** | **−0.430 / −3.14 %** |

Improves, no regression (bar: not >3 % regression).

### Microbench (kernel-only, N=8192, `scratch/bench_qknorm_rope_store_fuse.py`)

```
two-kernel   72.70 us
fused        38.87 us   (-33.83 us, +46.5%)   → ×36 layers = -1.22 ms/prefill
correctness vs two-kernel: q/k maxabs 3.125e-2 (≤1 bf16 ULP), v & v_cache 0.0
```

---

## 3. Post-change profile (B16×512, fuse default-on, `scratch/profile_batched_prefill.py`)

```
total GPU self-time 47.931 ms/prefill (8192 tokens)   gemm 91.9% / norm 7.7%
  18.838 ms  deep_gemm sm100_bf16_gemm
  15.591 ms  nvjet_sm100 128x256 2x2 2cta
   6.377 ms  nvjet_sm100 128x256 2x1 2cta
   3.061 ms  cudnn sdpa sm100 flash
   1.899 ms  fused_qknorm_rope_store_kernel<true, 128l, true, __nv_bfloat16>   ← NEW single kernel
   1.810 ms  fused_add_rmsnorm_reg_kernel                                       (residual norm, unchanged)
```

The two prelude kernels (`fused_qknorm_warp` 2.081 + `fused_rope_store_kernel`
1.382 = **3.463 ms**) are gone, collapsed into **1.899 ms** — profile self-time
delta −1.564 ms, matching the −1.579 ms wall.

---

## 4. Gate (acceptance authority)

- `python -m omoe.smoke` → **SMOKE PASS**.
- `python -m omoe.gate 128` (bf16, new default fuse-on) → **GATE PASS**, all 8
  stages. Stage-4 batched-prefill-B16-T128 **507/512 = 99.0 %** — identical to tip
  (no flip). Stage-2 distinct-B16 506/512, stage-5 sgl-fused 99.4 %.
- `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` → **GATE PASS**. Stage-4
  **502/512 = 98.0 %** = byte-identical to the recorded accepted fp8 path (the fuse
  does not fire under fp8: mode auto-downgrades to `rope_store`, which keeps
  FlashInfer qk-norm — EXPERIENCE 2026-07-20 STOP honored).

---

## 5. What shipped / kill switches

- `omoe/kernels/qknorm_rope_store/fused_qknorm_rope_store.cuh` — vendored kernel.
- `omoe/backends/sgl_fused_qknorm_rope_store.py` — JIT wrapper (SGLang `load_jit`
  over the repo `.cuh` via absolute-path cuda_files; module cache at import scope
  so the prebuilt `.so` loads once, not per call).
- `omoe/model.py` — `_bp_sgl_qk_fuse` flag (bf16 default-on when the SGL prelude is
  active) + one branch in `forward_prefill_batched` that calls the single kernel
  when `mode == "full"` and the coherent-residual research path is off. Kill switch
  **`ANE_BP_SGL_QK_FUSE=0`** → falls back to the tip two-kernel path.
- fp8 path, oracle `forward`/`_attn`/`_cos_sin`/`linear` untouched (git diff: no
  frozen def lines changed; 43 insertions / 2 deletions in model.py).
- Benches: `scratch/bench_qknorm_rope_store_fuse.py`, `scratch/ab_qk_fuse.py`.

## 6. Scope / STOP notes

- WIN is bf16 batched-prefill only. fp8 stays two-kernel (FI qknorm + SGL
  rope_store) by design.
- No more juice from this specific fusion: wall −1.579 ms already exceeds the
  microbench-predicted −1.22 ms kernel saving (rest is one-fewer-launch/layer). The
  q/k prelude is now a single 1.899 ms kernel; the remaining non-GEMM tail is
  `fused_add_rmsnorm` 1.810 ms + sdpa 3.061 ms. Reopen the tail only via those
  (separate BACKLOG items), not by re-touching the q/k prelude.

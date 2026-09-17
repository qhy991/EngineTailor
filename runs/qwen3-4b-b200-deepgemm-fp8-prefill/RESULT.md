# RESULT — DeepGEMM dense fp8 GEMM for batched prefill (Qwen3-4B / B200)

**Slug:** `qwen3-4b-b200-deepgemm-fp8-prefill`
**Verdict:** **WIN (MERGED-PARTIAL, opt-in `ANE_FP8_GEMM=deepgemm`, batched-prefill only)**
Date 2026-07-21. Tip `abb1682` (branch `task/qwen3-4b-b200-deepgemm-fp8-prefill`).

## TL;DR

Replacing the accepted rowwise `sgl_per_token_quant_fp8` + `torch._scaled_mm`
fp8 GEMMs with **NVIDIA DeepGEMM block-scaled fp8** (`fp8_gemm_nt`, 1×128 act /
128×128 weight, UE8M0 on SM100) on the **batched prefill path** cuts the primary
wall:

| metric | rowwise (tip) | DeepGEMM | delta |
|---|---|---|---|
| **fp8 B16×512 wall** (graph replay, median-5×9, idle GPU) | **38.939 ms** | **33.680 ms** | **−5.259 ms / −13.5% / 1.156×** |
| fp8 B16×128 wall (secondary) | 10.587 ms | 9.753 ms | −0.834 ms / −7.9% |

- **WIN #1 (≥1.5 ms):** met 3.5× over (−5.26 ms). Stretch **≤37.5 ms absolute** met (33.68 ms). Stretch **≥3% ahead of same-day SGLang fp8** met: SGLang fp8 B16×512 ≈ 39.48 ms (EXPERIENCE 2026-07-20) → omoe **~15% ahead**.
- **WIN #2 (gate):** `ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM=deepgemm python -m omoe.gate 128` → **GATE PASS**, all 8 stages. Stage-1 (B=1) 127/128 = 99.2%; **stage-4 (batched) 502/512 = 98.0%** — 1 step *better* than the tip fp8 path (which FAILS today at 501/512 = 97.9%).
- **WIN #3:** bf16 default path untouched (all deepgemm code gated on `_bp_fp8_dg`, False unless the env is set) — default gate green (see below).
- Secondary **B=1 PP@4k/8k: zero regression** — the B=1 `forward_prefill` keeps the accepted rowwise `_scaled_mm` (see scoping rationale).

## Evidence / bottleneck (step 2)

Scoreboard context: GEMM is ~58% of prefill wall and bf16 GEMM already sits at
~99% of B200 bf16 tensor peak (bf16 tiling STOP'd). The only roofline move is
bitwidth. B200 fp8 tensor peak is ~2× bf16, so the fp8 GEMM kernel itself is the
lever. Microbench (`scratch/bench_deepgemm_fp8.py`, exact Qwen3 projection
shapes) — **GEMM-only**, DeepGEMM vs `_scaled_mm`:

```
M=8192 (B16×512)   dg/smm ratio
  q       4096×2560   0.788
  o       2560×4096   0.876
  gate_up 19456×2560  0.776
  down    2560×9728   0.774
  lm_head 151936×2560 0.813
  TOTAL               0.810   (~19% faster GEMM)
```

fp8 error vs bf16 ref is the same class for both (~0.037–0.041 max-rel) — block
scaling's finer K-granularity offsets the UE8M0 scale rounding.

**Full quant+GEMM** per-layer estimate (`bench_deepgemm_fp8_full.py`, real fused
quant kernels, q/k/v sharing one act-quant): M=8192 **−3.91 ms/prefill**, M=2048
−0.44 ms/prefill. The measured wall win (−5.26 ms) exceeds the projection
because the fused SwiGLU+group-quant down prelude and one-fewer-launch/layer
compound under the captured graph.

## DeepGEMM APIs used + scale/layout contract (WIN req 4)

- **GEMM:** `deep_gemm.fp8_gemm_nt((aq, asf), (bq, bsf), out)` — `nt` = a row-major
  (M,K), b (N,K); computes `a @ b.T` = (M,N) bf16. Same operand layout as the
  HF (out,in) weight the rowwise path already uses.
- **Weight prep (once, in `Qwen3.__init__`):** `per_block_cast_to_fp8(w, use_ue8m0=True)`
  → (N,K) e4m3 + (N/128,K/128) block scale, then
  `transform_sf_into_required_layout(sf, mn=N, k=K, recipe=(1,128,128), is_sfa=False)`
  re-tiles the scale to the B operand's required TMA layout. Cost is offline; it
  duplicates the fp8 projection weights (~one extra fp8 copy, ~4 GB — batched
  path only; rowwise weights retained for B=1/lm_head).
- **Activation quant (per GEMM-input, graph-safe, one fused kernel):**
  `sglang_per_token_group_quant_fp8(x, group_size=128, column_major_scales=True,
  scale_tma_aligned=True, scale_ue8m0=True[, fuse_silu_and_mul=True])`. This
  emits the DeepGEMM-ready column-major/TMA-aligned/UE8M0-packed scale directly
  — **no separate `transform_sf_into_required_layout` at act time**, so the whole
  sequence is device-side and CUDA-graph capturable (JIT compiled during the
  batched-prefill eager warmup on the side stream, before capture). `fuse_silu_and_mul`
  folds `silu(gate)*up` + group-128 quant into ONE pass for the down_proj prelude.
- **Scale contract vs accepted rowwise:** rowwise = one fp32 scale per act row +
  one per weight out-channel (whole-K). DeepGEMM = per-token-per-128-K-group act
  + per-128×128 weight block, scales rounded to UE8M0 (power-of-2) as B200
  block-scaled tcgen05 MMA requires. Finer in K, coarser in the scale mantissa.

## The scoping decision (why batched-only)

Running DeepGEMM on **every** fp8 path first FAILED the standard gate at **stage-1
(B=1) 124/128 = 96.9%** while stage-4 (batched) PASSED at 98.0%. Root cause: B200
block-scaled fp8 forces **UE8M0 scales** (power-of-2), which lose ~½ bit of scale
range vs rowwise fp32 scales; the short B=1 stage-1 prefill is sensitive enough
to flip ~3 extra teacher-forced argmaxes, the long batched shapes are not.

Diagnostic baseline on the same box: **tip rowwise fp8** gives stage-1 99.2% but
stage-4 **97.9% (FAIL today)** — the two paths have *opposite* sensitivities at
the 98% edge. Scoping DeepGEMM to the batched path (B=1 keeps rowwise) therefore
takes the best of both: stage-1 99.2% ✓ AND stage-4 98.0% ✓ — a gate the tip fp8
path does **not** pass today. This is a surgical scope, not a hedge: the primary
target *is* B16×512, and B=1 PP gets zero regression for free.

## Files / variants

- `omoe/backends/fp8_gemm.py`: `dg_available()`, `dg_quantize_weight`,
  `dg_quantize_act`, `dg_mm_prequant`, `dg_linear`, `dg_swiglu_quant_act`
  (+ internal `_load_dg`, `_dg_*`). Generic rowwise functions unchanged.
- `omoe/model.py`: `__init__` builds parallel block-scaled weights + sets
  `self._bp_fp8_dg` when `ANE_FP8_GEMM=deepgemm` (batched, non-CPU);
  `forward_prefill_batched` fp8 branches route q/k/v/o/gate_up/down through the
  `dg_*` helpers when `_bp_fp8_dg`. B=1 `forward_prefill` and lm_head untouched.
- `scratch/bench_deepgemm_fp8.py`, `bench_deepgemm_fp8_full.py`,
  `ab_deepgemm_fp8.py`; logs under `runs/qwen3-4b-b200-deepgemm-fp8-prefill/`.

## Gate numbers (before → after)

```
ANE_PREFILL_GEMM=fp8 ANE_FP8_GEMM=deepgemm  python -m omoe.gate 128  -> GATE PASS
  [1] 127/128=99.2% (B=1, rowwise)   [4] 502/512=98.0% (batched, DeepGEMM)
  all of [2][3][5][6][7][8] PASS     graph decode 2.75 ms/tok
ANE_PREFILL_GEMM=fp8 (tip rowwise, same box)  -> GATE FAIL
  [1] 127/128=99.2%                  [4] 501/512=97.9%  (edge-fragile, prompt-set dependent)
```

## STOP / follow-ups

- lm_head stays rowwise in the batched path (M=16 last-token; negligible GEMM
  benefit, avoids the 151936×2560 weight copy). Reopen only if a longer lm_head M appears.
- B=1 fp8 on DeepGEMM is STOP by UE8M0 scale coarseness (stage-1 96.9%). Reopen
  if DeepGEMM exposes a non-UE8M0 (fp32-scale) SM100 block-scaled path, or if the
  B=1 residual-stack fidelity improves enough to absorb the UE8M0 rounding.
- Merging this to `main` as default-fp8 is an owner decision: it needs the extra
  ~4 GB weight copy and it changes which gate the fp8 path passes.

TASK-DONE qwen3-4b-b200-deepgemm-fp8-prefill

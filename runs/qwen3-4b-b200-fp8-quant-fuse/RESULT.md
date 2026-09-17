# RESULT — fp8 act-quant fusion into norm (qwen3-4b / B200)

**Slug:** qwen3-4b-b200-fp8-quant-fuse
**Verdict:** **MERGED-PARTIAL** (default-ON, kill switch `ANE_BP_FUSED_NORM_QUANT=0`).
Gate-passing, improves every fp8 cell (~1.6–2.5%); the primary B16×512 delta
(~0.68 ms robust) lands just under the strict ≥0.8 ms WIN bar.

## 1. Premise refresh (task Step 1) — FRESH fp8 B16×512 profile on tip

Tip has DeepGEMM default-on (`28616bb`), so the batched fp8 act-quant is
`sglang_per_token_group_quant_fp8` (group-128 UE8M0, TMA-aligned) via
`_dg_quantize_act`, **not** the rowwise `sgl_per_token_quant_fp8` the old
scoreboard profiled. Fresh Kineto (B16×512, 20 iters, idle GPU 1):

| kernel | ms/prefill | class |
|---|---|---|
| deep_gemm sm100 fp8 GEMM ×2 | 11.144 + 9.584 = 20.728 | GEMM (60.8%) |
| cudnn flash SDPA | 2.917 | attn (STOP) |
| **per_token_group_quant_8bit_v2 ×2** | **2.812 + 1.990 = 4.802** | **fp8 quant (OPEN, 14.1%)** |
| FI RMSNorm (qk-norm) | 2.061 | norm (STOP) |
| FI FusedAddRMSNorm (input/post-attn) | 2.018 | norm |
| fused_rope_store | 1.294 | rope (STOP) |
| **total self-time** | **34.106** | |

The quant class is **4.802 ms** — well above the ~1.5 ms STOP floor, so the class
is OPEN. Per-layer there are 4 group-quants: **#1 qkv-input** and **#3 gate_up-input**
read a `fused_add_rmsnorm` output; **#2 o_proj-input** reads attn output (no norm
producer → candidate #2 skip); **#4 down-input** is already the fused
silu+mul+quant. Candidate #1 targets folding #1 and #3.

## 2. Reuse survey (reuse-first)

No CUDA/SM100 kernel emits the DeepGEMM group-128 UE8M0 per-token scale from a
fused norm:
- FlashInfer `fused_add_rmsnorm_quant` / `rmsnorm_quant` emit a **per-tensor
  static** scale `(1,)`; `*_fp4quant` emit NVFP4 block-scale — neither is the
  DeepGEMM contract.
- SGLang `_fused_rmsnorm_fp8_per_token_quant` / `fused_rms_fp8_group_quant` are
  **aiter/ROCm-only** (AMD gfx95).

So candidate #1 = a **vendored** kernel (the proven SGL-JIT `.cuh` surface).

## 3. Correctness de-risk (the decisive probe)

Tip fp8 stage-4 (`batched-prefill-B16-T128`) = **502/512 = 98.0%** — zero margin
(one flip → 97.9% FAIL). The literature (model.py:158) said "the fp8 board keeps
FlashInfer norms; reference-exact norms cost 0.7pp". Probe: forced the SGL
`fused_add_rmsnorm` twin (≤1 ULP from FI — the *best case* a fused kernel can hit)
under fp8 → stage-4 **503/512 = 98.2%** (+1). **The fp8 path is NOT intolerant of
norm changes** — it is razor-edge, and the SGL-norm arithmetic lands slightly
better. This refuted the STOP hypothesis and justified building the kernel.

## 4. The fused kernel

`omoe/kernels/fused_add_rmsnorm_quant/fused_add_rmsnorm_group_quant.cuh`
(+ wrapper `omoe/backends/fused_add_rmsnorm_quant.py`, JIT via SGL `load_jit`):
one block per token (2560 elems, 160 threads × 16), copies SGL
`fused_add_rmsnorm.cuh` verbatim (residual add + fp32 square-sum CTA-reduce + rms,
`kCastXBeforeOutMul=false`), then appends the v2 group-quant. The layout aligns
perfectly: 8 threads/128-group, 20 groups over 5 warps → group amax is an 8-lane
subgroup `reduce_max` = the v2 `THREADS_PER_SUBWARP=8`. Emits **raw fp32 UE8M0
scale** + fp8 xq; the host packs it with `deep_gemm.get_mn_major_tma_aligned_
packed_ue8m0_tensor` (1.58 µs GPU-time under graph — the separable packer beats
hand-packing risk, and raw+pack reproduces the fused scale exactly).

**Bit-exact by construction** vs `[SGL fused_add_rmsnorm → v2 quant]`:
- norm reduction copied verbatim → bf16 normed x byte-identical to the SGL twin;
- amax is order-independent (MAX); scale (`fast_log2_ceil`/`fast_pow2`) and fp8
  cast (`fmul2_rn` + `__nv_cvt_float2_to_fp8x2` SATFINITE E4M3) copied verbatim.

`scratch/check_fused_norm_quant.py` (×3 trials, M=8192): **residual, fp8 xq
(0/20.97M mismatched bytes), and packed scale all bit-exact**.

Folds 71 pairs/prefill (35 input-norm layers 1..35 + 36 post-attn); layer-0 input
norm has no residual add → two-kernel. Gated on `fp8_dg && _prefill_fp8_kv &&
_bp_split_qkv` (all default-on) so the bf16 normed x is consumed by nothing but
the quant. bf16 path and B=1 `forward_prefill` untouched.

## 5. Scoreboard — microbench + e2e wall (dual, task rule)

**Kernel profile (B16×512, self-time ms/prefill):**

| class | fold-OFF (tip) | fold-ON |
|---|---|---|
| FI FusedAddRMSNorm (folded norms) | 2.018 | 0.027 (layer-0 only) |
| per_token_group_quant_8bit_v2 | 4.802 | 3.716 |
| **fused_add_rmsnorm_group_quant (new)** | — | 2.062 |
| **total self-time** | **34.106** | **33.418** (−0.688) |

**e2e wall — same-session interleaved A/B, idle GPU 1, median of rounds:**

| cell | fold-OFF (tip) | fold-ON | Δ |
|---|---|---|---|
| B16×512 (5 rounds ×9) | 34.553 | 33.707 | −0.846 ms (+2.45%) |
| B16×512 (11 rounds ×13) | 34.663 | 33.978 | −0.685 ms; paired median −0.651 |
| B16×512 (7 rounds ×11) | 34.776 | 34.138 | −0.638 ms (+1.83%) |
| **B16×512 robust** | | | **≈ −0.68 ms (~2.0%)** |
| B16×128 (7 ×11) | 10.435 | 10.266 | −0.169 ms (+1.62%) |
| B64×128 (7 ×11) | 35.799 | 35.014 | −0.785 ms (+2.19%) |

Mechanism: removes the bf16 normed-x write+reread (~82 MB/fold) between norm and
quant; the raw→packed scale step (0.11 ms total) is cheaper than that round-trip.

## 6. Acceptance ledger

1. **fp8 B16×512 improve ≥0.8 ms — MISSED.** Robust same-session ~0.68 ms
   (~2.0%); one 5-round sample hit 0.846 but the pooled paired median is
   ~0.65–0.70. Every cell improves (no regression); stretch ≤32.5 ms not met.
2. **`ANE_PREFILL_GEMM=fp8 gate 128` — PASS.** stage-1 127/128 = 99.2%,
   **stage-4 503/512 = 98.2% (+1 vs tip 502)**, all 8 stages green (FA4 default).
3. **bf16 default gate — PASS** (stage-1 99.2%, stage-4 509/512 = 99.4%,
   unchanged — fp8-only). **Negative control CONVICTS** (CONTROL PASS).
4. **Kill switch** `ANE_BP_FUSED_NORM_QUANT=0` (default-ON). Op-level byte-identical
   to an accepted numeric path; guard-clean (frozen `forward`/`_attn`/`_cos_sin`/
   `linear` untouched).
5. Kernels→profile→source mapped above. Files: `omoe/kernels/fused_add_rmsnorm_
   quant/fused_add_rmsnorm_group_quant.cuh` (new), `omoe/backends/fused_add_
   rmsnorm_quant.py` (new), `omoe/model.py` (fold wiring). Bonus: the fold makes
   the recommended `ANE_PREFILL_GEMM=fp8 gate` pass stage-4 with FA4 default.

## 7. Why MERGED-PARTIAL (not full WIN, not STOP)

The only OPEN quant seam (o_proj-input) has no norm producer, and down-input is
already fused — so ~0.68 ms is the fold's ceiling from the two norm-reading quants.
It is a real, gate-passing, all-cells improvement below the strict bar: merge
default-ON with a kill switch (consistent with the fp8-epilogue-numerics /
bf16-gemm-tail MERGED-PARTIAL precedent). **Reopen to cross 0.8 ms:** emit the
packed UE8M0 layout directly (saves the 0.11 ms packer → ~0.79) or find a
consumer seam for the o_proj-input quant.

## Cost
wall ~123 min spawn→done; candidates 1 (+1 probe); gate runs: fp8 ×2 (fold, control),
bf16 ×1, plus the tip baseline + probe. op-check ×3 trials bit-exact.

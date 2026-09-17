# RESULT — qwen3-4b-b200-bf16-gemm-tail

**VERDICT: MERGED-PARTIAL.** Two bf16-only batched-prefill levers merged and
gate-verified, worth **−0.72 ms (−1.4%)** at B16×512 and **−0.50 ms (−3.6%)** at
B16×128. The task's **≤49.5 ms wall bar is NOT met** (50.115 ms achieved), so this
is not a WIN. The task's *premise* — "~3 ms remains, almost all in GEMM tiling /
split qkv" — is **falsified by measurement**; see §5.

Target: Qwen3-4B, 1× B200, bf16 batched prefill B16×512 median wall.

---

## 1. Headline numbers (same session, uncontended GPU)

Interleaved base/new rounds, 5 rounds each, every round a median of 9 reps
(`scratch/bench_batched_prefill.py --repeats 9`), alternating configs so clock
and thermal drift hit both equally.

| shape | tip baseline | new default | delta | bar |
|---|---|---|---|---|
| **B16×512** | **50.834 ms** | **50.115 ms** | **−0.719 (−1.41%)** | ≤49.5 → **MISS** |
| B16×128 | 13.747 ms | 13.246 ms | −0.501 (−3.64%) | ≤+3% regression → **PASS** |

Per-round B16×512 — the new default is faster in **5/5 rounds**, so the sign is
not noise even though the magnitude sits near the per-round spread:

| round | base | new |
|---|---|---|
| 1 | 50.989 | 49.372 |
| 2 | 50.834 | 50.153 |
| 3 | 51.636 | 50.115 |
| 4 | 50.674 | 49.979 |
| 5 | 50.678 | 50.514 |

> **Measurement hygiene — this matters for reading the task premise.** The first
> pass of this work ran on GPU 3, which turned out to have two foreign processes
> on it (one holding 137 GB); `flock` did not exclude them. Those readings had
> ±0.7 ms of noise plus 33 ms/97 ms outliers and are discarded. Everything above
> was re-measured on GPU 1 (idle, 0 MiB, sole tenant). The clean tip baseline is
> **50.83 ms**, *not* the ~50.2 ms a contended single-shot suggested.

## 2. Verification (acceptance authority)

Guard runs first, on **committed** state — a gate re-run on a dirty worktree
proves nothing.

| check | result |
|---|---|
| `orchestrate/guard.py` | **PASS** — judges/oracle untouched (`forward`, `_attn`, `_cos_sin`, `linear` AST-identical) |
| `python -m omoe.smoke` | **PASS** |
| `python -m omoe.gate 128` (new default) | **GATE PASS** — all 8 stages; [1] 127/128=99.2%, [4] batched-prefill 506/512=**98.8%**, [6] "Paris" ✓; decode 2.69 ms/tok |
| `python -m omoe.gate 128 --negative-control` | **CONTROL PASS** — the gate convicts broken kernels |
| `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128` | **GATE PASS** — [4] 502/512 = **98.0%**, byte-for-byte the recorded accepted fp8 path (fp8 untouched, as required) |
| kill switches off (`ANE_BP_SGL_ADD_NORM=0 ANE_BP_MERGED_QKV=0`) | **GATE PASS** — [4] 507/512 = 99.0%, exactly the recorded tip |

New default costs 1 top-1 flip vs tip at stage 4 (507→506 of 512), far above the
98% bar and inside the same faithful class.

## 3. What was changed

Both default-on for **bf16 batched prefill only**, both with kill switches;
`omoe/model.py`.

**(1) `ANE_BP_SGL_ADD_NORM=1` — SGL JIT `fused_add_rmsnorm`.** After the SGL
qk/rope prelude and the DeepGEMM SwiGLU epilogue landed, FlashInfer's
`fused_add_rmsnorm` was the largest remaining non-GEMM kernel (2.58 ms of a
51 ms prefill, 72 calls). SGLang ships a JIT twin with an identical in-place
contract — a drop-in.

- Micro (`scratch/bench_add_rmsnorm_backends.py`, M=8192×H=2560): FlashInfer
  0.0321 ms (3920 GB/s) → SGL 0.0270 ms (4662 GB/s) = **−0.367 ms/prefill**.
- Numerics — same faithful class, not a widening: vs the fp32 reference **both**
  backends give out maxabs `3.125e-02` and residual maxabs **`0.0`**. The
  residual stream is bit-exact, so nothing accumulates across the 36 layers.
- Scoped to bf16: fp8 keeps the FlashInfer stack, because EXPERIENCE 2026-07-20
  showed fp8 stage-4 top-1 is sensitive to the residual-norm backend.

**(2) `ANE_BP_MERGED_QKV=1` — one QKV GEMM, strided views, no copy.**

This is **not** a retry of the STOPPED packed-qkv retile — **the precondition
flipped.** Split-QKV won on 2026-07-17 because FlashInfer's `fused_rmsnorm`
did `reshape(-1, D)` on its input, so a strided `(N,H,D)` view forced a per-head
copy. The SGL prelude merged on 2026-07-20 *replaced that consumer*, and both SGL
kernels take **independent symbolic q/k/v row strides**
(`TensorMatcher(...).with_strides({Sq, D, 1})`); `qknorm.cuh` even pre-offsets k
by `-num_qo_heads*head_dim`, i.e. it is written *for* the fused layout. So the
strided views are free, and merging recovers the narrow-N tiling loss (k/v at
N=1024 run ~1039 TF/s vs q's ~1625 TF/s).

- Micro (`scratch/bench_merged_qkv_gemm.py`, M=8192, K=2560): split 3 GEMMs
  0.1677 ms → merged 0.1615 ms = **−0.22 ms/prefill**.
- **The copy is the whole story:** merged + 3× `.contiguous()` costs 0.2783 ms
  = **+4.2 ms/prefill** — the copy costs 13× what the merge saves. This lever
  exists *only* because every downstream consumer is stride-safe.
- Downstream SDPA on strided q/k/v: output **bit-identical** (maxabs 0.0) and
  0.0841 vs 0.0867 ms — no penalty.
- Numerically identical to split-QKV: `qkv_w` is the row-cat of `q_w/k_w/v_w`,
  so it is the same GEMM decomposition on the same values.

## 4. Post-change profile — which kernel moved

`scratch/profile_batched_prefill.py --batch 16 --input-len 512`, GPU self-time
ms/prefill.

| kernel | before | after | delta |
|---|---|---|---|
| FlashInfer `FusedAddRMSNormKernel` | 2.576 | — | **−2.576** |
| SGL `fused_add_rmsnorm_reg_kernel` | — | 1.850 | +1.850 |
| → *net residual-norm* | | | **−0.726** |
| `nvjet ... 2x2` (q, o_proj, down_proj) | 18.549 | 15.967 | −2.582 |
| `nvjet ... 2x1` (was k/v; now merged qkv) | 4.213 | 6.541 | +2.328 |
| → *net QKV merge* | | | **−0.254** |
| `deep_gemm sm100_bf16_gemm_impl` (gate_up+SwiGLU) | 18.940 | 19.413 | +0.473 (path unchanged — run variance) |
| cudnn sdpa | 3.031 | 3.110 | +0.079 |
| SGL `fused_qknorm_warp` | 2.050 | 2.081 | +0.031 |
| SGL `fused_rope_store_kernel` | 1.360 | 1.382 | +0.022 |
| **total GPU self-time** | **51.071** | **50.696** | **−0.375** |

Two readings worth keeping:

- The merged QKV GEMM **moves from the 2×2 to the 2×1 cluster tile**. Folding q
  (N=4096) in with k/v to N=6144 makes cuBLAS pick the narrower cluster config,
  which eats most of the tiling win — the same cluster-limit behaviour EXPERIENCE
  already recorded for the DeepGEMM body. Net is still −0.25 ms, but this is why
  the merge returns 0.25 and not the ~2 ms a naive FLOP argument predicts.
- **The profiler's coarse buckets over-count `gemm`.** Its substring match puts
  `cudnn_...sdpa_sm100_...` (matches `sm100`) and FlashInfer's
  `kernel_cutlass_...fused_add_rmsnorm` (matches `cutlass`) into the GEMM bucket.
  Real GEMM at B16×512 is **~42.6 ms of 51.1 (83%)**, not the 93% the bucket
  printed. The apparent "gemm −2.28 / norm +1.88" swing in the after-profile is
  this artifact: SGL's norm kernel is not cutlass-named, so it re-buckets.

## 5. Why the bar was missed — the task premise is falsified

The task attributed the ~3 ms gap to SGLang to "**GEMM tiling / split qkv**".
Per-role measurement (`scratch/bench_prefill_gemm_roles.py`, M=8192) says
otherwise — **every GEMM role is already at hardware peak**:

| role | K | N | ms | TF/s | ms/prefill |
|---|---|---|---|---|---|
| q | 2560 | 4096 | 0.1057 | 1625 | 3.80 |
| k, v | 2560 | 1024 | 0.0413 ea | 1039 | 2.98 |
| **qkv (merged)** | 2560 | 6144 | 0.1615 | **1596** | 5.81 |
| o_proj | 4096 | 2560 | 0.1141 | 1506 | 4.11 |
| gate_up | 2560 | 19456 | 0.4917 | **1660** | 17.70 |
| down_proj | 9728 | 2560 | 0.2729 | 1495 | 9.82 |

Everything except the narrow k/v runs at **1495–1660 TF/s**, which is the bf16
ceiling this box reaches (EXPERIENCE independently measured 1487–1677 TF/s =
92% of the ideal-FLOP roofline). The *entire* split-vs-merged qkv opportunity is
**0.22 ms**, and I captured it. There is no ~3 ms of GEMM tiling to recover.

So the residual vs SGLang is **not** a GEMM problem. After these merges the
non-GEMM tail is: qknorm 2.08 + rope_store 1.38 + add_norm 1.85 + sdpa 3.11 ≈
8.4 ms, all already SGLang's own kernels or cudnn at ~89% of causal roofline.
Closing the rest needs **custom fused kernels** — which is BACKLOG **B3**, and
B3 is explicitly flagged as an owner decision to widen scope beyond reuse-first.

## 6. JUDGE — MERGED-PARTIAL, and STOP on the GEMM-tiling premise

**Merged** (both levers, default-on, gate-verified, fp8 untouched, kill switches
present). **STOP** on "close the bf16 tail by GEMM tiling": the lever is measured
at 0.22 ms against a ~1.3 ms shortfall to the bar, and the GEMMs are at peak.

**What would reopen it:**
- A cuBLAS/CUTLASS path that keeps the merged N=6144 QKV GEMM on the **2×2**
  cluster tile instead of dropping to 2×1 (an explicit CUTLASS tile/cluster
  choice, or a `cublasLt` heuristic override). The 2×2→2×1 downgrade is
  currently eating most of the merge win — worth ~1–2 ms if it can be pinned.
- An owner decision to dispatch **BACKLOG B3** (custom non-GEMM fusion,
  ~10% ceiling), which is where the remaining ~8 ms actually lives.
- A DeepGEMM release whose dense body reaches cuBLAS parity on this shape
  (currently STOP, cluster 2×1 vs nvjet 2×2 — and note the merged QKV just hit
  the *same* cluster limit from the cuBLAS side, which is corroborating evidence
  that this is a shape/cluster issue, not a library issue).

**Not retried** (STOP in EXPERIENCE, preconditions unchanged): fp8+SGL qk-norm,
fp8 GEMM backend swap, DeepGEMM body re-tune, `sgl_kernel.fused_qk_norm_rope`
(precision-dead for the prefill k head).

## 7. Repro

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate sglang
export CUDA_VISIBLE_DEVICES=1   # verify the GPU is actually idle first

python orchestrate/guard.py "$(git rev-parse --abbrev-ref HEAD)" --worktree .
python -m omoe.smoke
python -m omoe.gate 128
python -m omoe.gate 128 --negative-control
ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128

# wall A/B (alternate the two configs; do not trust a single shot)
ANE_BP_SGL_ADD_NORM=0 ANE_BP_MERGED_QKV=0 \
  python scratch/bench_batched_prefill.py --batch 16 --prefill-len 128,512 --repeats 9
python scratch/bench_batched_prefill.py --batch 16 --prefill-len 128,512 --repeats 9

# evidence
python scratch/bench_add_rmsnorm_backends.py --m 8192
python scratch/bench_merged_qkv_gemm.py --m 8192
python scratch/bench_prefill_gemm_roles.py --m 8192
python scratch/profile_batched_prefill.py --batch 16 --input-len 512
```

Variants kept with VERDICT docstrings: `fused_add_rmsnorm_sgl` (model.py),
the `merged_qkv` branch in `forward_prefill_batched`, and the four scratch
benches above.

# RESULT — down_proj epilogue + residual add + next RMSNorm (Qwen3-4B / B200)

**VERDICT: STOP.** The task's WIN — folding `residual += delta` **and the next
RMSNorm** into the `down_proj` GEMM store epilogue — is **architecturally
impossible** on SM100 for this shape. Best-effort PARTIAL (the enabling
DeepGEMM-down swap, which *is* reachable and gate-clean) converts to **−0.06 ms
e2e (noise)**. Both bars in §1.WIN are addressed: no ≤tip−0.8 ms win exists;
the STOP is backed by the kernel's own SASS-level static assertion plus a
measured partial well under the 0.3 ms the spec anticipated.

Target: bf16 batched prefill **B16×512**, Qwen3-4B tip `main`, idle B200 (GPU 1).

---

## 1. Baseline & headroom (measured, same session)

`scratch/bench_batched_prefill.py --batch 16 --prefill-len 512` (idle GPU 1):
**tip = 50.3 ms** (matches the merged deepgemm-body-default-on baseline 50.27 ms).
WIN bar = ≤ **49.5 ms** (tip − 0.8 ms).

Kineto kernel breakdown (`scratch/profile_batched_prefill.py`, B16×512, GPU
self-time **51.16 ms**):

| bucket | ms | % |
|---|---|---|
| gemm | 45.49 | 88.9 |
| **norm** | **4.12** | **8.1** |
| rope | 1.36 | 2.7 |
| copy/elementwise + other | 0.19 | 0.4 |

The `norm` bucket splits into `fused_qknorm_warp` (2.19 ms, Q/K norm — *not* my
target) + **`fused_add_rmsnorm_reg_kernel` 1.94 ms** (all 73 residual add+norm
sites) + rmsnorm 0.02 ms. Of that 1.94 ms, only the **36 down_proj→next
`input_layernorm` boundaries** are in scope ≈ **0.95 ms**. So the *entire*
add+norm slice this task can touch is ~0.95 ms — the WIN bar (0.8 ms) demands
deleting ~85% of it with zero added cost.

The down_proj GEMM is a **cuBLAS `nvjet`** kernel (`linear` = torch.mm); the
already-merged SwiGLU fusion is the DeepGEMM kernel.

---

## 2. Why the RMSNorm cannot live in the down_proj epilogue (SASS/roofline STOP)

**The WIN requires a full-row reduction the GEMM's store pipeline cannot host.**

RMSNorm over hidden `N=2560` needs, per output row *m*:
`rms = sqrt(Σ_n (residual+delta)[m,n]² / N + eps)` — a reduction over **all 2560
columns** of the row, *before* any element can be normalized and stored.

On SM100 (tcgen05), the GEMM output tile lives in **TMEM**, which is physically
**128 lanes × ≤512 fp32 columns**. This is not a soft limit — it is the patched
DeepGEMM kernel's own compile-time assertion:

```
include/deep_gemm/impls/sm100_bf16_gemm.cuh:107
  DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512,
                   "Invalid tensor memory columns");
```

`kNumTmemCols` is derived from `BLOCK_N` (the N-tile each CTA accumulates). For
`N=2560 > 512`, the N dimension is necessarily tiled across **≥5 CTAs** — no
single CTA ever holds a full output row in its accumulators. Even 2-SM
cooperative mode (`Allocator2Sm`) only doubles the reach to 1024 < 2560. So the
row-reduction the RMSNorm needs **spans CTAs**, and a store epilogue has no
cross-CTA barrier: it writes its own N-tile and exits.

**Contrast with the merged SwiGLU epilogue (why that one worked):** `silu(gate)*up`
is **element-local** — gate and up are co-located in the *same* accumulator tile
by the offline interleave, so the epilogue computes each output element from data
it already owns. RMSNorm is **row-global**. Element-local pointwise fuses into a
GEMM epilogue; a cross-column reduction does not. This is the general boundary.

**The only structure that could compute it — the "two-phase" split-reduction —
loses:** pass-1 CTAs atomic-add partial Σx² into an `[M]` scratch (still writing
the residual tile), a grid barrier, then pass-2 re-reads the full residual `[M,N]`
to normalize. That is *more* HBM traffic and a serialized grid dependency versus
the **existing single `fused_add_rmsnorm`** kernel, which already does add+norm in
one contiguous-row pass. There is no version of the norm fold that beats today's
default.

---

## 3. Best-effort PARTIAL — the reachable levers, measured

### 3a. Fold only the residual ADD into the epilogue (norm stays a separate kernel)
The residual add *is* element-local and tileable, so a `store_cd_add` epilogue is
architecturally possible. Traffic ceiling, per layer (`M·N` = 41.9 MB @ ~7 TB/s ≈
6 µs):

| path | HBM traffic |
|---|---|
| today: down writes delta; `fused_add_rmsnorm` reads delta+res, writes res+normed | 5·MN |
| add-in-epilogue: down reads res, writes res (no delta); `rmsnorm` reads res, writes normed | 4·MN |

Saving ≈ **1·MN write/layer ≈ 0.22 ms** across 36 layers — **below the 0.8 ms bar
by 4×**, and it requires threading a *second input tensor* (the residual) + its TMA
descriptor through DeepGEMM's host launch (the SwiGLU patch needed none — it only
reordered a weight). High plumbing cost, sub-0.3 ms ceiling → not built.

### 3b. Enabling swap: down_proj cuBLAS → DeepGEMM dense (bit-exact) — MEASURED
Any epilogue on down_proj first needs down on a header-JIT GEMM. Surprisingly,
DeepGEMM dense bf16 is **faster than cuBLAS** at the down shape (unlike the
gate_up shape, where it caps at 0.96×), and **bit-exact** (max_err = 0.0):

`scratch/bench_down_gemm_only.py` (M=8192,K=9728,N=2560, 3 trials):
`cuBLAS 0.29–0.33 ms/layer` vs `DeepGEMM 0.27–0.28` → ~0.4–0.6 ms faster ×36.

Wired as opt-in `ANE_BP_DG_DOWN=1` (`model._bp_down_proj`, per-M correctness
probe, default OFF). **e2e it does not convert:**

`scratch/bench_dg_down_paired.py` — paired *same-process* B16×512, 4 rounds,
median-of-9 each (cancels cross-process load drift):

| | median-of-medians |
|---|---|
| off (cuBLAS down) | **50.68 ms** |
| on (DeepGEMM down) | **50.62 ms** |
| **Δ** | **−0.06 ms (noise)** |

The isolated ~0.5 ms edge is swamped by pipeline overlap — the same *"installed
GEMM reuse does not convert e2e"* result recorded in EXPERIENCE 2026-07-14
(decode GEMM headroom STOP). The −0.5/−0.8 ms seen in early *cross-process* runs
was load noise, not signal; the controlled paired A/B is flat.

**Gate (ANE_BP_DG_DOWN=1), CUDA_VISIBLE_DEVICES=1 — GATE PASS:**
```
[1] PASS top-1 127/128 = 99.2%   [2] distinct-B16 508/512 = 99.2%
[3] distinct-B64 2035/2048 = 99.4%   [4] batched-prefill-B16-T128 506/512 = 98.8%
GATE PASS
```
So the swap is correct and merge-safe, just not a win. Kept as a documented
opt-in probe (default OFF) — the enabling substrate a future add-epilogue would
build on — per the never-delete-a-variant rule.

---

## 4. Decision

- **WIN (norm fold): impossible** — §2, grounded in the kernel's own
  `kNumTmemCols ≤ 512` assertion vs N=2560.
- **PARTIAL (add fold): ~0.22 ms ceiling, not built** — §3a, below bar, hard TMA
  plumbing.
- **PARTIAL (DeepGEMM-down enabling swap): measured −0.06 ms e2e, GATE PASS** —
  §3b, bit-exact, kept default-OFF as `ANE_BP_DG_DOWN`.

**What would reopen it:** a hidden dim ≤ 512 (single-tile row → in-epilogue
reduction becomes legal), or a fundamentally different engine layout where the
next QKV read and the norm can be co-scheduled so the norm's HBM round-trip is
hidden rather than deleted (task lever 3, documented not measured).

---

## 5. Recipes consulted
- `gemm-swiglu-epilogue-fusion` (WIN) — HELD as the *method* (header-JIT DeepGEMM
  epilogue) but its precondition "output is an **element-local** gated pointwise"
  is exactly what RMSNorm violates; that's the whole STOP.
- `residual-add-norm-fusion` (CONDITIONAL) — HELD: add+norm is already ONE fused
  kernel on this path (`fused_add_rmsnorm`); no further non-epilogue fusion left.
- `header-jit-source-fusion` (WIN/method) — HELD as substrate for §3b.
- `epilogue-transcendental-lowering` — N/A (no transcendental in add+norm epilogue).

New recipe drafted: `recipes/rmsnorm-epilogue-tmem-reduction-limit.md` (ANTI).

## 6. Files
- `omoe/model.py` — opt-in `ANE_BP_DG_DOWN` + `_bp_down_proj` (default OFF, VERDICT).
- `scratch/bench_down_epilogue_trade.py`, `bench_down_gemm_only.py`,
  `bench_dg_down_paired.py` — the measurements above.
- `recipes/header-jit-source-fusion.md` + `INDEX.md` — fixed pre-existing schema
  break (`verdict: WIN (method)` → `WIN`) so smoke is green.

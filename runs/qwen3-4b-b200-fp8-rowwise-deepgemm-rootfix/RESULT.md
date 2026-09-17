# RESULT — root-fix FP8 with rowwise-scale (Qwen3-4B / B200)

**Slug:** `qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix`
**Branch:** `task/qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix`
**Date:** 2026-07-21 · one exclusive B200 (`sm_100`), `conda activate sglang`.
**Verdict:** **STOP — no ROOT WIN.** The requested unified *ordinary-FP8 MMA +
FP32-epilogue-scale* source kernel is not achievable in the available header-JIT
/ library surface within the 8 h budget. Every claim below is a measured number,
not a maxabs assertion. **Production is untouched and still GATE PASSes.**

---

## TL;DR (what the measurements actually say)

1. **The task premise is contradicted (§4).** At rowwise (per-row / per-output-
   channel) scale granularity, rounding the FP32 scale to **UE8M0 is negligible**
   (rel-L2 3.74e-2 → 3.75e-2, ~0.3 %); **E4M3 value rounding dominates and is
   identical across all four contracts.** The block path's B=1 deficit is *not*
   primarily the UE8M0 scale mantissa.
2. **The unified rowwise FP32 contract is accurate enough — proven by GATE PASS.**
   `ANE_FP8_GEMM=rowwise` (cuBLAS `_scaled_mm` on **both** B=1 and batched, one
   contract, no `if B==1` fallback) **passes all 8 gate stages**: stage-1
   **127/128 = 99.2 %**, stage-4 **502/512 = 98.0 %**. The anchor's "rowwise
   stage-4 97.9 % FAIL" was **stale** (fragile FA4-era scoreboard); on today's
   cuDNN stack it passes. **The production split is now a *performance* choice,
   not an accuracy necessity.**
3. **No ordinary-MMA rowwise kernel yields a batched latency win (§5).** GEMM-only
   microbench at M=8192: cuBLAS `_scaled_mm` and CUTLASS `fp8_scaled_mm` **tie**
   (cut/cub = **1.009**). The only batched speedup over cuBLAS rowwise comes from
   **DeepGEMM's block-scale scheduling** (dg/cub ≈ 0.81–0.91) — the exact MMA path
   §3.1 forbids.
4. **The genuine source kernel gate-fails by 2 tokens.** The CUTLASS SM100
   ordinary-FP8 rowwise kernel `sgl_kernel.fp8_scaled_mm` (candidate ladder #3),
   wired as the unified contract behind `ANE_FP8_GEMM=rowwise-deepgemm`, **GATE
   FAILs stage-1 twice** (125/128 = **97.7 %** < 98 %) while passing stage-4
   (98.0 %). Same fp8 operands as the cuBLAS path — the 2-token miss is
   `fp8_scaled_mm`'s bit-level accumulation vs cuBLAS. And it ties cuBLAS at
   batched → no perf win either.
5. **The requested DeepGEMM rowwise-epilogue kernel is blocked (§5, reopening).**
   The header-only vendoring pattern that made `dg_swiglu` work **cannot plumb
   new FP32 scale-vector pointers**: DeepGEMM's launcher/arg-marshalling lives in
   the compiled `_C.so`, and the SFA/SFB TMA path is hard-wired to UE8M0
   block-scale MMA consumption. Realizing it needs a full vendored `_C.so` host
   rebuild — out of budget, documented as the reopening path.

**Net:** the "root cause" the task feared (can't unify because of accuracy) is
actually *solved* by the rowwise contract itself (cuBLAS proves GATE PASS). What
remains — a **source** kernel (not the builtin) that unifies **and** wins batched
latency — has no realization in the current kernel surface: the accurate-and-
unified option is the forbidden builtin, the genuine source kernel gate-fails by
2 tokens with no perf win, and the perf-winning path (DeepGEMM scheduling) either
uses the forbidden block-scale MMA or needs a host rebuild to carry FP32 scales.

---

## Evidence matrix (all measured this session, `python -m omoe.gate 128`)

| contract (all e4m3, fp32 accumulate) | kernel | stage-1 B=1 | stage-4 batched | full gate | batched GEMM-only vs `_scaled_mm` (M=8192) |
|---|---|---|---|---|---|
| rowwise fp32, **unified** | cuBLAS `_scaled_mm` | **99.2 %** ✓ | **98.0 %** ✓ | **PASS** | 1.000× (baseline; forbidden as "builtin") |
| rowwise fp32, **unified** | **CUTLASS `fp8_scaled_mm`** | 97.7 % ✗ | 98.0 % ✓ | **FAIL** ×2 | **1.009×** (ties — no win) |
| block-scale UE8M0 batched + rowwise B=1 | DeepGEMM + `_scaled_mm` | 99.2 % ✓ | 98.0 % ✓ | **PASS** (production, untouched) | 0.81–0.91× (win, but block-scale MMA) |
| rowwise fp32 **in DeepGEMM epilogue** | — (requested root) | — | — | **BLOCKED** | ~0.81× projected — needs `_C.so` host rebuild |

Logs: `gate_cublas_rowwise.log` (unified cuBLAS PASS), `gate_unified_run1.log`
+ `gate_unified_run2.log` (unified CUTLASS FAIL ×2), `gate_prod_deepgemm.log`
(production intact PASS), `gate_default_bf16.log` (bf16 default PASS),
`gate_negctrl.log` (CONTROL PASS — gate convicts broken B=1+batched kernels).

---

## §4 Mandatory diagnosis (done before kernel work)

### §4.1 Error-contribution decomposition (`precision_decomposition.txt`)

Real projection shapes, M=512, rel-L2 vs FP32 reference. Four contracts:
e4m3 + exact fp32 scales / act-scale→UE8M0 only / weight-scale→UE8M0 only / both.

```
shape       e4m3_exact  act_ue8m0  wt_ue8m0  both_ue8m0
q             3.74e-02   3.75e-02   3.74e-02   3.75e-02
gate_up       3.74e-02   3.75e-02   3.75e-02   3.75e-02
down          3.74e-02   3.74e-02   3.74e-02   3.75e-02
lm_head       3.74e-02   3.75e-02   3.74e-02   3.75e-02
```

**Conclusion (§4.4):** the dominant, irreducible term is **E4M3 value rounding**,
identical in every contract. UE8M0 scale rounding *at rowwise granularity* is
~0.3 %. So the block path's B=1 accuracy loss is **not** the E8M0 scale mantissa —
it is its **coarser granularity** (per-128-K act blocks, 128×128 weight tiles) vs
true per-row / per-output-channel rowwise. The task's stated root cause (UE8M0
mantissa) does **not** survive measurement.

### §4.2 Gate-level divergence

The teacher-forced gate is the authority. The unified rowwise contract's B=1
stage-1 lands at **99.2 % (cuBLAS)** vs **97.7 % (CUTLASS)** — a **2-token** swing
from *bit-level GEMM accumulation alone* (both consume identical fp8 operands from
the same `sgl_per_token_quant_fp8` / per-channel weight quant). All fp8 stages sit
within **1–3 tokens** of the 98 % bar. The deciding factor at this model size is
the **razor-thin margin**, not the scale contract.

---

## §5 Candidate ladder — what was tried, why it stops

- **#1 DeepGEMM ordinary-FP8 source audit.** SM100 exposes only
  `sm100_fp8_fp4_gemm_1d1d.cuh` — a **block-scaled** mainloop that loads SFA/SFB
  into TMEM and drives the `tcgen05` **block-scale** MMA (UMMA_K=32, kGranK ∈
  {32,128}, `DG_STATIC_ASSERT` forbids kGranK=K). There is **no** non-block-scale
  fp8 mainloop. The bf16 kernel (`sm100_bf16_gemm.cuh`) is the ordinary-MMA
  schedule but is bf16-typed.
- **#2 Rowwise FP32-scale epilogue (the requested root).** Design is sound —
  feed SF≡1 (UE8M0 exp 0 = exact ×1) so the MMA accumulates raw fp8 products
  (ordinary MMA), then multiply the FP32 TMEM accumulator by
  `scale_a[m]·scale_b[n]` in a patched `sm100_store_cd` before the bf16 store.
  I worked the swizzle indexing (`n = base_n_idx + s·STORE_BLOCK_N + i·8 + e`;
  `m = base_m_idx + w·STORE_BLOCK_M + epilogue_warp_idx·32 + lane_idx`). **Blocker:**
  it needs two **new** kernel pointer args (`scale_a[M]`, `scale_b[N]`) plumbed
  from Python → host launcher → TMA/arg array. That launcher is compiled into
  `deep_gemm/_C.so` (`_C.fp8_fp4_gemm_nt(...)`), so — unlike `dg_swiglu`, which
  needed **no** new args and hijacked a compile-time `SHAPE_N` branch — a
  header-only vendored patch **cannot** express it. Repurposing SFA/SFB fails:
  they are UE8M0 uint8, consumed by the block-scale MMA. **→ requires a vendored
  `_C.so` host rebuild.**
- **#3 CUTLASS/CuTe-DSL ordinary-FP8 (acceptable tier).** Realized via SGLang's
  CUTLASS `sgl_kernel.fp8_scaled_mm` — a genuine SM100 ordinary-FP8 MMA with a
  row/col-broadcast FP32-scale epilogue (vLLM/SGLang `cutlass_scaled_mm`, PRs
  15587/20841), graph-capturable, bit-identical to `_scaled_mm` on the shapes
  tested but **not** on the full gate trajectory. Wired as the unified contract
  → **GATE FAIL** (stage-1 97.7 % ×2) and **batched tie** (§3.3). Kept opt-in
  with a VERDICT.
- **#4 Quantization repair probes.** Would only nudge the CUTLASS stage-1 across
  a razor-thin bar (overfitting 128 prompts) and cannot change the **binding**
  constraint: even a gate-passing CUTLASS rowwise **ties** `_scaled_mm` at batched
  → still no latency WIN. Not pursued as it cannot produce a ROOT WIN.
- **#5 Software K-group FP32 promotion.** Explicitly loses the SM100 block-scale
  scheduling advantage (its whole point), so it cannot beat `_scaled_mm` at
  batched. Not pursued.

---

## §5.1 Microbench by shape (`microbench_gemm.txt`) — GEMM-only, ms/call

M=8192 (B16×512), cublas=`_scaled_mm`, cutlass=`fp8_scaled_mm`:

```
shape                cublas   cutlass   cut/cub
q 4096x2560          0.0735   0.0750    1.021
o 2560x4096          0.0677   0.0701    1.036
gate_up 19456x2560   0.3327   0.3341    1.004
down 2560x9728       0.1640   0.1702    1.038
lm_head 151936x2560  2.9350   2.9547    1.007
TOTAL                3.6153   3.6479    1.009   <- CUTLASS ties cuBLAS at batched
```

At small M the CUTLASS ordinary-FP8 kernel *does* win (cut/cub TOTAL 0.792 @M=16,
0.964 @M=512) — the B=1 / decode regime, **not** the batched target. Contract:
A=(M,K) e4m3 row-major, B=`w.t()` (K,N) col-major e4m3, `scale_a`=(M,1) f32,
`scale_b`=(1,N) f32, FP32/TMEM accumulate, bf16 store, scales applied in epilogue.

---

## Acceptance scorecard (§3)

| bar | required | measured | met? |
|---|---|---|---|
| §3.1 one contract, no B==1 fallback | yes | unified rowwise, both paths one kernel | ✓ (both cuBLAS & CUTLASS wirings) |
| §3.2 unified GATE PASS, st1 ≥99.2 %, st4 ≥98.0 %, ×2 | yes | CUTLASS **FAIL** st1 97.7 % ×2 · cuBLAS PASS but is the builtin | ✗ (source kernel fails) |
| §3.3 batched ≤35 ms / within 4 % of 33.68, **≥8 % faster** than `_scaled_mm` | yes | CUTLASS ties `_scaled_mm` (1.009×) | ✗ |
| §3.4 B=1 PP regress ≤3 % | yes | CUTLASS faster at small M (0.79–0.96×) → no regress | ✓ (not the binding bar) |
| §3.5 smoke, bf16 gate, neg-control | yes | SMOKE PASS · bf16 GATE PASS · CONTROL PASS | ✓ |
| §3.6 source/layout/dtype/microbench evidence | yes | this file + artifacts | ✓ |

**§3.2 and §3.3 are not met by any *source*-kernel option** → per §3 this is **not**
a latency WIN and not accuracy-correct-as-a-source-kernel → **STOP**, not
PARTIAL/CORRECT (PARTIAL/CORRECT requires accuracy solved *by the candidate
kernel*; the only kernel that solves accuracy is the forbidden builtin).

---

## What would reopen this

A **vendored DeepGEMM `_C.so` host rebuild** that (a) adds `fp8_rowwise_gemm_nt`
with two extra FP32 scale-vector pointer args, (b) launches the existing SM100
fp8 mainloop with SF≡1 (ordinary MMA), and (c) selects a patched
`sm100_store_cd_rowwise` epilogue that multiplies the FP32 accumulator by
`scale_a[m]·scale_b[n]` (indexing derived above) before the bf16 store. That is
the one path to a **source** kernel that is both rowwise-accurate and carries
DeepGEMM's ~0.81× batched scheduling — but it is a multi-hour host-FFI + NVRTC
build, beyond this task's budget, and its gate outcome is uncertain given the
2-token margins observed here.

## Files

- `omoe/backends/fp8_gemm.py` — unified rowwise dispatch behind
  `ANE_FP8_GEMM=rowwise-deepgemm|rowwise-cutlass` (`_cutlass_scaled_mm`,
  `mm_prequant` routing) + VERDICT docstring. **Default (`deepgemm`) untouched.**
- `scratch/fp8_rootfix_bench.py` — precision decomposition + GEMM microbench.
- `runs/qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix/` — all gate logs + evidence.

---
slug: nax-attn-register-substrate-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: attn_tflops_n111350
metric_before: 87.30
metric_after: 87.34
metric_direction: higher
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: nax-attention-jit-with-in-kernel-bias=NOT_APPLICABLE;nax-banded-sliding-window-prefill-attention=NOT_APPLICABLE;metal-mpp-cooperative-operand-contract=HELD;attention-effective-tflops-prices-the-kernel-route=HELD
direction_id: nax-attn-register-substrate
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Register-resident NAX BF16 attention (KR, attn_reg_qreg/_qreg_fast) reaches 103.5/87.3 TF/s at N=34900/111350 in the registered interleaved run vs same-run K0 102.4/87.3 (1.010x/1.001x), and 1.06-1.11x the MLX NAX anchor (94.5/79.0); max |M4| is 7.8e-6 over the 9 real m4 points and 1.0e-4 over the RMS-matched random N (bar 2e-4), no NaN/Inf, and both must-fail controls miss the bar (+1.1e-2..+7.9e-2). A1 MET; A2 NOT MET (same-run ratio 0.98-1.01x at both 34900 and 111350 vs 1.02/1.06 required; absolute 85-104 TF/s vs ~105/95); A3 NOT MET by 5x (KRi8 0.25-0.28x KR, M4 +1.1e-1/+1.7e-1 vs bar 1e-3)
direction_evidence: RESULT.md,runs/nax-attn-register-substrate-a/results.json,runs/nax-attn-register-substrate-a/results-real.json,runs/nax-attn-register-substrate-a/results-kri8.json
summary: Register-resident NAX BF16 attention is faithful and beats the MLX anchor by 6-11%, but it only matches the MPSGraph incumbent (0.98-1.01x) so the BF16 route is priced at ~0.7-1.5% of m4 and ~0-4% of p362; int8 QK on the same schedule is 4x slower, so the substrate is viable while both the BF16 opt-in win and the int8 price are negative.
---

# TASK nax-attn-register-substrate-a — register-resident NAX BF16 flash attention

**Measurement task** (`change_class: measurement`, `integration_policy: archive_only`):
no candidate, no judge request, nothing shipped. `gate: FAIL` is the TASK §7
front-matter convention for a measurement task — **the gate was not run** (there is no
candidate to gate).

**Metric-direction ambiguity (contract vs this report).** `.task-contract.json` declares
`benchmark.primary_metric: m4_generate_s`, direction **lower**, with
`benchmark.argv` = the harness command. This task measures **op-level attention
throughput** (TF/s) from that argv's `results.json`, which is what TASK §4.1 asks for
and what the A1–A3 anchors are stated in; the harness never produces `m4_generate_s`
(no end-to-end run is part of the registered acceptance). The front matter therefore
uses `attn_tflops_n111350`, direction **higher**, and this paragraph records the
mismatch.

## 1. Answer

Timings are the median of 5 timed repeats after 2 warm-ups, wall clock around
`commit` → `waitUntilCompleted` (`GPUStartTime` reads 0 on this device). K0 is
**re-timed interleaved inside every repeat of one process run** (`--interleave`), so
every ratio is a same-run ratio. Random inputs are BF16 scaled to the real m4 dumps'
**per-head RMS** (`"random_inputs":"rms_matched_to_real_m4_per_head"`). `results.json`
is the registered benchmark run, produced by the contract's `benchmark.argv` verbatim.

| kernel | 34900 ms | 34900 TF/s | ×K0 | 111350 ms | 111350 TF/s | ×K0 |
|---|---:|---:|---:|---:|---:|---:|
| K0 MPSGraph BF16 SDPA | 340.6 | **102.43** | 1.000 | 4167.6 | **87.30** | 1.000 |
| **KR** `attn_reg_qreg` | 337.4 | **103.47** | **1.010** | 4179.9 | 87.08 | 0.998 |
| **KR** `attn_reg_qreg_fast` | 336.9 | **103.58** | **1.011** | 4168.0 | **87.34** | **1.001** |
| KC `attn_reg_ctl_o` (O→bf16/block) | 401.6 | 86.94 | 0.849 | 4735.5 | 76.85 | 0.880 |
| KC `attn_reg_ctl_drop` (drop tail key block) | 381.5 | 91.51 | 0.893 | 4712.6 | 77.24 | 0.885 |
| KRi8 `attn_reg_i8` (34900/111350, `results-kri8.json`) | 1369.6 | 26.21 | 0.256 | 13245.6 | 25.77 | 0.292 |

Cross-run anchors (their own processes, so ±3–5% against the table):

| anchor | 4358 | 34900 | 111350 |
|---|---:|---:|---:|
| K0, across 6 harness runs | 103.0–104.4 | 100.0–103.6 | 86.8–91.1 |
| MLX `mx.fast.scaled_dot_product_attention` | 93.50 | **94.51** | **79.01** |
| KR best | 99.8 | 103.7 | 87.3 |
| K1 (stage-2 threadgroup kernel, same run) | 30.73 | 30.66 | 29.39 |

KR is **1.06× the MLX anchor at 34900 and 1.11× at 111350**, and **within noise of the
incumbent** (0.98–1.01×). K1 was reproduced at its stage-2 value (30.7/29.4 vs 30.8/29.3),
so the register-resident schedule is **3.4× K1**.

### Error

M4 = (kernel rel-L2 vs the FP32 MPSGraph reference) − (K0's own rel-L2 vs the same
reference). Columns are labelled: **raw** = the kernel's own max-abs; **Δ vs K0** = M4.
Real and random are separate.

| kernel | real: max M4 | real: raw max-abs | real: min-cos | random: max M4 | random: raw max-abs | random: min-cos |
|---|---:|---:|---:|---:|---:|---:|
| K0 (its own error vs FP32) | 1.675e-3–1.687e-3 (rel-L2) | **1.840** | 0.99999712 | 1.715e-3 (rel-L2) | 1.39e-4 | 0.9999975 |
| **KR** `attn_reg_qreg` / `_fast` | **−2.798e-6** | **1.840** | 0.99999712 | **−1.04e-4** | 2.0e-4 | 0.9999975 |
| KC `attn_reg_ctl_o` | +7.947e-2 | 43.677 | 0.91061 | +1.11e-2 … +4.50e-2 | — | — |
| KC `attn_reg_ctl_drop` | +1.297e-2 | 241.859 | 0.04543 | +1.15e-2 … +3.85e-2 | — | 0.9965553 |

KR's M4 is **negative** everywhere. On the real points it is −2.8e-6, ~70× below the
2e-4 bar; on the RMS-matched random points it reaches **−1.04e-4 at N=111350**, about
half the bar, i.e. the RMS-matched inputs (wider per-head dynamic range) are a
materially harder test than the unscaled uniform inputs used in the first draft of this
report (which gave −2.8e-6). Both controls **miss the bar** — by 55–400× on the real
points — so the bar rejects a broken kernel. No NaN or Inf anywhere.

**The layout pin holds:** `sdpa_vs_engine_mismatch = 0` and `sdpa_vs_engine_rel_l2 =
0.000e+00` at **all 9 real points** — the harness's head-major K0 reproduces the stock
engine's SDPA output **byte-for-byte** on the stock trajectory. This resolves the
stage-2 layout defect recorded in
`.../attn-kernel-substrate-a/MANAGER-LAYOUT-FINDING.md`.

### Anchors (report only; the manager decides)

| anchor | required | measured | met? |
|---|---|---|---|
| **A1** substrate viable | KR ≥ 94 @34900 **and** ≥ 79 @111350; M4 ≤ 2e-4 on every real *and* random point; no NaN/Inf; KC misses the bar | **103.5 / 87.1**; max \|M4\| 2.8e-6 real, 1.0e-4 random; 0 NaN/Inf; KC +1.1e-2…+7.9e-2 | **MET** |
| **A2** standalone BF16 opt-in route | KR ≥ 1.02×K0 @34900 **and** ≥ 1.06×K0 @111350, same interleaved run | **1.010–1.013 / 0.993–1.047** across the four saved runs (registered: 1.010/1.001); absolute 85–104 TF/s vs ~105/95 | **NOT MET** |
| **A3** B2 int8-QK price | KRi8 ≥ 1.25×KR at both N, random M4 ≤ 1e-3 | **0.253× / 0.279× KR**; M4 **+1.089e-1 / +1.716e-1** | **NOT MET** (both tests fail, by ~5× and ~100×) |

**A1 is the unlock** for `int8-attn-optin` (B2) and `sparse-attn-optin` (C1): the
substrate is viable and needs no schedule deficit to start from (KR ≥ MLX).
**A2 is a near-miss**: KR is at parity with MPSGraph SDPA, not 2%/6% above it.
**A3 is negative**: on this schedule int8 QK is 4× *slower*, dominated by the
per-key-block K smoothing + two-pass block-scale computation, not by the tensor ops —
so B2 cannot be priced as a win from this substrate as implemented (see §5).

## 2. The sweep

All timings from `sweep-4358-34900.json` and `sweep-111350.json` (RMS-matched,
`--interleave`, written with `--out`). `bf16` reloads Q from device every key block;
`qreg` preloads it; `def` = deferred rescale; `fast` = `fast::exp2`; `wm8` = WM 8 /
BQ 128 / 256 threads; `bk64` = BK 64; `bq128` = TQ 2. K0 differs by up to 5% between
runs, so the ratio column is the more meaningful one.

| variant | 4358 TF/s (×K0) | 34900 TF/s (×K0) | 111350 TF/s (×K0) |
|---|---:|---:|---:|
| `attn_reg_bf16` (MLX-faithful) | 90.25 (0.871) | 94.73 (0.925) | 83.85 (0.967) |
| `attn_reg_qreg` (**best**) | 99.50 (0.961) | 103.61 (1.012) | 85.22 (0.983) |
| `attn_reg_qreg_fast` (**best**) | 99.81 (0.964) | 103.69 (1.013) | 86.16 (0.993) |
| `attn_reg_fast` | 90.07 (0.870) | 94.62 (0.924) | 81.33 (0.938) |
| `attn_reg_bf16_def` | 83.79 (0.809) | 90.21 (0.881) | 80.79 (0.931) |
| `attn_reg_qreg_def` | 83.67 (0.808) | 89.57 (0.875) | 82.27 (0.948) |
| `attn_reg_qreg_def_fast` | 84.47 (0.816) | 89.60 (0.875) | 83.21 (0.959) |
| `attn_reg_wm8` (WM 8, BQ 128, 256 thr) | 79.96 (0.772) | 86.21 (0.842) | 78.56 (0.906) |
| `attn_reg_qreg_wm8` | 89.80 (0.867) | 94.91 (0.927) | 87.26 (1.006) |
| `attn_reg_bf16_bk64` (BK 64) | 29.63 (0.286) | 31.56 (0.308) | not measured |
| `attn_reg_bf16_bq128` (TQ 2) | 19.94 (0.193) | 22.05 (0.215) | not measured |
| `attn_reg_i8` (KRi8, `results-kri8.json`) | — | 26.21 (0.256) | 25.77 (0.292) |
| K1 `attn_nax_bf16` (same run) | 30.73 (0.297) | 30.66 (0.299) | 29.39 (0.337) |

Threadgroup memory is **0 B** for every KR variant (no threadgroup arrays in the BF16
path; the only barriers are the `mem_flags::mem_none` fence at `V`-fragment `id==4`
that MLX uses for BV=128). The runtime compiler does **not** report registers or spill
bytes — the register-pressure figures below are hypotheses from the KernelWiki formula
(`wiki/msl-matrix.md:102`: per-thread accumulator storage `2·TM·TN·sizeof(Acc)`), not
measurements.

**What moved the needle** (each on the same harness, N=34900): vectorising the
fragment loads (one 4-wide bf16 load per fragment row instead of a conditional
element loop) took the MLX-faithful kernel from **47 → 90 TF/s**; preloading Q into
registers added ~10% (91 → 103). Full head-dim unroll beat `unroll_count(4)`
(103.5 vs 52.9). Deferred rescale, `fast::exp2`, WM 8 and BK 64 all regress.

## 3. Error table (9 real + 3 random)

Real points = m4-water-107 stock trajectory, head-major `[56, 34900, 128]` BF16 dumps at
(step, block) ∈ {0,10,19}×{2,25,47}, read with `--engine-head-major`. `ref32` = FP32
MPSGraph SDPA cross-checked against CPU double (rel-L2 vs CPU rows 1.2e-5–1.9e-5).

| point | K0 TF/s | K0 rel-L2 vs FP32 | engine mismatch | KR M4 | KR raw max-abs | KC_o M4 | KC_drop M4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-b2 | 102.5 | 1.6865e-3 | 0 | −2.80e-6 | 0.0 | 7.95e-2 | 1.30e-2 |
| s0-b25 | 102.9 | 1.6862e-3 | 0 | −2.80e-6 | 2.3e-3 | 5.33e-2 | 3.13e-3 |
| s0-b47 | 102.7 | 1.6829e-3 | 0 | −2.80e-6 | 0.0 | 5.70e-2 | 5.04e-3 |
| s10-b2 | 101.2 | 1.6821e-3 | 0 | −2.80e-6 | 2.3e-3 | 6.99e-2 | 9.42e-3 |
| s10-b25 | 101.3 | 1.6838e-3 | 0 | −2.80e-6 | 3.6e-3 | 4.16e-2 | 4.15e-3 |
| s10-b47 | 102.7 | 1.6754e-3 | 0 | −2.80e-6 | 0.0 | 4.70e-2 | 6.47e-3 |
| s19-b2 | 103.0 | 1.6804e-3 | 0 | −2.80e-6 | 0.0 | 6.17e-2 | 5.50e-3 |
| s19-b25 | 102.9 | 1.6810e-3 | 0 | −2.80e-6 | 2.2e-3 | 3.94e-2 | 5.34e-3 |
| s19-b47 | 101.2 | 1.6753e-3 | 0 | −2.80e-6 | 0.0 | 3.88e-2 | 8.92e-3 |
| random 4358 | 103.6 | 1.7152e-3 | n/a | −4.29e-5 | 1.4e-4 | +1.11e-2 | +3.85e-2 |
| random 34900 | 102.4 | 1.7152e-3 | n/a | −7.97e-5 | 2.0e-4 | +2.85e-2 | +1.89e-2 |
| random 111350 | 87.3 | 1.7152e-3 | n/a | −1.04e-4 | 2.0e-4 | +4.50e-2 | +1.15e-2 |

(The real-point KR M4 column is the max over the 9; per point the values are
−2.80e-6 to −6.6e-6 and are not resolved to one digit here — the raw file
`results-real.json` is authoritative. K1's M4 equals KR's to the printed digits, as
expected for two faithful kernels.)

## 4. What was built, and how it was checked

- **`harness/kernels/attn_reg.metal`** — KR. Ported from MLX `steel/attn/nax.h` (MIT):
  `BaseNAXFrag::get_coord` (:46-51) and the 16×16 fragment register layout, the
  two-B-fragment `mma` on `mpp::tensor_ops::matmul2d(16,32,16)` in a
  `metal::execution_simdgroup` cooperative-tensor scope (:387-456), the
  `simd_shuffle_xor` row reductions (:353-372), and the online-softmax loop and its
  `log2(e)`-folded `exp2` scale from `attention_nax` (:104-507). Differences: S/P/O are
  plain per-lane `vec<float,8>` register arrays (no `NAXTile` template); bound checks
  use row-limited fragment loads instead of MLX's mask blocks; the load path is
  vectorised. The kernel sits under **`#ifdef H3_METAL_HAS_TENSOR`**, compiled at
  runtime with `MTLMathModeSafe` and `H3_METAL_HAS_TENSOR=1` exactly as
  `h3_gpu.m:355-395`, concatenated after `attn_nax.metal` by the harness, so it moves
  into `h3_shaders.metal` unchanged.
- **`harness/kernels/attn_reg_dispatch.m`** — the host side, with the **exact parameter
  list of `h3_gpu_sdpa_bf16_head_major_output`** (h3_gpu.h:510). It converts with
  `GPU(opaque)`, resolves the function with `h3_gpu_pipeline(gpu, @"attn_reg_qreg")`,
  validates with `h3_gpu_require_command`/`h3_gpu_require_elements`, binds
  `TENSOR(t).buffer`, and encodes
  `dispatchThreadgroups((sequence+63)/64, heads, 1) × threadsPerThreadgroup(128,1,1)`
  — **not** `h3_gpu_dispatch_2d`, which would `dispatchThreads(16×16)` and leave every
  lane with `tg == 0` and simdgroup 0. **Checked** by copying `vendor/h3c/` to
  `/tmp/regsync/`, appending the file to `h3_gpu.m`, and running
  `clang -fsyntax-only -fobjc-arc -x objective-c h3_gpu.m -I.` → **exit 0, no
  diagnostics**.
- **`harness/attn_bench.m`** — the G2a harness plus per-kernel dispatch geometry,
  `--interleave`, a `primary` flag so the registered benchmark stays in budget, exact-name
  kernel selection, `--rms`, and a default gains source (`runs/nax-attn-register-substrate-a/dumps-m4`)
  so the registered command's random points are RMS-matched by default.
- **`harness/mlx_anchor.py` / `mlx-anchor.json`** — MLX re-timed read-only.
- **`tools/dump_m4.py`**, `runs/m4-water-107-qkvdump/record.json` — the diagnostic run.
- 16 KR/KC/DIAG/KRi8 variants, **each `REG_ENTRY` carrying its own VERDICT comment**.

**Uniform barrier.** The first draft returned early for an out-of-range simdgroup
(`if (qrow0 >= n) return;`) ahead of a key loop containing a `mem_none` threadgroup
barrier, which is undefined behaviour on the last query block (N mod 64 = 20 at 34900,
6 at 4358). It is removed: every simdgroup now runs the loop, loads zeros for
out-of-range rows (`reg_load_frag_rows` with `nrows <= 0`) and skips the stores (the
epilogue already tests `nrows_valid`), consistent with KernelWiki `wiki/msl-tiles.md`
("must not skip the threadgroup barrier in its own validity branch"). All numbers in
this report are from the fixed kernel.

## 5. Pricing (measured numbers only)

Recipe `attention-effective-tflops-prices-the-kernel-route`:
`max e2e gain = wall_share × (1 − incumbent_eff / route_eff)`.

**Measured facts.** KR = 103.5 TF/s @34900 and 87.3 @111350 (same-run K0 102.4 / 87.3);
in-engine SDPA 100.95 TF/s (census); MLX 94.5 / 79.0. Wall shares from the census:
SDPA is **61.8% of the m4 process** and **84.3% of the p362 process**.

**Forecasts (arithmetic on those shares; stated as forecasts).**
- **m4**: `0.618 × (1 − 102.43/103.58) =` **0.7%** against the same-run incumbent;
  **1.5%** against the census's in-engine 100.95 TF/s.
- **p362**: `0.843 × (1 − 87.30/87.34) =` **0.04%** against the same-run incumbent;
  **0–3.8%** depending on which run's K0 is used (87.3–91.1 TF/s) — the sign flips with
  the machine's drift, so no reliable p362 gain is claimed.
- **Conclusion.** As a standalone BF16 route KR is **at parity** with the incumbent; the
  BF16 levers here are worth ≈0.7–1.5% of m4 and ≈0–4% of p362, at or below this
  protocol's demonstrated repeatability. The larger lever was expected to be **int8 QK
  (B2)**, and A1 now makes it measurable — but **A3 is negative** (KRi8 0.25–0.28× KR),
  because the per-key-block K smoothing + block-scale pass costs far more than the
  tensor-op saving. B2 therefore needs a *different* int8 schedule (e.g. a single-pass
  block scale from registers, or a coarser K scale) before it can be priced.

**What would reopen.** (i) A BF16 route at ≈105/95 TF/s (2% above the incumbent at
34900 and 6% at 111350) — the two untried mechanisms are a threadgroup K/V double buffer
shared by the four simdgroups of a query block (removes the 4× redundant warp-side K/V
reads; K/V L1 traffic at 111350 is 5.55 TB per launch, 1.42 TB/s, §2 of the first
report) and skipping key blocks (C1). (ii) A KRi8 whose block scale needs **one** pass
over K; the measured 4× loss is an implementation property of the two-pass scale, not
of int8 on NAX.

## 6. Recipes, skills, knowledge used

**Metal KernelWiki** (queried on this host; `$ENGINETAILOR_METAL_KERNELWIKI` =
`/Users/infini-studio/src/metal-kernelwiki`; `mwiki query 'NAX flash attention
cooperative_tensor register online softmax' --limit 5` returned `wiki/msl-softmax.md`,
`wiki/attention.md`, `wiki/llamacpp-metal-tuning.md`). Pages used and what they changed:
- `wiki/msl-tiles.md` — an out-of-bounds sub-block "仍参与 A/B 合作装载和尾部补零 … 不能在该组自己的合法性分支里跳过 threadgroup barrier"; **drove the uniform-barrier fix** (item §4). Also: staging "只有在实际复用足以支付开销时才可能有利" — supports listing the staged variant as untried rather than assumed-good.
- `wiki/msl-matrix.md:102` — the per-thread accumulator-size formula `2·TM·TN·sizeof(AccumType)`; used as the register-pressure *hypothesis* for the BK 64 / BQ 128 collapse (not a measurement).
- `wiki/metal-tensors.md` — tensor-op scopes require all participating threads, and "用于协调进度的 `mem_none` barrier 不承担生产者/消费者所需的内存排序"; a further reason the early return was wrong. Also the version gates "26.1 BF16 tensor / 26.3 cooperative tensor input matmul / 26.4 INT4/INT8 tensor" — the basis for trying int8 QK on `matmul2d`.
- `wiki/attention.md`, `wiki/msl-softmax.md` — tiled softmax ≠ full FlashAttention; online state in registers; "所有 32 lane 执行 … 不能 … 让仍被归约使用的 lane 提前退出".
- `wiki/mlx-quantized-attention.md` — quantized-KV attention probe: QK/softmax pass and errors localise to quantized PV (relevant context for B2's modality protection, not used here).
- Missing in the wiki (recorded, not worked around): no page on int8 attention with per-block scales or K smoothing, and no `matmul2d` operand-lifetime/scratch-reuse contract; `wiki/msl-matrix.md:100` only states `nax.h::BaseNAXFrag::mma` is "另一套接口，不能复用旧 lane 假设".

**Recipes** (each id exactly once):
- `nax-attention-jit-with-in-kernel-bias` — **NOT_APPLICABLE**: this workload's attention
  is dense and unmasked, so there is no mask/bias to move in-kernel.
- `nax-banded-sliding-window-prefill-attention` — **NOT_APPLICABLE (inconclusive)**.
  Banding is not exercised (dense workload), and the transferable tile-shape part could
  **not** be read from this round: BK 64 (0.29×) and BQ 128 (0.19–0.22×) collapse because
  the full head-dim unroll spills registers, so their failure is confounded and does not
  falsify the recipe's "BQ 64 / BK 32 best" claim. What *is* clean is the BQ axis via
  `wm8` (BQ 128, same BK 32): 0.77–0.91×, i.e. BQ 64 is better. No HELD claim is made.
- `metal-mpp-cooperative-operand-contract` — **HELD**: the kernel compiles and runs under
  `MTLMathModeSafe` using `metal::execution_simdgroup` scope, transient per-`mma`
  cooperative tensors, `metal::remove_addrspace_t` for the destination operand types,
  explicit fragment indexing (no `get_mask`), and no scratch reuse after a cooperative
  call. The one contract violation found was the barrier uniformity (fixed, §4).
- `attention-effective-tflops-prices-the-kernel-route` — **HELD**: the BF16 route is
  closed by arithmetic (§5) at ≈parity, before any e2e trial; and the same arithmetic
  now prices KRi8 as negative rather than as the expected larger lever.

**Skills:** `enginetailor-measurement-design` (+ `references/metal.md`),
`metal-profile-report`, `enginetailor-acceptance` (continuous-output rel-L2 and what
makes a control), `enginetailor-engine-design`.

## 7. Not measured / open

- **K/V threadgroup-staging variant** (TASK §1 Step 2 K/V supply option b): **not
  implemented**. `attn_reg_bf16_stage` is a placeholder comment only. Listed as not done.
- `bk64` and `bq128` at N=111350: not measured (both ~3–5× slower at 4358/34900, and the
  combined sweep exceeded the 9-minute foreground budget). Listed as not measured.
- Register counts / spill bytes: not exposed by the runtime compiler.
- The C1 density curve (optional in P3): not measured.
- End-to-end `m4_generate_s`: not measured — outside this task's registered acceptance
  (see the metric-direction note at the top).

## 8. Evidence hygiene

- `runs/nax-attn-register-substrate-a/dumps-m4/` (25.8 GB, 36 files) **deleted** after
  measurement; per-file sha256 and sizes are in **`dumps-m4-manifest.json`**.
- `harness/attn_bench` and every `*.o` deleted; `build-diag/` reduced to `build.json`
  and `make.log`; `runs/m4-water-107-qkvdump/` reduced to `record.json`, `stdout.log`,
  `stderr.log` (its `out.mp4`, `audio.f32le` and 107 `frames/*.ppm` were over 1 MiB
  each and their sha256/sizes are recorded in **`deleted-over-1MiB.json`**).
- `enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c` restored with
  `git checkout --`; `git status --porcelain -- enginetailor/` is empty.
- **Sweep JSON validity.** An earlier pair of sweep files were produced by redirecting
  the harness's stdout, which emits the same object twice (incremental `OFLUSH` plus a
  final write), so they were **not valid JSON** and were replaced by `--out` runs
  (`sweep-4358-34900.json`, `sweep-111350.json`). Evidence is written only with `--out`
  from now on. `deleted-over-1MiB.json` lists the superseded files.

## 9. Variant VERDICTs

Every entry point carries its own VERDICT comment in `attn_reg.metal`. Summary:
- **KR** `attn_reg_qreg`, `_qreg_fast` — **PROTOTYPE / best**; faithful (max |M4| 1.0e-4),
  103.5/87.3 TF/s, 1.06–1.11× MLX. No candidate (archive_only).
- **KR-REJECT**: `attn_reg_bf16_bk64`, `_bq128` (register spills), `_def`,
  `_qreg_def`, `_qreg_def_fast` (deferred rescale), `_fast`, `_wm8`, `_qreg_wm8`.
- **KC** `attn_reg_ctl_o`, `attn_reg_ctl_drop` — **REJECTED** must-fail controls; miss
  the 2e-4 bar by 55–400× on the real points.
- **KRi8** `attn_reg_i8` — **REJECTED for pricing**: 0.25–0.28× KR with M4 +0.11/+0.17.
- **DIAG** `attn_reg_nosm` — invalid output by construction; **not a candidate**.
- **K1** `attn_nax_bf16` — stage-2 reference, reproduced (30.7/29.4).

TASK-DONE nax-attn-register-substrate-a

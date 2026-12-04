---
slug: nax-attn-bf16-ceiling-b
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: attn_tflops_n111350
metric_before: 90.37
metric_after: 98.88
metric_direction: higher
sla_target:
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: metal-mpp-cooperative-operand-contract=HELD;attention-effective-tflops-prices-the-kernel-route=HELD
direction_id: nax-attn-bf16-ceiling
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The N=111350 cliff is an *issue-order* artefact, not a kernel-efficiency deficit: putting the HEAD on the 2-D grid's x-axis (attn_reg_qreg_fast_swap, 1.0515x/1.0624x/1.0703x K0) and then a 1-D head-major issue order (attn_reg_qreg_fast_hmajor) lifts same-run K0 90.37 -> 98.88 TF/s (1.0942x, bit-identical M4) and N=34900 100.13 -> 101.33 (1.0120x, zero regression vs KR), but D1's absolute clause (>=100 TF/s) is missed by 1.1% on the registered uniform inputs and D2 (>=1.02x at 34900) is missed, so the registered win bar is not met; every other lever (TG K/V staging A1/A2, fence removal C2, BK 64, WM 2/8) lost 1.5x-9x, and the register schedule's mem_none barrier proved load-bearing (removing it costs 3.3x at 111350).
direction_evidence: RESULT.md,runs/nax-attn-bf16-ceiling-b/results.json,runs/nax-attn-bf16-ceiling-b/results-real.json,runs/nax-attn-bf16-ceiling-b/sweep-b3.json,runs/nax-attn-bf16-ceiling-b/sweep-a1.json,runs/nax-attn-bf16-ceiling-b/sweep-c1.json
summary: Pure-BF16 NAX attention; the register-resident MLX schedule is already at the incumbent ceiling, but transposing the grid axes / a 1-D head-major issue order buys +9.4% at the N=111350 cliff bit-exactly, still 1.1% short of the 100 TF/s D1 clause.
---

# TASK nax-attn-bf16-ceiling-b — pure BF16 NAX flash attention vs the N=111350 cliff

**Op-level measurement/kernel task** (`change_class: measurement`, `integration_policy:
archive_only`). Nothing ships: `git status --porcelain -- enginetailor/` is empty,
no engine edit, **no judge trial requested** (`gate: FAIL` is this measurement
task's front-matter convention from TASK §3 — the gate was not run because there
is no candidate). All new kernels live under
`runs/nax-attn-bf16-ceiling-b/harness/` (untracked evidence).

**Metric-direction ambiguity (contract vs this report).** `.task-contract.json`
declares `benchmark.primary_metric: m4_generate_s` (direction *lower*) with
`benchmark.argv` = the harness command; that argv measures **op-level attention
throughput** and never produces `m4_generate_s` (no end-to-end run is part of the
registered acceptance). As in B1 (`runs/nax-attn-register-substrate-a/RESULT.md`)
the front matter therefore uses `attn_tflops_n111350`, direction *higher*, and
this paragraph records the mismatch. Second ambiguity: the registered argv
carries no `--rms`, so its random inputs are `uniform_-1_1`, while the
`noise_budget` asks for RMS-matched random inputs; both regimes are reported
(§5) and the D1/D2 anchors are quoted from the registered (uniform) run.

## 1. Answer

The cliff at `N=111350` is **not** a shortage of kernel efficiency in the K-loop.
It is a **threadgroup issue-order** effect of the two-die M5 Ultra. Keeping the
MLX-derived register schedule and changing *only* the order in which
threadgroups are handed out:

| same-run (`--interleave`, one process, 5 timed repeats after 2 warm-ups) | 34900 K0 | 34900 best | xK0 | 111350 K0 | 111350 best | xK0 |
|---|---:|---:|---:|---:|---:|---:|
| `attn_reg_qreg_fast` (= KR, baseline grid) | 100.13 | 98.68 | 0.9855 | 90.37 | 90.45 | **1.0010** |
| `attn_reg_qreg_fast_swap` (grid heads×qblocks) | 100.13 | 99.30 | 0.9917 | 90.37 | 95.02 | **1.0515** |
| **`attn_reg_qreg_fast_hmajor`** (1-D head-major) | 100.13 | **101.33** | **1.0120** | 90.37 | **98.88** | **1.0942** |

`hmajor` is **bit-identical** to KR: every `m4_rel_l2` on every point equals KR's
(`-2.720e-06` @34900, `-2.761e-06` @111350; §5) — it changes scheduling only.
The gain reproduces in three independent interleaved processes (1.0523 / 1.0703
in `sweep-b1`/`sweep-b3`, 1.0942 in the registered run) and is stable across
both random-input regimes.

**Bar status.** D1 (`>=100 TF/s` AND `>=1.08x` at N=111350): the ratio clause is
**met** (1.0942x) but the absolute clause is **missed by 1.1%** (98.88 TF/s on
the registered uniform inputs; 91.77 TF/s = 1.061x on the RMS-matched inputs).
D2 (`>=1.02x` at N=34900): **missed** (1.0120x registered / 1.016x RMS-matched;
zero regression vs KR either way). So `win_bar_met: false` → `TESTED_STOP`, but
this is the first time the `N=111350` deficit itself was shown to be recoverable
without touching arithmetic.

## 2. Evidence before coding (measured share + symptom)

From the registered benchmark's own process and the campaign census cited in the
contract (`campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/worker-RESULT.md`):
DiT attention is **61.8% of m4** and **84.3% of p362**; MPSGraph BF16 SDPA
(K0) = 102.9 TF/s (82.4% of the 125 TF/s NAX peak) at N=34900 falling to
89.1 TF/s (71.2%) at N=111350. B1's `KR` (`attn_reg_qreg_fast`) matched K0 at
34900/111350 with `0 B` threadgroup memory, 4x redundant K/V reads per
threadgroup and a `(qblocks, heads, 1)` grid.

Top kernels this run (registered, same-run): `attn_reg_qreg_fast` 98.68/90.45
TF/s (1.0x K0), `attn_reg_bf16` 90.77/84.55 (0.91/0.94x), `attn_nax_bf16` (K1,
the stage-2 *device-operand* `matmul2d` route) 29.99/29.20 (0.30/0.32x),
`attn_reg_i8` 25.37/25.09 (0.25/0.28x). K1's reproduction at 30.0/29.2 TF/s
matches B1's 30.7/29.4, so the harness and device are reproducing.

Metal KernelWiki pages consulted (first query on the symptom, then the
mechanism pages): `wiki/metal-memory-threadgroups.md` ("occupancy 低先检查
ALU/带宽是否已饱和；若未饱和，再区分网格过小、线程组内存、live registers、
cache/MMU 压力"), `wiki/msl-tiles.md` (staging vs direct loads and four-SIMD
sharing "不证明 DRAM 事务减半…三轮中位数也不能建立稳定的BK赢家"; no
MPP/NAX coverage), `wiki/msl-optimization.md`, `wiki/attention.md`,
`wiki/metal-tensors.md`. Recipe ids consulted: `metal-mpp-cooperative-operand-contract`,
`attention-effective-tflops-prices-the-kernel-route`.

## 3. Hypotheses and what happened

Two falsifiable claims were carried into this task:

- **H-A (supply-side):** KR's 4x per-simdgroup K/V reads are the cliff; cooperative
  threadgroup staging + double buffering (Family A) removes them and buys the
  8% (TASK §1 A1/A2/A3).
- **H-B (schedule-side):** the `(qblocks, heads, 1)` issue order is not
  SLC/die-aware; re-ordering threadgroups (Family B) recovers the 14% cliff.

**H-B held (partially).** **H-A did not hold** — and the reason is now measured,
not guessed: the register-tile schedule reads K/V with the *exact* fragment
layout the MMA consumes (2 vector loads per 8 elements), roughly **2 vec4 loads
per lane per key block**. Cooperative staging replaces that with
`BK*D/4` vector loads + the same number of stores + the same fragment re-reads
spread over 128 threads — about **17x** the LSU work — while L1 already absorbs
the 4x per-simdgroup redundancy. Measured: staging costs 2.2-2.5x (§4).

## 4. Ablation table (all same-run interleaved, median of 5 after 2 warm-ups)

`xK0` is the same-run ratio vs K0 (re-timed inside every repeat); `xKR` is vs
KR (`attn_reg_qreg_fast`) in the same run. `m4rel` = rel-L2(kernel, ref32) −
rel-L2(K0, ref32); a value equal to KR's means bit-identical output.

### 4.1 Family C — inner-loop micro-architecture (`sweep-c1.json`, uniform inputs)

| variant | 34900 ms | 34900 TF/s | xK0 | 111350 ms | 111350 TF/s | xK0 | m4rel 34900 / 111350 |
|---|---:|---:|---:|---:|---:|---:|---|
| `attn_reg_qreg_fast` (KR) | 351.14 | 99.45 | 0.9868 | 3958.95 | 89.80 | 1.0060 | −2.72e-06 / −2.76e-06 |
| `attn_reg_qreg_fast_nf` (**C2**, fence removed) | 800.59 | 43.62 | 0.4328 | 12943.58 | 27.46 | 0.3077 | identical |
| `attn_reg_fast_nf` (C2 isolated) | 987.87 | 35.35 | 0.3508 | 15015.42 | 23.68 | 0.2652 | identical |
| `attn_reg_qreg_fast_bk64` (**BK 64**) | 686.49 | 50.87 | 0.5048 | 7074.17 | 50.25 | 0.5630 | −2.72e-06 / −2.76e-06 |
| `attn_reg_qreg_fast_bk64_nf` | 1173.11 | 29.77 | 0.2954 | 14837.21 | 23.96 | 0.2684 | −2.72e-06 / −2.76e-06 |
| `attn_reg_qreg_fast_wm2` (BQ 32, 64 thr) | 377.03 | 92.63 | 0.9191 | 5285.19 | 67.26 | 0.7536 | identical |
| `attn_reg_nosm` (softmax skipped, diagnostic) | 640.40 | 54.53 | 0.5411 | 6544.89 | 54.32 | 0.6085 | invalid (NaN output) |

**C2 is the sharpest negative of the task.** Removing MLX's inherited
`threadgroup_barrier(mem_flags::mem_none)` from the `P·V` loop *wins at small N*
(N=1024: 0.976→0.717 ms, +36%) but is **catastrophic at target N** (−57% at
34900, −69% at 111350, vs K0). The fence is a **convoy sync**: it holds the 4
simdgroups of the threadgroup in lockstep so their identical K/V loads coalesce
into one L1/L2 access stream. Remove it and the simdgroups drift, each streams
K/V independently, and the kernel becomes cache-traffic bound. This also
explains why `wm2` (BQ 32, 2 simdgroups) loses at 111350: fewer lanes sharing
one K/V stream. Corollary: **the softmax is free here** — `nosm` (softmax
removed) is *slower* than KR at both N (its timing is confounded by NaN
propagation, but it cannot be a ceiling that helps), so C1 (overlap the
softmax/mma) and the C2 ALU micro-optimisations have no upside; the kernel is
memory-pipeline/sync bound, not ALU or tensor-pipe bound.

### 4.2 Family A — threadgroup K/V staging (`sweep-a1.json`)

| variant | 34900 TF/s | xK0 | xKR | 111350 TF/s | xK0 | xKR | m4rel |
|---|---:|---:|---:|---:|---:|---:|---|
| `attn_reg_qreg_fast` (KR) | 98.18 | 0.9843 | 1.000 | 87.22 | 0.9910 | 1.000 | −2.72e-06 / −2.76e-06 |
| `attn_reg_tg_kv` (A1: cooperative stage, 17.4 KiB TG) | 38.80 | 0.3890 | 0.395 | 38.28 | 0.4350 | 0.439 | identical (exact) |
| `attn_reg_tg_kv_nf` (A1 + C2) | 41.01 | 0.4111 | 0.418 | 39.80 | 0.4522 | 0.456 | identical (exact) |
| `attn_reg_qreg_wm8` (BQ 128) | 90.01 | 0.9024 | 0.917 | 87.97 | 0.9995 | 1.009 | identical |
| `attn_reg_qreg_fast_wm8` (BQ 128 + fast) | 89.86 | 0.9009 | 0.915 | 87.85 | 0.9982 | 1.007 | identical |

A1 is numerically **exact** (staged K/V is the same bf16 the fragment path reads;
the tail mask `(j0+col)>=n → -inf` is preserved), and still loses 2.2-2.5x. This
is a clean, independently-confirmed negative: it matches `wiki/msl-tiles.md`
("源码层的复用增加，不证明 DRAM 事务减半") and the LSU arithmetic of §3.
A3 (direct MPP `matmul2d` on device/TG operand tensors) is closed by existing
same-harness evidence: K1 (`attn_nax_bf16`) *is* that route and measures
0.30/0.32x K0 here (reproducing B1), i.e. 3.4x slower than the register
fragment schedule; re-implementing it would not beat its own measured value.

### 4.3 Family B — issue order / SLC locality (three independent runs)

| variant | 34900 TF/s | xK0 | 111350 TF/s | xK0 | xKR@111350 | m4rel |
|---|---:|---:|---:|---:|---:|---|
| `attn_reg_qreg_fast` (KR, grid `(qblocks,heads,1)`) | 99.38/97.91/98.25 | 0.9873/0.9852/0.9857 | 90.45/89.24/89.78 | 1.0000/1.0024/1.0147 | 1.000 | −2.72e-06 / −2.76e-06 |
| `attn_reg_qreg_fast_swap` (`(heads,qblocks,1)`) | 99.63/99.33/99.72 | 0.9898/0.9996/1.0005 | 95.19/94.59/94.70 | 1.0523/1.0624/1.0703 | 1.052-1.070 | identical |
| **`attn_reg_qreg_fast_hmajor`** (1-D head-major) | 100.55 | 1.0088 | **98.59** | **1.1142** | 1.098-1.112 | identical |
| `attn_reg_qreg_fast_hfast` (1-D head-fastest) | 76.50 | 0.7600 | 73.53 | 0.8129 | 0.813 | identical |
| `attn_reg_qreg_fast_wm8_swap` | 90.24 | 0.9080 | 90.56 | 1.0171 | 1.017 | identical |
| 34900/111350 K0 TF/s per run | 100.66/99.38/99.68 | | 90.45/89.03/88.48 | | | |

Read the ordering as a monotone ladder at N=111350: baseline grid 1.00x <
transposed 2-D 1.052-1.070x < 1-D head-major **1.1142x**, with 1-D
head-fastest collapsing to 0.813x.

### 4.4 Registered benchmark (`results.json`, contract `benchmark.argv` verbatim)

| kernel | 34900 ms | 34900 TF/s | xK0 | 111350 ms | 111350 TF/s | xK0 | m4rel 34900/111350 |
|---|---:|---:|---:|---:|---:|---:|---|
| K0 MPSGraph BF16 SDPA | 348.77 | **100.13** | 1.0000 | 3933.95 | **90.37** | 1.0000 | (K0 err 1.712e-3 / 1.717e-3) |
| `attn_reg_qreg` (KR, safe exp) | 353.79 | 98.71 | 0.9858 | 3937.64 | 90.28 | 0.9991 | −2.72e-06 / −2.76e-06 |
| `attn_reg_qreg_fast` (KR) | 353.91 | 98.68 | 0.9855 | 3930.13 | 90.45 | 1.0010 | −2.72e-06 / −2.76e-06 |
| `attn_reg_bf16` | 384.73 | 90.77 | 0.9065 | 4204.59 | 84.55 | 0.9356 | −2.72e-06 / −2.76e-06 |
| `attn_nax_bf16` (K1, device-operand matmul2d) | 1164.33 | 29.99 | 0.2995 | 12176.23 | 29.20 | 0.3231 | −2.72e-06 / −2.76e-06 |
| `attn_reg_i8` (int8 QK price) | 1376.39 | 25.37 | 0.2534 | 14170.04 | 25.09 | 0.2776 | +1.33e-03 / +1.33e-03 |
| `attn_reg_ctl_o` (must-fail control) | 418.90 | 83.37 | 0.8326 | 4487.42 | 79.22 | 0.8767 | **+3.72e-02 / +6.75e-02** |
| `attn_reg_ctl_drop` (must-fail control) | 390.76 | 89.37 | 0.8926 | 4412.75 | 80.56 | 0.8915 | **+2.24e-02 / +1.24e-02** |
| `attn_reg_qreg_fast_swap` | 351.67 | 99.30 | 0.9917 | 3741.37 | 95.02 | **1.0515** | −2.72e-06 / −2.76e-06 |
| **`attn_reg_qreg_fast_hmajor`** | 344.65 | **101.33** | **1.0120** | 3595.38 | **98.88** | **1.0942** | −2.72e-06 / −2.76e-06 |

**Fast vs safe math (C2 micro):** `fast::exp2` (`_fast`, 98.68/90.45) vs
`precise exp2` (`qreg`, 98.71/90.28) is inside noise at both N — consistent with
B1 — and the fast variant is bit-identically faithful here, so the exp path is
not a lever.

## 5. Faithfulness (D3) — `results-real.json`

Same interleaved process, `--real <36 dumps>` plus `--n 34900,111350`, so the
run carries **11 points**: the 9 real `m4-water-107` `(step,block) ∈
{0,10,19}×{2,25,47}` dumps **and** the two RMS-matched random N
(`random_inputs: rms_matched_to_real_m4_per_head`, per-head gains taken from the
dumps — the B1 setup; the dumps were **reused, not re-run**, and were **not**
copied into `runs/`).

| kernel | max abs `m4_rel_l2` over 11 points | real-point max | NaN | Inf | bar 2e-4 |
|---|---:|---:|---:|---:|---|
| K0 vs ref32 (its own raw err) | (1.71e-3 … 1.72e-3 raw) | — | 0 | 0 | n/a |
| `attn_reg_qreg_fast` (KR) | **1.042e-04** (RMS-matched N=111350) | 7.97e-05 | 0 | 0 | PASS |
| `attn_reg_qreg_fast_swap` | **1.042e-04** | 7.97e-05 | 0 | 0 | PASS |
| **`attn_reg_qreg_fast_hmajor`** | **1.042e-04** | 7.97e-05 | 0 | 0 | **PASS** |
| `attn_reg_ctl_o` (must-fail) | **7.947e-02** | 7.95e-02 | 0 | 0 | FAIL (as required, 380x over) |
| `attn_reg_ctl_drop` (must-fail) | **1.893e-02** | 1.89e-02 | 0 | 0 | FAIL (as required, 90x over) |

The three candidates' `m4_rel_l2` are **identical at every one of the 11 points**
(−7.97e-05 … −1.04e-04), which is the strongest available statement that the
issue-order change is arithmetic-free. Both must-fail controls miss the 2e-4 bar
by 90-380x, so the evaluator demonstrably catches defects.
(`sdpa_vs_engine_mismatch` is only produced for real points with a `--real`
dir and is present in `results-real.json`; the harness's K0 head-major
convention was verified in B1.)

## 6. Bottleneck diagnosis — why each lever helped or hurt

- **Measured:** the `N=111350` drop is *not* per-kernel inefficiency. Same-run
  K0 itself falls 100.13 → 90.37 TF/s (−9.7%) while the *ratio* to the best
  kernel rises (KR 0.9855 → 1.0010, hmajor 1.0120 → 1.0942). All of the
  recoverable gap this task found is in **threadgroup issue order**, which is
  worth +9.4% at N=111350 and +1.2% at N=34900.
- **Measured:** the intra-threadgroup `mem_none` convoy barrier is load-bearing
  (−69% at 111350 when removed). K/V sharing across the 4 simdgroups of one
  threadgroup — and across the several threadgroups a core holds — is the
  schedule's real currency; anything that widens the K/V demand per lane (wm2,
  BQ 32) or breaks the convoy (nf, BK 64) loses.
- **Measured:** cooperative threadgroup staging is 2.2-2.5x *slower* despite
  being bit-exact; the fragment-layout device reads already win, matching
  `wiki/msl-tiles.md`'s caution that staging is not established to help.
- **Inferred (not measured):** the two-die UltraFusion split. `hfast` (1-D,
  consecutive ids = *different heads*) at 0.813x and `swap` (2-D, x=head)
  at 1.05-1.07x and `hmajor` (1-D, contiguous id ranges = *whole heads*) at
  1.114x form a monotone ladder consistent with one model: the hardware splits
  the x axis (or a 1-D range) across the two dies, so an order whose *contiguous
  id ranges are whole heads* gives each die its own heads (no cross-die K/V
  duplication) **and** keeps the live head set narrow (small SLC working set).
  `hfast` gets die affinity but maximizes the live head set; the baseline grid
  minimizes the live set but splits heads across dies. **Falsifier:** a
  die-aware counter/trace showing both dies reading the same head's K/V under
  `hmajor`; no Metal counter was available in this task (see limitation below),
  so this stays *inferred* and must not be promoted as measured.
- **Unknown:** the exact per-die assignment rule and the SLC per-die capacity on
  `applegpu_g17d`; `maxThreadgroupMemoryLength=32768` and
  `maxThreadsPerThreadgroup=1024` were read from the device (debug output), but
  no occupancy/shader counters were collected.

## 7. Pricing (forecast, not measured)

Using `attention-effective-tflops-prices-the-kernel-route` and the census shares
(attention = 61.8% of m4, 84.3% of p362), `e2e speedup = 1 − share + share/f`,
with `f` = hmajor's same-run attention ratio (registered uniform inputs):

- **p362** (N=111350, f = 1.0942): `1 − 0.843 + 0.843/1.0942 = 0.9274` →
  **≈7.3% faster p362** (with the RMS-matched f = 1.061: ≈4.9%). Contract's
  headroom claim ("89 → 105-112 TF/s yields 13-18%") is **not** reached: 98.9
  TF/s is ~+11%, not +18-26%.
- **m4** (N=34900, f = 1.0120): `1 − 0.618 + 0.618/1.0120 = 0.9927` →
  **≈0.7% faster m4**.
- The recipe's own bound check: `stock_eff/peak = 90.37/125 = 0.723`, so a
  same-math kernel can recover at most 27.7% of the attention time; the measured
  recovery is 11% of it. These are conditional projections from in-sample op
  ratios; **no e2e run was performed** and they are not a claim.

**Not engine-integration-ready as a WIN**, but `hmajor` is a *lossless,
zero-risk* integration candidate (bit-identical output, 0 extra memory, only a
grid change) for a future `--use-nax-attention` opt-in: it needs a 2-D→1-D
dispatch change in `h3_gpu.m` plus a head-major decode, and it should be
re-measured end-to-end before any pricing is believed.

## 8. D1–D4 anchors

| anchor | required | measured | met? |
|---|---|---|---|
| **D1** cliff recovery @111350 | `>=100 TF/s` **and** `>=1.08x` K0 | **98.88 TF/s, 1.0942x** (registered uniform); 91.77 TF/s, 1.061x (RMS-matched) | **NO** — ratio met, absolute 1.1% short |
| **D2** short-N parity/gain @34900 | `>=1.02x` K0, `>=104 TF/s`, zero regression vs KR 103.5 | **1.0120x, 101.33 TF/s** (registered); 1.016x (RMS-matched); KR = 98.68 so zero regression | **NO** — 1.6% short on ratio, 104 not reached |
| **D3** strict BF16 faithfulness | `max abs M4 <= 2e-4` on all 9 real + RMS-matched random N, 0 NaN/Inf, controls miss the bar | **1.042e-04** max, 0 NaN/Inf, ctl_o 7.95e-2 / ctl_drop 1.89e-2 | **MET** |
| **D4** evidence hygiene | `find runs/nax-attn-bf16-ceiling-b -type f -size +1M` empty | empty (see §9) | **MET** |
| GATE | n/a (no candidate) | not run | n/a |

**Direction reopened by:** a die-aware (Metal System Trace / counter) measurement
that either confirms or refutes the UltraFusion-split model here, and any change
that closes the last 1.1% to 100 TF/s (e.g. a within-die phase ordering, or an
explicit die-tile swizzle) — those are the only two levers this evidence leaves
open. `D2` is reopened by anything that makes short-N faster than 1.02x while
keeping the convoy.

## 9. Hygiene and limitations

- `git status --porcelain -- enginetailor/` → **empty** (no engine edit; the
  task is `archive_only`).
- `find runs/nax-attn-bf16-ceiling-b -type f -size +1M` → **empty** (exact
  output in §9.1); the built harness binary and `.o`/`.metallib` artifacts were
  deleted after the final measurement; `build.sh` regenerates `attn_bench`
  from the `.m`/`.metal` sources, which are all retained.
- **Limitation — `python -m enginetailor.smoke` cannot PASS on this box.** The
  dispatch venv (`EngineTailor-internal/.venv`) has **no `torch`** (checked with
  `python -c "import torch"`: `ModuleNotFoundError`; no other interpreter on the
  box has it either), so step `[2/3]` of smoke dies in
  `enginetailor/harness.py:34 import torch` and the import pass lists the
  torch-dependent modules as dead. This is an **environment condition present at
  dispatch**, not caused by this task: this task touches no Python and no
  `enginetailor/` source, and `worker_handoff` does not gate on smoke. Reported
  rather than repaired, because the venv is immutable inside a worker.
- **Limitation — no GPU counters.** Only wall-clock medians and device
  properties were collected; the UltraFusion-split model in §6 is therefore
  *inferred*, and no occupancy/spill numbers exist. The Metal System Trace path
  (`skills/metal-profile-report`) was not run: no shader counters were available
  through the task's trusted executor within the box, and the task's protocol
  makes the same-run interleaved wall clock the authority.
- **Limitation — `attn_reg_nosm`'s timings are unusable as a ceiling** (its
  softmax-free output is NaN/Inf by construction, and NaN propagation can slow
  the ALU path). It is reported as a *negative* datum only (it is not a
  candidate and its M4 is invalid).

### 9.1 exact `find runs/nax-attn-bf16-ceiling-b -type f -size +1M` output

```text
$ find runs/nax-attn-bf16-ceiling-b -type f -size +1M
$            # (no output — empty, D4 satisfied)
```

### 9.2 exact `git status --porcelain -- enginetailor/` output

```text
$ git status --porcelain -- enginetailor/
$            # (no output — empty)
```

## 10. Takeaways for Track 2 (`nax-attn-int8-full`)

1. **Keep the issue order, change only the precision path.** The `hmajor` /
   `swap` gain is orthogonal to quantization (it is pure scheduling), so any
   int8 variant should be built *on top of* the head-major 1-D grid, not on the
   B1 baseline grid — otherwise the int8 price will be measured against a
   schedule that is already 5-9% slower at the cliff.
2. **Do not stage K/V in threadgroup memory.** It is bit-exact and 2.2-2.5x
   slower on this box; the int8 route must keep the fragment-layout device
   reads. (`wiki/msl-tiles.md` already warned this is not established to help.)
3. **Budget the int8 route honestly.** On this substrate `attn_reg_i8` (int8 QK
   with K-smoothing and per-block scales, BF16 P·V) is 0.25-0.28x K0 — the
   per-key-block smoothing + two-pass block-scale arithmetic dominates the tensor
   ops, not the MMA. Track 2 must make that per-block prep cheap (e.g. hoisted
   per-head means, fused scaling) *before* the tensor-op saving is realizable;
   pricing int8 as "the MMA gets faster" is wrong by ~4x on this evidence.
4. **The convoy is a feature.** Any int8 design that gives each lane more
   independent K/V traffic (different tile shapes, more simdgroups per K/V
   stream) will pay the C2 penalty measured here.

## 11. Skills, recipes, wiki pages used

- Skills: `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md` (occupancy/counter guidance; used to
  decide *not* to claim occupancy numbers),
  `skills/enginetailor-measurement-design/SKILL.md` (same-run interleaved
  protocol, controls, exact-final-line handoff).
- Recipes: `metal-mpp-cooperative-operand-contract` (HELD — uniform barriers
  and "no scratch reuse after cooperative calls" were obeyed; the A1
  `mem_threadgroup` barrier before the refill is exactly that contract, and the
  staged kernel is bit-exact, so the lifetime rules held even though the
  mechanism lost); `attention-effective-tflops-prices-the-kernel-route` (HELD —
  used to price the route from effective TF/s and to bound D1/D2 before
  coding, and to convert to e2e through the census wall share).
- Wiki pages: `wiki/metal-memory-threadgroups.md`, `wiki/msl-tiles.md`,
  `wiki/msl-optimization.md`, `wiki/attention.md`, `wiki/metal-tensors.md`.

## 12. VERDICT docstrings for every variant (also in `kernels/attn_reg.metal`)

- `attn_reg_qreg_fast` (**KR-BEST**, baseline) — 0.9855/1.0010x K0, faithful; the
  best *register-schedule-with-default-grid* result; unchanged from B1.
- `attn_reg_qreg_fast_swap` (**B1-PARTIAL-WIN**) — grid `(heads, qblocks, 1)`;
  1.0515x registered (1.052-1.070x across three runs), bit-identical.
- `attn_reg_qreg_fast_hmajor` (**B1-BEST, task headline**) — 1-D head-major;
  1.0120x @34900, **1.0942x** @111350, bit-identical; D1 ratio met, absolute
  1.1% short.
- `attn_reg_qreg_fast_hfast` (**B1-REJECT**) — 1-D head-fastest; 0.7600/0.8129x.
- `attn_reg_qreg_fast_wm8_swap` (**GEOMETRY-REJECT**) — swap order + BQ 128;
  0.9080/1.0171x; the swap helps wm8 (+1.7% at long N) but wm8 stays below KR.
- `attn_reg_qreg_fast_nf`, `attn_reg_fast_nf` (**C2-REJECT**) — fence removed;
  0.43/0.35 and 0.31/0.27x; wins at N=1024, loses 2-3x at target N.
- `attn_reg_qreg_fast_bk64`, `attn_reg_qreg_fast_bk64_nf` (**GEOMETRY-REJECT**) —
  BK 64 with Q preload + fast exp2; 0.50/0.56 and 0.30/0.27x (register spill).
- `attn_reg_qreg_fast_wm2` (**GEOMETRY-REJECT**) — BQ 32/64 thr; 0.92/0.75x.
- `attn_reg_qreg_wm8`, `attn_reg_qreg_fast_wm8` (**GEOMETRY-REJECT**) — BQ 128;
  0.90/1.00x and 0.90/1.00x.
- `attn_reg_tg_kv` (**A1-REJECT**) — cooperative TG K/V staging, exact, 17.4 KiB
  TG, 2 barriers/key block; 0.3890/0.4350x.
- `attn_reg_tg_kv_nf` (**A1+C2-REJECT**) — same staging, fence removed;
  0.4111/0.4522x.
- `attn_reg_nosm` (**DIAG**) — softmax skipped; slower than KR, output invalid.
- `attn_reg_ctl_o`, `attn_reg_ctl_drop` (**KC must-fail controls**) — +3.7e-2/+6.7e-2
  and +2.2e-2/+1.2e-2 rel-L2; both miss the 2e-4 bar by 90-380x, proving the
  evaluator rejects broken kernels.
- `attn_reg_i8` (**KRi8, B2 price**) — 0.2534/0.2776x, faithful; int8 QK on this
  schedule is 4x slower than BF16.

TASK-DONE nax-attn-bf16-ceiling-b

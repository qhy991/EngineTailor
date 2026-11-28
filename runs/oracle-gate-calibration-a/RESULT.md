---
slug: oracle-gate-calibration-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: m2_velocity_rel_l2_max_over_steps
metric_before: 0.0
metric_after: 0.03154
metric_direction: lower
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: oracle-gate-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The gate can be built on the op-level metric (M4) but not on the teacher-forced velocity metric (M2). M4 separates by ~520x on m4: K1 (faithful BF16 flash) has |m4| <= 7.2e-6 against the FP32 reference while the nearest negative, K2 (per-block int8 QK), has m4 >= 3.73e-3 at all 9 real points; K0's own error is 1.68e-3, well below every candidate delta but K1's. M2 separates on nothing: 0.02x-0.99x against the registered negative set on every reference, modality and statistic, because the single-block gain controls are not a controlled surgical harm (their frame-level effect, 23.7-30.8 dB PSNR, exceeds the whole BF16-vs-int8 GEMM swap at 28.4 dB, and is non-monotone in the gain)."
direction_evidence: RESULT.md,runs/oracle-gate-calibration-a/results/m2.json,runs/oracle-gate-calibration-a/results/m2-rows.json,runs/oracle-gate-calibration-a/results/m4-harness.json,runs/oracle-gate-calibration-a/results/m1-frames.txt
direction_reopen_trigger: "For the M2 STOP: a gain mechanism that scales monotonically with |gain-1|, or a reclassification of the single-block gain controls out of the negative set. For the M4 WIN to become usable: an owner decision on the per-modality M4 threshold and on whether the layer-O judge entry points at the op-level harness, plus the same calibration on p362 (G2b) and the M1 column at production length."
summary: "Instrument grounded four ways (zero floor byte-exact, identity perturb byte-identical to stock, route identity, and a byte-exact layout pin at all 9 stock dump points). M4 separates >= 3x on m4 (521x) and answers D5: K0's op error 1.68e-3 is 2.2x-110x below every candidate delta and the more-precise K1 has m4 < 0, so the BF16 reference is not a miscalibrated bar. M2 does not separate (0.02x-0.99x). M1 is measured only for the two single-block gain controls, whose frame/audio effect is larger than the whole int8-to-BF16 GEMM swap and non-monotone in the gain. Read-only, no candidate, no judge request."
---

# RESULT oracle-gate-calibration-a (G2a) — calibrating the oracle-referenced gate on m4

**Read-only measurement** (`change_class: measurement`, `integration_policy: archive_only`). No source is
promoted, no candidate was built, no judge trial was requested, the oracle / judge / reference-store
semantics are untouched, and `vendor/h3c` is back at the dispatch base
(`git status --porcelain -- enginetailor/` empty, `source_digest b0be1b59d943…`, HEAD = `.task-base` =
`4cab5503`). GATE is not applicable (no candidate); `gate: FAIL` is the contract's declared front-matter
value for a task whose win bar is a read-only measurement.

## 0. Answer first

| # | question | measured |
|---|---|---|
| 1 | zero floor | **PASS** — stock teacher-forced 4-step at m4 reproduces the store's `out-k.{v,a}` byte for byte at k ∈ {0,6,13,19} (rel-L2 = 0), frames/PCM = the frozen capture. |
| 2 | identity perturb | **PASS** — `n0` (`25:1.00`) byte-identical to stock. The perturb path adds no numerics. |
| 3 | route identity | `H3_NAX=0` ≡ oracle-flag-set-O; exact re-route ≡ stock; both byte-identical. |
| 4 | **layout pin** | **PASS, byte-exact at all 9 points**: `attention_heads` (= `qkv`), **offset 0**, **head-major `[56, 34900, 128]`**. mismatch = 0, rel-L2 = 0.000e+00. My earlier "non-zero offset" diagnosis was **wrong** — see §3. |
| 5 | **M4 separation ≥ 3×** | **YES — 521×.** worst positive K1 \|m4\| = 7.153e-6; best negative K2 m4 = 3.728e-3. Holding with or without n1 in the set. |
| 6 | **D5** — is K0's 1.68e-3 error "comparable to candidate deltas"? | **No.** K0's error is 1.68e-3; the candidate deltas are 3.73e-3 (K2, 2.2×), 7.65e-3 (N1, 4.6×) … 1.83e-1 (N2-4, 109×). The more-precise K1 has m4 ≤ 0, so an excess-error rule does not reject a strictly better kernel. The D5 reopen trigger is **not** fired. |
| 7 | M2 separation ≥ 3× | **NO — 0.02×–0.99×** on every reference, modality and statistic (excess, raw, per-row worst, median). |
| 8 | M2 without the single-block gain controls | audio **7.55×** (passes), video **2.56×** (fails). |
| 9 | **M1** | measured for the two gain controls only: n7 (×1.01) frames **23.7 dB** median vs stock / PCM rel-L2 **1.14**; n8 (×1.05) **30.8 dB** / **0.71**. For scale, the entire int8→BF16 GEMM swap is 28.4 dB / 0.295. Not measured: fp32, n1, q1, n2, p3, p6 — see §5. |
| 10 | A3 ratio N1/K2 | 1.75–2.27 at the 9 points (fails the ≥3× bar). |

## 1. Instrument

`patches/g2a-instrument.patch` (740 lines; `h3_dit.c`, `h3_gpu.h`, `h3_gpu.m`) = stage-1 `diag-tf.patch` +
the substrate's `diag-qkv.patch` + the G2a additions: `H3_DIAG_TF_STEPS` (2.9× cheaper teacher forcing,
exact at the selected steps), `H3_DIAG_ATTN_MODE` (`fp32`, `qdq-tensor8`, `qdq-block8`, `qdq-block8s`,
`qdq-block6`, `qdq-block4`) at the SDPA call site only, and `h3_gpu_set_head_major_sdpa_inputs()`. Build
`source_digest 4d4de69dc6ef…`, `binary_sha256 b1693850…`, 0 warnings; lane smoke PASS.

**Reviewer-driven fixes this round.** (a) `h3_diag_quantize()` smooths **K only**, per-head **per-channel**,
over all tokens — the K2 kernel's `kmean[heads][head_dim]`; the docstring now states the correct mechanism
(per-channel K-mean subtraction *is* softmax-invariant, which is why smoothing is used, and the buggy
variant's comment claiming otherwise is gone). The buggy variant is archived as
`patches/g2a-instrument-superseded-qsmooth.patch` with its numbers in `results/m2-superseded-qsmooth.json`
(VERDICT: SUPERSEDED — invalid). (b) The harness comparison layout is fixed, see §3.

## 2. Grounding (§4.6)

Zero floor / identity perturb / route identity as in §0. **Deviation:** the QKV dump ran at steps
**{0, 6, 19}**, not the TASK's `{0, 10, 19}`, because step 10 is not teacher-forced under
`H3_DIAG_TF_STEPS=0,6,13,19` and so its DiT forward is skipped. Steps 0 and 19 (the TASK's first and last)
are covered; step 6 replaces step 10. Costs: the dump run 185.1 s, peak 27.9 GB.

## 3. Layout pin (§4.6) — established, and my earlier diagnosis was wrong

My round-2 handoff blamed a non-zero output offset. **That was wrong.** The harness's real-point
comparison read the engine dump **row-major** (`eng + (r*HEADS + h)*HEAD_DIM`) while K0's own output is
head-major; comparing a correct result with a permuted copy of itself gives rel-L2 ≈ √2 = 1.414, which is
exactly the 1.41 measured. Under stock `run_block` takes the `head_major_attention_output` branch and
`h3_gpu_sdpa_bf16_head_major_output` passes `outputHeadMajor=1`, so the engine writes `[heads, N, dim]`. My
`cmp` argument ("no third of the `sdpa` file matches q/k/v") does not bear on the offset: those thirds are
the pre-norm/pre-RoPE fused QKV projection, not the post-norm q/k/v dumps.

Fix: the harness was copied into `runs/oracle-gate-calibration-a/harness/` (the evidence copy untouched) and
a `--engine-head-major` flag added, comparing against `eng + (h*N + r)*HEAD_DIM`, reading the first
`N*heads*dim` elements. Rerun on the existing dump:

| point | mismatch | rel-L2 | max-abs |
|---|---|---|---|
| s0-b2, s0-b25, s0-b47 | **0** | **0.000e+00** | **0** |
| s6-b2, s6-b25, s6-b47 | **0** | **0.000e+00** | **0** |
| s19-b2, s19-b25, s19-b47 | **0** | **0.000e+00** | **0** |

**Pin result: buffer `attention_heads` (= `qkv`), offset 0, head-major `[56, N, 128]`.** Full stdout for all
9 points: `results/m4-harness.json`, `results/m4-harness-table.txt` (deduped; the harness also appends its
own copy of each point, which is why the raw files carry 18 records for 9 points).

## 4. M4, op level (§4.5) — the gate metric that works

FP32 MPSGraph SDPA on the dumped Q/K/V, validated against a CPU double reference on sampled rows
(`ref32_rel_l2_vs_cpu_rows` 6.2e-6 – 1.9e-5). `m4` = kernel error − K0 error.

| point | K0 err vs FP32 | K1 BF16 flash rel / m4 | K2 int8 QK rel / m4 | N1 per-tensor rel / m4 | N2 6-bit rel / m4 | N2 4-bit rel / m4 |
|---|---|---|---|---|---|---|
| s0-b2 | 1.6865e-3 | 1.6807e-3 / −5.81e-6 | 9.2517e-3 / 7.5651e-3 | 1.4957e-2 / 1.3271e-2 | 3.7486e-2 / 3.5800e-2 | 1.8001e-1 / 1.7833e-1 |
| s0-b25 | 1.6862e-3 | 1.6791e-3 / −7.15e-6 | 8.5428e-3 / 6.8565e-3 | 1.6336e-2 / 1.4650e-2 | 3.4185e-2 / 3.2499e-2 | 1.5223e-1 / 1.5055e-1 |
| s0-b47 | 1.6829e-3 | 1.6791e-3 / −3.86e-6 | 9.9148e-3 / 8.2319e-3 | 1.8910e-2 / 1.7227e-2 | 3.9898e-2 / 3.8215e-2 | 1.7847e-1 / 1.7678e-1 |
| s6-b2 | 1.6834e-3 | 1.6787e-3 / −4.62e-6 | 8.9593e-3 / 7.2759e-3 | 1.4639e-2 / 1.2956e-2 | 3.6260e-2 / 3.4577e-2 | 1.7675e-1 / 1.7506e-1 |
| s6-b25 | 1.6846e-3 | 1.6784e-3 / −6.26e-6 | 8.1402e-3 / 6.4556e-3 | 1.5454e-2 / 1.3769e-2 | 3.2730e-2 / 3.1045e-2 | 1.4579e-1 / 1.4411e-1 |
| s6-b47 | 1.6763e-3 | 1.6730e-3 / −3.29e-6 | 8.9283e-3 / 7.2520e-3 | 1.7880e-2 / 1.6204e-2 | 3.6076e-2 / 3.4400e-2 | 1.7189e-1 / 1.7021e-1 |
| s19-b2 | 1.6804e-3 | 1.6783e-3 / −2.07e-6 | 5.4087e-3 / 3.7283e-3 | 9.3275e-3 / 7.6472e-3 | 2.1215e-2 / 1.9535e-2 | 9.9931e-2 / 9.8251e-2 |
| s19-b25 | 1.6810e-3 | 1.6757e-3 / −5.24e-6 | 7.8744e-3 / 6.1934e-3 | 1.4577e-2 / 1.2896e-2 | 3.1627e-2 / 2.9946e-2 | 1.4143e-1 / 1.3975e-1 |
| s19-b47 | 1.6753e-3 | 1.6722e-3 / −3.06e-6 | 9.3412e-3 / 7.6659e-3 | 1.9095e-2 / 1.7420e-2 | 3.7914e-2 / 3.6238e-2 | 1.8475e-1 / 1.8308e-1 |

**M4 separation row.** worst positive = K1, max |m4| = **7.153e-6** (stock is 0 by definition); best
negative = K2, min m4 = **3.7283e-3**; **ratio 521×** — ≥3× with n1 both included and excluded (K2 is the
smaller of the two in every case). A3 ratio N1/K2 = 1.754, 2.137, 2.093, 1.781, 2.133, 2.234, 2.051, 2.082,
2.272 → **1.75–2.27**, i.e. per-tensor int8 is *not* ≥3× worse than the per-block int8 kernel.

**D5 answered.** K0's own op error is 1.68e-3 rel-L2 against FP32. The candidate deltas that the gate must
separate start at 3.73e-3 (K2) and reach 1.83e-1 (N2-4) — 2.2× to 109× K0's error — and the faithful K1 has
m4 ≤ 0. So the BF16 reference error is **not** "comparable to candidate deltas": it is comfortably below
them, an excess-error rule against it does not reject a strictly more precise kernel, and D5 does not fire.

## 5. M1, free-running at production length

Two runs completed; both are stock-route controls. `H3_CPU_SAMPLER=1`, no teacher forcing, 20 steps,
1344×768×107, frames + PCM.

| id | control | real_s | frames vs stock | frames vs oracle | PCM vs stock | PCM vs oracle |
|---|---|---|---|---|---|---|
| n7 | gain ×1.01 block 25 | 561.3 | PSNR min 21.51 / med **23.69** / first 45.51 / mid 23.43 / last 23.05 | min 20.93 / med 22.61 | rel-L2 **1.1425** (SNR −1.16 dB) | 0.4871 (6.25 dB) |
| n8 | gain ×1.05 block 25 | 563.6 | min 26.31 / med **30.84** / first 47.53 / mid 30.79 / last 30.75 | min 23.32 / med 28.06 | rel-L2 0.7078 (3.00 dB) | 0.9462 (0.48 dB) |

PSNR is over the 12 sampled frames `{0,10,…,90,106}` (min/median/first/middle/last); the full-pixel MSE per
frame is exact, the frame *set* is sampled for time. Frames are **not** byte-identical to stock or oracle.
Against G1's reference scale at m4 (**d(stock, oracle) = 28.41 dB frames / 0.295 audio rel-L2**): a 1 % gain
on ONE block's attention-output projection moves the video by 23.7 dB and the audio by 1.14 rel-L2 — i.e.
**more than replacing every int8 GEMM in the model with BF16** — and the 5 % gain moves them less
(30.8 dB / 0.71). This is the M2 gain anomaly reproducing at frame level, and it settles the "is the
single-block control a surgical harm?" question: **no.**

**Why only two M1 controls.** The worker's foreground call cap is 600 s. Measured 4-step costs scale to
20 steps as encoders(~86 s) + 5× the 4-step denoise: stock 561 s; `p3` (+8.5 s per 4 steps → +42 s) ≈ 603 s
> cap; `fp32` (509 s per 4 steps → ≈ 21 min), `q1`/`n2`/`n3` (405 s → ≈ 17 min), `n1` (301 s → ≈ 13 min).
The `fp32` mode alone spends ≈ 0.68 s per block in the Float32 SDPA, which is ≈ 11 min of the 20-step
denoise. So `fp32`, `n1`, `q1`, `n2`, `p3` and `p6` are **not measured** at M1 — an implementation/wall-clock
limitation of the host-side instrument, not a negative result. `p6` additionally has no implementation
(the `k1` mode is unimplemented; TASK §2.2 offers a MPSGraph per-head fallback, not built).

## 6. M2 separation table (§4.1) — unchanged from round 2

21 controls measured at m4, teacher-forced at k ∈ {0,6,13,19}. Convention: `excess = d(v_c, v_R) −
d(v_stock, v_R)` — so `z0`'s excess is 0 by construction and a *reference's* excess against itself is
**−d(stock, ·)** (negative), not 0. Full tables (max, median, raw, per-row worst, per-step) in
`results/m2.json` and `results/m2-rows.json`; the printed table in `results/separation-m2.txt`.

| id | control | Vmax excess | Vmed | Amax | Vraw max | Vrow worst |
|---|---|---|---|---|---|---|
| z0 | stock | 0 | 0 | 0 | 0 | 0 |
| n0 | gain ×1.00 | 0 | 0 | 0 | 0 | 0 |
| R_gemm | oracle flags O | 2.283e-02 | 9.932e-03 | 1.771e-02 | 6.104e-02 | 2.492e-01 |
| R_attn | `fp32` SDPA | −1.224e-02 | −1.566e-02 | −3.058e-02 | 4.756e-02 | 1.699e-01 |
| p1 | bf16-qkv | **3.154e-02** | 5.510e-03 | 4.401e-03 | **6.742e-02** | 1.771e-01 |
| p2 | bf16-attention-output | 9.246e-03 | 1.279e-03 | 1.485e-02 | 6.076e-02 | **2.266e-01** |
| p3 | bf16-mlp | 1.448e-02 | 3.129e-03 | 4.012e-03 | 5.817e-02 | 1.835e-01 |
| p4 | H3_NAX=0 | 2.283e-02 | 9.932e-03 | **1.771e-02** | 6.104e-02 | 2.492e-01 |
| p5 | exact re-route | 0 | 0 | 0 | 0 | 0 |
| n1 | per-tensor int8 | 8.088e-02 | 5.406e-02 | 1.337e-01 | 1.277e-01 | 4.483e-01 |
| n2 | 6-bit QK | 1.341e-01 | 1.256e-01 | 5.459e-01 | 1.802e-01 | 5.736e-01 |
| n3 | 4-bit QK | 3.759e-01 | 2.562e-01 | 9.467e-01 | 4.277e-01 | 1.030e+00 |
| n4 | gain ×1.02 block 2 | 2.186e-02 | 1.944e-03 | 6.718e-02 | 6.445e-02 | 1.744e-01 |
| n5 | gain ×1.02 block 25 | 4.252e-03 | −7.639e-05 | 1.227e-02 | 4.099e-02 | 1.767e-01 |
| n7 | gain ×1.01 block 25 | 7.800e-03 | −7.322e-06 | 7.542e-02 | 4.323e-02 | 1.482e-01 |
| n8 | gain ×1.05 block 25 | **4.911e-04** | 3.874e-05 | 1.732e-02 | 3.209e-02 | 2.280e-01 |
| n9 | `--layers 46` | 1.317e-01 | 5.082e-02 | 2.073e-01 | 1.793e-01 | 9.696e-01 |
| n7x | gain ×1.10 block 25 | 5.193e-03 | 4.289e-03 | 1.960e-02 | 4.445e-02 | 1.438e-01 |
| n7y | gain ×1.20 block 25 | 2.575e-02 | 4.958e-03 | 6.298e-02 | 6.508e-02 | 2.597e-01 |
| q1 | `qdq-block8` K-smoothed | 2.971e-02 | 1.574e-02 | 1.163e-01 | 7.363e-02 | 4.657e-01 |
| q2 | `qdq-block8s` | 1.890e-02 | 1.276e-02 | 1.234e-01 | 7.231e-02 | 2.231e-01 |

Separation, four statistics, R_attn reference: **0.02×** (video excess, worst+ p1 3.154e-02 / best− n8
4.911e-04), **0.69×** (audio excess), **0.48×** (video raw), **0.65×** (video per-row worst), ≈0× (video
median). R_gemm reference: 0.22× / 0.80× / 0.48× / 0.67×. With the single-block gain controls removed from
the negative set: video **2.56×** (best− n1 8.088e-02), audio **7.55×** — audio only.

Probes as fractions of the [worst positive … n1] interval (R_attn, excess max): q1 video **−0.037** (inside
the positive band), audio 0.851; q2 video −0.256, audio 0.911; n1 1.000 (the interval end). Against
[worst positive … n3]: n1 = 0.143 (video) / 0.125 (audio), n2 = 0.298 / 0.569.

**Gain-response probe (block 25, video, k = 0).** d(·, stock): ×1.00 → 0; ×1.01 → 4.32e-2; ×1.02 → 4.10e-2;
×1.05 → 3.21e-2; ×1.10 → 4.44e-2; ×1.20 → 6.51e-2. Non-monotone, with a gain-independent ~3–4e-2 floor
until ×1.20; the arms are mutually near-equidistant (d(n7,n5) 3.08e-2, d(n5,n8) 3.82e-2, d(n7,n8) 4.20e-2).
The `25:1.0001` probe was **not** run (clock). Leading hypothesis, now corroborated at M1: the stock route
re-quantizes activations to int8 per block with a runtime amax scale, so any residual change flips rounding
boundaries and the measured difference is dominated by those flips. Not proven; the decisive BF16-route
experiment is impossible with this knob (`perturb_attention_output` needs the int8 scales the BF16 routes do
not allocate). **No control is reclassified**; both readings of the negative set are reported.

## 7. Not measured

* M1 for `fp32`, `n1`, `q1`, `n2`, `p3`, `p6` (see §5 for the measured reason) and `n6` (`gain ×1.02 block
  47`) anywhere.
* The **QDQ emulations on real points** (TASK §3B): the op error of the `qdq-*` emulations at the 9 dump
  points, and the N1 emulation-vs-kernel agreement, are **not measured** — the harness runs compiled Metal
  kernels and does not expose their outputs, and a Python re-derivation of full-N attention is not feasible
  for N = 34900. Consequently q1/q2 have no M4 placement in §4; their M2 placement is in §6.
* The `25:1.0001` gain-floor probe.
* M1 oracle/R_attn frame references: only stock (frozen capture) and oracle (G1 store) frames exist.

## 8. Cost

M2 teacher-forced (4-step) controls: stock-like 176–202 s, `n1` 301 s, `q2` 376 s, `q1`/`n2`/`n3` 405–484 s,
`fp32` 509 s. M1 (20-step, free-running): `n7` 561.3 s, `n8` 563.6 s. QKV dump 185.1 s. Harness: ~74 s per
point, 9 points. Peak footprint max 32.5 GiB (fp32), ceiling 84 GB. `escaped: []` on every run.

## 9. Boundaries, cleanup, skills

Never edited: `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
`vendor/h3c/tests/`, `orchestrate/minimax_h3_judge.py`, the judge config, the reference store, the read-only
oracle store. `vendor/h3c` restored to base. Every model process ran through `runner.run_cell` under the
shared Metal lock; the harness (a CPU/GPU op-level benchmark, no model weights) ran directly. No package
installed; no credentials printed; the evidence harness copy was not edited (the patched copy lives in the
workspace).

Skills: `skills/enginetailor-acceptance/SKILL.md` §3–§4; `skills/enginetailor-measurement-design/SKILL.md`
§2 with `references/metal.md`; `skills/metal-profile-report/SKILL.md`; Metal KernelWiki
`quantized-matmul-validation`, `mlx-float32-precision` (hypotheses only). The compiled contract's
`recipe_ids` is empty, so no recipe outcome is claimed.

## 10. Cleanup and verdict

**Cleanup (TASK §5).** `runs/oracle-gate-calibration-a/cleanup.py` deleted the QKV dump tree, every per-run
frame directory, every per-step latent dump and the rendered MP4/PCM: **3044 files, 37.28 GB**, recorded
with path + byte count + sha256 in `results/deleted-manifest.json`. Every `record.json`, `summary.json`,
`index.json`, stderr/stdout log, patch, script, text table and JSON result is kept; `runs/oracle-gate-calibration-a`
is now 5.3 MB.

**STOP.** The gate this task was asked to calibrate **can be built on M4** — it separates by ~520× on m4 and
the BF16 reference is not a miscalibrated bar (D5 answered) — and **cannot be built on M2**, which separates
on nothing against the registered negative set, because the single-block gain controls are not a controlled
surgical harm (their M1 frame/audio effect exceeds the whole int8→BF16 GEMM swap and is non-monotone in the
gain). The instrument is grounded four ways. Not measured: M4 for the QDQ emulations, M1 for the attention
modes and the BF16 routes, `n6`, the `25:1.0001` probe.

TASK-DONE oracle-gate-calibration-a

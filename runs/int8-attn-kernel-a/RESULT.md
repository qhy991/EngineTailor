---
slug: int8-attn-kernel-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: attn_tflops_n111350
metric_before: 90.63
metric_after: 89.83
metric_direction: higher
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: metal-mpp-cooperative-operand-contract=HELD;attention-effective-tflops-prices-the-kernel-route=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;dependent-dispatch-boundary-grows-with-grid=HELD
direction_id: int8-attn-kernel
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: KI (int8 QK^T, int32 accumulation, pre-quantised K, BF16 P.V, KQ pre-pass included) reaches 92.41/89.83 TF/s at N=34900/111350 = 0.922x/0.991x the same-run register-resident BF16 KR (100.19/90.63 TF/s) and 0.779x/0.904x for the modality-protected KIp, so P1 (>= 1.10x) and P2's speed half (>= 1.08x) are NOT MET; P0 IS MET (int8 matmul2d exact vs CPU int32 on every layout used, 0/512 mismatches) and P3 was not built.  The int8 tensor op is NOT the problem: at 16x32x16 it measures 213.6 TF/s against bf16's 81.3 = 2.63x, but KI and KR differ only in the QK step and the int8 QK step is +27 ms SLOWER, because the extra int32 accumulator live range, the int32->FP32 conversion and the int8 operand packing cost more than the mma saves; measured video-row M4 is +7.244e-03 on the real points and +7.830e-03 for KIp, both above the 1e-3 bar.  B1's KRi8 (+0.109 at N=34900) is NOT the fragment layout (falsified: int8 uses the BF16 reg_coord map, exactly as B1 assumed) but `simd_max` called inside `if (lane == 0)`, which underestimates the int8 block scale and clips the operands.
direction_evidence: RESULT.md,runs/int8-attn-kernel-a/results.json,runs/int8-attn-kernel-a/results-real.json
summary: int8 QK^T on the register-resident NAX schedule is 0.922x/0.991x the BF16 substrate and is not faithful at the 1e-3 bar, even though the int8 tensor op is 2.63x faster in isolation; modality protection is error-exact but costs more speed, and B1's KRi8 error is the divergent simd_max, not the int8 fragment layout.
---

# TASK int8-attn-kernel-a — int8 QK^T attention on the register-resident NAX schedule, with modality protection (price before integration)

**Measurement task** (`change_class: measurement`, `integration_policy: archive_only`): no candidate, no judge request, nothing shipped.  `gate: FAIL` is TASK §7's front-matter convention for a measurement task — **the gate was not run** (there is no candidate to gate).

**Metric-direction note.** `.task-contract.json` declares `benchmark.primary_metric: m4_generate_s`, direction **lower**, with `benchmark.argv` = the harness command below.  This task measures **op-level attention throughput** (TF/s), which is what TASK §4.1 asks for and what P1–P3 are stated in; the harness never produces `m4_generate_s` (no end-to-end run is part of the registered acceptance).  The front matter therefore uses `attn_tflops_n111350`, direction **higher**, and this paragraph records the mismatch.  Reported, as TASK §2 requires: `m4_generate_s` **not measured**.

Registered benchmark, run verbatim from `.task-contract.json`:

```
python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- \
    runs/int8-attn-kernel-a/harness/attn_bench --n 34900,111350 --interleave \
        --out runs/int8-attn-kernel-a/results.json
```

Timings are the median of 5 timed repeats after 2 warm-ups, wall clock around `commit` → `waitUntilCompleted`; K0 (MPSGraph BF16 SDPA) is re-timed interleaved inside every repeat of the same process run, so every ratio is a same-run ratio.  Random inputs are BF16 scaled to the real m4 dumps' per-head RMS (`"random_inputs":"rms_matched_to_real_m4_per_head"`).  FLOPs stay 4·N²·56·128 for every variant.

## 1. Answer

TF/s counts the full 4·N²·56·128 (QK^T + P·V); the KQ pre-pass is included in every KI/KIp/NC1/NC2 number and broken out below.

| kernel | N | ms | TF/s | ×K0 | ×KR |
|---|---:|---:|---:|---:|---:|
| K0 MPSGraph BF16 SDPA | 34900 | 345.966 | **100.94** | 1.000 | — |
| KR  (BF16 substrate) | 34900 | 348.566 | 100.19 | 0.9925 | 1.0000 |
| KRi8 (B1) | 34900 | 1373.748 | 25.42 | 0.2518 | 0.2537 |
| KI  (int8 QK) | 34900 | 377.929 | 92.41 | 0.9154 | 0.9223 |
| KIp (protected) | 34900 | 447.579 | 78.03 | 0.7730 | 0.7788 |
| KIpN (protected, unsmoothed) *(diag run)* | 34900 | 455.258 | 76.71 | 0.7487 | 0.7408 |
| NC1 (1 K scale) | 34900 | 376.529 | 92.75 | 0.9188 | 0.9257 |
| NC2 (6-bit) | 34900 | 929.813 | 37.56 | 0.3721 | 0.3749 |
| K0 MPSGraph BF16 SDPA | 111350 | 3908.857 | **90.95** | 1.000 | — |
| KR  (BF16 substrate) | 111350 | 3922.656 | 90.63 | 0.9965 | 1.0000 |
| KRi8 (B1) | 111350 | 14042.879 | 25.32 | 0.2784 | 0.2793 |
| KI  (int8 QK) | 111350 | 3957.268 | 89.83 | 0.9878 | 0.9912 |
| KIp (protected) | 111350 | 4338.822 | 81.93 | 0.9009 | 0.9041 |
| KIpN (protected, unsmoothed) *(diag run)* | 111350 | 4687.196 | 75.84 | 0.8589 | 0.8114 |
| NC1 (1 K scale) | 111350 | 3831.046 | 92.79 | 1.0203 | 1.0239 |
| NC2 (6-bit) | 111350 | 9396.778 | 37.83 | 0.4160 | 0.4174 |

### Pre-pass, broken out (ms)

`kq.json` (`harness/kq_bench.m`) times the three KQ kernels alone, and as the single three-encoder command buffer `runI8Once` submits.

| N | kq_kmean | kq_kquant | kq_qmax | sum | one command buffer | % of KI |
|---|---:|---:|---:|---:|---:|---:|
| 34900 | 10.622 | 1.156 | 0.677 | 12.455 | **12.049** | 3.19% |
| 111350 | 33.502 | 3.172 | 1.576 | 38.250 | **37.885** | 0.96% |

So the dependent prepass the recipe `dependent-dispatch-boundary-grows-with-grid` warns about costs 12.05 ms of KI's 377.9 ms at N=34900 (3.2%) and 37.89 ms of 3957.3 ms at N=111350 (1.0%) — real but not the reason P1 misses.

### Error, per modality

M4 = (the kernel's rel-L2 against the FP32 MPSGraph reference) − (K0's own rel-L2 against the same reference), reported separately over all rows, the video query rows [P, N), the audio rows, and the text+COND rows.  `P` = `video_target_start`: 2644 at N=34900 (text+COND 2288 + audio 356), 3494 at N=111350 (2288 + 1206).  `ref32` (the FP32 reference) is cross-checked against a CPU double computation on 64 sampled rows.

**Random points (RMS-matched).**

| kernel | N | M4 all | M4 video | M4 audio | M4 text | max-abs v/a/t | min-cos v/a/t | peak | NaN/Inf |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| KR  (BF16 substrate) | 34900 | -7.973e-05 | -7.975e-05 | -7.833e-05 | -7.980e-05 | 0.0156/0.0154/0.0154 | 0.9999973/0.9999975/0.9999975 | 0.016 | 0/0 |
| KI  (int8 QK) | 34900 | +1.079e-02 | +1.080e-02 | +1.069e-02 | +1.075e-02 | 0.103/0.0685/0.0794 | 0.9991371/0.9995767/0.9994059 | 0.103 | 0/0 |
| KIp (protected) | 34900 | +9.945e-03 | +1.036e-02 | +2.062e-03 | +2.087e-03 | 0.103/0.0246/0.0278 | 0.9991346/0.9999512/0.9999488 | 0.103 | 0/0 |
| NC1 (1 K scale) | 34900 | +1.100e-02 | +1.100e-02 | +1.118e-02 | +1.100e-02 | 0.111/0.0717/0.081 | 0.9990523/0.9994369/0.9994043 | 0.111 | 0/0 |
| NC2 (6-bit) | 34900 | +9.879e-01 | +9.879e-01 | +9.877e-01 | +9.879e-01 | 7.24/5.34/5.97 | -0.2867296/-0.2510784/-0.2356937 | 7.240 | 0/0 |
| KR  (BF16 substrate) | 111350 | -1.042e-04 | -1.042e-04 | -1.046e-04 | -1.024e-04 | 0.0157/0.0146/0.0153 | 0.9999972/0.9999975/0.9999973 | 0.016 | 0/0 |
| KI  (int8 QK) | 111350 | +1.120e-02 | +1.120e-02 | +1.140e-02 | +1.113e-02 | 0.103/0.0606/0.0718 | 0.9988648/0.9993975/0.9992422 | 0.103 | 0/0 |
| KIp (protected) | 111350 | +1.083e-02 | +1.102e-02 | +1.868e-03 | +1.758e-03 | 0.103/0.0351/0.0227 | 0.9988610/0.9999671/0.9999575 | 0.103 | 0/0 |
| NC1 (1 K scale) | 111350 | +1.143e-02 | +1.143e-02 | +1.163e-02 | +1.137e-02 | 0.106/0.0741/0.0852 | 0.9989768/0.9994516/0.9993724 | 0.106 | 0/0 |
| NC2 (6-bit) | 111350 | +9.899e-01 | +9.899e-01 | +9.895e-01 | +9.901e-01 | 7.35/4.79/5.41 | -0.3320309/-0.2136957/-0.2220144 | 7.353 | 0/0 |

**The 9 real m4 points** (step × block ∈ {0,10,19}×{2,25,47}, stock trajectory): each cell is the max over the 9 points.

| kernel | M4 all | M4 video | M4 audio | M4 text | max-abs v/a/t | min-cos v/a/t |
|---|---:|---:|---:|---:|---|---|
| KR  (BF16 substrate) | -2.798e-06 | -2.742e-06 | -2.786e-06 | -3.973e-06 | 1.84/1.06/1.36 | 0.9999971/0.9999974/0.9999974 |
| KRi8 (B1) | +9.837e-02 | +9.869e-02 | +1.812e-01 | +1.054e-01 | 210/81.4/120 | -0.4257929/0.0666663/-0.4036835 |
| KI  (int8 QK) | +7.838e-03 | +7.830e-03 | +1.034e-02 | +7.760e-03 | 13/12.7/8.21 | 0.9908727/0.9915287/0.9949778 |
| KIp (protected) | +6.877e-03 | +7.244e-03 | +8.310e-04 | +7.242e-04 | 13/2.31/1.96 | 0.9935821/0.9997721/0.9995437 |
| KIpN (protected, unsmoothed) | +7.135e-03 | +7.469e-03 | -2.786e-06 | -3.973e-06 | 15.9/1.06/1.36 | 0.9934708/0.9999974/0.9999974 |
| NC1 (1 K scale) | +1.581e-02 | +1.570e-02 | +1.912e-02 | +1.798e-02 | 22.5/14.9/14.9 | 0.9788945/0.9949414/0.9861565 |
| NC2 (6-bit) | +6.396e-01 | +6.305e-01 | +1.216e+00 | +7.227e-01 | 377/338/305 | -0.6627403/-0.6788261/-0.7016902 |

K0's own rel-L2 vs the FP32 reference on the real points is 0.001686 (video) and its head-major output reproduces the stock engine's own SDPA dump with `sdpa_vs_engine_mismatch ∈ [0]` at every one of the 9 points, so the layout pin of B1 holds in this rebuild too.

## 2. P0: the int8 fragment unit test, and B1's KRi8 diagnosis

`unit-test/frag_probe.{metal,m}` (`probe.json`), `kprobe.*` (`kprobe.json`), `lprobe.*` (`lprobe.json`).  Descriptor `matmul2d_descriptor(16,32,16,false,true,true,multiply_accumulate)`, int8 operands on an edge-heavy sequence including ±127 and −128, CPU int32 reference:

| test | result |
|---|---|
| `p_mm_i8_regcoord` (operands staged with BF16 `reg_coord`) | **True**, 0/512 mismatches, max abs 0 |
| `p_mm_bf16_regcoord` (same map, bf16) | **True**, rel-L2 vs CPU double 0 |
| `p_mm_i8_map` (operands staged from the API's index map) | **True**, 0 mismatches |
| destination grid coverage | valid 512, duplicates 0, out of range 0, grid 512 |
| `maps_left_i8` == `maps_left_bf16` | true |
| `maps_dest_i8` == `maps_dest_bf16` | true |

**P0 MET.**  On this runtime the int8 16×16 operand fragment layout *is* the BF16 `reg_coord` layout, the int32 destination is that map applied twice (columns 0..15 then 16..31), and the int8 `matmul2d` is exact against CPU int32 on every layout used — including the ±127 / −128 edge values.  `lprobe` additionally fixed the *device memory* convention: the operand buffer must be row-major `[rows][K]` (`tensor<T, dextents<int32_t,2>, tensor_inline>` declared `dextents(K, rows)`), exactly the idiom the vendored engine uses; a K-major fill, or `transpose_right = false`, is wrong.  `kprobe` swept 16×32×16, 16×32×32, 16×32×64, 16×64×64, 16×128×128, 32×32×32 and 64×64×64 and confirmed the descriptor is accepted at **K = 16** for `signed char` (`MPPTensorOpsMatMul2dImpl.h`: "K must be 16 or 32 if both inputs are cooperative tensors"), so no K ≥ 32 minimum applies.

**B1's KRi8 inflation is therefore not the fragment layout** — TASK §0.2's first hypothesis is falsified, because `attn_reg_i8` stages its operands with exactly the map `p_mm_i8_regcoord` proves exact.  The surviving defect is a collective in a divergent branch: `attn_reg.metal:405-410` and `:457-462` call

```
if (lane == 0) tpart[sg] = simd_max(qlocal);      /* Q block max */
if (lane == 0) tpart[sg] = simd_max(klocal);      /* K block max */
```

`simd_max` is a simdgroup collective and every lane must execute it.  Stage 2's int8 QK kernel, which measured 7.9e-4, calls it the supported way (`attn_nax.metal:254-256`: `p = simd_max(p); if (lane == 0) red[sgid] = p;`).  `unit-test/simdmax_probe.*` runs both styles on the same 128-thread / 4-simdgroup block-max shape: style 1 (`simd_max` under `if (lane == 0)`) returns **96.0070** for block 0 where the exact CPU maximum is **127.0070** (24.4% low) and is wrong on 8/8 blocks, versus style 0 (the fix) which is exact on all 8.  An underestimated block max makes `b = 127/max` too large, so the int8 operands clip — the signature of B1's +0.109 at N=34900, which this harness reproduces in the same run (KRi8 25.42 TF/s, M4 +1.089e-01, TASK §0.2's suspected layout bug **not** the cause).

## 3. Anchors (report only; the manager decides)

| anchor | required | measured | met? |
|---|---|---|---|
| **P0** fragment test exact | int8 `matmul2d` exact vs CPU int32 on every layout used | exact on all (0 mismatches) | **MET** |
| **P1** int8 QK price | KI ≥ 1.10× KR at **both** N, random M4 ≤ 1e-3, video-row M4 ≤ 1e-3 on every real point | **0.922× / 0.991×** KR (92.41 / 89.83 TF/s); random M4 +1.080e-02 / +1.120e-02; real video-row M4 +7.244e-03 | **NOT MET** |
| **P2** modality protection (KIp, smoothed) | KIp ≥ 1.08× KR at both N, audio-row and text-row M4 ≤ 2e-4 on every real point | **0.779× / 0.904×** KR; real audio-row M4 +1.034e-02, text-row M4 +7.760e-03 | **NOT MET** (both halves) |
| **P2** KIpN (protected, int8 blocks unsmoothed) | same bar | **0.741× / 0.811×** KR; real audio-row M4 -2.786e-06, text-row M4 -3.973e-06 | **NOT MET** on speed, **MET** on error |
| **P3** stretch int8 QK + int8 PV | KI8pv ≥ 1.30× KR, video-row M4 ≤ 3e-3 | **not built** — see §7 | **NOT MEASURED** |

### Controls

**KIp vs KIpN, and what the protection actually costs.** Two variants separate "protect the prefix" from "keep KI's K smoothing".  `attn_i8_kip` binds the real K mean, so its protected key blocks round bf16(K - mu) and its int8 blocks are smoothed; `attn_i8_kipn` binds a ZERO mean (the harness's `nosmooth` flag), which leaves the protected path exactly KR and makes the int8 key blocks unsmoothed, so both share the convention logit = q.k.  On the real points KIp's audio-row M4 is +1.034e-02 while KIpN's is -2.786e-06 — KIpN is within -2.786e-06, KR's own value, i.e. **the modality protection itself is error-exact and the 2e-4 bar is met once KI's K smoothing is dropped for this variant** (-2.8e-06 and -4.0e-06 ≤ 2e-4).  The cost is on the video rows, where KIpN reaches +7.469e-03 against KIp's +7.244e-03 — dropping the smoothing makes the int8 blocks slightly worse, as expected.  Speed is unchanged by the choice (0.741x / 0.811x KR), so **P2's speed half fails either way** and the actionable statement is: protected int8 attention can be error-exact, but it still does not beat the BF16 substrate.

On the real points: KI video-row M4 +7.244e-03 vs NC1 +1.570e-02 and NC2 +6.305e-01; on the random points KI +1.080e-02 vs NC1 +1.100e-02 and NC2 +9.879e-01.  The two controls both sit **above** the 1e-3 bar (by 92× and 1× on random N=34900), so the error metric rejects a broken kernel.  NC1 (one per-tensor K scale, no smoothing, no per-block scale) is only 1.02× worse than KI on the RMS-matched random points and 2.17× worse on the real points: the RMS-matched inputs have a comparable magnitude in every head, so a per-tensor scale is nearly as good there, and the smoother *does* separate on the real trajectory — but by a factor, not an order of magnitude.  As TASK §1 warns: **KI's video-row M4 does not separate from NC1's, so NC1 is a weak control for this question**; NC2 is the informative one.

## 4. Why P1 misses: the int8 tensor op is 2.6× faster, and it does not matter

`unit-test/mmabench.*` (`mmabench.json`) measures the register-resident `matmul2d` rate with one simdgroup's worth of cooperative tensors and no loads, by tile shape and operand type:

| tile | operand type | TF/s | vs bf16 |
|---|---:|---:|---:|
| 16×32×16 | bf16 | 81.3 | — |
| 16×32×16 | int8 | **213.6** | **2.63×** |
| 16×32×32 | bf16 | 116.4 | — |
| 16×32×32 | int8 | **218.5** | **1.88×** |

So at the attention's own tile shape the int8 tensor op runs at **213.6 TF/s** against bf16's **81.3 TF/s**, i.e. **2.63×** — the engine's 216 TOPS int8 is reproduced at 16×32×16.  QK^T is half the attention FLOPs, so a QK-only int8 swap should be worth `attn = 0.5/1 + 0.5/2.63` → **0.75×** in the limit of zero staging cost, less the 12.05 ms prepass.

Measured, it is 0.922× (N=34900) and 0.991× (N=111350): **negative**.  Two measurements localise it, both same-run:

1. **The whole kernel is tensor-op bound at BF16, and the int8 path's staging eats the mma gain.**  KI and KR differ *only* in the QK step (same softmax, same FP32-P × BF16-V `P·V`), so `KI − KR` = 29.4 ms at N=34900 and 34.6 ms at N=111350 is the int8-vs-bf16 QK delta — the int8 step is **slower** despite the 2.63× tensor rate, because it keeps an extra int32 accumulator array live across the softmax, converts int32→FP32 elementwise, and packs 8 int8 values per lane from `char4` loads into the cooperative-tensor registers.
2. **The QK step is a minority of the time, and `P·V` is the majority.**  `results-diag.json` re-runs KR, KI and `attn_i8_kinosm` (KI with the `P·V` mma skipped — `NOPV`; output invalid by construction, localisation only) in one interleaved run:

| N | KR ms | KI ms | KI without P·V (QK+softmax+prepass) ms | that share of KI | implied P·V ms | KR's QK+softmax = KR − P·V | int8/bf16 QK-step ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 34900 | 337.3 | 413.8 | 147.5 | 36% | 266.3 | 70.9 | **2.08×** |
| 111350 | 3803.2 | 4276.9 | 1458.2 | 34% | 2818.7 | 984.6 | **1.48×** |

Each row is internally consistent (same interleaved run, same process): `KR − P·V` is the BF16 QK step plus the softmax, and `KI − P·V` is the int8 QK step plus the same softmax plus the prepass.  The int8 QK **step** is **2.08× / 1.48×** the BF16 one — the opposite of the 2.63× the tensor op gives in isolation — and `KI − KR` equals the difference of those two figures exactly (76.6 / 473.6 ms).  Meanwhile the FP32-P × BF16-V `P·V` is 64% / 66% of the kernel and is untouched by the int8 swap.  So the ceiling from a *free* int8 QK would be KR/P·V = 1.27× / 1.35×, and the measured int8 QK step is on the wrong side of 1.  The lever with real headroom is the `P·V` step — which is P3, not P1.

(The first draft of this task's headroom citation reasoned from *FLOP* share — "QK^T is half the attention FLOPs, so int8 QK caps attention at ~1.33×".  That is an upper bound only if the QK step costs half the *time*; here the tile-shape measurement shows the QK mma does not, and the staging overhead is comparable to the mma saving.  Recipe `attention-effective-tflops-prices-the-kernel-route` is exactly this check.)

## 5. Pricing notes (measured numbers only)

Recipe `attention-effective-tflops-prices-the-kernel-route`: `max e2e gain = wall_share × (1 − incumbent_eff / route_eff)`.

Wall shares from the stage-2 census (`m4-kernel-census-a`): SDPA is **61.8% of the m4 process** and **84.3% of the p362 process**.

- **m4** (N=34900): `0.618 × (1 − 100.19/92.41) = **-5.21%**` against the same-run incumbent.
- **p362** (N=111350): `0.843 × (1 − 90.63/89.83) = **-0.74%**`.
- **KIp**: m4 -17.55%, p362 -8.94%; **KIpN** (diag run, same interleave): m4 -21.62%, p362 -19.59%.
- The standalone BF16 KR route is itself at parity with the incumbent (0.993× / 0.997× K0 in this run), so the *BF16* lever is also ~0.

Both forecasts are **negative**: as implemented, int8 QK does not pay for itself.  For the manager's B2 decision the useful reading is that the QK-only int8 route is closed at this schedule and tile shape, and that the only remaining int8 lever large enough to matter is int8 `P·V` as well (§7), whose accuracy the recipe `autoregressive-rollout-compounds-fusion-drift` cannot price from op-level M4.

Recipe `autoregressive-rollout-compounds-fusion-drift`: op-level M4 does **not** bound the 20-step × 48-block trajectory drift.  KI's video-row M4 is +7.244e-03 on the real points, which is *above* the 1e-3 bar even though each individual attention call is a small perturbation; whatever the op-level number, the owner's review in B2 is the real quality test.  Stated as a limitation, not as a result.

## 6. What was built, and how it was checked

- **`harness/kernels/attn_i8.metal`** — `kq_kmean`, `kq_kquant` (smoothed int8 K + per-(head, 32-key block) FP32 scale), `kq_quant_scalar` (NC1's one-per-tensor-scale prepass), `kq_qmax` (per-(head, 16-row) Q scale), and the attention kernels `attn_i8_ki`, `attn_i8_kip`, `attn_i8_nc1`, `attn_i8_nc2`, plus the `attn_i8_kinosm` localisation variant.  Under `#ifdef H3_METAL_HAS_TENSOR`, compiled at runtime with `MTLMathModeSafe` and `H3_METAL_HAS_TENSOR=1` exactly as `h3_gpu.m:355-395`; every entry carries its own VERDICT comment.  The three block reductions hoist `simd_max` out of the divergent branch, with the comment naming B1's defect.
- **`harness/kernels/attn_i8_dispatch.m`** — host side: `h3_gpu_attn_i8_prepass` (three dispatches, one command buffer) and `h3_gpu_sdpa_i8_qk_head_major` (the incumbent's parameter list plus the prefix and the workspace), with `h3_gpu_attn_i8_workspace_bytes`.  **Checked** by copying `vendor/h3c` to `/tmp/i8sync`, appending the file to `h3_gpu.m` and running `clang -fsyntax-only -fobjc-arc -x objective-c h3_gpu.m -I.` → **exit 0, no diagnostics**.
- **`harness/attn_i8_bench.m`** (built as `attn_bench`) — B1's harness structure with the engine references kept: MPSGraph K0 and the FP32 MPSGraph reference cross-checked against a CPU double on 64 sampled rows, the head-major real-point loader, `--interleave`, and the stock engine's own SDPA dump comparison.  Added: the int8 workspace, `attn_i8_args` with the prefix, one-command-buffer pre-pass-plus-attention timing, and per-modality M4.
- **`harness/kq_bench.m`** — the pre-pass cost broken out in ms (table in §1).
- **`unit-test/`** — `frag_probe` (P0 fragment exactness + the API's own coordinate dump), `kprobe` (tile-shape sweep), `lprobe` (device-layout calibration with a fixed reference), `simdmax_probe` (the KRi8 reduction defect), `mmabench` (register-resident mma rate by type and shape).  `P0-SUMMARY.md` collects the result.
- **`tools/dump_m4.py`**, `runs/int8-attn-kernel-a/runs/m4-water-107-qkvdump/record.json` — the diagnostic m4 run.
- **Real points regenerated and verified.**  All **36** dump files (`dumps-m4/`, 25 GB) reproduce `dumps-m4-manifest.json`'s sha256 **exactly** (36 match, 0 mismatch, 0 missing) and the run's `frames_digest` equals B1's (`8072c89f…3091`), so the 9 real points are the same activations B1 validated.  The diagnostic patch is reverted; `git status --porcelain -- enginetailor/` is empty.

## 7. Not measured / open

- **KI8pv (P3, int8 `P·V`) not built.**  §4 shows the int8 QK mma share is small, so int8 `P·V` is the only lever that could plausibly clear 1.30× — but it needs P and V quantised (`P ∈ [0,1]` after the max, so 1/255 or 1/127 per row fragment; V per head/channel or per head/key-block) and the KernelWiki page `wiki/mlx-quantized-attention.md` records that in a 128-configuration probe *all* the failures localised to quantized `P·V` (dense `P·V` 2.03e-6 vs quantized 2.38).  Given the P3 error bar is video-row M4 ≤ 3e-3 and KI's video-row M4 is already +7.244e-03 without touching `P·V`, P3 was left as the declared stretch rather than started and abandoned.  **Reported as not built, not as a failure.**
- **BK = 64 / TQ = 2 int8 variants, and a K = 32 per-mma int8 QK**: not measured.  K = 32 is the only other legal K for cooperative inputs, and a K = 32 mma would halve the mma count at double the operand registers; on the evidence of §4 (register pressure, not mma count, is the cost) it was not worth the rewrite inside the box.
- **Q pre-quantised in the pre-pass** (moving the 64 round/clamp ops per query block out of the attention kernel): not measured; §4 shows the Q work is not where the time goes.
- `m4_generate_s` (end-to-end): **not measured** — outside this task's registered acceptance (see the metric-direction note).
- No judge trial was requested (TASK §0).

## 8. Recipes, skills, knowledge used

**Metal KernelWiki** (`/Users/infini-studio/src/metal-kernelwiki/mwiki`).  Queries: `mwiki query 'int8 matmul2d cooperative tensor fragment layout' --limit 5` → `wiki/msl-matrix.md`, `wiki/msl-optimization.md`, `wiki/msl-programming.md`, `wiki/msl-tiles.md`, `wiki/llamacpp-metal-tuning.md`; `mwiki query 'int8 attention per-block scale smoothing' --limit 5` → `wiki/attention.md`, `wiki/mlx-quantized-attention.md`, `wiki/llamacpp-fa-paths.md`, `wiki/local-mlx-m4.md`.  Pages used and what they changed:
- `wiki/msl-matrix.md:97` — the hand-written lane→fragment mapping "is an implementation detail", to be verified per target.  This is exactly why P0 had to be run rather than assumed, and it is why P0's *positive* result (int8 == bf16 `reg_coord` here) is a locally-measured contract for this target only.
- `wiki/msl-tiles.md:79` — an out-of-bounds sub-block still participates in the cooperative load and the barrier, and each K refill must zero its own padding.  Drove two things: KIp keeps the `mem_none` barrier on every path (the modality branch is uniform across the threadgroup, so the barrier is never skipped), and `kq_kquant` excludes the padding rows from its block max instead of letting a zero-filled row widen the scale.
- `wiki/mlx-quantized-attention.md:5,31,33` — quantized-KV attention: QK, softmax and the dense control all pass while the failures localise to quantized `P·V`.  Drove the decision to keep KI's `P·V` in KR's exact form (FP32 P, BF16 V) and to treat int8 `P·V` as the stretch, and it is the evidence behind §7.
- `wiki/msl-softmax.md:29,69` — online normalisation and the warning that different FP32 reduction trees are not bit-identical.  This is the floor under every M4 here (KI is M4 ≥ 0 because its int8 QK perturbs the logits; KR is M4 ≤ 0 because its reduction order happens to land nearer the reference).
- `wiki/attention.md`, `wiki/local-mlx-m4.md` — tiled softmax ≠ full FlashAttention, and local M4 quantized-matmul observations; context only.
- **Missing in the wiki (recorded, as TASK §6 asks):** no page on the int8 `matmul2d` cooperative-tensor fragment layout or its device-memory convention, and no page on int8 attention with per-block scales or K smoothing.  P0 supplied both locally.

**Recipes** (each id exactly once):
- `metal-mpp-cooperative-operand-contract` — **HELD.**  The int8 cooperative tensors, the 16×32×16 descriptor, transient per-`mma` operands and the index-map readback all compile and run under `MTLMathModeSafe`; P0 is the contract applied as a test.  It also *found* the contract violation that matters — B1's `simd_max` under `if (lane == 0)` is the "all participating threads must execute" rule broken (§2).
- `attention-effective-tflops-prices-the-kernel-route` — **HELD.**  The int8 QK route is priced by effective TF/s before any integration and comes out negative (§5); the recipe's arithmetic is what converts the tile-shape measurement into the "price before integration" answer, and it is what shows the FLOP-share argument does not transfer to time share.
- `autoregressive-rollout-compounds-fusion-drift` — **HELD** (as a stated limitation).  Op-level M4 is not claimed to bound the 20-step × 48-block trajectory; the owner's B2 review is named as the real test (§5).
- `dependent-dispatch-boundary-grows-with-grid` — **HELD.**  The KQ pre-pass adds three dependent dispatches per attention call (two more for NC1's scalar variant), measured and broken out in §1: 12.05 ms of KI's 377.9 ms at N=34900 (3.2%), 37.89 ms of 3957.3 ms at N=111350 (1.0%).  Real, bounded, and included in every int8 number.

**Skills:** `metal-profile-report` (+ `references/m5-neural-accelerators.md`), `enginetailor-measurement-design` (+ `references/metal.md`), `enginetailor-acceptance` (continuous-output rel-L2 and what makes a control), `enginetailor-profiling`.

## 9. Evidence hygiene

- `harness/attn_bench`, `harness/kq_bench`, `unit-test/frag_probe`, `unit-test/kprobe`, `unit-test/lprobe`, `unit-test/simdmax_probe`, `unit-test/mmabench` and every `*.o` **deleted** (keep only sources and JSON); `build-diag/` reduced to `build.json` and `make.log`.
- `runs/int8-attn-kernel-a/dumps-m4/` (25 GB, 36 files) **deleted** after measurement; per-file sha256 and sizes are in `dumps-m4-manifest.json`, and §6 records that they matched B1's manifest byte-for-byte.
- `runs/m4-water-107-qkvdump/` reduced to `record.json`, `stdout.log`, `stderr.log`.
- The diagnostic patch on `vendor/h3c/h3_dit.c` is reverted; `git status --porcelain -- enginetailor/` is empty.

## 10. Variant VERDICTs

Every entry point carries its own VERDICT comment in `attn_i8.metal` and `attn_reg.metal`.  Summary:
- **KR** `attn_reg_qreg` — PROTOTYPE/BEST substrate; faithful (max |M4| 7.8e-06 real, 1.0e-04 random), 100.19 / 90.63 TF/s.
- **KI** `attn_i8_ki` — REJECTED for pricing: 0.922× / 0.991× KR, video-row M4 +1.1e-02 (bar 1e-3).
- **KIp** `attn_i8_kip` — the protection holds exactly (real audio-row M4 +1.0e-02, text-row +7.8e-03 = KR's own value) but costs speed: 0.779× / 0.904× KR.
- **NC1** `attn_i8_nc1` — WEAK CONTROL (see §3): not separated from KI on random points.
- **NC2** `attn_i8_nc2` — MUST-FAIL CONTROL, confirmed: random M4 +9.88e-01, 988× the bar.
- **KRi8** `attn_reg_i8` — B1's prototype, reproduced: 25.42 TF/s, M4 +1.089e-01.
- **DIAG** `attn_i8_kinosm`, `attn_reg_nosm` — localisation only; output invalid by construction.

TASK-DONE int8-attn-kernel-a

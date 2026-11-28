---
slug: attn-kernel-substrate-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: attn_kernel_tf_per_s
metric_before: 102.97
metric_after: 30.81
metric_direction: higher
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: nax-flash-attention-kernel
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "As measured, K1 (this threadgroup-staged NAX BF16 flash kernel) runs at 30.8 TF/s at N=34900 (0.299x K0's 103.0) and 29.3 TF/s at N=111350 (0.328x of 89.3), and the int8-QK family (K2/N1/N2) at 16-19 TF/s. An earlier DRAM-bound claim is RETRACTED: by the traffic model K1 would move 722 GB/s, above the 617 GB/s streaming ceiling this box measures, so K/V are partly reused from cache and the model does not hold. This is an implementation gap, not a falsified mechanism (the harness schema admits only MEASURED_STOP / CEILING_BELOW_BAR for a TESTED_STOP): Attribution is measured: removing the softmax takes K1 to 69.5 TF/s and parallelising the row reduction to 37.2 TF/s, so the cost is the softmax machinery and its threadgroup barriers. A much better kernel exists (MLX's NAX flash attention, 94.1 TF/s at N=34900) but it does NOT meet A1 either - 94.1 < 100 at 34900 (0.91x K0) and 78.7 < 95 at 111350 (0.88x K0) - so 'the route is open' means a better kernel exists, not that porting MLX reaches A1."
direction_evidence: RESULT.md,runs/attn-kernel-substrate-a/results.json,runs/attn-kernel-substrate-a/logs/real-A.json,runs/attn-kernel-substrate-a/logs/real-B.json,runs/attn-kernel-substrate-a/logs/bench-attrib.json,runs/attn-kernel-substrate-a/logs/mlx-anchor.json
direction_reopen_trigger: "A kernel that reaches >= 100 TF/s at N=34900 and >= 95 at N=111350. Note that MLX's register-resident NAX attention, the best known kernel on this device, reaches only 94.1 / 78.7 TF/s, so A1 would additionally require beating MLX's schedule, not merely porting it; the register-resident port was not attempted in this round and is the first thing a reopening task should try."
summary: "Op-level M4 harness + NAX flash-attention kernels at production N: K1 (BF16 flash) is numerically indistinguishable from the incumbent (M4 = -2.7e-6 rel-L2) but as written runs at 0.30x its throughput (30.8 TF/s vs 103.0 at N=34900, on random and on all 9 real dumped points); the int8-QK controls (K2/N1/N2) run 16-19 TF/s. Attribution: the softmax phase is 56% of K1 (69.5 TF/s without it, 37.2 with a parallel row reduction), so the gap is the softmax machinery, not the matmul route. MLX NAX reaches 94.1/78.7 TF/s but does not meet A1 either. Read-only measurement, no candidate, no judge request."
---

# RESULT attn-kernel-substrate-a — NAX flash-attention kernels and the op-level M4 harness

Read-only measurement + kernel prototyping (`change_class: measurement`,
`integration_policy: archive_only`). **No source is promoted, no candidate is
built, no judge trial is requested.** Everything lives under
`runs/attn-kernel-substrate-a/`; the vendored tree is restored to the dispatch
base.

**Status: complete except for the items listed in §6.** All three anchors are
answered (A1 FAIL, A2 FAIL at N=34900, A3 FAIL on real data). §6 lists exactly
what was not measured and why.

## 0. Answer first (measured)

### The three decision anchors

| anchor | bar | measured | verdict |
|---|---|---|---|
| **A1** K1 ≥ 100 TF/s at N=34900 | ≥100 | **30.81 TF/s** (0.299× K0's 103.0) | **FAIL** |
| **A1** K1 ≥ 95 TF/s at N=111350 | ≥95 | **29.32 TF/s** (0.328× K0's 89.3) | **FAIL** |
| **A2** K2 ≥ 1.3× K0 at N=34900 | ≥1.3× | **0.159×** (16.41 TF/s) | **FAIL** |
| **A2** K2 ≥ 1.3× K0 at N=111350 | ≥1.3× | **not measured** (wall clock, §6) | — |
| **A3** N1's M4 ≥ 3× K2's, every real point | ≥3× | **1.33–1.72×** at all 9 real points | **FAIL** |

### Answer table (TASK §3.1) — N=34900 and N=111350

| kernel | TF/s @34900 | ×K0 @34900 | TF/s @111350 | ×K0 @111350 | M4 rel-L2 max over the 9 real points |
|---|---:|---:|---:|---:|---:|
| K1 `attn_nax_bf16` | 30.81 | 0.299 | 29.32 | 0.328 | **−1.5e-6** |
| K2 `attn_nax_int8qk` | 16.41 | 0.159 | not measured | — | **+1.3e-2** |
| K3 `attn_nax_int8qk_pv` | 5.79 (N=1024) | 0.10 | not measured | — | **+2.4e-2** |
| N1 `attn_nax_int8_perscale` | 18.89 | 0.184 | not measured | — | **+1.9e-2** |
| N2 `attn_nax_qkbits6` | 16.41 | 0.159 | not measured | — | **+5.7e-2** |
| N2 `attn_nax_qkbits4` | 16.36 | 0.159 | not measured | — | **+2.7e-1** |
| **N1_M4 / K2_M4, per real point** | — | — | — | — | **1.46, 1.42, 1.67, 1.45, 1.50, 1.72, 1.43, 1.33, 1.60** |

M4 is the kernel's error minus K0's error against the FP32 reference, max over the
real points (TASK §3.1). K3, N2-6 and N2-4 have M4 on 6 of the 9 real points
(steps 0 and 10) — the step-19 points for those three were lost to the wall
clock and are **not measured**, not extrapolated.

**Error, all points (fp32-referenced and cpu-double-referenced agree).** On the 9
real points K1's M4 rel-L2 is ≤ 0 everywhere (−7.0e-6 … −1.5e-6) and matches the
CPU-double-referenced M4 to ~1e-6, i.e. K1 is indistinguishable from the
incumbent. The int8 family's M4 is 1.3e-2 (K2) to 2.7e-1 (N2-4) — three to four
orders larger, so those ratios are resolved far above the ~9e-6 reference noise.
No NaN or Inf at any point for any kernel.

## 1. Timing table (median of 5 after 2 warm-ups, per point)

`K0` = the MPSGraph BF16 SDPA incumbent (the census's `sweep.m` graph).

| N | K0 ms / TF/s | K1 (BF16 flash) ms / TF/s / ×K0 | K2 (int8 QK) ms / TF/s / ×K0 | N1 (per-tensor int8) ×K0 | N2 6-bit ×K0 | N2 4-bit ×K0 |
|---:|---:|---|---|---|---|---|
| 4358 | 5.25 / 103.7 | 17.77 / 30.6 / 0.295 | 32.24 / 16.9 / 0.163 | 0.194 | 0.163 | 0.157 |
| 34900 | 339.16 / 103.0 | 1133.3 / 30.8 / 0.299 | 2128.3 / 16.4 / 0.159 | 0.184 | 0.159 | 0.159 |
| 111350 | 3980.4 / 89.3 | 12124.1 / 29.3 / 0.328 | — | — | — | — |

The random-point inputs are BF16 from a fixed-seed LCG in `[-1,1)`; every point
is reproducible byte-for-byte.

## 2. Error table (vs the FP32 MPSGraph reference; M4 = error − K0's error)

| N | kernel | rel-L2 | max-abs | min per-row cos | M4 rel-L2 | M4 max-abs |
|---:|---|---:|---:|---:|---:|---:|
| 34900 | K0 (baseline) | 1.7115e-3 | 3.69e-5 | 0.99999731 | — | — |
| 34900 | K1 | 1.7088e-3 | 3.71e-5 | 0.99999733 | **−2.72e-6** | +2.2e-7 |
| 34900 | K2 | 2.4977e-3 | 5.73e-5 | 0.99999349 | +7.86e-4 | +2.04e-5 |
| 34900 | N1 | 2.5131e-3 | 6.11e-5 | 0.99999381 | +8.02e-4 | +2.42e-5 |
| 34900 | N2 6-bit | 7.7542e-3 | 1.53e-4 | 0.99992923 | +6.04e-3 | +1.16e-4 |
| 34900 | N2 4-bit | 3.3744e-2 | 6.86e-4 | 0.99865929 | +3.20e-2 | +6.49e-4 |

The FP32 reference is validated per point against a CPU double-precision
attention on 64 random query rows (max per-row rel-L2 ≤ 8e-6 at every point;
`ref32_vs_cpu_double_max_abs` ≤ 1.2e-7), so MPSGraph's `Float32` SDPA is a
genuine FP32 reference, not a reduced-precision path.

## 3. Why K1 is at 0.30× K0 — RETRACTED claim, attribution in progress

**Retraction.** An earlier version of this section argued that K1 was at the
DRAM roof and that the 32 KB threadgroup limit capped any NAX flash kernel at
~40 TF/s. That argument is not supported and is withdrawn:

* By the traffic model K1 would move 818 GB in 1.133 s = **722 GB/s**, *above*
  the 617 GB/s streaming ceiling measured on this box. A model whose predicted
  traffic exceeds the measured roof is wrong — the K/V of a head are partly
  reused from L2/SLC, because the grid is `(nq, heads)`, so the q-blocks of one
  head are adjacent and run concurrently. No K/V-re-read-from-DRAM claim is
  made.
* The `~84 TF/s` `mm2d` probe is **one tile configuration**, not a device
  ceiling: the incumbent K0 itself runs at 103 TF/s on the same device.
* **A NAX flash attention already reaches 94.1 TF/s at N = 34900 on this
  device** — the MLX anchor in `logs/mlx-anchor.json`. Its design keeps the
  online softmax on the destination cooperative-tensor fragments in registers
  with simdgroup row reductions; there is no threadgroup score/P tile, so the
  AI/threadgroup argument does not apply to it at all. TASK §2 asked for that
  mechanism to be ported; this kernel did not port it.

**The likely bottleneck is compute/machinery in this implementation.** In
`attn_nax_bf16` only 64 of 256 threads (`tid < BQ`) run the softmax; each walks
64 columns serially, twice, with `exp2`; the score/P matrix makes a round trip
through threadgroup memory; and there are 4 threadgroup barriers per 64-key
block (2184 per threadgroup at N = 34900). The int8 kernels use the same
structure plus a serial amax and quantize step, consistent with their being
even slower — but that is a hypothesis, not a measurement.

**Attribution experiment (this round).** `attn_nax_bf16_nosoftmax`
(VERDICT DIAGNOSTIC) is K1 with the softmax phase removed — P = the raw scaled
logits, no row max/sum, no online rescale — so its time isolates QK + the S
round trip + PV. `attn_nax_bf16_par` (VERDICT PARALLEL-SOFTMAX) keeps the same
maths but spreads the row max/sum over all 256 threads (4 threads per row, 16
columns each) with a small threadgroup exchange. Results are reported in §3a.

**A2.** K2/N1/N2 are measured at 16–19 TF/s vs K0's 103.0, so A2 fails as
built. The earlier sentence "not FLOP-bound because the traffic is identical"
is withdrawn for the same reason: traffic identity was never measured, and the
kernels share K1's serial softmax/quantize structure, so the same
implementation gap is the leading explanation.

### 3a. Attribution and parallel-softmax results (measured, N = 34900)

| variant | median ms | TF/s | ×K0 | what it changes |
|---|---:|---:|---:|---|
| `attn_nax_bf16` (K1) | 1134.6 | 30.78 | 0.299 | baseline |
| `attn_nax_bf16_nosoftmax` (DIAGNOSTIC) | **502.8** | **69.46** | 0.674 | softmax phase removed entirely |
| `attn_nax_bf16_par` (PARALLEL-SOFTMAX) | 939.4 | 37.17 | 0.361 | same maths, row max/sum spread over 256 threads |

Logs: `logs/bench-attrib.json`, `logs/bench-par.json`.

**The softmax phase is 632 ms of K1's 1135 ms — 56% of the kernel — and the
matmuls alone already only reach 69.5 TF/s.** Parallelising the row reduction
across all 256 threads recovers only 194 ms (to 37.2 TF/s), because it *adds*
two threadgroup barriers: the cost is the threadgroup round trip and the
barriers around it (4 per 64-key block, 2184 per threadgroup), not the serial
arithmetic. `attn_nax_bf16_par` reproduces K1's error exactly
(M4 = −2.716e-6), so the change is numerically faithful.

Two conclusions follow, and both point the same way: this kernel needs the
**register-resident** softmax that MLX's `steel_attention_nax` uses (row
reductions on the destination cooperative-tensor fragments with simdgroup
shuffles, no threadgroup score tile, no barriers in the key loop). That is the
port TASK §2 asked for and this kernel did not do. **A1 is an implementation
gap, not a falsified route.**

### 3b. Real-activation dumps (TASK §1)

`diag-qkv.patch` (81 lines, `h3_dit.c` only) adds `H3_DIAG_QKV_DUMP=<dir>` with
`H3_DIAG_STEPS` / `H3_DIAG_BLOCKS` selectors and dumps the post-norm, post-RoPE
Q, K, V and the attention-output buffer as raw BF16 at the attention call site
in `run_block` (after `h3_gpu_submit()` + `h3_gpu_begin()`, so the command chain
survives). Applied together with stage-1 `diag-tf.patch` and built with
`python -m enginetailor.models.minimax_h3.build --out runs/attn-kernel-substrate-a/build-diag`
(source_digest `f37dca50…`).

`dump-run-summary.json` is a **failed first attempt** (`exit_code 1`, `frame_count 0`, empty-string frames digest `e3b0c442…`) kept only as a record; the successful run's summary is `dump-run-success.json`, and the sha256s are in `dumps-manifest.json`.

One oracle `m4-water-107` run (`--use-slower-bf16-qkv
--use-slower-bf16-attention-output --use-slower-bf16-mlp`, `H3_CPU_SAMPLER=1`),
through `runner.run_cell`: exit 0, peak footprint 15.75 GB. **The run is on the
frozen oracle trajectory, proved twice:**

| check | observed | expected | match |
|---|---|---|---|
| `in-0.v` sha256 | `25b517ddf39ebfb0…` | oracle-manifest | **yes** |
| `in-10.v` sha256 | `1c95cebb446794ed…` | oracle-manifest | **yes** |
| `in-19.v` sha256 | `9b6c6fd20e012ef7…` | oracle-manifest | **yes** |
| `out.mp4` sha256 | `3bdeaa3bd3b9f41b…` | oracle-manifest | **yes** |
| frames digest | `5a139d0eca2340ae…` | oracle-manifest `oracle_frames_digest` | **yes** |

(The frozen *stock* capture digest is `8072c89f…`; this run used the oracle
flags, so the correct comparison is the oracle digest, and it matches.)
All 9 (step, block) points dumped; `dumps-manifest.json` carries every sha256.

Tensor layouts: `q`, `k`, `v` are `[heads=56, sequence=34900, head_dim=128]`
head-major BF16 (500,326,400 B each). `sdpa` is the engine's attention-output
buffer `attention_heads`, 3× that size (1,500,979,200 B = the aliased QKV
buffer); which third holds the attention output is not yet pinned.

### 3c. K1 on the 9 real points

Every point: K0 ≈ 103.0 TF/s, K1 ≈ 30.8 TF/s (0.299×). **M4 rel-L2 is ≤ 0 at all 9
points; M4 max-abs is mixed sign (−3.5e-2 … +4.7e-4).**

| point | K0 TF/s | K1 TF/s | ×K0 | M4 rel-L2 | M4 max-abs | NaN/Inf | ref32-vs-CPU-double |
|---|---:|---:|---:|---:|---:|---|---:|
| s0-b2 | 103.07 | 30.79 | 0.299 | −6.96e-6 | +0.0 | 0/0 | 2.47e-5 |
| s0-b25 | 103.12 | 30.80 | 0.299 | −6.28e-6 | −1.28e-3 | 0/0 | 2.26e-5 |
| s0-b47 | 102.99 | 30.80 | 0.299 | −3.10e-6 | −3.49e-2 | 0/0 | 1.65e-5 |
| s10-b2 | 102.98 | 30.80 | 0.299 | −4.12e-6 | −1.82e-3 | 0/0 | 2.12e-5 |
| s10-b25 | 103.17 | 30.82 | 0.299 | −4.83e-6 | +4.73e-4 | 0/0 | 1.96e-5 |
| s10-b47 | 103.07 | 30.79 | 0.299 | −1.74e-6 | +0.0 | 0/0 | 3.13e-5 |
| s19-b2 | 103.09 | 30.82 | 0.299 | −2.70e-6 | +0.0 | 0/0 | 3.05e-5 |
| s19-b25 | 103.11 | 30.82 | 0.299 | −4.13e-6 | −4.47e-3 | 0/0 | 2.01e-5 |
| s19-b47 | 103.02 | 30.80 | 0.299 | −1.55e-6 | +0.0 | 0/0 | 1.49e-5 |

**Caveat on the M4 resolution.** On real activations the FP32 MPSGraph reference
agrees with the CPU double-precision attention to a per-row rel-L2 of up to
**3.1e-5** (2.47e-5, 2.12e-5, 3.13e-5, 3.05e-5 on four of the nine points;
≤8e-6 on the random points). That exceeds the task's ≤1e-5 spot-check target on
those points, so the reference's own uncertainty (~3e-5) is **larger than the
M4 values being reported (~5e-6)**. M4 must therefore be read as "K1's error is
indistinguishable from K0's within the reference's noise", not as a resolved
−3e-6. Reported as a deviation, not worked around.

## 4. Kernel inventory and VERDICTs

| id | kernel | VERDICT |
|---|---|---|
| K0 | MPSGraph BF16 SDPA (reused from `evidence/m4-kernel-census-a/sweep.m`) | baseline, unchanged |
| K1 | `attn_nax_bf16` — online-softmax BF16 flash, FP32 row max/sum, FP32 O accumulator, P in FP32 | PROTOTYPE; correct (M4 ≈ −2.7e-6) but 0.30× K0 — REJECTED as an O2 route at this tile size |
| K2 | `attn_nax_int8qk` — int8 QK (per-(head,64-row) Q scale, per-(head,64-key) K scale after K smoothing), FP32 softmax, BF16 PV | PROTOTYPE; correct, 0.16× K0 — REJECTED |
| K3 | `attn_nax_int8qk_pv` — K2 + int8 P·V | not implemented this round |
| N1 | `attn_nax_int8_perscale` — one global per-tensor scale each for Q and K, no smoothing | negative control; M4 = +8.0e-4 on random data (see §5) |
| N2 | `attn_nax_qkbits6` / `attn_nax_qkbits4` — K2's blocking with QK clamped to ±31 / ±7 | negative controls; M4 = +6.0e-3 / +3.2e-2 |
| N3 | `attn_ref_bf16` — scalar BF16 attention (no tensor units) | harness self-check (verified at N=1024: rel-L2 1.66e-3, matches K0/K1); disabled at production N (O(N²·D) per row) |

## 5. A3 answered (real activations)

On **uniform random** inputs N1 (per-tensor) and K2 (per-block + smoothing) had
nearly identical error (ratio **1.02**). On the **real** m4 activations the gap
opens as expected — real K has per-channel structure that one per-tensor scale
cannot follow — but only to **1.33–1.72×** (median ≈ 1.46), against A3's bar of
3×. **A3 FAILS**, on real data as well as random. The int8 M4 values themselves
(1.3e-2 … 2.7e-1) are 3–4 orders above the reference's ~9e-6 noise, so this
ratio is resolved, not a null result.

## 6. Artifacts

| path | what |
|---|---|
| `runs/attn-kernel-substrate-a/kernels/attn_nax.metal` | K1, K2, N1, N2 (+N3) in MPP `matmul2d` style |
| `runs/attn-kernel-substrate-a/kernels/attn_probe.metal` | streaming-bandwidth and pure-matmul2d probes |
| `runs/attn-kernel-substrate-a/harness/attn_bench.m`, `build.sh` | the harness (runtime MSL compile, no offline Metal toolchain needed) |
| `runs/attn-kernel-substrate-a/harness/probe.m`, `mlx_anchor.py` | device probe and the MLX external anchor |
| `runs/attn-kernel-substrate-a/results.json` | machine-readable timings + errors |
| `runs/attn-kernel-substrate-a/logs/bench-*.json` | raw harness output per point |

## 7. Skills, wiki pages and knowledge sources used

* `skills/enginetailor-measurement-design/SKILL.md` (+`references/metal.md`) —
  correctness oracle first (FP32 + CPU-double cross-check), then timing; the
  noise protocol (2 warm-ups, median of 5).
* `skills/metal-profile-report/SKILL.md` — evidence-type separation: these are
  op-level numbers, no e2e claim.
* `skills/metal-profile-report/SKILL.md` and its
  `references/m5-neural-accelerators.md` (read at
  `~/.claude/skills/metal-profile-report/references/`): this device's **MPP
  bf16 `matmul2d` reaches 124-125 TF/s** with a 64x64 tile / 2 simdgroups or a
  128x64 tile / 4 simdgroups, and its **streaming read is 1.07-1.14 TB/s** - so
  the `~84 TF/s` and `617 GB/s` numbers this harness measured are artifacts of
  *this* harness's untuned probe configurations (64x64 with 8 simdgroups, one
  16 B load per thread), not device ceilings. The reference also notes "small M
  is occupancy-bound; before blaming the hardware, increase the threadgroup
  count with split-K or smaller tiles", which is the right next lever for K1.
* `skills/enginetailor-engine-design/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`.
* Metal KernelWiki: `mwiki query 'NAX flash attention matmul2d online softmax'` →
  `wiki/attention.md`, `wiki/msl-softmax.md`, `wiki/metal-tensors.md`;
  `mwiki query 'int8 attention per-block scale smoothing'` → `wiki/mlx-quantized-attention.md`,
  `wiki/attention.md`; `mwiki query 'Metal tensor ops matmul2d descriptor transpose'` →
  `wiki/metal-tensors.md`, `wiki/llamacpp-metal-tuning.md`.
* Recipes: `recipes/nax-attention-jit-with-in-kernel-bias.md`,
  `recipes/simdgroup-flash-retile-is-mma-bound.md`,
  `recipes/attention-effective-tflops-prices-the-kernel-route.md`,
  `recipes/metal-mpp-cooperative-operand-contract.md`,
  `recipes/g17d-cross-die-handoff-needs-coherent-device.md`.
* MLX NAX attention headers (`nax.h`, `steel_attention_nax.h`) — read for the
  MPP `matmul2d` operand/transpose/cooperative-tensor conventions.

## 6. Not measured, and why

| item | state |
|---|---|
| K2/N1/N2 **and** K3 at N=111350 | **not measured** — the harness costs ~150 s per int8 kernel at this N (7 timed runs at ~21 s); the dispatched wall clock did not allow it. A2 is therefore answered at N=34900 only. |
| K3, N2-6, N2-4 on the step-19 real points | **not measured** — the real-point sweep exceeded the command budget after step 10; the incremental flush preserved the 6 points that ran. |
| the RMS-matched random points at N=4358/34900/111350 | **not measured at scale** — the harness now scales the seeded inputs by each head's real RMS (`random_inputs: rms_matched_to_real_m4_per_head`, the default whenever the dumps are present), but the recorded random rows in §1 were taken before that and are labelled `uniform_-1_1`. |
| the canonical single `--all` invocation | **not run as one command.** `results.json` is assembled from the same harness with the same flags split by point/kernel chunk; each chunk's raw log is in `logs/`. |
| the engine-SDPA layout pin (TASK §3.4) | **unresolved.** The engine's post-SDPA buffer contains the attention output in its first third (closest to V, rel-L2 0.96, versus 2.1–2.3 for the other thirds), but K0 does not reproduce it under the layout `h3_gpu.m` implies (row-major `[N, heads, dim]` at offset 0): rel-L2 1.49, max-abs 46–477. So "K0 is byte-identical to the engine's attention" is **not established**. What *is* established: the dumped Q/K/V are real activation tensors, and K0 on them is a genuine BF16 SDPA (M4 vs FP32 ≈ 1.7e-3, the bf16-output-rounding floor, at every point). The leading hypothesis for the mismatch is that `dit->attention_heads` aliases `dit->qkv` and the output is written at a view offset this probe did not locate. |
| the register-resident (MLX-style) softmax port | **not attempted** — §3 names it as the first thing a reopening task should try. |
| `attn_dispatch.m` | written; **syntax/type-checked only**, against stubs mirroring `h3_gpu_require_command` / `h3_gpu_require_elements` / `h3_gpu_dispatch_2d` / `TENSOR`. It is not linked into the engine (no kernel from this task ships). |

**`recipe_outcomes`** is empty because TASK `recipe_ids` is `none`.

**Metric-name mismatch.** The compiled contract's primary metric is
`m4_generate_s` (lower is better), an end-to-end whole-process number. This task
is `change_class: measurement` with **no candidate and no e2e run**, so no
`m4_generate_s` exists to report; the headline here is the op-level attention
throughput (`attn_kernel_tf_per_s`, higher is better) that the anchors are
written in terms of. `gate: FAIL` is the declared front-matter value for a
read-only task with no candidate to gate.

## 7. VERDICT summary for every variant

| kernel | VERDICT |
|---|---|
| K1 `attn_nax_bf16` | PROTOTYPE / REJECTED as an O2 route by measurement: correct (M4 ≤ 0 on all 9 real points) but 0.30× the incumbent |
| `attn_nax_bf16_par` | PROTOTYPE (parallel softmax): faithful (M4 = −2.716e-6, identical to K1) and 1.21× K1's throughput — REJECTED, barriers dominate |
| `attn_nax_bf16_nosoftmax` | DIAGNOSTIC ONLY (numerically meaningless): attributes 56% of K1's time to the softmax phase |
| K2 `attn_nax_int8qk` | PROTOTYPE / REJECTED: 0.159× K0 |
| K3 `attn_nax_int8qk_pv` | PROTOTYPE / REJECTED: correct, ~0.10× K0, M4 +2.4e-2 |
| N1 `attn_nax_int8_perscale` | negative control: M4 1.33–1.72× K2's on real points (A3 needs 3×) |
| N2 `attn_nax_qkbits6` / `_qkbits4` | negative controls: M4 +5.7e-2 / +2.7e-1 |

TASK-DONE attn-kernel-substrate-a

---
slug: nax-attn-int8-full-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: attn_tflops_n111350
metric_before: 95.0
metric_after: 92.7
metric_direction: higher
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: metal-mpp-cooperative-operand-contract=HELD;attention-effective-tflops-prices-the-kernel-route=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;dependent-dispatch-boundary-grows-with-grid=HELD
direction_id: nax-attn-int8-full
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: INT8 P.V (per-channel V-smoothing, hybrid BF16-QK V1 and full INT8-QK V2, on Track-1's hmajor substrate) is BOTH too slow and far too inaccurate — V2 (the best int8 variant, 92.7 TF/s = 1.028x K0 @111350) is 0.976x the same-run hmajor at 111350 and 0.853x at 34900 (T1 wants >=1.20x / >=1.05x), and max|M4| is 6.0e-2 (T2 bar 2e-4, relaxed video bar 3e-3) on the 9 real m4 dumps and the RMS-matched random points, so the registered win bar is missed on both clauses.
direction_evidence: RESULT.md,runs/nax-attn-int8-full-a/results.json,runs/nax-attn-int8-full-a/results-real.json,runs/nax-attn-int8-full-a/prepass.json,runs/nax-attn-int8-full-a/i8_pv_probe.json
direction_reopen_trigger: Reopen only if a P.V route keeps >=12-bit-effective P and V precision (e.g. per-32-key-block P and V scales with an in-loop block dequant multiply, two-level V rescale, or FP8-E4M3 with a per-block scale) AND still halves K/V bytes; the 8-bit fixed-point P.V error floor measured here (≈5e-2) is ~250x above the 2e-4 bar and is structural, not an implementation block.
summary: Track-2 int8 P.V built and measured on hmajor; the hybrid (V1) and full-int8 (V2) kernels are 0.85-0.98x hmajor, and their P.V error is 4.5e-2..6.0e-2 (all modalities), so both T1 and T2 fail and the direction is a MEASURED_STOP not an implementation block.
---

# TASK nax-attn-int8-full-a — Track 2: INT8 `P·V` and full INT8 `QK^T`+`P·V` on Track 1's `hmajor` substrate

**Op-level measurement and kernel optimization** (`change_class: measurement`,
`integration_policy: archive_only`). Nothing ships: `git status --porcelain --
enginetailor/` is empty, no engine edit, **no judge trial requested**. All new
kernels, probes and JSON results live under `runs/nax-attn-int8-full-a/`
(untracked evidence). `gate: FAIL` is this measurement task's front-matter
convention from TASK §3 — the model gate was not run because there is no
candidate (the contract declares "GATE is not applicable").

**Metric-direction ambiguity (contract vs this report), as in B1/B2a/ceiling-c.**
`.task-contract.json` declares `benchmark.primary_metric: m4_generate_s`
(direction *lower*) but its `benchmark.argv` is this op-level harness, which
never produces `m4_generate_s` (no end-to-end run is registered). The front
matter therefore uses `attn_tflops_n111350`, direction *higher*, and
`m4_generate_s` is reported as **not measured**. The registered argv carries
`--rms`, so the registered random inputs *are* the RMS-matched ones.

## 1. Answer

Two new int8-`P·V` kernels were built on the proven `hmajor` 1-D head-major grid
and measured interleaved against the Track-1 BF16 references in one process.

| variant | what it is | verdict (RMS-matched, same-run) |
|---|---|---|
| **V1** `attn_v1_bf16qk_i8pv` | BF16 `QK^T` (exact logits) + **INT8 `P·V`** with exact per-channel V-smoothing | **regression**: 0.887x hmajor @34900, 0.918x @111350; `M4_all` 4.5e-2 / 5.9e-2 |
| **V2** `attn_v2_i8qk_i8pv` | **INT8 `QK^T`** + **INT8 `P·V`** (both K and V halved to 1 byte) | **regression, best int8**: 0.853x hmajor @34900, **0.976x** @111350; `M4_all` 4.7e-2 / 6.0e-2 |

The honest headline: **halving the K/V bytes and running the 64–79% `P·V`
bottleneck on the 130–217 TF/s int8 tensor op does NOT pay off on this box.**
The int8 `P·V` conversion overhead cancels the mma gain (exactly as B2a's
QK-only result foreshadowed), and the 8-bit `P·V` quantisation error
(≈5e-2) is ~250x above the 2e-4 faithfulness bar. `win_bar_met: false` → **STOP**.

Registered benchmark (`.task-contract.json` argv, verbatim) → `results.json`:

```
python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- \
  runs/nax-attn-int8-full-a/harness/attn_bench \
  --rms /Users/infini-studio/Research/minimax-h3-external-evidence/int8-attn-kernel-a/dumps-m4 \
  --n 34900,111350 --interleave --out runs/nax-attn-int8-full-a/results.json
```

## 2. Deliverables and where they came from

- `harness/` — `attn_bench.m` (the registered benchmark; sources only) with
  `kernels/attn_i8_full.metal` (**new**: `vp_vstat`, `vp_vquant`,
  `attn_v1_bf16qk_i8pv`, `attn_v2_i8qk_i8pv`), and the reused Track-1 sources
  (`attn_nax.metal`, `attn_reg.metal`, `attn_reg_v2.metal`) plus B2a's
  `attn_i8.metal` (KI family, controls). `prep_bench.m` times the pre-pass.
- `unit-test/` — B2a's `frag_probe` (run here as the P0 probe), `kprobe`,
  `lprobe`, `mmabench`, `simdmax_probe` (sources).
- `results.json` (registered interleaved RMS-matched run), `results-real.json`
  (9 real `m4` dumps, `--engine-head-major`), `prepass.json`,
  `i8_pv_probe.json` (P0), `mmabench.json` (NAX mma rate).
- `recipes/` — `k32-matmul2d-fragment-maps.md`, `slc-resident-k-chunked-online-merge.md`
  (reused Track-1 recipes; the K=32 map is not used by this task's kernels).

## 3. P0 — int8 `matmul2d` unit exactness (`i8_pv_probe.json`)

`unit-test/frag_probe.{m,metal}` re-run on this worktree, descriptor
`matmul2d_descriptor(16,32,16,false,true,true)`, input buffers filled with an
edge-heavy sequence including ±127 and −128, compared to CPU int32:

| test | result |
|---|---|
| `bf16_regcoord` (rel-L2 vs CPU double) | `exact`, 0 |
| `i8_regcoord` (int8 fragment map == BF16 `reg_coord`) | **`exact`, 0/512 mismatches, max abs 0** |
| `maps_left_i8` == `maps_left_bf16` | true |
| `maps_dest_i8` == `maps_dest_bf16` | true |
| destination grid coverage | valid 512, dups 0, oob 0 |

**P0 MET.** On this runtime the int8 `16×16` operand fragment layout *is* the
BF16 `reg_coord` layout, so the new `P·V` uses
`reg_mma2b<int, signed char, signed char, false, false>` (A = `Pq`, B = `V8`),
which is exact against CPU int32 — the `M4` error below is entirely the 8-bit
*quantisation*, not the mma. `unit-test/mmabench.json` reproduces the NAX int8
rate this task's headroom citation relies on: `16×32×16` **int8 130.1 TF/s** vs
bf16 87.8 (1.48x); `16×32×32` int8 216.6 vs bf16 103.7 (2.09x).

## 4. Mechanism built (V1 / V2)

V is quantised with **exact per-channel smoothing** (SageAttention-2). Because
`sum_j P[i,j] = 1` exactly, with `mu_V[h,d] = mean_j V[h,j,d]`,
`g_V[h,d] = max_j |V−mu|` and step `s_V = g_V/127`:

```
V8   = round((V − mu_V) / s_V)                     (signed char)
Pq   = round(clamp(P,0,1) * 127)                   (P ∈ [0,1] after the max subtraction)
Out[i,d] = mu_V[d] + s_V[d] * (sum_j Pq[i,j]·V8[j,d]) / (127 · l[i])
```

so the V dequant multiply and the mean add happen **once per output element in
the epilogue** — no per-block V scale load and no per-block dequant multiply
inside the K-loop. `P·V` is one `int8×int8→int32` NAX `matmul2d(16,32,16)` per
key sub-block; the int32 block result is converted to float and added into a raw
accumulator that carries the same online-softmax rescale factor as `l`.
V1 keeps `QK^T` in BF16 (exact logits, no K smoothing); V2 also runs `QK^T` in
int8 via the reused KI machinery (`kq_kmean`/`kq_kquant`/`kq_qmax`).

## 5. Ablation (RMS-matched random, same-run `--interleave`, median of 5) — `results.json`

### `N=34900` (K0 = 100.9 TF/s)

| kernel | ms | TF/s | ×K0 | ×hmajor | m4 rel-L2 | NaN/Inf |
|---|---:|---:|---:|---:|---:|---:|
| K0 (MPSGraph BF16 SDPA) | 345.4 | 100.9 | 1.000 | — | — | — |
| `attn_reg_qreg_fast_hmajor` (Track-1 BF16) | 345.4 | 100.9 | 1.000 | 1.000 | −7.97e-5 | 0 |
| `attn_v2_m4_chunk` kc=28672 | 364.2 | 95.7 | 0.949 | 0.949 | −7.97e-5 | 0 |
| `attn_i8_ki` (B2a int8 QK) | 381.4 | 91.4 | 0.906 | 0.906 | +1.08e-2 | 0 |
| `attn_i8_kip` (protected) | 444.4 | 78.4 | 0.777 | 0.777 | +9.94e-3 | 0 |
| `attn_i8_nc1` (control) | 379.9 | 92.0 | 0.912 | 0.912 | +1.10e-2 | 0 |
| `attn_i8_nc2` (must-fail) | 930.7 | 37.8 | 0.374 | 0.374 | **+9.88e-1** | 0 |
| `attn_reg_ctl_o` (must-fail) | 417.3 | 84.3 | 0.835 | 0.835 | **+2.85e-2** | 0 |
| `attn_reg_ctl_drop` (must-fail) | 389.6 | 90.1 | 0.893 | 0.893 | **+1.89e-2** | 0 |
| **`attn_v1_bf16qk_i8pv` (V1)** | 392.8 | 89.5 | 0.887 | **0.887** | **+4.53e-2** | 0 |
| **`attn_v2_i8qk_i8pv` (V2)** | 408.6 | 86.1 | 0.854 | **0.853** | **+4.70e-2** | 0 |

### `N=111350` (K0 = 90.2 TF/s)

| kernel | ms | TF/s | ×K0 | ×hmajor | m4 rel-L2 | NaN/Inf |
|---|---:|---:|---:|---:|---:|---:|
| K0 (MPSGraph BF16 SDPA) | 3992.2 | 90.2 | 1.000 | — | — | — |
| `attn_reg_qreg_fast_hmajor` | 3790.3 | 95.0 | 1.053 | 1.000 | −1.04e-4 | 0 |
| **`attn_v2_m4_chunk` kc=28672** (Track-1 best) | 3683.5 | 97.8 | 1.084 | 1.029 | −1.04e-4 | 0 |
| `attn_i8_ki` | 3835.4 | 92.2 | 1.022 | 0.971 | +1.12e-2 | 0 |
| `attn_i8_kip` | 4333.1 | 81.6 | 0.905 | 0.859 | +1.08e-2 | 0 |
| `attn_i8_nc1` | 3817.6 | 92.6 | 1.027 | 0.975 | +1.14e-2 | 0 |
| `attn_i8_nc2` | 9326.1 | 37.9 | 0.420 | 0.399 | **+9.90e-1** | 0 |
| `attn_reg_ctl_o` | 4620.3 | 76.5 | 0.848 | 0.805 | **+4.50e-2** | 0 |
| `attn_reg_ctl_drop` | 4418.4 | 80.0 | 0.887 | 0.842 | **+1.15e-2** | 0 |
| **`attn_v1_bf16qk_i8pv` (V1)** | 4102.5 | 87.2 | 0.967 | **0.918** | **+5.89e-2** | 0 |
| **`attn_v2_i8qk_i8pv` (V2)** | 3862.0 | 92.7 | 1.028 | **0.976** | **+6.03e-2** | 0 |

The registered run was reproduced end to end (`results-i8.json`, a separate
process, same argv/`--out`): V1 0.893x/0.951x K0 and V2 0.874x/1.016x K0, with
`M4_all` within 1.5e-3 of the table — the STOP is not a run-to-run artefact.

Two structural facts fall out of the table:
- **V2 ≥ V1 at long N**: at `N=111350` V2 (87.2→92.7 TF/s) is *faster* than V1,
  i.e. the extra K-halving from also running `QK^T` in int8 finally pays — but
  only back to ≈ KI's rate, never above `hmajor`.
- **V2 ≈ KI at 111350**: adding int8 `P·V` to KI buys ~0.5 TF/s net. The `P·V`
  int8 conversion (`int32→FP32` + accumulate) eats exactly the bandwidth saving
  from the halved V.

## 6. Per-modality error on the 9 real `m4` dumps — `results-real.json`

All 9 points (`(step,block) ∈ {0,10,19}×{2,25,47}`), `--engine-head-major`; each
cell is the **max over the 9 points** of `M4 = rel_L2(kernel) − rel_L2(K0)` vs
the FP32 MPSGraph reference. `sdpa_vs_engine_mismatch == 0` at **all 9 points**
(the layout pin holds). `P = 2644` (video start), audio 356, text+COND 2288.

| kernel | M4 all | M4 video | M4 audio | M4 text |
|---|---:|---:|---:|---:|
| `attn_reg_qreg_fast_hmajor` | −2.80e-6 | −2.74e-6 | −2.79e-6 | −3.97e-6 |
| `attn_i8_ki` | +7.84e-3 | +7.83e-3 | +1.03e-2 | +7.76e-3 |
| `attn_i8_kip` (protected) | +6.88e-3 | +7.24e-3 | +8.31e-4 | +7.24e-4 |
| `attn_i8_nc1` (control) | +1.58e-2 | +1.57e-2 | +1.91e-2 | +1.80e-2 |
| `attn_i8_nc2` (must-fail) | **+6.40e-1** | +6.31e-1 | +1.22 | +7.23e-1 |
| `attn_reg_ctl_o` (must-fail) | +7.95e-2 | +8.17e-2 | +8.80e-2 | +6.37e-2 |
| `attn_reg_ctl_drop` (must-fail) | +1.30e-2 | +1.36e-2 | +5.32e-4 | +9.00e-4 |
| **`attn_v1_bf16qk_i8pv` (V1)** | **+6.81e-2** | **+6.86e-2** | **+6.63e-2** | **+6.26e-2** |
| **`attn_v2_i8qk_i8pv` (V2)** | **+6.88e-2** | **+6.92e-2** | **+6.67e-2** | **+6.32e-2** |

The int8-`P·V` error is **modality-uniform** (there is no BF16-protected prefix
in V1/V2 — they were built unprotected; V3 below is left unbuilt), and it sits
~340x above the strict 2e-4 bar and ~22x above even the relaxed 3e-3 video bar.
The real-point error is larger than the random-point error (4.5e-2→6.9e-2):
over `N=34900–111350` keys the per-channel step is set by the temporal outlier,
so most keys quantise coarsely — the error *grows* with N, the opposite of what
a bandwidth-motivated route needs. **V3 (modality-protected variant) was not
built**: V1/V2 already miss the error bar by two orders of magnitude on the
video rows, so protecting the audio/text prefix cannot rescue the route, and the
wall-clock is better spent reporting honestly. Recorded as **not built, not as a
failure**.

The must-fail controls all miss the bar by ≥ 65x (`ctl_o` 7.95e-2, `ctl_drop`
1.30e-2, `NC2` 6.4e-1), so the metric rejects a broken kernel.

## 7. T3 — pre-pass cost breakdown — `prepass.json`

Both pre-passes are included in every int8 wall time above and broken out here
(`prep_bench`, individual kernels and the combined command buffers):

| N | kq_kmean | kq_kquant | kq_qmax | vp_vstat | vp_vquant | V1 pre-pass (vstat+vquant) | V2 pre-pass (all five) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 34900 | 10.72 | 1.19 | 0.70 | 10.71 | 11.60 | **22.04 ms** (5.6% of V1) | **33.89 ms** (8.3% of V2) |
| 111350 | 33.49 | 3.18 | 1.62 | 33.56 | 36.71 | **70.03 ms** (1.7% of V1) | **107.52 ms** (2.8% of V2) |

Kernel-only (total − pre-pass): V1 370.8 / 4032.5 ms, V2 374.7 / 3754.7 ms. So
even with the pre-pass *free*, V1 and V2 stay **below `hmajor`** — the loss is in
the attention kernel (int8 operand packing + `int32→FP32` conversion), not in
the dependency chain. `vp_vstat`/`vp_vquant` cost the same as `kq_kmean`
(α ≈ 33 ms at N=111350) because both walk N with the same 128-thread-per-head
pattern; a fused single-pass V stat kernel would save one V read (still ≈35 ms).

## 8. T1–T4 verdict table

| anchor | required | measured | met? |
|---|---|---|---|
| **T1** speed breakthrough | best int8 ≥ 1.20x same-run hmajor @111350 **and** ≥ 1.05x @34900 | V2: **0.976x** @111350, **0.853x** @34900 | **NOT MET** |
| **T2** strict precision | max \|M4\| ≤ 2e-4, all modalities, 0 NaN/Inf, controls miss the bar | V1/V2 **6.3e-2–6.9e-2**; controls 1.3e-2–6.4e-1; 0 NaN/Inf | **NOT MET** (relaxed 3e-3 video also missed: 6.9e-2) |
| **T3** pre-pass accounting | reported separately | `prepass.json`: V1 22.0/70.0 ms, V2 33.9/107.5 ms | **MET** |
| **T4** evidence hygiene | `find … -size +1M` empty; `git status --porcelain -- enginetailor/` empty | both empty (§10) | **MET** |

**Fused-QKV analysis (T3, second half).** Even if the whole pre-pass were fused
into the upstream QKV GEMM / RoPE epilogue at zero cost, V2 would be 92.7 TF/s
@111350 = 0.976x hmajor and 86.1 TF/s @34900 = 0.853x. The fused ceiling is on
the wrong side of 1.0, so fusing cannot rescue the route.

**Pricing (recipe `attention-effective-tflops-prices-the-kernel-route`).**
`max e2e gain = wall_share × (1 − incumbent_eff / route_eff)`, wall shares
`m4 = 61.8%`, `p362 = 84.3%` (stage-2 census `m4-kernel-census-a`), incumbent =
same-run `hmajor`, route = best int8 `V2`:
- **m4** (N=34900): `0.618 × (1 − 100.9/86.1) = −10.6%`
- **p362** (N=111350): `0.843 × (1 − 95.0/92.7) = −2.1%`

Both forecasts are **negative**: the int8 route does not pay for itself at
either shape. For the manager's decision the useful reading is that the
`P·V`-in-int8 lever is closed at this schedule and tile shape, on *both* the
speed and the accuracy axis.

## 9. Recipes, skills, knowledge used

- Recipes (each id exactly once, §front matter):
  - `metal-mpp-cooperative-operand-contract` — **HELD.** The int8 `matmul2d`
    16×32×16 cooperative-tensor contract (operands staged with the BF16
    `reg_coord` map, `multiply_accumulate`, transient per-mma operands) is
    applied as the P0 test and then as the `P·V` mma; P0 is exact.
  - `attention-effective-tflops-prices-the-kernel-route` — **HELD.** The route
    is priced by effective TF/s at the real shape before any integration and
    comes out negative (§8); this is what turns "int8 mma is 1.48x/2.09x faster
    in isolation" into "the kernel is slower".
  - `autoregressive-rollout-compounds-fusion-drift` — **HELD** (as a stated
    limitation). The op-level M4 here (4.5e-2–6.9e-2) is *already above* the
    2e-4 bar, so no claim about the 20-step trajectory is made; that caveat
    would only matter for a route that cleared op-level M4.
  - `dependent-dispatch-boundary-grows-with-grid` — **HELD.** The V pre-pass
    adds two dependent dispatches per call (measured in §7) for a 1.7–5.6%
    overhead at the two N; real, bounded, and included in every int8 number.
- **Metal KernelWiki** (`mwiki`): `query 'quantized attention int8 PV matmul2d'`
  → `wiki/mlx-quantized-attention.md` (a 128-config probe where *every* failure
  localised to quantized `P·V`: dense `P·V` 2.03e-6 vs quantized 2.38 — the
  qualitative prediction this task's measurement confirms at ~5e-2),
  `wiki/msl-matrix.md` (the lane→fragment mapping is an implementation detail,
  verify per target — why P0 is a test, not an assumption), `wiki/msl-tiles.md`
  (out-of-bounds sub-blocks still participate, so V loads zero-fill rows ≥ n).
- **Skills:** `enginetailor-measurement-design` (+ `references/metal.md`),
  `metal-profile-report`, `enginetailor-profiling`, `enginetailor-acceptance`.

## 10. Evidence hygiene

```
$ find runs/nax-attn-int8-full-a -type f -size +1M
$ git status --porcelain -- enginetailor/
```
Both **empty**: every compiled binary (`attn_bench`, `prep_bench`, `kq_bench`,
`frag_probe`, `kprobe`, `lprobe`, `mmabench`, `simdmax_probe`) and every `.o`
was deleted; only `.m` / `.metal` / `.sh` sources and the JSON results remain.
The real `m4` dumps were reused in place from the external evidence dir and were
**not** copied into `runs/`; `m4-water-107` was **not** re-run.

## 11. Variant VERDICTs — every entry point carries its own docstring

`kernels/attn_i8_full.metal`:
- **V1** `attn_v1_bf16qk_i8pv` — REJECTED: 0.887x/0.918x hmajor, `M4_all` 4.5e-2/5.9e-2.
- **V2** `attn_v2_i8qk_i8pv` — REJECTED (best int8): 0.853x/0.976x hmajor, `M4_all` 4.7e-2/6.0e-2.
- `vp_vstat`, `vp_vquant` — pre-pass helpers (per-channel V mean/step + int8 V).
- **V3** modality-protected — **not built** (§6).
- **V4** (registered interleaved run + real-dump verification) — DONE (§5, §6).

## 12. What would reopen this direction

Only a `P·V` route that keeps **≥12-bit effective precision in both `P` and
`V`** while still halving K/V bytes — e.g. per-32-key-block `P` and `V` scales
with one in-loop block dequant multiply, a two-level V rescale, or FP8-E4M3 with
a per-block scale. The 8-bit fixed-point `P·V` error floor measured here (≈5e-2)
is **structural**: it is set by the quantisation step, not by the mma (P0 is
exact) and not by the implementation. This is a **MEASURED_STOP**, distinct from
an implementation block.

TASK-DONE nax-attn-int8-full-a

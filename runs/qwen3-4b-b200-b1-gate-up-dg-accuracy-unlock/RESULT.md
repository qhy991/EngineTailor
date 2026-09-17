# RESULT — B=1 `gate_up` second DeepGEMM role, accuracy-unlock attempt (B200)

**Slug:** `qwen3-4b-b200-b1-gate-up-dg-accuracy-unlock`
**Branch:** `task/qwen3-4b-b200-b1-gate-up-dg-accuracy-unlock` (from `main` `9d9122c`)
**Date:** 2026-07-21 · 1× NVIDIA B200 (`sm_100`), `conda activate sglang`.
**Verdict:** **STOP — no accuracy-safe recipe clears the latency bar, because the
latency headroom does not exist at B=1 under fair measurement.** The accuracy was
unlockable (a mask holding stage-1 **127/128**, one token better than the merged
`down`-only 126/128, **GATE-PASSes all 8 stages**); the binding constraint is that
the second `gate_up` role recovers **~0 ms @8k** interleaved, not the ~2.5 ms the
headroom report projected.

---

## TL;DR

- **Target (TASK §1):** land a second B=1 fp8 DeepGEMM block-scale role (`gate_up`)
  on top of merged `down`-only, clearing **PP@8k ≤ down-only median − 1.0 ms** at a
  GATE PASS.
- **Accuracy IS solvable** — sensitivity is **layer-position dependent**, not
  count-dependent. Per-role band `down,gate_up@18:36` (gate_up on the *late* 18
  layers) holds **stage-1 127/128 = 99.2%** and the full **`omoe.gate 128` → GATE
  PASS** (all 8 stages; decode 2.74 ms/tok, TG unregressed). Whole-model `mlp`
  (down+gate_up all 36) is 124/128 FAIL as before.
- **Latency is NOT there.** Clean interleaved median-of-9 A/B on an idle B200: the
  **ceiling** `gate_up@all` (36 layers) is **+0.000 ms @8k** vs down-only; the
  gate-green masks give **−0.10 / +0.26 ms @8k** — all far under the **≥1.0 ms** WIN
  bar and under the **0.5 ms** STOP floor.
- **Root cause (microbench):** `gate_up`-DG *adds* a group-128 act-quant kernel that
  cancels its raw-GEMM win (net **0.881×** rowwise), whereas `down`-DG *removes* a
  kernel by fusing silu+mul+quant (**0.707×**). At B=1 the projection GEMMs are not
  the wall, so gate_up's added kernel washes out its GEMM saving.
- The **~2.5 ms @8k headroom** in `runs/explore-8/sm100-gemm-frontier/REPORT.md`
  §5.1 was a **sequential single-shot timing artifact** (drift), refuted by paired
  A/B. **STOP criterion met** (TASK §5): *"a green mask yields PP@8k gain <0.5 ms."*

---

## Baseline (this box, same-session, clean idle GPU 0)

`down`-only is the MERGED-DEFAULT (`ANE_B1_FP8_DG_ROLES=down`) — the WIN-bar
denominator. Interleaved-A arm, median-of-9, `ANE_PREFILL_GEMM=fp8`:

| metric | down-only median (this session) |
|---|---|
| PP@4k | ~23.5 ms |
| PP@8k | **~52.5 ms** (A-arm 52.45 / 52.50 / 52.82 across runs) |

WIN bar = PP@8k ≤ 52.5 − 1.0 = **≤ 51.5 ms**.

## Candidate 1 — group-128 DeepGEMM `gate_up`, per-role layer band

Reuse-first: routes `gate_up` through the already-built batched `gate_up_w_dg`
block-scale weights (no extra weight copy), via a new per-role band env
`ANE_B1_FP8_DG_ROLES=down,gate_up@lo:hi`. No finer-scale kernel, no `_C.so`
rebuild — the cheap path was decisive on its own (TASK §3 order honored).

### Stage-1 accuracy scan (128-step teacher-forced, bar 98% = 126/128)

Layer-position, not count, decides. `gate_up` on **late** layers is tolerated
(their block-scale errors have fewer subsequent layers to compound); early/spread
bands are not:

| mask (down=all +) | stage-1 | verdict | gate_up layers |
|---|---|---|---|
| rowwise baseline | 127/128 99.2% | PASS | 0 |
| down-only | 126/128 98.4% | PASS | 0 |
| gate_up **all** (=mlp) | 124/128 96.9% | FAIL | 36 |
| gate_up 0:6 | 125/128 97.7% | FAIL | 6 |
| gate_up 0:12 | 126/128 98.4% | PASS | 12 |
| gate_up 0:18 | 126/128 98.4% | PASS | 18 |
| gate_up 0:24 | 125/128 97.7% | FAIL | 24 |
| gate_up 12:36 / 9:36 / 6:36 | 125/125/124 | FAIL | 24/27/30 |
| gate_up **15:36** | 126/128 98.4% | PASS (max coverage) | 21 |
| gate_up **18:36** | **127/128 99.2%** | **PASS (best margin)** | 18 |
| gate_up 20:36 | 127/128 99.2% | PASS | 16 |
| gate_up stride2 / stride3 | 124 / 125 | FAIL | 18 / 12 |

### Interleaved A/B PP (median-of-9 paired, idle GPU 0 — the drift-robust number)

| mask | PP@8k A-B (down − cand) | ≥1.0 ms bar |
|---|---|---|
| gate_up **all** (ceiling, 36L) | **+0.000 ms** | miss |
| gate_up 15:36 (21L, gate-green) | −0.103 ms | miss |
| gate_up 18:36 (18L, gate-green) | +0.259 ms | miss |

The ceiling (all layers, ignoring accuracy) is zero, so **no accuracy recipe can
clear the bar** — unlocking more layers cannot recover latency that isn't there.

> ⚠️ A first, *sequential* single-shot pass reported −1.0…−1.2 ms @8k for these
> masks (`pp_survivors.txt`); those were drift, refuted by the interleaved A/B
> above (non-monotone: 21L gave *less* than 18L). A mid-run foreign process on
> GPU 3 (6 GB — the `flock` non-exclusion trap TASK §7 warns about) further
> contaminated one ceiling run (PP@8k jumped 53→65 ms); the re-run on
> verified-idle GPU 0 gave the stable +0.000 ms.

### Microbench — root cause (isolated CUDA-event GPU-time, real layer-0 weights)

| arm @ M=8192 | ms | ratio | max-rel vs bf16 |
|---|---|---|---|
| gate_up rowwise `linear_fp8` | 0.3713 | 1.000 | 4.03e-2 |
| gate_up DG `dg_linear` (group-128 quant + gemm) | 0.3271 | **0.881** | 3.96e-2 |
| gate_up DG **gemm-only** (quant excluded) | 0.2816 | 0.758 | — |
| down rowwise (silu+mul + quant + mm) | 0.3773 | 1.000 | — |
| down DG **fused** `dg_swiglu_quant_act` | 0.2668 | **0.707** | — |

The raw gate_up GEMM is 24% faster (0.758×), but the group-128 act-quant kernel it
must add halves that to net 0.881× (~0.044 ms/GEMM). `down` nets 0.707× because its
DG path *fuses away* the separate silu kernel — a **−kernel** vs gate_up's
**+kernel**. Same fp8 error class (max-rel 3.96e-2 vs 4.03e-2), so this is a
kernel-count/pipeline effect, not numerics. 18 gate-green layers × 0.044 ms ≈
0.8 ms of *GEMM* saving that the B=1 pipeline does not expose (measured A/B ≈ 0).

**Roofline note:** at B=1 the fp8 projection GEMMs are not the wall (bf16 PP is
already ~90–92% MFU; fp8 ~45% of 2× peak per the frontier report). `down` wins
only because its fusion cuts a launch; a role with no fusion seam (gate_up) has no
model-level latency to give, independent of its GEMM ratio.

## STOP — record (TASK §5) and what reopens it

- **STOP:** the second `gate_up` role has no accuracy-safe latency win at B=1. The
  accuracy lock is real but *not* the blocker (solved by `gate_up@18:36`, GATE
  PASS); the latency headroom is absent under fair interleaved measurement (ceiling
  +0.000 ms @8k). Finer-granularity (group-64) or SmoothQuant work would only
  unlock more accuracy — pointless against a 0 ms ceiling — so their `_C.so`
  rebuild / calibration cost (TASK §3) is unjustified. **Not merged; default stays
  `down`-only, unchanged.**
- **Reopens if:** (a) gate_up's input group-128 quant is **folded into its producer
  `fused_add_rmsnorm`** (recipe `norm-quant-fold-blockscale-fp8`, already MERGED for
  the batched path) so the DG path *removes* a kernel instead of adding one — then
  the 0.758× GEMM win would survive and merits a re-measure; or (b) a larger batch
  where the projection GEMM is actually the wall; or (c) a graph-capturable
  non-UE8M0 finer SM100 block path that makes the gate_up DG GEMM materially faster.

## Files / variant retained (TASK §4 — kept with VERDICT)

- `omoe/model.py` — `_parse_b1_dg_env` + `_b1_use_dg`: new **per-role band** syntax
  `ANE_B1_FP8_DG_ROLES=role@lo:hi` (default-inert; default `down` behaves exactly
  as before — smoke + default-path unchanged). Full STOP VERDICT in the
  `_b1_use_dg` docstring. This is the re-scorable variant.
- `scratch/b1_gate_up_band.py` — stage-1 + sequential-PP band scanner.
- `scratch/b1_gate_up_ab.py` — interleaved median-of-9 A/B (the trustworthy timer).
- `scratch/b1_gate_up_micro.py` — isolated fp8 arm microbench (root cause).
- Evidence: `runs/qwen3-4b-b200-b1-gate-up-dg-accuracy-unlock/{stage1_band_scan,
  stage1_late_scan,pp_survivors,ab_interleaved,ab_ceiling,ab_ceiling_gpu0,
  micro_gemm,gate_unlock_mask}.txt`.

Recipes consulted: `blockscaled-fp8-scope-by-M` (held: DG UE8M0 forced, scope by
role/M), `norm-quant-fold-blockscale-fp8` (did-not-apply *here* but names the exact
reopen condition — fold gate_up's quant into the norm).

## Gate (authority) — `ANE_PREFILL_GEMM=fp8 ANE_B1_FP8_DG_ROLES=down,gate_up@18:36 python -m omoe.gate 128`

```
  python 3.12.13  torch 2.11.0+cu130  cuda 13.0
  gpu NVIDIA B200  178 GiB  sm_100
  [1] PASS  top-1 agreement 127/128 = 99.2% (bar 98%)
  [2] PASS  distinct-B16: top-1 vs oracle 507/512 = 99.0% (bar 98%)
  [3] PASS  distinct-B64: top-1 vs oracle 2026/2048 = 98.9% (bar 98%)
  [4] PASS  batched-prefill-B16-T128: top-1 vs oracle 503/512 = 98.2% (bar 98%)
  [5] PASS  qk-backend toggle: B=64 [sgl-fused 98.9%, separate 98.8%]
  [6] PASS  graph-greedy "capital of France" contains "Paris"
  [7] PASS  batched decode: 4 rows identical
  [8] PASS  prefix cache: first tokens identical with vs without
  graph decode    2.74 ms/tok  median of 5   364.3 tok/s
GATE PASS — eligible for acceptance.
```

This proves the accuracy unlock is complete (B=1 stage-1 127/128, one token above
the merged down-only 126/128). It is recorded for evidence; the mask is **not
merged** because it misses the latency WIN bar. Default (`down`-only) is unchanged.

## Cost

- `.task-started` 2026-07-21T23:20:13Z → RESULT 2026-07-21T23:48Z (~28 min).
- Candidates: **1** scale recipe (group-128 DG + per-role layer band); ~19 masks
  scanned cheaply at stage-1 (well within ≤5 candidates).
- Full gate runs: **1** (`down,gate_up@18:36` accuracy-unlock proof; ≤2 budget).
- GPU: idle B200 under `flock`; foreign-process contamination detected via
  `nvidia-smi` and the affected run re-done on a verified-idle GPU.

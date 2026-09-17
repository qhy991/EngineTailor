# RESULT — B=1 norm→group-128 quant fold + re-score `gate_up` DeepGEMM (B200)

**Slug:** `qwen3-4b-b200-b1-norm-quant-fold-gate-up-dg`
**Branch:** `task/qwen3-4b-b200-b1-norm-quant-fold-gate-up-dg`
**Date:** 2026-07-22 · 1× NVIDIA B200 (`sm_100`), `conda activate sglang`, GPU pin 2.
**Verdict:** **STOP — fold ported and PROVEN gate-correct, but latency-neutral at
B=1: the fold ceiling is ≤0 ms @8k.** Reopen condition (a) from B29 is now
EXHAUSTED. Default stays `down`-only, unchanged. The fold is kept as a
default-OFF, GATE-PASSing variant (`ANE_B1_FUSED_NORM_QUANT`).

---

## TL;DR

- **Precondition tested (B29 reopen (a)):** "if gate_up's input group-128 quant is
  folded into its producer `fused_add_rmsnorm` so the DG path *removes* a kernel
  instead of adding one, the 0.758× GEMM win would survive and merits a
  re-measure." I ported the MERGED batched fold (`fused_add_rmsnorm_group_quant`,
  recipe `norm-quant-fold-blockscale-fp8`) into the B=1 `forward_prefill` and
  re-measured. **The fold works — and it still yields ~0 ms @8k.**
- **Fold is correct.** Full `ANE_PREFILL_GEMM=fp8` gate with fold ON +
  `down,gate_up@18:36` → **GATE PASS**, stage-1 **127/128 = 99.2%**, all 8 stages
  green (stage-4 503/512), decode 2.69 ms/tok. Op-level the fold reuses the exact
  bit-exact-by-construction kernel B27 verified (`scratch/check_fused_norm_quant.py`).
- **Latency is NOT there — even at the ceiling.** Interleaved median-of-9 paired
  A/B on a verified-idle B200 (GPU 2):
  - accuracy-safe `gate_up@18:36` + fold: **+0.067 ms @8k** (miss; < 0.5 ms STOP
    floor).
  - `gate_up@all` + fold (ceiling, 36 L): **−0.200 ms @8k**.
  - `qkv@all,gate_up@all` + fold (**MAX** fold coverage, 72 folds): **−0.356 ms
    @8k** — the fold ceiling is *negative*. Removing the standalone group-quants
    and folding them into the norm buys nothing at B=1; the per-fold DeepGEMM
    scale-packer (host) marginally outweighs the removed launch.
- **STOP criterion (TASK §5) met:** correct fold, paired gain +0.067 ms @8k
  (< 0.5 ms) AND no fold-alone seam ≥0.5 ms (see below). B29's lesson repeats,
  now with the reopen lever itself falsified.

---

## Decision protocol trace

1. **MEMORY.** `recipes/INDEX.md` → `norm-quant-fold-blockscale-fp8` (CONDITIONAL,
   regime **batched B≥16**; effect −0.68 ms @B16×512, MISSED the 0.8 ms bar there
   too) and `blockscaled-fp8-scope-by-M` (CONDITIONAL, scope DG by M/role).
   `EXPERIENCE.md` / B29 `runs/…-b1-gate-up-dg-accuracy-unlock/RESULT.md`: gate_up
   second role STOP because gate_up-DG *adds* a group-quant (net 0.881×) while the
   projection GEMMs are not the B=1 wall → +0.000 ms ceiling. Reopen (a) = fold
   the quant into the norm. **Preconditions to flip: fold must make gate_up-DG a
   −kernel.**
2. **EVIDENCE.** B29 microbench: gate_up DG net **0.881×** (quant +0.044 ms cancels
   the **0.758×** raw-GEMM win). New microbench (`scratch/b1_fold_micro.py`, real
   layer-0 weights, M=8192): the fold *does* remove the standalone quant —
   two-kernel 0.3511 ms → fold **0.3318 ms (0.945×, −0.0193 ms/GEMM)**. So the
   fold is a −kernel as predicted, but the isolated saving is only ~0.02 ms/GEMM
   (the fused kernel absorbs the norm work), i.e. ~0.35 ms of GPU-time over 18
   layers — the *upper bound* the B=1 pipeline could expose.
3. **HYPOTHESIS (falsifiable).** *With the fold ON, `down,gate_up@18:36` clears
   PP@8k ≤ tip −1.0 ms because the removed group-quant launches let the 0.758×
   raw-GEMM win reach the wall.* Lever: op-fusion (norm→quant), reusing the B27
   vendored kernel — no new kernel, no `_C.so` rebuild.
4. **TRY.** Ported the batched fold into B=1 `forward_prefill` for **both**
   post-attn→gate_up-input (primary) and input→qkv-input (mirrors the batched
   twin), each gated on its DeepGEMM role + `ANE_B1_FUSED_NORM_QUANT` (default
   OFF). Smoke PASS. Microbench (above) confirms −kernel + graph-capturable (same
   packer the batched path graph-captures at 1.6 µs). A/B ran cleanly.
5. **JUDGE → STOP.** Hypothesis **falsified**: paired gain +0.067 ms @8k; ceiling
   −0.356 ms. The fold is correct (GATE PASS) but exposes zero B=1 latency, so no
   accuracy mask (`@18:36`/`@15:36`/`@all`) can help — same shape as B29. Kept the
   variant default-OFF; did **not** touch the default (`down`-only).

---

## Baseline (this box, same-session, verified-idle GPU 2, 0 MiB)

`down`-only fold-OFF = MERGED-DEFAULT and the WIN-bar denominator. Interleaved
median-of-9, `ANE_PREFILL_GEMM=fp8`: **PP@4k ≈ 23.9 ms, PP@8k ≈ 53.5–53.8 ms**.
WIN bar = PP@8k ≤ tip − 1.0 ms; fold-alone alt = ≤ tip − 0.8 ms; STOP floor 0.5 ms.

## Candidate — B=1 norm→group-128 quant fold (`ANE_B1_FUSED_NORM_QUANT`)

Reuse-first: the vendored `omoe/kernels/fused_add_rmsnorm_quant/…cuh` +
`omoe/backends/fused_add_rmsnorm_quant.py` (B27, MERGED batched). No new kernel.
Wired into `forward_prefill` mirroring `forward_prefill_batched`: when a role runs
DeepGEMM on layer *i*, `fused_add_rmsnorm_group_quant(delta, residual, …)` emits
the DeepGEMM A operand directly (drop-in for `dg_quantize_act`), and
`dg_mm_prequant` consumes it — the bf16 normed x is never materialized. Layer 0
input norm (no residual add) stays two-kernel.

| arm (fold ON) | stage-1 | PP@8k A−B (tip − cand) | bar |
|---|---|---|---|
| `gate_up@18:36` (accuracy-safe) | 127/128 PASS | **+0.067 ms** | miss |
| `gate_up@all` (ceiling, 36 L) | 124/128 | −0.200 ms | miss |
| `qkv@all,gate_up@all` (MAX, 72 folds) | 123/128 | −0.356 ms | miss |

Isolated microbench (M=8192, `scratch/b1_fold_micro.py`): two-kernel 0.3511 ms →
fold **0.3318 ms (0.945×)**; fold-vs-two-kernel max-rel 1.5e-2 (the FI→SGL-norm
+ fp8-quant class, gate-neutral-to-better per B27's probe).

**Why ~0 ms in the pipeline (root cause, confirms B29):** at B=1 the prefill wall
is attention + the high-MFU projection GEMMs; the standalone group-quants are not
the wall, and removing them (while adding a host-side packed-UE8M0 pack per fold)
nets ≤0. The isolated 0.35 ms of GPU-time never reaches the wall — exactly B29's
roofline note ("a role with no fusion seam has no model-level latency to give").

### Fold-alone alternate — not applicable at B=1

The fold only fires where a norm output is consumed by a **DeepGEMM** group-quant.
On the tip `down`-only path, qkv and gate_up run **rowwise** (`quantize_act`, not
group-128) and `down` uses `dg_swiglu_quant_act` (reads gate_up output, not a
norm) — there is **no norm→DG-group-quant seam to fold**. So "fold on tip
down-only" is a no-op (+0 ms), and the fold ceiling above (≤0 ms) already bounds
any B=1 realization. Alternate WIN unreachable.

## Gate (authority) — `ANE_PREFILL_GEMM=fp8 ANE_B1_FUSED_NORM_QUANT=1 ANE_B1_FP8_DG_ROLES=down,gate_up@18:36 python -m omoe.gate 128`

```
[1] PASS top-1 127/128 = 99.2%     [5] PASS qk-backend toggle 98.9/98.8%
[2] PASS distinct-B16 507/512      [6] PASS "Paris" probe
[3] PASS distinct-B64 2026/2048    [7] PASS batched decode identical
[4] PASS batched-B16-T128 503/512  [8] PASS prefix cache
graph decode 2.69 ms/tok  median of 5  372.2 tok/s
GATE PASS — eligible for acceptance.
```

Proves the B=1 fold port is a correct, gate-passing implementation (stage-1
one token above the merged down-only 126/128). **Not merged to default** — misses
the latency WIN bar; kept as a default-OFF variant with VERDICT.

## Files / variants retained (TASK §4 — kept with VERDICT)

- `omoe/model.py` — `__init__._b1_fused_norm_quant` (env `ANE_B1_FUSED_NORM_QUANT`,
  default OFF); `forward_prefill` qkv-input + gate_up-input fold branches
  (default-off path byte-identical to the prior logic). Full STOP VERDICT inline.
- `scratch/b1_fold_micro.py` — isolated fold vs two-kernel GPU-time + max-rel.
- `scratch/b1_fold_ab.py` — fold-aware interleaved median-of-9 A/B (the timer).
- Evidence: `runs/qwen3-4b-b200-b1-norm-quant-fold-gate-up-dg/{micro_fold,ab_fold,
  gate_fold_18_36}.txt`.

Recipes consulted: `norm-quant-fold-blockscale-fp8` (HELD as the reuse surface;
its **batched B≥16** regime scope now REINFORCED — B=1 refutation added), B29
`gate-up-dg-accuracy-unlock` RESULT (reopen (a) tested & closed), B27
`fp8-quant-fuse` RESULT (source kernel), KH `direct-output-two-stage-fallback`.

## STOP — record & what reopens it

- **STOP:** the norm→quant fold is correct and gate-passing at B=1 but exposes
  ≤0 ms @8k even at the maximum 72-fold ceiling. Reopen (a) is now **exhausted**:
  making gate_up-DG a −kernel does not create B=1 latency because the B=1 wall is
  not the quant launches. Default `down`-only unchanged.
- **Reopens if:** (b) a **larger batch** where the projection GEMMs are the wall
  (there the isolated 0.945× fold + 0.758× GEMM should convert — this is exactly
  the batched fold's proven regime); or (c) a **graph-capturable finer non-UE8M0
  SM100 block path** that makes the gate_up DG GEMM materially faster than 0.758×;
  or (d) a packed-UE8M0 **direct emit** from the fused kernel removing the host
  packer (~0.11 ms) *and* a batch where that pack is on the critical path.

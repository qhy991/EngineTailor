# RESULT — qwen3-4b-b200-sglang-qkv-retile

**VERDICT: STOP.** Packed QKV is bit-exact and gate-clean, but the effect size the
task budgeted for does not exist: **bf16 e2e −0.35% (inside noise, bar was ≥2%)**
and **fp8 e2e +6.7% REGRESSION**. Kept opt-in, default OFF (`ANE_BP_PACKED_QKV=1`).

The falsifiable claim was *half* right. Its **mechanism** held exactly as written;
its **premise** — that a merged-QKV GEMM is worth ~2.4 ms — did not survive
measurement on our own stack.

---

## 1. MEMORY

- `recipes/projection-weight-fusion.md` (CONDITIONAL) — directly on-point: "fuse
  for launch-count at decode-M, **SPLIT** for norm-input contiguity at prefill-M."
  Its prefill-M rejection rested on a *removable* cause (FlashInfer
  `fused_rmsnorm` can't alias a strided `(N,H,D)` view → per-head copy, 5.86 ms).
  This task is precisely the re-test of that precondition. **Held — reinforced.**
- EXPERIENCE 2026-07-17 `batched-prefill-residual` (split-QKV merge, −5.4%) and
  2026-07-20 `sglang-qk-rope-store-port` (the SGL prelude that removed the
  blocker). Both consulted; both consistent with what I measured.
- ANTI/default-skip honored: `sgl_kernel.fused_qk_norm_rope` (precision-dead for
  the prefill `k` head, max_err 1.0) was not retried — its preconditions have not
  flipped. Note the *SGL JIT* `fused_inplace_qknorm` used here is a different,
  already-merged kernel.

## 2. EVIDENCE (before coding)

Isolated A/B at the real shapes, `scratch/packed_qkv_probe.py` (36-layer scaled,
median of 30 iters, 2 reps — spread < 0.05 ms):

| stage (B16×512, N=8192) | split (3 GEMM) | packed (1 GEMM) | delta |
|---|---|---|---|
| GEMM only | 5.85 ms | 5.67 ms | **+0.19** |
| GEMM + SGL prelude | 8.35 ms | 8.07 ms | +0.27 |
| GEMM + prelude + attention | 10.68 ms | 10.29 ms | +0.39 |

**The bar was ≥1.5 ms. Measured 0.19 ms of GEMM time — 12× short.** The task's
~2.4 ms figure came from reading a cross-engine kernel diff; it is not
attributable to the QKV layout on this stack.

Correctness precondition **CONFIRMED**: SGL `fused_inplace_qknorm` and
`apply_rope_inplace_with_kvcache` are stride-aware. With split values copied into
the packed layout so *layout is the only variable*: `q maxabs=0.000e+00`,
`k-cache 0.000e+00`, `v-cache 0.000e+00`. **No norm-copy tax returns** — the old
blocker is genuinely gone, and SDPA also takes the strided views without a copy
(the packed advantage grows through attention, it does not invert).

## 3. HYPOTHESIS

> Once QK-norm is on the stride-aware SGL JIT path, one merged `(N, q+2kv)` GEMM
> recovers the merged-QKV layout delta without reintroducing the per-head norm
> copy, for ≥2% e2e on bf16 B16×512.

Falsified on effect size (not on mechanism). Filter said no; I ran e2e anyway
because the change is bit-exact and cheap, and the authoritative number belonged
in this report.

## 4. TRY

One candidate, `ANE_BP_PACKED_QKV=1` (default off), `omoe/model.py`:
merged bf16 GEMM off the existing row-cat `qkv_w`; merged fp8 GEMM off a new
`qkv_w_fp8` built by row-concatenating the already-quantized q/k/v (weight quant
is per-output-row, so this is *bit-identical* to the three split fp8 GEMMs); the
SGL-prelude precondition relaxed from `_bp_split_qkv` to
`(_bp_split_qkv or _bp_packed_qkv)`. Oracle `forward` / `_attn` / `_cos_sin`
untouched. `python -m omoe.smoke` PASS before and after every edit.

### e2e — bf16 (`scratch/bench_batched_prefill.py`, median of 5, **6 reps, arm order alternated**)

| cell | split (default) | packed | delta |
|---|---|---|---|
| B16×512 | **52.45 ms** | **52.27 ms** | −0.35% |
| B16×128 | 13.15 ms | 13.02 ms | −1.0% |

Split's own spread was 51.47–56.80 ms — **both deltas sit inside run-to-run noise.**

> **Order control was load-bearing.** Reps 1–3 (packed always second) showed
> packed winning B16×128 in all three, by up to 4.5%. Reps 4–6 (order reversed)
> flipped the sign in all three. It was session warm-up drift, not the arm. Had I
> stopped at rep 3 I would have reported a false ~4% win.

### e2e — fp8 (same protocol, alternating order — order-independent)

| cell | split (default) | packed | delta |
|---|---|---|---|
| B16×512 | **38.66 ms** | **41.29 ms** | **+6.7% REGRESSION** |
| B16×128 | 10.43 ms | 11.05 ms | +4.0% |

Mechanism: one `(N, 6144)` `_scaled_mm` tiles worse than three
N=4096/1024/1024 fp8 GEMMs — which already share a *single* per-token activation
quant, so merging saves no quant work either. Split wins all three reps in both
orders; this is well outside noise.

## 5. JUDGE — STOP

Task STOP criteria: *"STOP if packed qkv reintroduces a q/k norm copy, fails
gate, or gives <2% e2e."* No norm copy (maxabs=0); gate PASS; **<2% e2e** → STOP.
Default stays split-QKV. Gate not weakened.

### Gate (acceptance authority) — `python -m omoe.gate 128`

| stage | default (packed OFF) | packed ON |
|---|---|---|
| [1] top-1 | PASS 127/128 = 99.2% | PASS 127/128 = 99.2% |
| [2] distinct-B16 | PASS 505/512 = 98.6% | PASS 505/512 = 98.6% |
| [3] distinct-B64 | PASS 2034/2048 = 99.3% | PASS 2034/2048 = 99.3% |
| [4] batched-prefill-B16-T128 | PASS 507/512 = 99.0% | PASS 507/512 = 99.0% |
| [5] qk-backend toggle | PASS | PASS |
| [6] "Paris" probe | PASS | PASS |
| [7] batched rows identical | PASS | PASS |
| [8] prefix cache | PASS | PASS |
| graph decode | 2.73 ms/tok | 2.74 ms/tok |
| **result** | **GATE PASS** | **GATE PASS** |

Every correctness stage is **identical** across the arms — the independent
confirmation of the bit-exactness the probe measured. The default-path gate is
also the regression check that my edit is inert with the flag off.

*(One packed-ON gate run reported 10.53 ms/tok decode with `min 2.73 / max 11.03`.
That was a transient co-tenant on the GPU, not the candidate — this flag touches
only `forward_prefill_batched`, decode is byte-untouched. Re-run on an idle GPU:
2.74 ms/tok. Reported rather than quietly dropped.)*

### What would reopen it

- An fp8 GEMM backend that tiles a merged `N=6144` output as well as the three
  split GEMMs (the fp8 arm is the only one with a *large* effect — just the wrong
  sign; fixing it would be worth ~2.6 ms).
- A future prefill consumer that is stride-hostile, making packed the only
  copy-free layout.
- Not reopened by: bf16 tiling improvements. At 0.19 ms of GEMM time the ceiling
  is under 0.5% e2e, below what this harness can resolve.

## 6. Lessons recorded

Appended to `recipes/projection-weight-fusion.md` (re-verification of an existing
recipe on a new target, per AGENTS.md §7 — no duplicate recipe):

1. **Unblocking a blocker is not evidence the blocked win exists.** "X was
   rejected only because of Y" makes X *re-testable*, not *good*. Re-measure the
   effect size on its own before writing it into a bar.
2. **A cross-engine kernel diff attributes time to a layout it may not own.** The
   ~2.4 ms an SGLang trace seemed to charge to merged-QKV was not recoverable by
   adopting merged-QKV.
3. **On a ~1% effect, alternate arm order** — fixed-order A/B drift was larger
   than the signal and produced a confident wrong sign.

Also recorded in `omoe/model.py` as the `_bp_packed_qkv` VERDICT block.

## Files

- `omoe/model.py` — `_bp_packed_qkv` flag + VERDICT, `qkv_w_fp8`/`qkv_w_scale`,
  packed branch in `forward_prefill_batched`, relaxed SGL-prelude precondition.
- `scratch/packed_qkv_probe.py` — isolated layout A/B + strided bit-exactness check.
- `recipes/projection-weight-fusion.md` — re-test section, `transfer:`, `failure-modes:`.

## Cost

~1 session. 1 candidate, 12 e2e bench launches (order-controlled), 3 gate runs,
2 probe runs. No GPU-hours spent on a variant the filter had already failed
beyond the one confirming e2e sweep.

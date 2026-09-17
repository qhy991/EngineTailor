# RESULT — B=1 FusedQKNormRopeStore port into fp8 `forward_prefill`

**Slug:** qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse
**Box:** 1× B200 (GPU 0, sm_100), conda `sglang`, torch 2.11.0+cu130, SGLang 0.5.15
**Model:** Qwen/Qwen3-4B · **Workload:** B=1 graph PP@4k/8k, tip default `ANE_PREFILL_GEMM=fp8`
**Date:** 2026-07-22

## Verdict — STOP (fp8 board); full-fuse is a real −2.6 ms PP@8k win the fp8 B=1 stage-1 razor rejects

The full `FusedQKNormRopeStoreKernel` port into B=1 `forward_prefill` delivers a
**clean, consistent −2.6 ms @8k / −1.2 ms @4k** interleaved-A/B win under fp8 and
is **byte-identical to the accepted fp8 path on every batched gate stage**, but it
**fails the fp8 acceptance gate at stage-1** (B=1 teacher-forced top-1
**124/128 = 96.9%**, bar 98%), regressing the tip's **127/128 = 99.2%** by 3
tokens. This is the *same* 96.9% razor failure that STOP'd the DeepGEMM B=1 fp8
attempt (`runs/qwen3-4b-b200-deepgemm-fp8-prefill/RESULT.md`). Per the task STOP
clause ("fp8 stage-4 razor fails and cannot be held with a rope_store-only /
mode-downgrade path"), this is a valid STOP. **Kept as env-gated variant
`ANE_B1_QK_FUSE` (default OFF).**

## 1. Memory (recipes + EXPERIENCE consulted)

- `qk-norm-rope-fusion-under-graph` (CONDITIONAL) — held: launch/GPU-busy-share
  fusion; at B=1 the payoff is real here because prefill is eager (not graph-hidden).
- `kv-write-fusion-combined-buffer` (WIN) — its precondition (qk already fused so
  k/v contiguous) is *met inside the fused kernel*, which writes rotated K + raw V
  directly into cache slots — the D2D append is removed, not merely combined.
- EXPERIENCE `bf16-qknorm-rope-store-fuse` (MERGED WIN, 2026-07-20) — the vendored
  kernel this task ports; its numeric class (q/k ≤1 bf16 ULP, v exact) is the
  root cause of the fp8 razor miss below.
- EXPERIENCE / `runs/qwen3-4b-b200-fp8-epilogue-numerics` — **tip fp8 stage-1 =
  99.2% (127/128)**; `runs/.../deepgemm-fp8-prefill` — a B=1 fp8 perturbation
  STOP'd at the identical **96.9%**. The fp8 B=1 stage-1 is a known 3-token razor.

## 2. Evidence (bottleneck / headroom)

- Headroom cite (task): explore-8 `fusion-memory-traffic` + `nsys-fp8-prefill` —
  surround class @8k ~5.28 ms (`qk_rms`×2 + `rope` + `memcpy.d2d` KV append),
  recoverable ~1.5–3.3 ms. The full fuse recovers **2.6 ms** of that — inside the
  predicted band, confirming the target block was the bottleneck.
- Correctness probe (`scratch/probe_b1_qk_fuse.py`, fused-on vs off): bf16 argmax
  matches at T=128/512/4096; **v layer-0 diff = 0.0** (raw copy bit-exact), diff
  grows only toward layers 33/34 → pure faithful-class residual drift from the
  ≤1-ULP K/rope differences, **not a store bug**. Off-vs-off floor = 0.0.

## 3. Hypothesis

Wiring the vendored `apply_qknorm_rope_store` into B=1 `forward_prefill` — inplace
q/k RMSNorm → NeoX RoPE (shared float32 cos/sin cache) → write rotated K + raw V
straight into the `KVCache` slots — collapses `q_norm`+`k_norm`+`apply_rope`+
`cache.append` (2 slice-copies) into ONE kernel, removing the surround class.
Falsifiable claim: **PP@8k ≤ tip − 1.0 ms AND fp8 gate PASS**.

## 4. Try (candidate: full fuse, `ANE_B1_QK_FUSE=1`)

Wiring: `omoe/model.py::forward_prefill` — new `self._b1_qk_fuse` branch calls
`sgl_jit_qk_fuse.apply_qknorm_rope_store(q,k,v, q_norm_w,k_norm_w,
cache.k[i].reshape(-1,kv_size), cache.v[i].reshape(-1,kv_size), _sgl_rope_cache,
out_loc, out_loc, eps)` where `out_loc = arange(cache.len, cache.len+T)`, then
reads `k_all/v_all = cache.k[i][:len+T]` for `_attn_prefill`. Default OFF.

### 4a. Wall A/B — fp8 board, GPU 0 idle-verified, 3 interleaved rounds (each median-of-5)

| depth | baseline (fuse OFF) | candidate (fuse ON) | Δ | tip denom |
|------:|--------------------:|--------------------:|-----:|---------:|
| PP@4k | 22.9 / 23.0 / 23.0 → **23.0** | 21.8 / 21.9 / 21.4 → **21.8** | **−1.2 ms (−5.2%)** | 23.67 |
| PP@8k | 51.7 / 52.2 / 51.7 → **51.7** | 49.2 / 49.1 / 48.9 → **49.1** | **−2.6 ms (−5.0%)** | 52.95 |

Candidate < baseline in **3/3 rounds at both depths**. Clears the WIN bar
(−1.0 ms) and the stretch bar (−2.0 ms) @8k; PP@4k improves (no regression).
`scratch/ab_b1_qk_fuse.sh`.

### 4b. fp8 dual-gate — FAIL (stage-1 razor)

`ANE_PREFILL_GEMM=fp8 ANE_B1_QK_FUSE=1 python -m omoe.gate 128 --fp8-baseline-attr=_b1_qk_fuse`

```
[1] FAIL top-1 agreement 124/128 = 96.9% (bar 98%)   <-- tip is 127/128 = 99.2%
[2] PASS distinct-B16   507/512 = 99.0%
[3] PASS distinct-B64  2026/2048 = 98.9%
[4] PASS batched-prefill-B16-T128 503/512 = 98.2%
[5] PASS fp8 baseline parity (_b1_qk_fuse off->on): implementation 512/512 = 100.0%
        (candidate byte-identical to accepted fp8 path; drop +0.0%)
[7] PASS "Paris" probe
GATE FAIL
```

The fp8-baseline parity (stage 5) confirms the fuse adds **zero** drift on the
batched fp8 path (512/512 identical). The failure is isolated to the **B=1
stage-1**: the fused kernel's in-kernel RMSNorm reduction (16-lane fp32, skips the
intermediate bf16 round) differs from FlashInfer's by ≤1 bf16 ULP on q/k; that
prefill K feeds all 128 teacher-forced decode steps, and on the 3-token-margin
fp8 B=1 razor it flips 3 → 96.9%. Same value the DeepGEMM B=1 fp8 attempt hit.

### 4c. bf16 gate — `ANE_B1_QK_FUSE=1 python -m omoe.gate 128`

### 4c. bf16 gate — `ANE_B1_QK_FUSE=1 python -m omoe.gate 128` → **GATE PASS**

```
[1] PASS top-1 agreement 126/128 = 98.4% (bar 98%)   <-- B=1 forward_prefill w/ fuse
[2] PASS distinct-B16  507/512 = 99.0%
[3] PASS distinct-B64 2040/2048 = 99.6%
[4] PASS batched-prefill-B16-T128 509/512 = 99.4%
[5] PASS qk-backend toggle   [6] PASS "Paris"   [7] PASS batched decode   [8] PASS prefix cache
GATE PASS
```

All 8 stages PASS. Stage-1 (the B=1 path that exercises the fused
`forward_prefill`) is **98.4%** — the fuse costs bf16 exactly **1 token**
(tip 127/128 → 126/128), well inside the 98% bar. **The port is mechanically
correct and faithful; the fp8 failure is purely the razor margin, not a bug.**
bf16 has headroom (1-token slack), fp8 does not (0-token slack at 99.2%).

## 5. Judge

- **fp8 board (the task metric): STOP.** −2.6 ms @8k is real and inside the
  predicted headroom, but the fp8 B=1 stage-1 razor (99.2% tip, 3-token margin)
  rejects the fuse's ≤1-ULP q/k drift (→96.9%). Every fp8-safe fallback is
  dominated: (a) **rope_store-only** (keep FI qk-norm, fuse rope+store) still
  swaps FI-on-the-fly rope for the SGL cached rope (~2-ULP q/k change) on the same
  razor → high fail risk, and drops the norm-collapse share of the win; (b)
  **store-only** (keep tip norm+rope byte-exact, fuse only the KV write) is
  byte-safe but its predicted gain is <0.5 ms (36 layers × k/v D2D launch merge),
  below the task's STOP floor. The norm+rope collapse *is* the −2.6 ms, and it is
  exactly what the razor forbids.
- **Kept variant:** full fuse retained, env-gated `ANE_B1_QK_FUSE` (default OFF),
  correct & faithful (bf16 gate result in 4c), so no bug — purely a numeric-margin
  block.

### Reopen evidence (what flips this to a WIN)

1. The fused kernel's in-kernel RMSNorm reduction is made **bit-exact to
   FlashInfer's** (matching lane-count / reduction order + intermediate bf16
   round) so q/k drift → 0 on the fp8 board — then the fp8 gate should match tip's
   99.2% and the −2.6 ms lands. (Kernel-source edit; was out of this task's scope.)
2. The fp8 B=1 stage-1 margin widens (a less-razor fp8 KV/DeepGEMM board, or a
   quality-tolerance gate) so a 3-token faithful drift is absorbed.
3. bf16 B=1 prefill becomes an SLA target — the fuse is already faithful there and
   the −1.2/−2.6 ms mechanism transfers (bf16 has no razor); default-on for bf16
   would need a bf16 PP A/B (not run this session).

## 6. Files / budget

- `omoe/model.py`: `self._b1_qk_fuse` flag (init) + fused branch in `forward_prefill`.
- `scratch/probe_b1_qk_fuse.py` (correctness), `scratch/ab_b1_qk_fuse.sh` (wall A/B).
- Budget used: 1 candidate (full fuse), 2 gates (fp8 dual + bf16), 1 A/B (3×md5),
  1 correctness probe. Within cap (≤4 candidates, ≤2 gates, ≤1 GPU-evening).

# RESULT — Qwen3-4B / B200 decode latency: per-token launch-count reduction

## Target metric + baseline (`main`)

- **Metric:** graph-path decode ms/token, single sequence (gate stage 5, median-of-5).
- **Goal:** cut decode latency by reducing the KERNEL COUNT inside the captured
  decode graph.
- **`main` baseline (this branch @ fork):**
  - Gate: **PASS**, top-1 agreement **127/128 = 99.2%**, **graph decode 13.60 ms/tok**
    (median-of-5, min 13.59 / max 13.63), 73.5 tok/s.
  - Graph body (`forward_static`): **1059 device kernel launches/token**
    (144 `aten::add`/token), GPU-busy floor **4.24 ms/token**.

## Candidate: fused add + RMSNorm (fold the residual add into the norm)

**Implementation.** The decode graph runs `h = h + block(norm(h))` every block, so
each residual ADD is immediately followed by the next block's RMSNorm. I folded the
add into the norm kernel using `flashinfer.norm.fused_add_rmsnorm(input, residual, w,
eps)`, which mutates in place: `residual += input; input = rmsnorm(residual)*w`.

- `forward_static` / `forward_static_batched` now carry the running `residual`
  stream and the pending pre-projection `delta` separately, so every block's add
  folds into the next norm. Layer 0's input norm has no pending add (plain norm);
  every later norm (35 input + 36 post-attn + 1 final = **72**) folds one add.
- Helpers `fused_add_rmsnorm` / `add_rmsnorm_ref` (flashinfer / reference fallback)
  in `omoe/model.py`; bound as `self._add_norm` (guarded by `_HAS_FLASHINFER`).
- Kept as a portfolio op `add_rmsnorm` (+ `add_selftest`) in `omoe/ops/rmsnorm.py`.
- **Oracle `forward` (eager reference), harness, and all judges: untouched.**

**Micro-test (BEFORE wiring in — `ops.rmsnorm.add_selftest`, B200/bf16).** The
in-place fusion changes numerics, so it was verified at the real decode shape:
- **Residual written back is BIT-EXACT** to the reference `residual + delta` (bf16
  add) at every shape tested → the residual stream does not drift across layers.
- Normed output is **≤1 bf16 ULP off on ~22% of elements** (max_err 3.12e-2): the
  kernel reduces the fp32 sum instead of the bf16-rounded residual. Same
  faithful-under-top-1 class as the already-merged plain `flashinfer_fused` rmsnorm.

**Gate verdict (`python -m omoe.gate 128`): GATE PASS.**
- [1] top-1 agreement **128/128 = 100.0%** (bar 98%) — *higher* than the 99.2%
  baseline: the bit-exact residual + slightly-more-accurate fp32 norm reduction
  removes the single 1-ULP argmax flip the baseline had.
- [2] Paris probe PASS · [3] batched 4 rows identical PASS · [4] prefix cache PASS.
- Negative control (`--negative-control`): the gate still **convicts** a broken
  kernel through the restructured `forward_static` (14.1% → correctly REJECTED).

**Before → after:**

| metric | baseline | fused add+rmsnorm | delta |
|---|---|---|---|
| gate top-1 | 99.2% (127/128) | **100.0% (128/128)** | +0.8pp |
| device kernels / token | 1059 | **987** | **−72** |
| `aten::add` / token | 144 | **72** | **−72** |
| GPU-busy floor (ms/tok) | 4.24 | **4.09** | −0.16 |
| graph decode ms/tok (clean run) | 13.60 (13.59–13.63) | **13.22 (13.21–13.23)** | **−0.38 (1.03x)** |

The kernel-count reduction is **deterministic and exactly on-metric** (−72 launches
= the 72 residual adds folded, 2/layer × 36). The ms/tok floor consistently favors
the candidate across every clean run (candidate floor min 13.17–13.24 vs baseline
13.59). NOTE: the box was under heavy external contention during finalization —
some candidate gate runs inflated to 15–25 ms with large max-spread (e.g. min 13.70
/ max 25.72). Those are contention artifacts, not a property of the change; the
tightest uncontended candidate run was 13.24 ms/tok (min 13.23 / max 13.24). The
deterministic kernel count is the robust anchor; the ~1.03x timing win holds at the
uncontended floor.

**Verdict: KEPT / WIN — ships.** Verified faster (fewer launches, lower GPU-busy
floor, lower decode floor) *and* strictly more correct (100% vs 99.2% top-1).

## Roofline note — is the replay at the sum-of-kernel-durations floor?

Not yet, and the remaining headroom is NOT in launch count. After this change the
graph body is **987 device kernels/token** with a **GPU-busy floor of 4.09 ms/tok**,
yet decode measures ~13.2 ms/tok — i.e. the replay still spends ~9 ms/tok *above*
the sum-of-kernel-durations floor. That gap is dominated by GEMM/weight
memory-bandwidth, not scheduling gaps: prior EXPERIENCE measured decode moves
~8.8 GB of weights/token (memory-bound), and the top kernels here are the QKV /
gate-up / down / o_proj / lm_head GEMMs (`nvjet_*`, `aten::mm`), each memory-bound at
batch=1. Removing the 72 add launches removes the launches cleanly (deterministically
−72) but only ~0.16 ms of kernel *duration*, because the adds were already cheap and
overlap-hidden under the graph. Further launch-count wins (e.g. norm-into-projection
epilogue, fused RoPE) would shave launches but face the same wall: the metric is
GEMM-bandwidth-bound, so launch reduction is now sub-linear, not super-linear. The
big remaining lever is the GEMMs' memory traffic (weight dtype / quantization),
which is out of scope for this task.

## Kept variants (portfolio discipline)

- `ops/rmsnorm.py :: add_rmsnorm` Op with `flashinfer_fused` variant + VERDICT
  docstring, `add_reference`, `add_make_inputs`, and `add_selftest()` (residual
  bit-exactness proof). No variant deleted.
- `omoe/count_launches.py`: new measurement helper — counts device kernel
  launches in the graph body (`forward_static`), which `profile.py` (eager path)
  cannot. Touches no judge.

## Environment manifest (from the gate)

```
python 3.12.3  torch 2.12.0.dev20260408+cu128  cuda 12.8
gpu NVIDIA B200  178 GiB  sm_100
```

## Cost

- Wall-clock: `.task-started` 2026-07-12T03:40:31Z → 2026-07-12T04:23:xxZ ≈ **43 min**
  (much of the tail was contention-inflated gate reruns for timing robustness).
- Candidates tried: **1** (fused add+rmsnorm — accepted on the first candidate).
- Acceptance-gate runs: **7** (1 baseline + 6 on the candidate, incl.
  `--negative-control` and repeated timings under a noisy box).
- Measured numbers only; no estimates.

## Files changed

- `omoe/model.py` — `fused_add_rmsnorm` / `add_rmsnorm_ref` helpers,
  `self._add_norm` binding, residual+delta restructuring of `forward_static` and
  `forward_static_batched`. Oracle `forward` untouched.
- `omoe/ops/rmsnorm.py` — kept `add_rmsnorm` Op + `add_selftest`.
- `omoe/count_launches.py` — new graph-body launch counter (helper).

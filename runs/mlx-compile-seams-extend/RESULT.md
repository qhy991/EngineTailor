---
slug: mlx-compile-seams-extend
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
stop_reason: DISPATCH_BUCKET_EXHAUSTED
summary: step-1 re-census measured the mx.compile-fusable bucket at 84-112 kernels/token = 1.83-2.52% of the current step (not the projected ~15%), because 339 of the 451 remaining elementwise kernels are pinned by MLX's reduction and CSE fusion barriers; no candidate built.
---

# RESULT — `mlx-compile-seams-extend` (cell 11, backlog M4X)

**Verdict: STOP — `DISPATCH_BUCKET_EXHAUSTED`.** Step 1 was a measurement and it
ended the task, exactly as the TASK's own gate on it provides for. The remaining
`mx.compile`-fusable bucket measures **84–112 kernels/token = 0.2489–0.3319 ms =
1.89–2.52%** of the current step, against a 5% floor. Per the win bar — *"report
it and do NOT build a candidate to chase it"* — no candidate module, no registry
entry, no gate, no negative control, and no product A/B were spent. The two
authorized source paths are untouched; `git status` shows evidence files only.

Phase 1 (dispatch-count cutting via order-preserving `mx.compile`) closes here at
a **measured** ceiling, not an assumed one.

## 1. Environment ambiguity, resolved and recorded

The dispatch prompt exports `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`, but
this task's model is `Qwen/Qwen3-0.6B`. `omoe.mlx_runner.resolve_snapshot` rejects
the mismatch outright:

```
ValueError: ANE_MODEL_DIR names a different repository than --model:
  '/mnt/OS-oKqEXySb/models/Qwen3-4B' != 'Qwen/Qwen3-0.6B'
```

TASK.md is the environment source of truth and names the 0.6B revision, so
`ANE_MODEL_DIR` was **unset** for every command; the snapshot resolves from the HF
cache at the pinned revision `c1899de289a04d12100db370d81485cdf75e47ca`. No
install, upgrade, or `site-packages` mutation. `python -m omoe.smoke` → **PASS**
before and after (no source edits were made). MLX 0.31.2 / mlx-lm 0.31.3.

A second, benign contract/prose divergence: `.task-contract.json` policy says to
leave `RESULT.md` untracked (`/RESULT.md` is gitignored at the worktree root by
design), while TASK.md §"Commit" says to commit it. The contract is the
dispatch-time authority, so this file stays at the worktree root untracked and
only the evidence is committed.

## 2. Evidence — the re-census (Step 1)

`flock`-locked, tip default `cached-norm-rope-gate-up-compiled`, prompt 512 /
steps 128 / max-context 2048 / repeats 5 →
`evidence/recensus-current-default.json`.

Measured this run: **13.609583 ms/token**, dependent-chain dispatch
**2.8553 µs/kernel** (R² 0.9986), byte term at achieved bandwidth 5.698 ms
(41.9% of the step), fixed submit+sync 0.3136 ms.

### 2a. The probe's counted graph is a KV-cache **growth** step — a 112-kernel over-count

`mlx_lm.models.cache.KVCache.step = 256`, and a 512-token prefill leaves
`offset == keys.shape[2] == 512`, so the *first* decode step after prefill
reallocates (`mx.zeros` + `concatenate`, twice per layer). That is precisely the
step the probe histograms. Measured over four consecutive steps
(`evidence/growth-vs-steady-census.json`):

| decode step | functional primitives | `Full` | `Concatenate` | KV alloc |
|---|---|---|---|---|
| 1 (growth) | **1071** | 56 | 112 | 512 → 768 |
| 2 | **959** | 0 | 56 | 768 |
| 3 | **959** | 0 | 56 | 768 |
| 4 | **959** | 0 | 56 | 768 |

The growth step over-counts by **112 kernels** (`Full` 56 + `Concatenate` 56),
which amortize to **0.44 kernels/token** over the 256-step allocation. So the
honest steady-state per-token count is **959**, not 1071. This does **not**
disturb the landed win: both the pre-fusion 1748 and the post-fusion 1071 were
measured on the same growth basis, so the −677 delta and the −13.393% product
result stand unchanged. It only shrinks the forward-looking bucket.

### 2b. Steady-state census by op type, and the delta vs the pre-fusion table

| op | pre-fusion | now (growth basis) | now (steady) | bucket |
|---|---|---|---|---|
| Multiply | 451 | 0 | 0 | absorbed |
| AsType | 226 | 113 | **113** | elementwise |
| Add | 225 | 56 | **56** | elementwise (residual) |
| Square | 113 | 113 | **113** | elementwise |
| Sum | 113 | 113 | **113** | elementwise |
| Rsqrt | 113 | 0 | 0 | absorbed |
| Negative | 56 | 56 | **56** | elementwise (rope) |
| Full | 56 | 56 | 0 | KV growth only |
| `Compiled…Rsqrt…AsType` (norm) | — | 113 | 113 | compiled |
| `Compiled…Multiply…Add` (rope) | — | 56 | 56 | compiled |
| `CompiledSigmoid…Multiply` (swiglu) | 28 | 28 | 28 | compiled upstream |
| Matmul | 169 | 169 | 169 | weight |
| SDPA / SliceUpdate / Concatenate | 28/56/112 | 28/56/112 | 28/56/56 | attention+cache |
| **functional total** | **1748** | **1071** | **959** | |
| **elementwise bucket** | **1353** | **507** | **451** | |

**Correction to headroom citation (c).** The citation projected the uncovered
bucket as `1353 − 677 = 676` kernels ≈ 2.0 ms ≈ 15%. That subtracts the *net*
primitive delta from the *elementwise* count. The landed fusion actually removed
**846** elementwise ops while adding **169** compiled nodes (846 − 169 = the
−677 net, which reconciles exactly). The measured uncovered elementwise bucket is
**507** on the growth basis and **451** in steady state — never 676.

## 3. Hypothesis and the falsifiable claim

**Claim tested:** the remaining ~451–507 elementwise kernels/token are reachable
by *extending* the same order-preserving `mx.compile` seam, and are worth ≥5% of
the current step.

**Result: falsified on the second half, and on the mechanism.** Measured with the
probe's own instrument (`mx.export_to_dot`, view primitives free) over the exact
bodies a candidate would ship — `evidence/fusability-screen.{py,json}` and
`evidence/fusability-screen-bodies.{py,json}`.

### 3a. Three structural fusion barriers, each measured

- **Reduction barrier.** `Sum` is never fused with its producers.
  `mx.compile(lambda x: mean(square(astype(x))))` →
  `{CompiledAsTypeSquare, Sum, CompiledBroadcastMultiply}`: the elementwise chain
  *does* fuse, but `Sum` stays its own kernel and the `×1/N` becomes a third.
- **CSE barrier.** In the landed body `x_fp32` feeds both `square` and the
  epilogue, so `AsType` must be materialized. Duplicating the cast to make each
  use single-consumer does **not** undo this — `mx.compile` common-subexpression-
  eliminates it straight back to one node (identical histogram, below).
- **Concatenate barrier.** MLX never fuses `Concatenate`; the rope `rotate_half`
  concat survives in every variant tried.

Together these **pin 339 of the 451** remaining elementwise kernels
(`AsType` 113 + `Square` 113 + `Sum` 113). `mx.compile` cannot remove them at any
region width.

### 3b. Every extension lever, measured per call

| lever | landed | extended | saving/call | model level |
|---|---|---|---|---|
| **E1** cast-recompute so `AsType+Square` fuse | 4 | 4 | **0** (CSE'd back) | **0** |
| **E2** residual `Add` folded into the norm prologue → `CompiledAddAsType` | 5 | 4 | **−1**/pair | 28–56 |
| **E3** rope sign fold: `(-a)·s ≡ a·(-s)`, precomputed into the memoized `sin` table | 3 | 2 | **−1**/call | 56 |
| **E4** widen the region: norm+rope in one compiled body | 4+3 = 7 | 7 | **0** | **0** |

E2 reaches 56 only by threading `(h, r)` through the public
`TransformerBlock`/`Qwen3Model` call interface; without that surgery it is 28
(one of the two residual adds per block is consumed by the *next* block's
`input_layernorm`).

**Bit-identity verified for all three** against the runner's own accepted seams,
using the same `mx.view(..., uint16)` comparison as
`_assert_order_preserving`: E1 at 4 shapes (1024/128 wide × decode/prefill), E2
on both outputs, E3 at 2 shapes — **all True**. So the levers are legitimate;
they are simply worth almost nothing. Nothing here reverts to
`mx.fast.rms_norm`/`mx.fast.rope`, and no cast was reordered.

## 4. Sizing the fusable bucket against the 5% floor

**FUSABLE BUCKET = 84–112 kernels/token** (E2 28–56 + E3 56; E1 and E4 are zero).

At the TASK-prescribed **2.963 µs/kernel**:

| basis | ms | % of step |
|---|---|---|
| TASK's current step 13.147868 ms | 0.2489–0.3319 | **1.89% – 2.52%** |
| this run's measured step 13.609583 ms | 0.2489–0.3319 | **1.83% – 2.44%** |

At this run's freshly measured 2.8553 µs/kernel it is 0.2399–0.3198 ms =
1.76–2.43%. **Every basis is sub-bar by a factor of ~2–2.7×**, so the boundary is
not calibration-sensitive.

For scale, the absolute ceiling if *all* 451 elementwise kernels vanished is
451 × 2.963 µs = 1.336 ms = **10.2%** of the step — but reaching it requires a
custom Metal kernel, not `mx.compile`, which is outside this task's authorized
surface. Steady-state total dispatch serialization is 959 × 2.8553 µs = 2.739 ms
= 20.1% of the step.

**Floor check.** The BF16 bytes floor is 6.619 ms = 50.3% of the 13.148 ms step
(the probe independently measures the byte term at achieved bandwidth as
5.698 ms = 41.9%). Nothing here approaches, let alone beats, that floor —
consistent with floor G7: each further launch-count cut is a smaller share of a
smaller step.

## 5. Judgement, and what would reopen this

**STOP, `DISPATCH_BUCKET_EXHAUSTED`,** against the measured anchor. The mechanism
had one bite (−13.393%, banked) and does not have a second: what it left behind
is not missed opportunity but the irreducible residue of MLX's own fusion
barriers. Building the candidate anyway would have spent a gate, a control, and a
product A/B to chase a ≤2.52% ceiling against a strict ≥5.0% bar with G7
sub-linearity guaranteed on top.

Variants kept with a `VERDICT` docstring: **none applicable** — no variant was
built, by the win bar's own instruction. The measured refutation of each lever is
carried instead by the two committed reproducer scripts under `evidence/`.

Evidence that would reopen it:

1. **An MLX release that fuses elementwise producers into reductions** (or exposes
   a fused reduction epilogue). That unpins the 339 kernels — 1.005 ms ≈ 7.6% of
   the step — and puts this lever back above bar with no new numerics risk.
2. **A custom oracle-ordered `mx.fast.metal_kernel` RMSNorm** that holds
   sequential B4 at 63/64. Same 339-kernel target ≈ 7.6%, but it is a *different
   mechanism* (hand-written kernel, not `mx.compile`) and needs its own task and
   parity proof — `recipes/cross-backend-norm-rope-cast-parity` is the standing
   warning that fused norm/rope substitutions are where this target breaks.
3. **A workload with more residual adds per byte moved** (deeper/narrower model,
   or batched decode where the elementwise kernels stop being pure dispatch).

Hand-off: the campaign's Phase-2 **bytes** lever is where the headroom now is —
this same probe run sizes weight-only quantization at
`best_quantization_ceiling_fraction_of_decode = 0.3164` (31.6%, all roles),
against the 41.9% measured byte share. That is an order of magnitude above the
2.5% left in dispatch.

## 6. Budget and artifacts

Well inside the ≤4h budget (~35 min wall). Spent: **1** probe re-census (the
authorized one), plus 3 non-product kernel-count/bit-identity screens that touch
no product timer and no gate. **Not** spent: the positive gate, the negative
control, the product A/B — no candidate existed to measure. No sidecar, no
admission wait, no host monitor, no `quiescent_metal_measure.py`. Every
GPU-touching command ran under `flock /tmp/ane-m1pro-metal.lock`. Host provenance
(uptime, `vm_stat`) recorded as provenance only in
`evidence/host-provenance-recensus.txt`.

Committed evidence:

- `evidence/recensus-current-default.json` + `.log` — the Step-1 re-census
- `evidence/growth-vs-steady-census.{json,py}` — the growth-step over-count
- `evidence/fusability-screen.{json,py}` — barrier discovery (tests A–E)
- `evidence/fusability-screen-bodies.{json,py}` — the shippable bodies E1–E3, with bit-identity
- `evidence/host-provenance-recensus.txt`

Source paths changed: **none** (`omoe/mlx_candidate_compile_seams_extended.py`
was never created; `omoe/mlx_runner.py` untouched). `DEFAULT_MLX_VARIANT`
unchanged. Oracle, gate, harness, and fixtures untouched.

TASK-DONE mlx-compile-seams-extend

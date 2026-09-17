---
slug: oasis-rope-writethrough-kv-scatter
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 26.662
metric_after: 26.313
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: bitexact-triton-needs-scalar-lowering-sm100=HELD;autoregressive-rollout-compounds-fusion-drift=NOT_APPLICABLE;zeros-like-preserve-format-keeps-stride-permutation=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: oasis-rope-writethrough-kv-scatter
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: "The campaign's last unmeasured estimate is now a measured number and it is smaller than the estimate: deleting the incr k scatter outright is worth 0.4188 ms/frame (1.572%, 5/5 same sign), not 0.585. The 0.585 was never a measurement of k -- it is exactly (0.8410+0.3285)/2, a 50/50 split of a K+V total the census measured jointly, and of that split only the 0.4205 incr half was ever in this task's scope. The write-through captures 0.3491 ms/frame of the 0.4188 (83%) at rel-L2 exactly 0.000e+00, deleting exactly 144 launches/frame (5664 -> 5520, profiler-confirmed); the missing 0.06 is spent, not lost -- the strided store costs rope_kernel +0.022 ms/frame against the 0.463 ms/frame of copy kernel it deletes. At 1.309% against a 5% bar (1.333 ms/frame at my tip) the direction is exhausted, not extended, and the frontier closes here."
direction_evidence: RESULT.md,runs/oasis-rope-writethrough-kv-scatter/candidate-ab.json,runs/oasis-rope-writethrough-kv-scatter/ceiling-direct.json,runs/oasis-rope-writethrough-kv-scatter/aa-control-base.json,runs/oasis-rope-writethrough-kv-scatter/exactness.json,runs/oasis-rope-writethrough-kv-scatter/profile.json,runs/oasis-rope-writethrough-kv-scatter/gate.log,runs/oasis-rope-writethrough-kv-scatter/gate-negctl.log,runs/oasis-rope-writethrough-kv-scatter/gate-ablate.log
direction_reopen_trigger:
summary: "The never-measured ceiling is 0.4188 ms/frame (1.572%), not 0.585; the write-through takes 0.3491 of it (26.662 -> 26.313, 1.309%, 5/5 same sign) at rel-L2 0.000e+00 with 144 launches/frame deleted, and ships default-ON below the 5% bar."
---

# Let the rope kernel write where the copy was going to put it

**Verdict: ENABLE.** Default ON, kill switch `OMOE_OASIS_KWT=0`.
Not a WIN, and not claimed as one: 1.309% against a 5% bar.

## 0. The deliverable this task actually owed: the ceiling

The TASK was explicit that the ceiling came before the candidate, and that
0.585 ms/frame was an estimate nobody had measured. **It is measured now, and
it is smaller.**

The probe deletes `cached_k[:, :, -1:].copy_(k)` and puts *nothing* in its
place (`OMOE_OASIS_KWT_ABLATE=1`). That prices the copy directly rather than
inferring it from a roofline. Round-blocked against the incumbent in one
process, 5 rounds:

| arm | median | min | max | span |
|---|---|---|---|---|
| `graph` — incumbent | 26.637 | 26.630 | 26.671 | 0.042 |
| ceiling — copy deleted, nothing added | 26.235 | 26.185 | 26.286 | 0.101 |

**Ceiling = 0.4188 ms/frame (1.572%)**, median of per-round paired deltas,
5/5 rounds same sign, per-round range −0.4454 … −0.3438.

### Why 0.585 was never a number about `k`

It is exactly `(0.8410 + 0.3285) / 2 = 0.58475` — a 50/50 split of a K+V total
the census measured **jointly**. K and V are not symmetric: K arrives dense
from this very rope kernel, V arrives as a strided `chunk` view with a row
pitch of 3072. Splitting a joint total in half is not a measurement of either
half. Of that split, only the incr portion (0.4205) was ever in this task's
scope, `fill` being optional — and 0.4205 estimated vs **0.4188 measured** is
close. So the estimate was not so much wrong as it was about the wrong thing,
and the honest correction is that the *in-scope* ceiling was 0.42, not 0.585.

### The ablation is measuring real work, not dead work

Load-bearing check, because a "ceiling" from deleting dead work would be
meaningless. With the probe armed the model breaks, hard:

```
OMOE_OASIS_KWT=0 OMOE_OASIS_KWT_ABLATE=1 python -m omoe.gate_oasis 40 --variant=graph_velide
  [1] FAIL rel-L2 4.319e-01 (bar 8.000e-03), cosine 0.905020
  [3] FAIL 6,016,863/27,648,000 decoded bytes differ (21.7624%)
```

(Note the `--variant=` **equals** form. `gate_oasis` parses only that; the
space form its own usage line shows is silently ignored and leaves the variant
at `graph`, which reads as a spurious PASS. That cost one run to notice.)

## 1. Evidence — where the time was

`python -m omoe.bench_oasis --profile --profile-at saturated`, both arms, one
process. This is also the **activation proof** (§3).

| | incumbent | write-through | Δ |
|---|---|---|---|
| launches / frame | 5664 | 5520 | **−144** |
| copy kernel (`elementwise_kernel<128,4,…nocast>`) ms/frame | 2.163 | 1.700 | **−0.463** |
| `rope_kernel` ms/frame | 2.013 | 2.035 | **+0.022** |
| `copy_cast` bucket ms/frame | 2.55 | 2.08 | −0.47 |
| `copy_cast` launches / fwd | 66 | 51 | −15 |
| GPU busy ms/frame | 27.37 | 26.95 | −0.42 |
| wall ms/frame | 37.12 | 36.57 | −0.55 |

−144 launches/frame is exactly 16 blocks × 9 incremental DDIM steps. The
account closes: −0.463 deleted, +0.022 paid back, net −0.441 device, against a
measured −0.42 GPU-busy and −0.349 e2e.

## 2. Hypothesis

> The rope kernel already reads through an arbitrary per-row offset table
> (`src = tl.load(ROW + r)`); only its *store* is hardcoded flat
> (`base = r * HD`). Giving the store the same treatment lets it write the
> non-contiguous `cached_k[:, :, -1:]` directly, which makes the scatter
> redundant. Because only the destination address changes — same loads, same
> `y1`/`y2`, same `.to(tl.float16)` rounding, same order — the result is
> bit-identical by construction.

Falsifiable on three counts: bit-identity, the launch count, and whether the
strided store gives back more than the copy costs. All three measured below.

## 3. Exactness — and proof the path is ACTIVE

The TASK warned that `_FusedOp.verify` falls back **silently**, so a broken
write-through reads as "no speedup" rather than as a gate failure, and that
this has bitten the campaign twice. Verdicts dumped, not assumed
(`exactness.json`, 34-frame rollout, both arms, one process):

| check | result |
|---|---|
| final latents `torch.equal` | **True**, max abs delta 0.000e+00 |
| all 16 `cached_k` buffers | **16/16 `torch.equal` True** |
| all 16 `cached_v` buffers (untouched control) | 16/16 True |
| cache stride / `is_contiguous()` | **identical** — `[32768, 2048, 64, 1]`, True |
| per-shape verdicts | 129 total, **129 True, 0 False** |
| PTX scan | `.f32x2` 0, `fma.rn.f32` 0, `mul.rn.f32` 4, `add.rn.f32` 1, `sub.rn.f32` 1 — **token-for-token identical to the incumbent kernel** |

The layout row is checked at the **fill** shape deliberately: at the `incr`
shape `T=1` the stride permutation is degenerate and a probe that only looked
there would miss a re-layout — the exact trap
`zeros-like-preserve-format-keeps-stride-permutation` records. The cache was
**not** re-laid-out; that decision stands untouched.

Independent of the verdict dump, **−144 launches/frame** is the activation
proof that cannot be faked by a silent fallback: a demoted write-through leaves
the count at 5664.

## 4. The paired A/B

Round-blocked, one process, one model load, one baseline. `OMOE_OASIS_KWT=0`
makes `graph` the incumbent and `graph_velide` the candidate.

| arm | median | min | max | span |
|---|---|---|---|---|
| `graph` — incumbent | 26.662 | 26.650 | 26.726 | 0.076 |
| `graph_velide` — write-through | 26.313 | 26.265 | 26.364 | 0.099 |

Per-round paired deltas: −0.384, −0.414, −0.293, −0.349, −0.338 ms/frame.

- **median paired delta −0.3491 ms/frame (−1.309%)**
- **sign agreement 5/5 rounds faster**
- noise budget 2% = 0.533 ms/frame; observed arm spans 0.076 / 0.099. (The
  contract's "or 5 ms" clause is non-binding at this metric scale — 5 ms is
  18.8% of the tip.)
- WIN bar 5% = **1.333 ms/frame** at my tip. Measured 0.349. **Not a WIN.**

Contract benchmark on the shipped default path afterwards: **26.26 ms/frame**
(median of 5, min 26.17 / max 26.31, NOISE OK) — `tip-after.json`.

### Capture ratio

0.3491 of 0.4188 = **83%** of the measured ceiling. The residual 0.070 is the
strided store: the lever trades one fully-coalesced flat store *plus* a copy
kernel for one strided store, and the profiler prices that at +0.022 ms/frame
on `rope_kernel`.

### The A/A control, reported because it cuts against my number

The A/B borrows the `graph_velide` arm, so the arm was controlled for on the
**pristine base commit**, where `graph` and `graph_velide` are identical by
construction. They did not measure identical:

- `graph` 26.714, `graph_velide` 26.766 → **+0.0584 ms/frame (+0.218%)**,
  **0/5 rounds faster** (consistently *slower*), range +0.0072 … +0.1124.

That is an order/arm bias and it runs **against** this candidate, which
occupies the same slot. So −0.349 is the conservative reading; bias-corrected
the effect is ≈ −0.408, which is essentially the whole ceiling (ceiling
corrected the same way is ≈ −0.477, capture 85%). I quote the uncorrected
number as the headline.

**That control is also what caught a confound.** The ceiling probe originally
rode the `graph_velide_only` arm and produced a "ceiling" **0.37 ms/frame
SLOWER** than the incumbent while supposedly deleting work. Cause:
`oasis_glue.rescfg_active` returns False for that arm, so it *also* disables
the residual launch config (~0.75 ms/frame). A borrowed arm is a hypothesis
about neutrality, not a free variable. Cost: one bench run. The probe is now
confined to the one arm whose neutrality is measured.

## 5. Scope — `incr` shipped, `fill` refused, and why

TASK §2 asked for a proof before touching `fill`. The proof runs the other way,
so `fill` is **not** shipped:

- On **`incr`**, post-rotary `k` feeds **nothing** except
  `cached_k[:, :, -1:].copy_(k)` — `q` goes to SDPA, `k` does not. Redirecting
  the store makes the copy strictly redundant. This is the clean case.
- On **`fill`**, post-rotary `k` is *not* dead after the scatter: it feeds
  `F.scaled_dot_product_attention(query=q, key=k, value=v, …)` over **all T
  rows**. So a fill write-through cannot merely redirect the store — either the
  kernel dual-stores (no byte saved, no launch saved), or SDPA is re-pointed at
  `cached_k`, which changes what SDPA reads and needs its own exactness
  argument. The TASK framed `fill` as the "row T−1 written early" question; the
  SDPA consumer is the harder half and it is why I stopped at `incr`.

`v` is out of scope structurally, not for schedule: `v` is never rotated, so no
kernel produces it that could write through.

## 6. Acceptance

| check | result |
|---|---|
| `python -m omoe.smoke` | **PASS** |
| `python -m omoe.gate_oasis` | **GATE PASS**, rel-L2 **0.000e+00**, cosine 1.000000, worst single-frame 0.000e+00, **0/138,240,000 decoded bytes differ**, 169 saturated frames of 200 |
| `python -m omoe.gate_oasis --negative-control` | **CONTROL PASS** — convicts at rel-L2 7.354e-01 |
| `python -m orchestrate.guard … --warnings-as-errors` | **PASS** — judges and oracle untouched |
| 200-frame gate length | yes, gate ran at benchmark length |
| tip regression | none — the default path moved 26.66 → 26.31 |

## 7. Recipes

- **`bitexact-triton-needs-scalar-lowering-sm100` — HELD.** The kernel stayed at
  the RPB=4/warps=4 scalar lowering and `enable_fp_fusion=False`; the
  write-through is a *new shape key* so it earned its own `torch.equal` + PTX
  verdict rather than inheriting the flat store's. PTX came back token-for-token
  identical to the incumbent (`.f32x2` 0, `fma` 0). The recipe's demand — test
  the expression tree per kernel per shape, and time under replay not eagerly —
  was followed and passed.
- **`autoregressive-rollout-compounds-fusion-drift` — NOT_APPLICABLE.** It binds
  when a candidate changes per-op rounding. This one does not, and that is
  measured rather than argued: identical PTX float-op counts and
  `torch.equal` outputs mean there is no rounding delta to compound. Its
  residual demand (gate at 200 frames, bound the *worst single frame*) was still
  honoured — worst single-frame rel-L2 0.000e+00.
- **`zeros-like-preserve-format-keeps-stride-permutation` — HELD.** The cache was
  not re-laid-out to suit the kernel; stride and `is_contiguous()` measured
  identical at the **fill** (widest) shape, where the permutation is not
  degenerate. This recipe is why the destination got an offset table instead of
  a pointer swap.
- **`single-launch-bytes-set-the-bandwidth-roofline` — HELD**, with a caveat worth
  recording. Its in-graph fixed-term arithmetic (144 × ~1.95 µs ≈ 0.28 ms/frame)
  is a correct **lower** bound but under-called the measured 0.463 ms/frame of
  deleted copy kernel by ~40%, because the lever deletes bytes as well as
  launches (the intermediate's read+write round trip), which the recipe's own
  framing anticipates. Its warning that a strided store would give some back was
  borne out exactly: +0.022 ms/frame.
- **`ceiling-estimates-expire-when-the-tip-moves` — HELD**, and this is the task
  where it paid. The 0.585 estimate was struck at a 28.1902 tip; my tip is
  26.66, the 5% bar moved to 1.333 ms/frame, and the estimate itself turned out
  to be a half-split of a joint measurement rather than a datum. Measuring first,
  as the TASK ordered, is what surfaced all three.

## 8. Variants kept

Both carry `VERDICT` docstrings in source:

- `_KWT_VERDICT` (`omoe/oasis_context.py`) — the shipped lever, ENABLE,
  default ON, `OMOE_OASIS_KWT=0` restores the copy.
- `KWT_ABLATE_ENV` (`omoe/oasis_context.py`) — the ceiling probe, default OFF,
  **not** a correctness-preserving path, and documented as such with the gate
  failure that proves it.

## 9. Facts that do not flatter the result

- The candidate takes 83% of its own ceiling, not all of it; the strided store
  is a real cost and it is priced, not hidden.
- The A/A control shows the borrowed arm is biased **against** the candidate by
  0.058 ms/frame. I report the uncorrected (smaller) number as the headline.
- My first ceiling probe was confounded by a non-neutral arm and produced a
  physically impossible result (deleting work made it slower). It was caught by
  disbelieving the sign, not by a checklist.
- The very first tip-baseline run of the session came back **NOISE FAIL**
  (median 53.90, span 29.97) under host loadavg ~40 from co-tenants on this
  shared box. Every number above therefore comes from round-blocked in-process
  pairing, where a disturbance lands on both arms; no absolute number is
  compared across processes. Arm spans in the accepted runs are 0.04–0.10 ms.
- The co-tenant occupied GPU 3; the dispatch-leased GPU 0 was used throughout
  and never overridden.

TASK-DONE oasis-rope-writethrough-kv-scatter

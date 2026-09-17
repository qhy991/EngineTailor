---
slug: mlx-w8-elementwise
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 0.982210
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
stop_reason: SUBBAR
summary: step-1 census cleared the 5% gate at 5.73% (225 of 959 kernels) by defeating the CSE barrier a sibling task had measured as impassable; the candidate was built, removed exactly the modelled 225 kernels bit-identically with the gate anchor unmoved and 6.41 MB less peak memory, but two paired A/B runs measured 0.940548 and 0.982210 — run 2 misses 0.950, and the drift-robust per-block median puts the real effect at ~3.7%.
---

# RESULT — `mlx-w8-elementwise` (cell 11, backlog M4X)

**Verdict: STOP — `SUBBAR`.** Step 1 did *not* end the task: the fusable bucket
measured **5.73%**, above the 5.0% gate, so the candidate was built as the win
bar provides for. It works — **959 → 734** non-view primitives per steady-state
decode step, exactly the 225 modelled, bit-identical arithmetic, gate anchor
unmoved, and 6.41 MB *less* peak memory. But the win bar's second condition
requires **both** paired A/B runs to clear `B/A ≤ 0.950` independently, and run 2
measured **0.982210**. Per the TASK's own ladder — *"STOP SUBBAR if either run
misses 0.950"* — that ends it.

The candidate is kept, registered, and **OFF the default path**.
`DEFAULT_MLX_VARIANT` is unchanged.

## 0. Environment ambiguities, resolved and recorded

1. **`ANE_MODEL_DIR`.** The dispatch prompt exports
   `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`, but this task's model is
   `Qwen/Qwen3-0.6B`; `resolve_snapshot` rejects the mismatch outright. TASK.md
   is the environment source of truth and names the 0.6B revision, so
   `ANE_MODEL_DIR` was **unset** for every command and the snapshot resolved
   from the HF cache at the pinned revision
   `c1899de289a04d12100db370d81485cdf75e47ca`. No install, upgrade or
   `site-packages` mutation. MLX 0.31.2 / mlx-lm 0.31.3, Python 3.11.2.

2. **Base check — the runner swap fired.** The base had
   `DEFAULT_MLX_VARIANT = "w8-scoped"`, which **is** a key of
   `EXTERNAL_MLX_CANDIDATE_MODULES`, so arm A could not have been constructed
   and the A/B would have died on the harness's arm-A invariant. As TASK.md
   directs, `omoe/mlx_runner.py` was taken from `task/mlx-w8-lmhead-land`
   (`DEFAULT_MLX_VARIANT = "cached-norm-rope-gate-up-compiled-w8-scoped"`, the
   *native* packaging of the same content). **Saying so, as instructed.** Both
   A/B runs confirm arm A resolved to that native variant. The imported runner
   also registers `w8-lmhead`, whose module is not on this branch; that is inert
   (`attention-kv` is already dangling the same way in the base) and smoke
   passes.

3. **"median block B/A" is ambiguous, and here it straddles the bar.** The
   harness emits exactly one headline,
   `result.comparison.candidate_over_accepted_ratio` — the contract's
   `primary_metric` — computed as `median(B over all 10 samples) / median(A over
   all 10)`. It also emits five per-block ratios but never their median.
   `task/mlx-w8-lmhead-land` reported the headline field (0.891348 / 0.903283),
   so that is the convention followed for the front-matter metric. **Both
   readings are reported below**, because on this candidate they fall on
   opposite sides of 0.950 — and the disagreement is itself the finding (§5).

## 1. Evidence — the Step-1 census (the gate that could have ended the task)

Instrument: `mx.export_to_dot` over one *un-evaluated* decode-step graph,
`VIEW_PRIMITIVES` free — identical to `scripts/mlx_decode_roofline_probe.py`.
All commands under `flock /tmp/ane-m1pro-metal.lock`.

`scripts/mlx_decode_roofline_probe.py` supplied this session's calibrations:
**2.98 µs/dependent dispatch** (R² 0.9978), host build 0.41 µs/op, sustained
bandwidth 148.7 GB/s, and a measured **11.695 ms/token** decode step (median of
5, via the protected `omoe.mlx_runner.benchmark_decode`). It aborted at its
final stage — its BF16/W8/W4 discriminator reads `mlp.gate_proj.weight`, which
the W8-scoped lane deletes at install — *after* every number used here was
printed; that stage is not part of the census. Log:
`evidence/census-current-default.log`.

### 1a. Growth vs steady state — the citation's 507 is a KV-growth step

`KVCache.step = 256` and a 512-token prefill leaves `offset == keys.shape[2]`,
so the *first* decode step reallocates. That is the step the probe histograms:

| decode step | functional | elementwise | `Full` | `Concatenate` |
|---|---|---|---|---|
| 1 (growth) | **1071** | **507** | 56 | 112 |
| 2 | **959** | **451** | 0 | 56 |
| 3 | 959 | 451 | 0 | 56 |
| 4 | 959 | 451 | 0 | 56 |

The growth step over-counts by 112 kernels, amortizing to 0.44/token over the
256-step allocation. The citation's headline **507 is reproduced exactly**, but
the honest per-token bucket is **451**. (`evidence/w8-elementwise-census.json`.)

### 1b. Classification of all 451, as the TASK asks

| primitive | n | issued by | class |
|---|---|---|---|
| `Sum` | 113 | the RMSNorm reduction | **PINNED** (reduction barrier) |
| `AsType` | 113 | RMSNorm FP32 prologue cast | **FUSABLE** (F1) |
| `Square` | 113 | RMSNorm FP32 reduction | **FUSABLE** (F1, merges with `AsType`) |
| `Negative` | 56 | RoPE `rotate_half` | **FUSABLE** (F3) |
| `Add` | 56 | the two residual adds per block | **FUSABLE** (F2) |

**`quantized_matmul` contributes ZERO graph-level elementwise primitives.** The
steady-state histogram carries 168 `QuantizedMatmul` nodes and no dequant
arithmetic beside them: the dequant is internal to the Metal kernel. So none of
the 451 is quantization work, none is reachable by changing the quantization,
and the "internal to `quantized_matmul`" bucket the TASK asked me to size is
**empty by measurement**. This lane is purely a dispatch-count question.

### 1c. The lever a sibling task measured as zero — and why it was not

`runs/mlx-compile-seams-extend/` stopped at 1.83–2.52% partly because its lever
**E1** ("cast-recompute so `AsType+Square` fuse") measured **0**: `x_fp32` feeds
both the reduction and the epilogue, so it must be materialized, and duplicating
the cast is common-subexpression-eliminated straight back to one node.

That is true **within one compiled region**, and this task reproduces it
(screen `A1`: 4 kernels, unchanged, bit-identical). It is **not** true across
regions. Each `mx.compile` is its own trace, so a cast recomputed inside a
*second* trace is not a shared graph node and there is nothing for CSE to merge
(`evidence/fusability-screen.json`):

| screen | kernels | histogram |
|---|---|---|
| `A0` shipped, one region | 4 | `AsType`, `Square`, `Sum`, `Compiled…` |
| `A1` cast duplicated, same region | 4 | unchanged — CSE'd back |
| **`A2` split regions, cast recomputed** | **3** | `CompiledAsTypeSquare`, `Sum`, `CompiledAsType…` |
| `A3` prologue alone | 2 | `CompiledAsTypeSquare`, `Sum` — the reduction never absorbs its producer |
| `A4` + residual add folded in | 3 | `CompiledAddAsTypeSquare`, `Sum`, `CompiledAsType…` |
| `B0` shipped rope | 3 | `Negative`, `Concatenate`, `Compiled…` |
| **`B1` sign folded into the sin table** | **2** | `Concatenate`, `Compiled…` |
| `B2` halves computed separately | 3 | no better than `B1` |

Every one is **bit-identical** to the runner's own accepted seam (`mx.view(…,
uint16)`, the same comparison `_assert_order_preserving` uses). `A3` isolates the
**reduction barrier**: `mx.compile` never fuses elementwise producers into a
reduction at any region width, which is what pins the 113 `Sum` kernels.

### 1d. Sizing — the gate verdict

| bucket | kernels | ms @2.98 µs | % of 11.695 ms |
|---|---|---|---|
| F1 split-region RMSNorm | 113 | 0.3367 | 2.88% |
| F2 residual add fold | 56 | 0.1669 | 1.43% |
| F3 RoPE sign fold | 56 | 0.1669 | 1.43% |
| **FUSABLE TOTAL** | **225** | **0.6705** | **5.73%** |
| PINNED (`Sum`) | 113 | 0.3367 | 2.88% |
| INTERNAL to `quantized_matmul` | **0** | — | — |

**5.73% ≥ 5.0% → the gate said build.** Against the TASK's stated anchor step
(11.934547 ms/token) it is 5.62%; without the cross-block half of F2 it is
5.02%/4.92%, which is why F2 was implemented in full. The decision was also
checked against the one landed calibration point on this exact lane: the
compile-seams win removed 677 kernels = 12.9% modelled and realized −13.4%, so
the model had not previously been optimistic here.

## 2. Hypothesis (falsifiable)

> Removing 225 of the decode step's 959 dispatches by three order-preserving
> `mx.compile` regroupings — which the census sizes at 5.73% — moves the paired
> product A/B to `B/A ≤ 0.950` in both runs with the gate anchor unmoved.

**Falsified on the second half.** The kernel removal landed exactly as modelled
and the gate anchor did not move; the *latency* did not clear the bar.

## 3. What was built

`omoe/mlx_candidate_w8_elementwise.py` (new) + one additive line in
`EXTERNAL_MLX_CANDIDATE_MODULES`. **Exactly the two authorized source paths**;
the runner diff against `task/mlx-w8-lmhead-land` is that single line. No
protected file touched, no oracle edit, `DEFAULT_MLX_VARIANT` unchanged.

It is self-contained by *calling* `omoe.mlx_candidate_w8_scoped.install` rather
than restating it, so arm B is arm A plus exactly these three fusions and the
quantization cannot drift:

- **F1 — split-region RMSNorm** (−113). The seam becomes two compiled regions;
  the epilogue recomputes `x.astype(float32)` in its own trace and reads BF16
  instead of FP32.
- **F2 — residual add folded into the norm prologue** (−56). All 56 residual
  adds are consumed by an RMSNorm, so each is handed to that norm's prologue
  region, which returns the residual sum as a second output — one kernel, two
  outputs. Reaching all 56 rather than 28 requires the residual to stay unadded
  across the block boundary, so `TransformerBlock.__call__` and
  `Qwen3Model.__call__` are re-issued verbatim apart from threading the pending
  `(h, delta)` pair.
- **F3 — RoPE sign folded into the memoized sine table** (−56). `a·(−s)` is
  bit-identical to `−(a·s)` (IEEE-754 takes the product sign as the XOR of the
  operand signs), and the fold is applied once per table build, host-side.

Nothing substitutes `mx.fast.rms_norm` / `mx.fast.rope`, no cast is reordered,
no addition re-associated, and the quantization, the M threshold and the
compiled seam are untouched. `_assert_bit_identical` proves all three against
`_cached_weight_rmsnorm` / `_cached_table_rope` at both norm widths (1024, 128)
and at both the decode and prefill sequence lengths, at install, on every run
reported here.

**Confirmed on the real graph** (`evidence/w8-elementwise-census-candidate.json`):

| | default | candidate | Δ |
|---|---|---|---|
| steady-state functional | 959 | **734** | **−225** |
| elementwise bucket | 451 | **113** | −338 |
| `AsType` / `Square` / `Negative` / `Add` | 113/113/56/56 | 0/0/0/0 | gone |
| `Sum` (pinned) | 113 | 113 | unchanged |
| `CompiledAsTypeSquare` / `CompiledAddAsTypeSquare` | 0/0 | 57/56 | new |

57 + 56 = 113 norms; the 57 unfolded ones are the 28 `q_norm`, 28 `k_norm` and
block 0's `input_layernorm`, which have no residual to fold. **The model
predicted −225 and the graph delivered −225.**

## 4. Gate and control — the anchor did not move

`python -m omoe.gate_mlx --candidate-variant w8-elementwise …`

```
stage=teacher_forced            agree=126 total=128 percent=98.438 PASS
stage=batch_sequential          agree=63  total=64  percent=98.438 PASS
stage=split_prefill_equivalence cases=2 full_equals_incremental=2 oracle_matches=2 PASS
stage=paris                     text="The capital of France is **Paris**." PASS
GATE PASS top1=126/128 median_ms_per_token=10.992742
```

Negative control: `agree=0/128` and `agree=0/64` → **CONTROL PASS**, both
teacher-forced stages convicted the deliberately rolled logits.

**Win-bar condition (1) is met exactly**: main 126/128 ≥ 126/128, sequential B4
63/64 ≥ 63/64, split-prefill 2/2, Paris, control 0/128 + 0/64. Bit-identical
arithmetic, bit-identical gate counts — as it must be.

## 5. The paired A/B — and why it fails, honestly

Two independent runs, direct under `flock`, no sidecar, no admission wait, no
host monitor. Arm A = `cached-norm-rope-gate-up-compiled-w8-scoped`.

| run | arm A | arm B | **headline B/A** | median of block B/A | neg. blocks |
|---|---|---|---|---|---|
| 1 | 10.161602 | 9.557475 | **0.940548** ✓ | 0.963600 | 5/5 |
| 2 | 10.504647 | 10.317773 | **0.982210** ✗ | 0.962923 | 4/5 |

Per-block ratios — run 1: 0.983341, 0.993385, 0.947035, 0.963600, 0.932379;
run 2: 0.871575, **1.022225**, 0.935065, 0.977445, 0.962923.

- Medians agree within **4.166pp** < 5pp → **not** `UNSTABLE_PRODUCT_AB`.
- Run 2's headline **0.982210 > 0.950** → **`SUBBAR`**, and run 2 also has only
  4/5 same-sign negative blocks against a 5/5 requirement.

**The two statistics disagree by 4.166pp on the headline and by 0.068pp on the
per-block median — and that asymmetry is the real finding.** The per-block
median is a *paired* statistic: each block times both arms adjacently, so host
drift cancels within the block. The headline pools all ten samples per arm
across an entire run, so the unbalanced **3×ABBA + 2×BAAB** schedule lets drift
leak straight into it — which is precisely the ±2.6% per-run systematic the
noise budget documents from the `mlx-w8-scoped-native` NULL (1.026332 /
0.977405, 4.89pp apart on a true ratio of 1.000).

So, plainly, as the TASK requires: **the headline's 4.166pp swing is the
instrument, not the candidate.** The drift-robust reading reproduces at
**0.9636 / 0.9629 — 0.068pp apart across two independent runs** — and says the
candidate is worth about **3.7%**, real and repeatable but **below the 5.0%
bar**. Run 1's 0.940548 is the same ~3.7% effect plus a favourable drift
excursion; it should not be read as a 5.95% win.

**The dispatch model over-predicted.** 225 kernels × 2.98 µs = 5.73% modelled
against ~3.7% realized ≈ **65%** of model. This is floor G7 sub-linearity, and
it contradicts the single prior calibration point on this lane (compile-seams:
12.9% modelled → 13.4% realized). The difference is scale: 677 kernels removed
from a 1748-kernel step is a regime where dispatch genuinely serializes the
step; 225 from 959 is not — the remaining 734 dispatches plus the byte term
absorb part of the removal.

**Win-bar condition (3), synchronized bench** (reported for completeness, one
run, `evidence/synchronized-bench.json`): median post-first **9.774060
ms/token**, TTFT 252.399416 ms, end-to-end 1496.579042 ms. Against the
like-for-like wall-token anchor 15.317 ms/token that is **−36.19%** (eval-token
14.030 reported separately, −30.34%). **This number is not evidence for the
candidate**: it is a single-arm absolute on a differently-loaded box (load
average fell from 9.74 to 5.03 during this session), and cross-session absolutes
are exactly what the paired A/B exists to replace. It is recorded because the
win bar asks for it.

**Win-bar condition (4), peak memory — disclosure only.** Same-session allocator
readout, fresh subprocess per arm (`evidence/peak-memory.json`):

| arm | peak MLX memory |
|---|---|
| `cached-norm-rope-gate-up-compiled-w8-scoped` | 2607369816 B (2486.58 MB) |
| `w8-elementwise` | 2600644624 B (2480.17 MB) |
| **Δ** | **−6725192 B (−6.41 MB)** |

The candidate is *cheaper*: F3's 28 negated sine tables cost 7.00 MB resident
(28 × 1024 rows × 128 dims × 2 B), and F1 more than repays it by never
materializing the FP32 norm intermediate — which at the 512-token prefill is a
2 MB transient per norm.

## 6. Judgement, and what would reopen it

**STOP, `SUBBAR`.** The hypothesis' mechanism is sound and fully delivered —
225 kernels removed, bit-identically, gate anchor unmoved, memory slightly
better — but the win bar is a *latency* bar and the effect is ~3.7% against 5.0%.
Merging it default-ON would claim a 5% decode win the instrument does not
support, which the noise budget explicitly forbids. It stays registered and OFF,
with the `VERDICT` docstring in the module carrying this outcome.

This also closes the dispatch lever class on the quantized lane with a number,
which was the campaign's real question: after this candidate the step is 734
kernels, of which **113 `Sum` are pinned behind MLX's reduction barrier** and the
rest are matmul, attention/cache and already-compiled work. There is no third
`mx.compile` bite.

Evidence that would reopen it:

1. **A balanced A/B schedule** (an even block count, or 3×ABBA + 3×BAAB). The
   candidate's effect is real and reproduces to 0.068pp on the drift-robust
   statistic; it is the *headline* that cannot resolve it. A balanced schedule
   would measure ~3.7% cleanly — still sub-bar, but it would let a *combination*
   of this lane with another sub-bar lever be judged instead of discarded.
2. **Composition rather than solo dispatch.** At 3.7% this is the largest
   remaining sub-bar lever on the lane. If the campaign ever admits a stacked
   candidate (this plus a second ~2–3% lever), it clears 5% together; on its own
   it never will.
3. **An MLX release that fuses elementwise producers into reductions**, or a
   fused-reduction epilogue. That unpins the 113 `Sum` — 0.337 ms ≈ 2.9% — and
   would push a stacked candidate to ~6.6% with no new numerics risk.
4. **A workload where dispatch serializes a larger share**: a longer output (the
   byte term grows with KV, so dispatch share falls — this cuts the other way),
   or a deeper/narrower model where 959 dispatches sit on a smaller byte floor.

What would **not** reopen it: re-tuning the quantization, the M threshold or the
compiled seam (out of scope), and any fused-norm/rope substitution — see
`recipes/cross-backend-norm-rope-cast-parity`.

## 7. Budget and artifacts

~1h10m wall against a ≤4h budget. Spent: 1 probe census, 1 positive gate, 1
negative control, **2** paired A/B runs, 1 synchronized bench — each at or under
its cap. Plus non-product graph/bit-identity screens and an allocator readout,
none of which touches a product timer. No sidecar, no admission wait, no host
monitor, no `quiescent_metal_measure.py`. Every GPU-touching command ran under
`flock /tmp/ane-m1pro-metal.lock`. `python -m omoe.smoke` → **PASS** before the
first edit and after every edit.

Source paths changed (exactly the two authorized):

- `omoe/mlx_candidate_w8_elementwise.py` — new, with the `VERDICT` docstring
- `omoe/mlx_runner.py` — taken from `task/mlx-w8-lmhead-land` per the base
  check, plus one additive registry line

Committed evidence under `evidence/`:

- `w8-elementwise-census.{py,json}` — the Step-1 census, growth vs steady state
- `w8-elementwise-census-candidate.json` — the candidate's 734-kernel graph
- `fusability-screen.{py,json}` — per-lever kernel counts and bit-identity
- `census-current-default.log` — probe calibrations (2.98 µs, 11.695 ms/token)
- `gate-w8-elementwise.log`, `gate-negative-control.log`
- `product-ab-run1.{json,log}`, `product-ab-run2.{json,log}`
- `synchronized-bench.{json,log}`, `peak-memory.{py,json}`
- `host-provenance-census.txt`

`RESULT.md` is left untracked at the worktree root, as `.gitignore` and the
contract's budget clause both require. Nothing was written under `runs/<slug>/`.

TASK-DONE mlx-w8-elementwise

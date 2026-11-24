---
slug: native-decode-residual-cut-a
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: vs trial 17 (TASK section 0 rule, TTFT within +2%) - e1k/o1024 TTFT +2.04%, e1k/o8192 TTFT +3.47%; all six cells TTFT +1.80..+3.47% including the byte-identical e100k prefill; no cell TPOT worse
metric_name: suite_request_latency_s
metric_before: 601.31
metric_after: 600.97
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: parity-seam-table-memoization=DID_NOT_HOLD;residual-add-norm-fusion=NOT_APPLICABLE;mlx-lazy-node-construction-is-not-submission=HELD
direction_id: native-decode-residual-cut
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On Inkling-2-Mini native decode (M5 Ultra, MLX 0.32.4), four exact residual cuts removed 280 of 3197 kernel-launching primitives per step (-8.8%) with bit-equal logits and identical tokens, but host async_eval fell only 0.28 ms while host graph build rose about 0.2 ms; paired TPOT was -0.93% e1k / -1.08% e100k, and full judge trial 18 was ADMITTED at 600.97 s, only -0.06% vs trial 17 (inside the 1% noise floor), with e1k/o1024 and e1k/o8192 TTFT breaching the pre-registered +2% rule vs trial 17
direction_evidence: RESULT.md,runs/native-decode-residual-cut-a/receipt-full-1.json,runs/native-decode-residual-cut-a/judge-full-1-vs-trial17.json,runs/native-decode-residual-cut-a/paired-ab.json,runs/native-decode-residual-cut-a/evidence-all.json,runs/native-decode-residual-cut-a/evidence-all-v1.json,runs/native-decode-residual-cut-a/census-base.json,runs/native-decode-residual-cut-a/census-final.json,runs/native-decode-residual-cut-a/sumorder.json,runs/native-decode-residual-cut-a/gate/gate-native-judge.txt,runs/native-decode-residual-cut-a/host-precheck.txt
direction_reopen_trigger: a decode cut whose census shows the whole host step (build + async_eval) falling by >= 0.5 ms at e1k, not async_eval alone; or a same-host A/A judge pair on 7a64f9e3 showing a >= 2% TTFT spread, which would recast the trial-18 TTFT breach as host drift (the gain would still be ~0)
summary: Exact residual decode cuts (RUNTIME_RC_CUTS, commit 347720db) - full judge trial 18 ADMITTED at 600.97 s (-14.61% vs oMLX MTP-off, -0.06% vs trial 17), GATE PASS, semantic PASS, 0 garbled; e2e gain unresolved and two e1k cells breach the +2% TTFT rule vs trial 17, so STOP under TASK section 0
---

# native-decode-residual-cut-a — STOP

**Candidate commit:** `347720dbc8238df99b6abcce7c2cf73613ca5bca`. It is one commit on base `7a64f9e3` and touches only
`enginetailor/models/inkling2/vendor/model_impl.py`. Nothing was committed after the full trial.

**Judge:** native judge ledger **trial 18** (full tier, id `native-decode-residual-cut-a-full-1`) is **ADMITTED**:
- suite 600.97 s, −14.61% vs oMLX MTP-off (703.78 s);
- semantic PASS, 0 garbled, max RSS 45.79 GB.

`gate_native_judge` (trusted internal copy, `--runtime-worktree` this worktree, under the Metal lock) prints:

> `GATE PASS: native judge trial 18 ADMITTED 347720db… at full tier: suite 600.97 s (-14.61% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)`

`--negative-control` prints `CONTROL PASS`. Output: `runs/native-decode-residual-cut-a/gate/`.

**Why STOP despite GATE PASS.** TASK §0 makes "no regression vs trial 17" a requirement for ENABLE. It defines a
regression as any cell TTFT above +2% or any cell TPOT worse. Two cells breach the TTFT bound, and the pre-registered
falsifier "the full trial … regresses a cell vs trial 17" is triggered. Independently, the suite moved only −0.06% vs trial
17 (601.31 → 600.97 s). That is far inside the 1.0% reference-to-reference noise in `docs/CALIBRATION.md` and below the
manager's forecast of −1..−3%. So there is no resolved e2e gain to weigh against the breach.

## Judge trial 18 vs trial 17, per cell (median of 3, full tier)

Machine copy: `runs/native-decode-residual-cut-a/judge-full-1-vs-trial17.json`. Trial 17 is `3f71add3`, whose tree equals the
base `7a64f9e3`.

| Cell | TTFT s (t17 → t18) | TPOT ms (t17 → t18) | Request s (t17 → t18) | §0 rule |
|---|---|---|---|---|
| e1k/o1024 | 0.3284 → 0.3351 (**+2.04%**) | 17.382 → 17.319 (−0.36%) | 18.11 → 18.05 (−0.31%) | **TTFT breach** |
| e10k/o1024 | 2.6468 → 2.6970 (+1.90%) | 17.730 → 17.708 (−0.12%) | 20.78 → 20.81 (+0.13%) | ok |
| e100k/o1024 | 31.2583 → 31.8343 (+1.84%) | 22.008 → 21.998 (−0.04%) | 53.77 → 54.34 (+1.05%) | ok |
| e1k/o8192 | 0.3473 → 0.3593 (**+3.47%**) | 17.547 → 17.497 (−0.29%) | 144.08 → 143.68 (−0.28%) | **TTFT breach** |
| e10k/o8192 | 2.6686 → 2.7176 (+1.83%) | 18.136 → 18.085 (−0.28%) | 151.22 → 150.86 (−0.24%) | ok |
| e100k/o8192 | 31.2783 → 31.8398 (+1.80%) | 22.228 → 22.173 (−0.25%) | 213.34 → 213.23 (−0.05%) | ok |
| **Suite** | | | **601.31 → 600.97 (−0.06%)** | |

- TPOT is not worse in any cell; it improved −0.04..−0.36%, against the paired in-process −0.93/−1.08%.
- WIN bar (≤ 571.24 s): not met.
- Contract `win_bar` (measured vs oMLX MTP-off): its ENABLE clauses all hold, at −14.61% suite. They held equally for the
  base, so they do not tell candidate from base. TASK §0's trial-17 rule is the discriminating one, and it is the one this
  verdict follows (see Ambiguities).

Per-repeat TTFT, in judge order (`trials/<id>/e2e.json`). The shift appears in every cell, including the 31-s e100k
prefills, whose code is byte-identical between base and candidate:

| Cell | t17 repeats (s) | t18 repeats (s) |
|---|---|---|
| e1k/o1024 | 0.2984, 0.3284, 0.3340 | 0.2980, 0.3351, 0.3354 |
| e1k/o8192 | 0.3473, 0.3461, 0.3492 | 0.3437, 0.3595, 0.3593 |
| e100k/o1024 | 31.797, 31.258, 31.213 | 31.305, 31.834, 31.914 |
| e100k/o8192 | 31.740, 31.278, 31.222 | 31.610, 31.871, 31.840 |

**What this suggests, not proven.** TTFT = prefill chunks + the last-prompt-token call + the forced thinking-budget
tokens (`native.generate` lines 200–204). The last two run on the decode path this task changed. Three facts suggest the
breach is host drift, not the candidate:
- in the same-process paired protocol, e1k TTFT was **faster in 5/5 pairs** (median +0.68%);
- the e100k TTFT moved +1.8%, which is about 0.57 s, on a prefill path with an unchanged graph;
- the shift is uniform, +1.8..+3.5% across all six cells.

I did not re-run the trial: no re-runs and no optional stopping, and the deadline is near. Reaching a conclusion would
need a same-host A/A judge pair (see the reopen trigger).

**Host precheck** (`runs/native-decode-residual-cut-a/host-precheck.txt`), before full-1 at 2026-11-24T07:31:38Z:

| Model processes | free + inactive + speculative | Swap used | Thermal |
|---|---|---|---|
| 0 | 87.1 GB (≥ 60) | 2879 MB | no warning |

After the trial: 90.3 GB, swap 3049 MB. The request was queued at 07:32:03Z, 22.5 min after dispatch (limit 70 min). The
receipt was reserved at 07:32:05Z and finished at 08:07:33Z. The judge's accelerator lock was not held by me during the
trial.

## Evidence that chose the levers (top costs / wall share)

Base decode step, e1k warm mid-decode step, census loop n = 32, in-process split:

| Quantity | Run 1 | Run 2a | Run 2b |
|---|---|---|---|
| step (ms) | 17.36 | 17.31 | 17.53 |
| build (ms) | 2.42 | 2.33 | 2.49 |
| `async_eval` (ms) | **14.98** | **14.99** | **15.02** |

`async_eval` is **86%** of the step, so the step is still host-encode-bound. It runs 3197 kernel-launching primitives of
7994 evaluations; this reproduces `census-final.json` of the previous worker exactly (3197). Math (Matmul + GatherQMM +
SDPA + CustomKernel) is 617 of them. Top residual sites on the base are in `census-base.json:sites_ranked`:
- L2-clip `Sum` 144;
- norm-weight `AsType` 112;
- clip `Multiply` 96;
- `RMSNorm → AsType → Matmul` 64;
- `Gather` 64.

## Hypothesis (falsifiable) and outcome

**Claim:** exact, value-preserving residual cuts on the single-token decode path lower `async_eval` by 0.2–0.8 ms per step.
With tokens identical, they give TPOT −1..−4% and suite −1..−3% vs trial 17, with no cell regressed.

| Falsifier | Required | Measured | Triggered |
|---|---|---|---|
| Per-arm encode delta | ≥ 0.2 ms | all-on arm −0.27 / −0.29 ms. Single-class arms are all < 0.2 ms: nw +0.10, stk +0.03, moe −0.09 / −0.12, lr −0.13 / −0.11 | no (rung); yes for every class alone |
| Token identity | 5/5 | 5/5 identical | no |
| Paired TPOT, every pair positive (e1k, e100k) | 5/5 each | 5/5 each | no |
| Full trial ADMITTED, no cell regressed vs trial 17 | both | ADMITTED; 2 cells TTFT > +2% | **yes** |

**Expected vs measured:**

| Quantity | Expected | Measured |
|---|---|---|
| Encode | −0.2..−0.8 ms | −0.28 ms |
| Whole step (build + encode + wait) | — | −0.04 / −0.13 ms (build +0.19..+0.27 ms) |
| TPOT | −1..−4% | paired −0.93 / −1.08%; judge −0.04..−0.36% |
| Suite | −1..−3% | −0.06% |

**Calibration:**
- 280 removed launches bought −0.28 ms of `async_eval`, about **1.0 µs each**. This matches the previous worker's 1.13 µs.
- The re-expressed graph added view primitives, which the compiled tape replays at build time, and they ate most of it.
  The first `moe`/`lr` version used per-index slices: +1188 views and +0.27 ms build, so the step was unchanged
  (`evidence-all-v1.json`). Switching to one `mx.split` per operand cut the extra views to +132. Build still rose about
  +0.2 ms.
- Forecast from the whole step, not from `async_eval` alone.

## The rung (one commit, four cut classes, separate switches)

All four classes are behind `RUNTIME_RC_CUTS` in `vendor/model_impl.py`. When it is off, the `7a64f9e3` decode graph is
restored (census off-arm = 3197, identical to the base). Every site checks a length-1 condition (`h.shape[1] == 1`,
`length == 1`, `inds.shape[0] == 1`, `x.shape[1] == 1`), so prefill chunks never take a new branch and **the prefill graph is
byte-for-byte unchanged**. No cached array depends on request data. Each site has a VERDICT docstring or comment.

1. **nw** (`RUNTIME_RC_NW`), −112 AsType per step. `_rc_norm` feeds `mx.fast.rms_norm` the exact FP32 copy of a BF16 norm
   weight whenever the input is FP32. Copies are made once and eagerly, outside any trace, by `Inkling2Layer._rc_prepare`
   (attn / q / k / v / mlp norms) and on the first decode step for the final `norm`. They are stored in `_PC_W32`,
   identity-checked, with fallback to `norm(x)`.
2. **stk** (`RUNTIME_RC_STK`), −24 Concatenate. On a looped pass, `mx.stack([xq, xk, xv])` of slices of one
   attention-residual mixture becomes a view:
   - `mixed.transpose(2, 0, 1, 3)` for full layers;
   - `broadcast_to(xq[None], (3, …))` for sliding layers, where q, k and v are the same slice.
3. **moe** (`RUNTIME_RC_MOE`), −96 (Sum + AsType per MoE). The top-k combine `sum(z·w, axis=-2).astype` becomes
   `0.0 + z0·w0 + … + z7·w7` over one `mx.split` per operand, fused into one kernel.
4. **lr** (`RUNTIME_RC_LR`), −48 Sum. The loop controller's two-half `sum(axis=1)` becomes `(0.0 + lw0) + lw1`, fused into the
   BF16 rounding kernel.

`set_residual_cuts(model, on, nw=, stk=, moe=, lr=)` flips the switches and drops the compiled traces. Only the A/B harness
uses it.

**Not cut, and why:**
- The L2-clip `Sum` (144) and its `Multiply` (96) reduce over the full head dimension. They are real reductions, and a
  sequential re-expression is not proven bit-equal there.
- The `RMSNorm → AsType → Matmul` (64) cast is the reference's BF16 rounding point.
- The `Gather` sites (64) are data-dependent: expert scales and the relative-bias window.

### Correctness and bit-exactness (`evidence-all.json`, `sumorder.json`)

- **Reduction order** (`sumorder.json`): in 200 random mixed-magnitude trials per shape, MLX 0.32.4's GPU `mx.sum` was
  **bit-equal** to the sequential chain, eager and compiled. Shapes: [1, 8, 2304] on axis −2, and [3|1, 2, 1, 32|64|128]
  on axis 1.
- **Cached weights:** all **57/57** cached norm weights are `mx.array_equal` to the per-call `w.astype(float32)`. Every
  source is BF16, and every cached copy is FP32.
- **Full-vocab logits:** **bit-equal** (`(off == on).all()`) over 24 greedy decode steps after a real prefill, at p1024
  and e1k.
  - Both runs agree: v1 with slices, v2 with split, the final code.
  - `max_abs_diff` reads NaN only because masked −inf entries give inf − inf.
- **Token identity**, off vs on, final code: p1024 ×128, p4096 ×128, p16384 ×128, e1k ×256 and e100k ×64 are all
  **identical**, with first_diff = None.
  - Note: the JSON's `cases` key holds the identity cases; the bitexact per-case lines are in the run log above and in
    `all_bit_equal: true`.

### Census before → after (`census-base.json` → `census-final.json`)

| | Base (off) | Candidate (on) | Δ |
|---|---|---|---|
| Kernel-launching (non-view) | 3197 | **2917** | **−280 (−8.76%)** |
| View-like | 4797 | 4929 | +132 |
| AsType | — | — | −160 |
| Sum | — | — | −96 |
| Concatenate | — | — | −24 |

Per-arm loop split, in ms (n = 32 each; `evidence-all-v1.json` = run 1, `evidence-all.json` = run 2, which repeated
off and on):

| Arm | non-view | build | `async_eval` | step |
|---|---|---|---|---|
| off (r1 / r2a / r2b) | 3197 | 2.42 / 2.33 / 2.49 | 14.98 / 14.99 / 15.02 | 17.36 / 17.31 / 17.53 |
| on, final (r2a / r2b) | 2917 | 2.61 / 2.68 | 14.73 / 14.73 | 17.28 / 17.40 |
| on, v1 slices (r1) | 2917 | 2.69 | 14.70 | 17.40 |
| nw only (r1) | 3085 | 2.53 | 15.08 | 17.57 |
| stk only (r1) | 3173 | 2.52 | 15.01 | 17.51 |
| moe only (r1 slices / r2 split) | 3101 | 2.63 / 2.62 | 14.89 / 14.87 | 17.58 / 17.49 |
| lr only (r1 slices / r2 split) | 3149 | 2.61 / 2.51 | 14.85 / 14.88 | 17.40 / 17.39 |

## Pre-registered paired protocol (section 5), raw samples in order (`paired-ab.json`)

The protocol:
- one process under `/tmp/enginetailor-metal.lock`, model loaded once;
- one untimed warm-up per arm, plus an untimed 16-token re-trace after each switch flip;
- `mx.clear_cache()` between requests;
- order AB BA AB BA AB, with A = off and B = on.

| Pair | Order | e1k TPOT ms off / on (gain) | e100k TPOT ms off / on (gain) | e1k TTFT s off / on (gain) |
|---|---|---|---|---|
| 1 | AB | 17.482 / 17.430 (+0.30%) | 22.258 / 22.156 (+0.46%) | 0.32006 / 0.31788 (+0.68%) |
| 2 | BA | 17.624 / 17.478 (+0.83%) | 22.378 / 22.114 (+1.18%) | 0.32038 / 0.31762 (+0.86%) |
| 3 | AB | 17.662 / 17.408 (+1.44%) | 22.393 / 22.093 (+1.34%) | 0.32326 / 0.32129 (+0.61%) |
| 4 | BA | 17.570 / 17.407 (+0.93%) | 22.289 / 22.049 (+1.08%) | 0.32346 / 0.32177 (+0.52%) |
| 5 | AB | 17.607 / 17.382 (+1.28%) | 22.306 / 22.073 (+1.05%) | 0.32420 / 0.32140 (+0.87%) |
| **Median** | | **+0.93%** | **+1.08%** | **+0.68%** |

- The paired pass rule was met: every pair is positive and there is no TTFT regression. No pairs were dropped, nothing
  was re-run, and there was no optional stopping.
- Peak memory was 40.70 GB. Swap went 2927 → 2879 MB, and thermal stayed 0.
- The paired gain is real but small, about 0.16–0.26 ms per token. In the judge it shrank to −0.04..−0.36% TPOT, close to
  that trial's own noise.

## Smoke

- `python -m enginetailor.models.inkling2.smoke` prints `SMOKE PASS: inkling2 lane arms=3 prompts=3 … apps=48` after the
  rung and after the final comment edit (`smoke-inkling2-rung.txt`, `smoke-inkling2-final.txt`).
- The generic `python -m enginetailor.smoke` exits 1 **identically to the previous worker's base run**: the diff covers
  only worktree paths (`smoke-generic.txt`, `smoke-generic-final.txt`).
  - Cause: the shared `.venv` has no `torch`, so unrelated torch modules fail to import.
  - This is a pre-existing environment capability gap. Nothing was installed.

## Ambiguities recorded

1. **Win-bar reference.**
   - `.task-contract.json` `win_bar` is measured vs the oMLX MTP-off baseline. Under it, trial 18 meets every ENABLE
     clause: ADMITTED, semantic PASS, 0 garbled, no TTFT regression > 2% vs oMLX, suite −14.61%.
   - TASK §0 restates acceptance vs trial 17 and requires "no regression" for ENABLE.
   - The oMLX-relative bar is met by the base itself, so it cannot tell candidate from base. I followed TASK §0's
     pre-registered rule, and the verdict is STOP. A manager who reads the contract bar as sufficient could reclassify
     this as ENABLE with a gain of about 0. I do not recommend that.
2. **`default_on: false`.** The candidate commit sets `RUNTIME_RC_CUTS = True`. A STOP changes no tip default, and the
   switch is the rollback if the diff is ever reused.
3. **Gate module location.** `enginetailor/models/inkling2/gate_native_judge.py` is not in this worktree's tree. As in the
   previous task, I ran the trusted internal copy: `PYTHONSAFEPATH=1 <internal>/.venv/bin/python
   <internal>/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree <this worktree>`, under the Metal lock.
4. **Semantic review.** `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED` is unset, so the trusted judge's semantic probe (PASS) is
   the semantic authority.
5. **Evaluator best.** The ledger's `best` column now names trial 18, at 600.97 s < 601.31 s. That reflects the ledger's
   lower-is-better order only. It is not a verdict on the TASK rule, and the difference is inside noise.

## Recipes

- `parity-seam-table-memoization`: **DID_NOT_HOLD** for speed on this target.
  - Its "cache the norm-weight cast once" component (−0.253% on M1 Pro) was exact here: 57/57 equal, −112 AsType.
  - It bought no resolvable encode change: the nw arm measured 15.08 vs 14.98 ms.
  - It changed my recommendation: the cast cache stays scoped to decode only and identity-checked, but it is not a lever
    worth a task on MLX 0.32 / M5 Ultra.
- `residual-add-norm-fusion`: **NOT_APPLICABLE**. No residual-add + norm fusion was built. The `RMSNorm → AsType → Matmul`
  site is the reference's rounding point and was left in place. Its transfer warning was confirmed again: an exact launch
  cut (−8.8%) does not authorize an e2e gain (−0.06%).
- `mlx-lazy-node-construction-is-not-submission`: **HELD**. Construction and submission are separate costs.
  `async_eval` fell 0.28 ms, but graph build (the compiled-tape replay of the extra view nodes) rose about 0.2 ms, so the
  whole step barely moved. The slice-vs-split contrast (+1188 vs +132 views) isolates the build cost.
- New, saved: `runs/native-decode-residual-cut-a/recipes/mlx-small-strided-sum-sequential-unroll.md`. It covers how to
  unroll a small strided Sum so it fuses, exact on MLX 0.32.4, plus the split-not-slice rule and the
  norm-weight-cast-does-not-pay note. Status: local measurement, not independent acceptance.

## Skills and knowledge used

- `skills/enginetailor-launch-graph/SKILL.md` §6, the kernel-count floor inside the graph, and §8, prove reachability:
  every cut site is confirmed by the census's per-arm count delta.
- `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md` ("Timed unit and execution mode").
  - The timed unit was one compiled decode step, plus the paired in-process AB/BA protocol.
  - Forecasting from the whole-step delta, not from counts, was the lesson here.
- `skills/enginetailor-acceptance/SKILL.md`:
  - §2: the judge is the only authority;
  - §3: FAIL means a broken candidate or a miscalibrated bar. The TTFT breach is reported with evidence pointing to drift,
    not argued away;
  - §5: a suspicious result is escalated, not merged.
- `skills/enginetailor-profiling/SKILL.md` §1, the altitude ladder (wall split first), and
  `skills/metal-profile-report/SKILL.md` ("Decompose an overlapped MLX engine in-process"). These gave the in-process
  build / `async_eval` / wait split.
- Metal KernelWiki (`/Users/infini-studio/src/metal-kernelwiki/mwiki query`, CPU-only; `runs/native-decode-residual-cut-a/wiki/mwiki-queries.txt`):
  - `fusion`: small-op and command-buffer submission overhead;
  - `mlx-execution`: compile fusion boundaries, and reductions are not fused;
  - `mlx-async-evaluation`: evaluation-boundary host cost;
  - `mlx-residual-rms` and `mlx-custom-rms`: RMSNorm dtype and rounding-order cautions.
  - No page gives MLX 0.32's GPU Sum accumulation order or a per-view build price. Both measurements here are new local
    evidence.
- Previous worker's harness, adapted as `runs/native-decode-residual-cut-a/rc_harness.py`, from
  `runs/native-decode-primitive-cut-a/evidence/pc_harness.py`.

## Kill switches on the candidate commit

In `enginetailor/models/inkling2/vendor/model_impl.py`:
- `RUNTIME_RC_CUTS = True` is the master; False restores the `7a64f9e3` decode graph.
- `RUNTIME_RC_NW`, `RUNTIME_RC_STK`, `RUNTIME_RC_MOE` and `RUNTIME_RC_LR` are per-class switches.
- `set_residual_cuts(...)` is for the A/B harness only.

## Frozen paths

The following were not touched:
- `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle and pins, and the prompt files;
- `e2e.py`, `native_e2e.py`, `native_gate.py`, `semantic.py` and `native_semantic.py`;
- the stored baselines, the judge and `vendor/loader.py`.

`git diff --stat 7a64f9e3 347720db` lists only `vendor/model_impl.py`. There were no installs, no pushes and no sudo.

## Variants and VERDICTs

| Variant | Verdict |
|---|---|
| v1 moe/lr with per-index slices (uncommitted) | REJECTED: +1188 view primitives and +0.27 ms build cancelled the encode gain (`evidence-all-v1.json`) |
| v2 `mx.split` (committed `347720db`) | STOP: exact and paired-positive, but judge gain −0.06% and the TTFT rule breached vs trial 17 (VERDICT comment at `RUNTIME_RC_CUTS`) |

TASK-DONE native-decode-residual-cut-a

---
slug: flux1-vae-b200-up3-gn-silu-triton
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 24.497119903564453
metric_after: 20.663503646850586
metric_direction: lower
sla_target:
cell: 16
metric_level: L2
gate_stage1: n/a
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-b200-pointwise-portfolio=HELD;native-elementwise-256bit-vectorization=HELD;bitexact-triton-needs-scalar-lowering-sm100=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;epilogue-transcendental-lowering=NOT_APPLICABLE;header-jit-source-fusion=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;residual-add-norm-fusion=HELD
direction_id: flux-vae-up3-gn-silu-triton
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact fixed-shape Triton coalescing of all seven reachable up3 GroupNorm and SiLU chains clears both the absolute and relative end-to-end bars on the pinned B200 workload.
direction_evidence: RESULT.md,runs/flux1-vae-b200-up3-gn-silu-triton/final-validation.md,runs/flux1-vae-b200-up3-gn-silu-triton/projection.md,runs/flux1-vae-b200-up3-gn-silu-triton/static-compiler-audit.md,runs/flux1-vae-b200-up3-gn-silu-triton/profile/up3-c128-residual-candidate/analysis/summary.md
direction_reopen_trigger:
summary: Default-on exact up3 Triton overlay reduces paired FLUX VAE decode latency by 3.833616 ms or 15.65 percent with the unchanged gate and rollback green.
---

# Result

VERDICT: WIN.

The default `variant="compile"` path now selects a repo-owned exact Triton
overlay for the pinned BF16 latent. In the accepted clean, same-process paired
run it improved VAE decode from `24.497120` to `20.663504 ms`, saving
`3.833616 ms` (`15.6493%`). This clears both TASK bars: at least 1 ms absolute
and at least 5% relative. `ANE_FLUX_VAE_UP3=0` remains the independently gated
incumbent compiled rollback; unsupported tensor contracts also use that path.

## Five-step evidence chain

### 1. Memory

The task's nine declared recipes were consulted before implementation. They
pointed to a dependency-closed portfolio, explicit BF16 residual rounding,
reachability/kernel-count proof, final SASS inspection, and a measured traffic
floor. Existing lessons covered the observed mechanisms, so no new recipe or
`recipes/INDEX.md` edit was justified.

### 2. Evidence

The dispatch base was `dec378e2e4d065080a78ed5473d523e716dfbb11` on physical
GPU 0, UUID `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`. The clean flag-off
baseline passed the faithful gate and negative control. Its literal samples
were `24.396353, 24.372831, 24.347391, 24.188992, 24.345760 ms`, median
`24.347391 ms` and span `0.207361 ms`.

The archived attribution exposed seven exact up3 chains at `6.720121 ms` over
34 launches. A clean reproduction over the real tensors measured the incumbent
family at `5.417360 ms`; the difference is explained by two separately
materialized returned sums in the isolated residual harness. The candidate
family measured `2.712976 ms`, a conservative projected saving of at least
about `2.48 ms` after removing that harness overcount. Every candidate site
dispatched exactly three named kernels, for 21 total and no incumbent
GroupNorm fallback.

### 3. Hypothesis

The seven chains were paying for poorly coalesced GroupNorm expansion and
redundant residual/norm materialization. A fixed-contract, channels-last
three-stage Welford family should reduce physical traffic and launch count
while retaining FP32 statistics/affine arithmetic, exact SiLU, and the
observable BF16 residual seam.

### 4. Try

One exact configuration was implemented; no approximation or second
numerics-lowering candidate was needed:

- C256 plain GN32 + exact SiLU;
- C128 plain GN32 + exact SiLU;
- C128 BF16 residual materialization + GN32 + exact SiLU, returning the fresh
  rounded shortcut;
- tile-local FP32 Welford, one 32-group merge, then FP32 affine/exact SiLU;
- fixed shape/dtype/stride/device validation and fake/meta registration;
- a fullgraph candidate-only decoder closure replacing exactly one C256 plain,
  four C128 plain, and two C128 residual chains while reusing every upstream
  convolution, attention block, up block 0-2, and output convolution.

The initial static integration review found that the pinned Diffusers up3
resnets label their plain norm branch `time_embedding_norm="group"`; the
fail-closed architecture validator and a CPU regression test were corrected
before the first integrated GPU launch.

### 5. Judge

Accepted clean integrated evidence:

| check | result |
|---|---|
| faithful default-on gate | `GATE PASS`; rel-L2 `7.092189e-03`, cosine `0.999974966` |
| negative control | `CONTROL PASS`; rel-L2 `1.458733e+00`, cosine `-0.068044096` |
| flag-off rollback gate | `GATE PASS`; rel-L2 `7.093288e-03`, cosine `0.999974966` |
| paired incumbent | median `24.497120 ms`, span `0.237633 ms`, six samples |
| paired candidate | median `20.663504 ms`, span `0.414753 ms`, six samples |
| paired delta | `-3.833616 ms`, `-15.6493%`, both WIN bars PASS |
| literal candidate benchmark | median `20.557728 ms`, span `0.098400 ms`, five samples |

Both paired arms received three warmups and alternating AB/BA order. A first
paired block was rejected because its pre-inventory showed a foreign 5.4 GiB
Python process; the one allowed timestamped contamination retry was clean
before and after and is the only paired timing used above. The literal result
also improves the clean dispatch literal median by `3.789663 ms` (`15.56%`).

The default-on output was finite BF16 with exact `(1,3,1024,1024)` shape. The
gate proved the input and all 244 parameter/buffer tensors and contents
unchanged. In the paired harness, candidate versus incumbent output had rel-L2
`2.585584e-03`, cosine `0.999996781`, and max-abs `0.01953125`.

## Compiler and NCU evidence

All seven warmed artifacts target PTX 8.8 / SM100a, use 256-thread CTAs, and
have no stack, local memory, global scratch, TMEM, or spills. Partial kernels
use aligned `LDG.E.128`; the residual SASS contains packed BF16 add and vector
stores before FP32 Welford. Merge uses coalesced 128-bit loads, and affine uses
vector activation streams with exact libdevice exponential/division lowering.
Registers range from 26-32 in partial/merge kernels and 50/58 in the exact-SiLU
affine kernels. The only unrounded affine seam contracts to `FFMA`; scalar
lowering was not applicable because this gate is not bit-exact and the exact
candidate was already green.

The one permitted representative NCU capture targeted only the C128 residual
partial kernel. A foreign TP4 process arrived before collection, so its
duration, bandwidth, cache rate, occupancy, and stall proportions are marked
contaminated and are not acceptance evidence; it was not repeated. Structural
results still showed 32 registers/thread, zero local loads/stores, and half the
archived incumbent's DRAM-read count (`1,073,880,320` versus
`2,147,522,304 B`). The clean CUDA-event projection and e2e blocks—not NCU—make
the performance decision.

## Validation and source boundary

- `python -m omoe.smoke`: PASS after the final source edit.
- `python -m pytest -q tests/test_flux_vae_up3.py`: 26 passed.
- Protected source hash proof: PASS for `configure_runtime`,
  `scale_flux_latents_for_decode`, `FluxVAEDecoder.__init__`,
  `_decode_upstream`, and `decode`.
- `orchestrate/guard.py ... --warnings-as-errors`: PASS.
- Candidate dispatch: exact 1/4/2 custom-op nodes under fullgraph trace; no
  supported-path fallback.
- Worker-owned source commit: `f4564b5a` (`omoe/backends/flux_vae_up3.py`,
  `omoe/model_flux_vae.py`, `tests/test_flux_vae_up3.py`).
- Vendor/package changes: none. Generated caches remained outside the repo.
- `RESULT.md` and `runs/**` remain untracked.

## Recipe findings

- `walloss-b200-pointwise-portfolio` — HELD: only the dependency-closed seven-
  site portfolio cleared the bar; residual rounding was retained explicitly.
- `native-elementwise-256bit-vectorization` — HELD: final SASS inspection
  ruled out scalar fallback and proved coalesced 128-bit main streams; the
  target cleared the bar without forcing a CUDA-only 256-bit aggregate.
- `bitexact-triton-needs-scalar-lowering-sm100` — NOT_APPLICABLE: an affine
  FFMA seam exists, but the contract is tolerance-gated rather than bit-exact
  and the unchanged e2e gate passed, so scalar lowering would be cargo cult.
- `native-fragment-reachability-gates-fuse` — HELD: fullgraph export and the
  profiler proved all seven exact sites and 21 candidate kernels execute.
- `single-launch-bytes-set-the-bandwidth-roofline` — HELD: direct traffic and
  measured-chain evidence replaced a datasheet-bandwidth claim; no synthetic
  peak was used for acceptance.
- `epilogue-transcendental-lowering` — NOT_APPLICABLE: this is a standalone
  exact pointwise stage, not a GEMM value epilogue, and approximation was not
  needed to clear the bar.
- `header-jit-source-fusion` — HELD: the repo-owned Triton boundary provided
  the legal extraction/fusion route while stock Diffusers and packages stayed
  untouched.
- `ceiling-estimates-expire-when-the-tip-moves` — HELD: the task refreshed the
  family attribution and baseline against the dispatch tip before deciding.
- `residual-add-norm-fusion` — HELD: explicit rounded shortcut ownership let
  two residual-inclusive sites delete materialization safely; the product A/B,
  rather than launch count alone, authorized the win.

No manager-owned next direction is proposed. Redundant invariant affine/stat
loads are visible in SASS, but they have no measured e2e ceiling and therefore
do not qualify as a backlog item.

TASK-DONE flux1-vae-b200-up3-gn-silu-triton

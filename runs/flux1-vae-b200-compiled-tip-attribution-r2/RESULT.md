---
slug: flux1-vae-b200-compiled-tip-attribution-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_direction: lower
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;attn-backend-gputime-under-graph=HELD;attention-tile-quantization-not-bandwidth=NOT_APPLICABLE;bitexact-triton-needs-scalar-lowering-sm100=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: flux-vae-compiled-tip-attribution
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: At the pinned compiled tip, the verified archive maps all 23.461406 ms of mean GPU activity and all 228 launches per decode, so the attribution question is scientifically closed; no candidate was authorized or measured, and exposure is not recoverable headroom.
direction_evidence: RESULT.md,runs/flux1-vae-b200-compiled-tip-attribution-r2/attribution.md,runs/flux1-vae-b200-compiled-tip-attribution-r2/provenance.md,runs/flux1-vae-b200-compiled-tip-attribution-r2/runtime-controls.md
direction_reopen_trigger: Re-run attribution only after a qualified accepted-tip or runtime revision changes the production launch mix beyond the declared noise budget, or if independent verification invalidates an archived artifact digest.
summary: Read-only recovery validated the compiled FLUX VAE tip and closed its production source attribution without changing runtime code.
---

# FLUX.1 VAE compiled-tip attribution recovery

## Outcome

**STOP — measurement complete.** The faithful gate, sensitivity control, and
single canonical benchmark are green. The archived production trace maps 100%
of compiled GPU activity to an exact generated launch sequence and upstream
decoder regions. This task selected no ecosystem candidate, implemented no
candidate, and changed no product source, so it makes no latency-win claim.

The accepted tip remains `24.293184 ms`. Its exact OR bar remains **at least
1.000000 ms absolute or at least 1.214659 ms (5%)**. The recovery benchmark's
`24.370975 ms` median is `+0.077791 ms` (`+0.3202%`) versus that accepted tip,
well inside the `1.000000 ms` run noise budget; it is a consistency control,
not a before/after comparison.

## Required controls

- Initial smoke: `SMOKE PASS`.
- Faithful authority, `python -m omoe.gate_flux_vae`: `GATE PASS` with
  candidate rel-L2 `7.097091e-03 <= 8.0e-03`, cosine
  `0.999974847 >= 0.999`, correct finite BF16 output, independent oracle
  agreement, unchanged input, and all 244 state tensors unchanged.
- Sensitivity control, `python -m omoe.gate_flux_vae --negative-control`:
  `CONTROL PASS`; rel-L2 `1.458634e+00` and cosine `-0.068037406` are correctly
  convicted by the faithful bar.
- Literal benchmark, run once: samples
  `[24.385696, 24.424768, 24.293633, 24.370975, 24.240929] ms`; median
  `24.370975 ms`; span `0.183840 ms <= 1.000000 ms`; `PASS`; candidate
  `compile`, three warmups, CUDA-event timing, latent `(1,16,128,128)`, finite
  BF16 output `(1,3,1024,1024)`.
- Final smoke and immutable-HEAD audit: recorded in
  `runs/flux1-vae-b200-compiled-tip-attribution-r2/runtime-controls.md` before
  handoff.

## Production attribution

The five archived production windows each contain 228 physical kernels and one
memset on one stream, with zero memcpy operations and direct launches. Mean GPU
active time is `23.461406 ms`; mean repeat wall is `24.488843 ms`; mean idle is
`1.027437 ms`; busy ranges from `95.352%` to `96.299%`. The exclusive eight-row
decoder partition sums exactly to `23.461406 ms` and therefore covers 100% of
compiled GPU activity.

The dominant dependency-closed source regions are:

- `up_blocks[3]`: `9.120424 ms` exposure (`37.543%` of accepted e2e), requiring
  a `1.123x` region speedup to save 1 ms or `1.154x` to save 5%. Its seven
  non-additive GroupNorm/SiLU/residual chains expose `6.720121 ms`; the family
  would require `1.175x` or `1.221x`, respectively.
- `up_blocks[2]`: `6.074733 ms` (`25.006%` e2e), requiring `1.197x` or
  `1.250x`.
- mid attention closure: `3.672677 ms` (`15.118%` e2e), requiring `1.374x` or
  `1.494x`. Its dominant FMHA leaf is `3.564831 ms`.
- `up_blocks[1]`: `3.258368 ms` (`13.413%` e2e), requiring `1.443x` or
  `1.594x`.

Those numbers are perfect-deletion ceilings and eligibility tests, not
recoverable-headroom claims. Exact partitions, all threshold calculations,
edit reachability, rollback seams, gate risks, ecosystem annotations, and the
seven up3 dependency chains are in
`runs/flux1-vae-b200-compiled-tip-attribution-r2/attribution.md`.

## Nsight Compute synthesis

Measured facts are kept separate from inference:

- **Up3 GroupNorm representative:** mapped launch 189 is `981.152 us`, with
  `98.30%` memory/L1TEX throughput, `2,147,522,304` DRAM read bytes, 16 load
  sectors/request, roughly 91% excessive sectors, `77.1%` long-scoreboard
  samples, and no spill. This makes a coalesced, fixed-shape Triton family a
  source-reachable experiment; it does not predict a win without paired timing
  and the continuous-output gate.
- **Mid attention representative:** `3.564256 ms`, `55.20%` SM/tensor elapsed
  throughput, `0.865` waves/SM, `18.90%` achieved occupancy, `99.56%` L2 hit,
  `0.227%` DRAM-read peak, and no spill. This is tensor/shared/scheduler limited,
  not DRAM-bandwidth limited. No alternative backend was timed, so the needed
  `1.390x` leaf or `1.374x` closure speedup remains unproved.
- **Up1 convolution representative:** `800.288 us`, `79.12%` tensor elapsed,
  `4.108` waves/SM, `12.13%` achieved occupancy, 198 registers/thread,
  226,304 bytes shared memory, and no spill. It already uses an SM100 CUTLASS
  tensor-core path; one geometry cannot establish headroom for the heterogeneous
  convolution portfolio.

No optional NCU launch was run. The missing evidence is candidate A/B GPU time,
candidate gate output, and source-line attribution inside opaque vendor
binaries. Another representative launch cannot supply those facts or change the
measurement-closure verdict.

## Recipe decisions

- `ceiling-estimates-expire-when-the-tip-moves=HELD`: the accepted compile win
  moved the tip from roughly 80.8 ms to 24.293184 ms, so this run recomputed the
  launch map and ceilings instead of carrying eager-era shares forward.
- `attn-backend-gputime-under-graph=HELD`: the transferable rule held—attention
  was measured on the actual compiled production path with GPU tracing. Its
  earlier Qwen/FA4 result was not transferred, and this path is direct rather
  than CUDA-graph captured.
- `attention-tile-quantization-not-bandwidth=NOT_APPLICABLE`: `q_len=16384`, 512
  CTAs, and the NCU tensor/shared signature are not the recipe's short-sequence,
  mostly-empty-tile regime.
- `bitexact-triton-needs-scalar-lowering-sm100=NOT_APPLICABLE`: no Triton
  expression, PTX/SASS lowering, or exactness-sensitive candidate was changed.
- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: this workload
  is not the recipe's small-M, few-MiB weight-streaming GEMM case; no datasheet
  bandwidth ceiling was imported.
- `native-fragment-reachability-gates-fuse=HELD`: the archived production launch
  map, not source availability alone, was required to bind every ceiling to an
  executing generated symbol and upstream site.

No new recipe was drafted: the transferable lessons are already represented by
the declared recipes; the remaining findings are target- and shape-specific.

## Manager-owned future directions (not dispatched)

1. A repo-owned fixed-shape Triton implementation for the seven up3
   GroupNorm/SiLU/residual chains, gated behind `decode_candidate`, is the
   strongest measured trial surface: `6.720121 ms` exposure and a concrete
   uncoalesced-load mechanism. It must save at least 1 ms end to end and pass the
   tight continuous-output gate.
2. A cuDNN Frontend or source-visible Triton attention bakeoff at
   `(1,1,16384,512)` is eligible from `3.672677 ms` closure exposure, but needs
   `1.374x` closure speedup for the absolute bar and has reduction-order risk.
3. Convolution work should start with paired per-geometry backend evidence,
   especially the repeated `4x38` geometry. The incumbent already contains
   CUTLASS/nvjet kernels, so a generic “use CUTLASS” trial is not distinct.

The manager owns any registration or dispatch. None of these prospective
directions is an outcome of this zero-candidate measurement task.

## Scope and provenance

HEAD is the immutable dispatch base
`dec378e2e4d065080a78ed5473d523e716dfbb11`; no tracked diff, source commit,
package mutation, nsys recapture, Inductor regeneration, or candidate edit was
made. The detailed environment, checkpoint, archive commits, raw-report hashes,
mapping hashes, and known archive limitations are in
`runs/flux1-vae-b200-compiled-tip-attribution-r2/provenance.md`.

TASK-DONE flux1-vae-b200-compiled-tip-attribution-r2

# FLUX.1 VAE / B200 focused convolution review

Reviewed at `2026-08-04T15:57:00Z` for the exact target bound by
`broad.json`. This pass follows accepted up3 and mid-attention wins. The latest
site-resolved production evidence contains thirteen disjoint BF16 convolution
sites totaling `4.917425 ms`; the accepted current tip is `18.285440 ms`, so
the relative side of the unchanged OR bar is `0.914272 ms`. These are exposure
and admission facts, not an achieved convolution saving.

The focused search used the exact B=1 convolution contract, BF16, SM100/B200,
the observed weight-stationary s64 kernel family, and the measured reachable
share. Official primary sources produced no third source-reachable candidate
with exact-shape evidence that distinguishes it from cuDNN Frontend or CUTLASS.
The local KernelWiki inventory likewise contained no convolution-specific
SM100 result that changes this ordering.

## Reviewed candidates

- `cudnn-frontend` remains admitted for a bounded exact-plan trial. Contrary to
  the pre-profile broad review, the immutable `sglang` environment does contain
  `nvidia-cudnn-frontend 1.26.0`; its Python module reports cuDNN backend
  `91900` and exposes `pygraph.conv_fprop`. Official graph documentation covers
  support checking, engine configurations, plan building, autotuning, and
  workspace. The trial must use the public installed API, enumerate only exact
  real-tensor contracts, warm reusable setup, and include all recurring layout
  and workspace costs. Selection of the incumbent s64 kernel is a measured
  reject, not a novel implementation.
- `cutlass` remains admitted only as the second bounded lane. The frozen
  environment contains `nvidia-cutlass-dsl 4.5.2`, and pinned upstream CUTLASS
  exposes SM100 convolution machinery. Because the incumbent already is a
  tensor-active CUTLASS SM100 s64 weight-stationary convolution, an experiment
  is distinct only when source/PTX/SASS identifies a concrete schedule, tile,
  cluster, tail, or epilogue mechanism for an exact repeated geometry. A
  generic CUTLASS wrapper or generated-cache edit is a duplicate and is not
  admissible source.

## Task admission and bounds

The convolution task selects exactly `cudnn-frontend,cutlass`, preserves the
accepted up3 and attention overlays in both timing arms, and refreshes the
post-attention production trace before coding. It may time at most four
backend-by-exact-contract configurations over at most two geometry keys and
integrate at most two complete portfolios. Candidate admission requires a
conservative disjoint-site projection that clears `min(1 ms, 5% of the fresh
incumbent median)` after recurring preparation, workspace, layout, and
epilogue costs. The unchanged end-to-end gate and paired median-of-five result
remain the only acceptance authority.

Primary upstream evidence is pinned in `focused-conv.json`. Local measurement
provenance is in
`campaigns/flux1-vae-b200/manager-evidence/post-attn-conv-direction.md` and
`runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/RESULT.md`.

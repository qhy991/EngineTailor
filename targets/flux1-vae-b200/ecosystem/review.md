# FLUX.1 VAE / B200 ecosystem review

Reviewed at `2026-08-04T07:00:00Z` for the exact target recorded in
`broad.json`. Discovery covered official model/runtime, compiler, graph,
kernel-library, kernel-DSL, attention, quantization, and benchmark sources.
Scheduler, memory-management, communication, and model-conversion lanes had
no target-specific candidate because this workload is one fixed-shape,
single-GPU decoder call with resident weights and no service scheduler.

The local authority is the post-bring-up profile in
`runs/flux1-vae-b200-bringup/RESULT.md`: compiled tip 24.293184 ms, 23.594 ms
GPU activity, with 11.177 ms compiled norm/glue, 7.420 ms convolution, and
3.580 ms attention. The continuous gate is already at rel-L2
`7.097091e-3 / 8e-3`, so admission is permission for a bounded measurement,
not permission to change the oracle or accuracy bar.

## Decisions

- `pytorch-inductor`: rejected as a new trial because it is the incumbent
  accepted implementation, not an untested candidate. Future work may deepen
  a source-mapped compiler barrier, but must not rerun generic compile.
- `diffusers-autoencoderkl`: rejected as a candidate because this exact
  Diffusers implementation defines the frozen oracle/model closure. Its
  attention-processor seams remain source evidence, not authority to edit the
  reference.
- `cudnn-frontend`: admitted for a later bounded trial. The pinned official
  source supports Blackwell BF16 graph primitives for convolution, SDPA, and
  normalization. The Python package is absent from the frozen environment, so
  a worker may only use a reproducible vendored/header integration after the
  profile identifies an applicable >=1.215 ms leaf; no in-worker install.
- `cutlass`: admitted for a later bounded trial. The pinned official source
  exposes SM100 BF16 convolution and epilogue building blocks. Admission is
  conditional on NCU showing that the existing vendor convolution has a
  code-reachable shape/tile/epilogue gap.
- `triton`: admitted. Triton 3.6.0 is already present and is the source-visible
  backend for the incumbent Inductor pointwise kernels. Any custom trial must
  be source-mapped, beat the >=1.215 ms e2e bar in projection, and honor the
  SM100 scalar-lowering/torch.equal checks in the recipe inventory.
- `xformers`: deferred. It offers exact memory-efficient attention, but is not
  installed in the frozen environment and the pinned source does not establish
  this FLUX VAE shape on SM100 as faster than the incumbent attention kernel.
- `tensorrt`: deferred. It is a plausible fixed-shape graph/conv alternative,
  but is absent from the frozen environment and requires a whole-path port.
  Reconsider only if current-tip attribution leaves >=1.215 ms outside the
  source-reachable PyTorch/Triton/cuDNN/CUTLASS paths.
- `pid-latent-decoder`: rejected. PiD replaces the decoder/weights and therefore
  changes the model semantics judged by the sacred AutoencoderKL oracle.
- `modelopt-diffusers`: rejected for this campaign. Its relevant mechanisms are
  quantization/compression; the objective excludes quantization without a new
  quality contract.

## First-task selection

The first campaign task selects `none`: it is a read-only current-tip
attribution/NCU census. It must first establish compiled wall-vs-busy, map the
top generated/vendor kernels back to decoder sites, and calculate a zero-cost
e2e ceiling. Only that evidence can select an admitted implementation for a
candidate task.

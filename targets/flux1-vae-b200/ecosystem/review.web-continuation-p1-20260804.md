# Focused ecosystem review — FLUX VAE current-tip residuals

Generated: 2026-08-04T22:56:22Z  
Campaign: `flux1-vae-b200-web-continuation`  
Phase-1 result: `runs/flux1-vae-b200-web-p1-currenttip-attribution/RESULT.md`

## Measured search boundary

The independently verified exact tip measured `19.27292823791504 ms`; its 5%
bar is `0.963646 ms` for this run, while the campaign admission threshold
pre-registered from Phase 0 remains `0.956826 ms` or `1 ms` absolute. The
production trace attributed 100% of GPU activity and left only three
perfect-deletion ceilings above the lower threshold:

| closure | conservative exposure | incumbent detail | required total time for 5% |
|---|---:|---|---:|
| `up1.upsampler0` | `1.036602 ms` | `0.803963 ms` CUTLASS SM100 conv plus `0.231615 ms` resize/layout kernels in representative repeat 1 | `<=0.079776 ms` |
| `up2.resnet0.norm1_silu` | `0.991705 ms` | `0.754267 ms` GN reduction plus `0.230846 ms` affine/SiLU and three tiny helpers | `<=0.034879 ms` |
| `up2.upsampler0` | `1.159417 ms` | `0.708860 ms` CUTLASS SM100 conv plus `0.449629 ms` resize/layout kernels in representative repeat 1 | `<=0.202591 ms` |

These are gross perfect-deletion ceilings, not recoverable headroom. Focused
public retrieval therefore searched official PyTorch, CUTLASS, Triton,
Diffusers, and SGLang sources for an exact BF16 B200 implementation of either
nearest-resize + convolution + layout as one closure or GN32 + SiLU at this
spatial shape.

## Primary-source findings

- PyTorch documents that `upsample_nearest2d` is decomposed under
  `torch.compile` into indexing and contiguous operations. That matches the
  current executing symbols and means the incumbent compiler does not preserve
  a whole resize semantic op for a backend resize+convolution rule. The current
  generated kernels are already aggressively fused around the decomposed
  indexing; generic compiler replay is not a distinct candidate.
- CUTLASS publishes SM100 BF16 convolution and configurable convolution/GEMM
  epilogues. Its official examples and changelog do not provide a
  nearest-neighbor resize producer fused into SM100 convolution. Both measured
  closures already spend most of their time in named CUTLASS SM100 convolution
  kernels, so wrapping the same library cannot meet the required `5.7x` to
  `13.0x` whole-closure speedup and is the predecessor generic-convolution
  replay forbidden by the objective.
- Triton 3.6 is a compatible source-visible implementation surface, and the
  accepted up3 overlay proves reachability. The official source/release does
  not publish an exact GN32/SiLU or nearest-resize+convolution implementation
  for these shapes. A new custom kernel would still need `28.4x` for the GN
  closure or make an already-optimized CUTLASS convolution `3.5x` to `10x`
  faster after deleting every layout kernel. The search found no public
  implementation or source-reported result supporting those requirements.
- Diffusers defines the frozen AutoencoderKL semantics; replacing its resize,
  convolution, or GN numerics is candidate work, not a reusable optimized
  backend. SGLang's public diffusion fusion work targets adaptive LayerNorm/
  RMSNorm or transformer pointwise seams, not this AutoencoderKL GN32 and
  nearest-resize closure.

## Intake consequence

No new candidate id is discovered. `cutlass` and `triton` remain admitted only
as generic trial surfaces, but neither becomes selected: Phase 1 supplies no
distinct implementation with measured or source-reported headroom. The three
closures therefore do not satisfy A4's measured-recoverable-headroom rule and
do not enter `BACKLOG.md`. Reopen only if a public or repo-owned implementation
demonstrates, on the exact tensors, an isolated bound at or below `0.079776 ms`,
`0.034879 ms`, or `0.202591 ms` respectively before paired e2e/gate work.

Primary sources:

- PyTorch issue 112744, `upsample_nearest2d` compile decomposition:
  https://github.com/pytorch/pytorch/issues/112744
- NVIDIA CUTLASS SM100 convolution/changelog:
  https://github.com/NVIDIA/cutlass/blob/9d79de097be048b67be8e527ceced4ba017e5e1d/CHANGELOG.md
- NVIDIA CUTLASS repository and Blackwell convolution example:
  https://github.com/NVIDIA/cutlass/tree/9d79de097be048b67be8e527ceced4ba017e5e1d
- Triton 3.6.0 source and release:
  https://github.com/triton-lang/triton/tree/7c56a5e40f7fd928dfd5c72902d5def0097db73a
  https://github.com/triton-lang/triton/releases/tag/v3.6.0
- Diffusers AutoencoderKL source:
  https://github.com/huggingface/diffusers/blob/cc92165331e1b20afc1a47e03f63e8f3a930f8cc/src/diffusers/models/autoencoders/autoencoder_kl.py

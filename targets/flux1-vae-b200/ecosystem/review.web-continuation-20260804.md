# FLUX.1 VAE B200 public-ecosystem review — continuation

Reviewed: 2026-08-04T20:29:57Z  
Target: FLUX.1 AutoencoderKL decoder only, BF16, B=1 fixed 1024px decode on one NVIDIA B200  
Campaign: `flux1-vae-b200-web-continuation`

## Search boundary

This is a fresh broad public-network/public-docs review for the owner-authorized
continuation. It does not reuse the predecessor intake as current admission
authority. Search covered official runtime/extension, compiler, graph/memory,
kernel-library, kernel-DSL, model/conversion, quantization, serving, and
benchmark sources for FLUX/AutoencoderKL/VAE decode on Hopper/Blackwell. The
single-device decoder has no communication or scheduler subsystem, and the
search found no target-specific public communication/scheduler candidate.

Primary-source findings:

- Official PyTorch diffusion guidance recommends compiling the VAE decode with
  `fullgraph=True` and using channels-last layout; the FLUX-specific guidance
  likewise identifies compiler fusion and channels-last output as important.
  The accepted ANE tip already uses fixed-shape fullgraph compile and its up3
  overlay returns channels-last tensors. A predecessor whole-model
  channels-last trial regressed because it materialized 59 layout conversions
  (`runs/flux1-vae-b200-bringup/RESULT.md`). This is therefore a duplicate or
  anti-replay, not a fresh candidate.
- Current cuDNN Frontend documents Blackwell B200 support, SDPA, convolution,
  normalization/activation graphs, and open-source SDPA/RMSNorm+SiLU kernels.
  The accepted tip already uses the pinned cuDNN Frontend path for the only
  long-sequence mid-attention leaf. The newly advertised fused normalization is
  RMSNorm, not this decoder's GN32 contract; replacing the pinned package also
  requires an owner-audited environment change.
- Current CUTLASS documents SM100 convolution, CuTe DSL kernels, and epilogue
  construction. The predecessor real-tensor convolution bakeoff showed the
  incumbent already selected the same named CUTLASS SM100 s64 path and bounded
  the remaining generic geometry portfolio below the campaign bar. A future
  trial must name a distinct source/PTX/SASS route and first survive fresh
  current-tip attribution.
- Triton 3.6.0 is already pinned in the frozen environment and implements the
  accepted up3 GN32/SiLU overlay. It remains an admissible source-visible DSL
  for a *new, dependency-closed* current-tip seam, but this review does not
  nominate one.
- xFormers' current changelog adds a CUTLASS FMHA operator for Blackwell. That
  changes the public precondition since the predecessor review, but xFormers is
  absent from the frozen environment and no primary source establishes support
  or a gain for `(B,H,S,D)=(1,1,16384,512)`. It is deferred pending both an
  owner-audited dependency change and fresh exact-shape evidence.
- TensorRT and TensorRT-LLM expose NVIDIA inference/diffusion paths, and the
  latter lists FLUX.1 with parallel-VAE support. Both are absent from the pinned
  environment; the public support is a whole-pipeline or parallel-VAE route,
  not evidence for this single-device decoder-only cell.
- The official Black Forest Labs FLUX repository and Diffusers AutoencoderKL
  sources are useful reachability references, but neither is editable oracle
  authority. Replacement decoder weights/architectures are contract-forbidden.
- NVIDIA Model Optimizer's relevant FLUX/Diffusers route changes precision.
  Quantization remains outside this campaign without a separately frozen
  quality contract.

## Candidate decisions

| candidate | decision | repository-grounded reason |
|---|---|---|
| `pytorch-inductor` | rejected | already the accepted fullgraph compiler; generic channels-last is a measured anti-replay |
| `diffusers-autoencoderkl` | rejected | defines the frozen reference/model closure |
| `cudnn-frontend` | deferred | accepted SDPA already present; new HEAD/package needs an audited env change and a fresh distinct seam |
| `cutlass` | admitted for bounded trial | legal vendored source only for a distinct profile-backed SM100 seam; generic convolution replay forbidden |
| `triton` | admitted for bounded trial | pinned source-visible DSL; only a fresh dependency-closed seam may select it |
| `xformers` | deferred | new Blackwell support claim, but dependency absent and exact head-width/sequence evidence missing |
| `tensorrt` | deferred | runtime absent and whole-graph conversion is premature before residual attribution |
| `black-forest-labs-flux` | rejected | reference/source comparison only; not an optimization implementation for the frozen Diffusers closure |
| `modelopt-diffusers` | rejected | precision/quality contract change is out of scope |
| `tensorrt-llm-diffusion` | rejected | full-pipeline/parallel-VAE route mismatches one-device decoder-only workload |

Admission grants only permission for a future bounded trial. The first Phase 0
requalification and Phase 1 attribution tasks select `none`. Any source-mutating
task still requires fresh measured headroom of at least 1 ms or 5% and the
frozen gate/control.

## Primary public sources

- PyTorch, [Accelerating Generative AI Part III: Diffusion, Fast](https://pytorch.org/blog/accelerating-generative-ai-3/)
- PyTorch, [torch.compile and Diffusers](https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/)
- PyTorch, [Presenting Flux Fast](https://pytorch.org/blog/presenting-flux-fast-making-flux-go-brrr-on-h100s/)
- Hugging Face, [fast Diffusers inference](https://huggingface.co/docs/diffusers/main/tutorials/fast_diffusion)
- NVIDIA, [cuDNN Frontend](https://github.com/NVIDIA/cudnn-frontend/tree/05533fc544975bde0db9d0b80b5fd597c01b8956)
- NVIDIA, [CUTLASS](https://github.com/NVIDIA/cutlass/tree/9d79de097be048b67be8e527ceced4ba017e5e1d)
- Triton, [v3.6.0 source](https://github.com/triton-lang/triton/tree/7c56a5e40f7fd928dfd5c72902d5def0097db73a)
- xFormers, [Blackwell FMHA changelog](https://github.com/facebookresearch/xformers/blob/d57d5359e683a535f87640a8d5c9198e7a62ed97/CHANGELOG.md)
- NVIDIA, [TensorRT](https://github.com/NVIDIA/TensorRT/tree/1dade062a4e796c14ab6b3f32461ad694ec58951)
- NVIDIA, [TensorRT-LLM supported models](https://github.com/NVIDIA/TensorRT-LLM/blob/536326f01b26a3b8be955b8525a782f26c05afa8/docs/source/models/supported-models.md)
- Black Forest Labs, [official FLUX inference source](https://github.com/black-forest-labs/flux/tree/802fb4713906133fcbd0d8dc5351620ca4773036)
- NVIDIA, [Model Optimizer Diffusers examples](https://github.com/NVIDIA/Model-Optimizer/blob/151d87da6a1ae959b1ab9f350b9ace1fa83429df/examples/diffusers/README.md)


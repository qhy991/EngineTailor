# Focused ecosystem review — post-UP2 algebraic VAE rewrites

Generated: 2026-08-06T05:36:00Z  
Campaign: `flux1-vae-b200-web-continuation`  
Integration tip: `e94efbf9de6a5d13172177f26319f4ee7703eb79`

## New evidence boundary

The owner supplied
`$HOME/vae-bakeoff-aligned-20260806.md`
(`sha256=7be0e2bd8d9d8614593bdbbe70000d5979c42a8f8782928ebd9f918a4018f9ba`).
It aligns the local FLUX.1 1024px decoder with an external
`vae_decoder_accel` report and identifies two real-domain algebraic rewrites
not attempted by this campaign:

1. fold the single-head attention output projection into the value projection;
2. replace nearest-neighbor 2x resize followed by a 3x3, stride-1, padding-1
   convolution with a synthesized 4x4, stride-2, padding-1 transposed
   convolution.

The report's inferred 14.7 ms external result is not a local candidate
measurement and its 18.05 ms local tip sample exceeded this campaign's noise
budget. It is discovery evidence only. The running exact-tip qualification and
one fresh post-UP2 attribution remain the local authorities for the denominator
and removable ceilings.

## Source and algebra review

The accepted mid-attention path has one head of width 512 and biased BF16
`to_v` / `to_out[0]` linears. In row-vector convention, over real arithmetic,

`Wf = Wo @ Wv`, `bf = Wo @ bv + bo`

removes the output projection because each softmax row sums to one. The prior
exact production trace, however, measured the output-projection GEMM at only
10.368–10.687 microseconds; even complete deletion is far below either the 5%
or 1 ms OR bar. Fresh attribution must remeasure it, but no source task may
aggregate the SDPA leaf or unrelated residual/layout work into this direction.

For each frozen Diffusers upsampler, nearest-2x plus Conv2d(k3,s1,p1) is
identical over real arithmetic, including boundaries, to ConvTranspose2d
(k4,s2,p1) after a deterministic tap-sum transform of the original weights;
the convolution bias is unchanged. A local float64 construction reproduced
the boundary cases to approximately 7.1e-15. BF16 evaluation is not bit exact,
so the unchanged continuous-output gate, negative control, state fingerprint,
and explicit rollback remain mandatory.

## Intake decision

The pinned PyTorch/Inductor implementation already present in the environment
provides the stock `conv_transpose2d` trial surface and fixed-shape compilation.
The prior focused review rejected generic compiler replay because no distinct
whole-closure implementation existed. The owner-supplied exact tap-sum rewrite
changes that precondition: `pytorch-inductor` is admitted for one bounded,
untracked real-tensor isolated trial and, only if its aligned conservative
savings clear the live OR bar, one default-OFF source candidate.

CUTLASS and Triton remain generic admitted implementation surfaces but are not
selected by the algebraic trial. The attention fold is a repo-owned source
hypothesis, not a third-party candidate; its measured leaf ceiling decides its
direction disposition. No package, runtime, precision, oracle, gate, or
2048px-cell change is admitted.

Primary pinned source:

- PyTorch source at the campaign pin:
  https://github.com/pytorch/pytorch/tree/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch
- PyTorch convolution modules at the same pin:
  https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/nn/modules/conv.py


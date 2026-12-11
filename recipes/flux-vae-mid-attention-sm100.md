---
id: flux-vae-mid-attention-sm100
op: attention.prefill
technique: kernel-substitution
bottleneck: dispatch-fallback
hardware: sm_100 (B200)
regime: decode, B1, long-sequence spatial self-attention (S=16384, H=1, D=512)
verdict: WIN
effect: public cuDNN Frontend changed the exact attention leaf from 3.5987 -> 0.9981 ms mean; paired full VAE decode 20.9675 -> 18.2854 ms (-2.6820 ms, -12.79%) with up3 on in both arms
evidence: enginetailor.models.flux.gate_vae faithful/control/rollback PASS; runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/RESULT.md; runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/evidence/{paired-ab.json,candidate-profile.json}
source: runs/flux1-vae-b200-mid-attn-currenttip-bakeoff
date: 2026-08-04
model-scope: diffusion-VAE with one fixed long-sequence spatial self-attention head
preconditions: exact fixed BF16 4D Q/K/V contract is supported by installed cuDNN Frontend, native SM100 plan is measurably different from the framework-selected binary, production path is fullgraph safe, FP32 softmax/statistics and explicit scale preserve the frozen gate
failure-modes: assuming a framework SDPA selector reaches every installed vendor plan; timing frontend plan compilation or allocation first-touch; treating a set backend flag as kernel proof; accepting a fast leaf without the full decoder gate and same-process paired A/B
---

For a long-sequence head-width-512 attention call on B200, PyTorch's public
SDPA selectors did not expose the installed native SM100 cuDNN plan. Default,
forced efficient, and safe 4D layout variants all executed the same legacy
`fmha_cutlassF_bf16_aligned_32x128_gmem_sm80` family at about 3.59 ms. Forced
flash rejected head width 512, forced PyTorch cuDNN was unsupported for the
contract, and the math fallback took about 11.66 ms. Repacking or changing rank
either preserved the same binary or fell back to math.

The installed public cuDNN Frontend operator accepted the exact real tensors
and selected one
`cudnn_generated_fort_native_sdpa_sm100_flash_fprop_f16_knob_7_128x128x512`
kernel at 0.9981 ms mean. Its plan is engine 10 / knob 7, uses zero workspace,
declares native CUDA-graph support, and keeps a 65536-byte FP32 statistics
buffer. Fullgraph execution retained the same binary. NCU confirms that this is
a Blackwell tensor-core plan (`UTCHMMA`/TMEM plus `MUFU.EX2` softmax), not a
launch-overhead or bandwidth illusion.

## Mechanism

An installed vendor library can contain a materially better architecture-native
plan than the framework selector's declared capability surface exposes. At an
edge contract such as head width 512, **backend availability is not backend
reachability**: the framework may reject a selector or dispatch a compatible
legacy binary even while the lower-level public frontend can build a native
plan. The discriminating evidence is the exact kernel identity on the real
tensors, followed by CUDA-event time in production execution mode.

This differs from a layout-dispatch recipe. Every safe layout here either kept
the same old binary or invoked math; only crossing the API boundary changed the
plan family. The useful transfer question is therefore: “Does the installed
frontend accept this exact contract and emit a different architecture-native
kernel?”—not “Can I reshape until the framework selector changes its mind?”

## Reuse sequence

1. Freeze shape, strides, dtype, scale, mask/causal flags, statistics precision,
   and observable output dtype from the real model. Extract real Q/K/V rather
   than synthesizing merely shape-compatible tensors.
2. Force every framework backend and prove the actual binary. Stop layout work
   if the supported cells keep the same kernel or silently take math.
3. Call the already-installed public vendor frontend without package or
   environment mutation. Warm plan construction and allocator first-touch
   before CUDA-event samples.
4. Record plan name, engine/knobs, graph behavior notes, workspace, auxiliary
   allocations, exact kernel count, and fullgraph kernel identity. Reject moved
   work or hidden multi-kernel reductions.
5. Fail closed on package/backend/device/model topology and tensor contract.
   Keep the incumbent path as an explicit flag-off rollback with a separate
   compiled cache.
6. Require the model gate, negative control, rollback gate, and order-balanced
   same-process e2e A/B. The leaf projection alone is exploratory evidence.

## Boundary of transfer

This recipe predicts a win only when the frontend emits a genuinely different
native plan and the attention region has enough absolute exposure. It does not
say cuDNN Frontend universally beats framework SDPA. Short sequence, ordinary
head widths, masks/causal modes, different strides, or a framework release that
already selects the native plan can erase the advantage. On this target the
new kernel is still limited by 128-register occupancy, local spills,
shared-memory staging, and a partial second wave; it is not DRAM bound, so
bandwidth-oriented call-site tuning is not a credible follow-up.

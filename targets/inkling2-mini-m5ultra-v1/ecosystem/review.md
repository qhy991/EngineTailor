# Inkling-2-Mini on the Apple M5 Ultra — broad intake review

2026-11-22. Read the official checkpoint's `config.json`, `hf_quant_config.json` and the
safetensors headers of `model-00001-of-00001.safetensors` and `mtp.safetensors`; the oMLX 0.8.2
release, its shipped `omlx/patches/inkling2/{loader,oq_layout,oq_virtual}.py` sources, and its
custom-kernel availability report on this host; MLX 0.32.4's dtype table; and `mlx-lm` `main` at
`1bf8da05`. Coverage is **partial**: a targeted search for an engine that can execute this
architecture, not an exhaustive ecosystem sweep.

## What the search found

Inkling-2-Mini is a 26.389 B-total / 3.4 B-active sparse MoE with a looped middle stack and a
separate multi-token-prediction draft. It does not run on the MLX stack as published: `mlx-lm`
`main` has no `inkling2_loop` architecture, and the upstream implementation is an open, unmerged
pull request (`ml-explore/mlx-lm#2086`). oMLX 0.8.2 is the only public engine that implements it
(`omlx/patches/inkling2/`), and it is also the engine that produced the published
`mlx-community` oQ build with its own oQ quantizer.

That is the finding this intake is built on: **the engine is selected by availability, not by
preference.** No engine comparison is being made here, so no engine claim can be made here.

## The artifact under test

Measured from the safetensors header, not from the model card:

| region | layers | dtype |
|---|---|---|
| routed experts | 0–19 | NVFP4 — `U8` codes, `E4M3` block scales, `F32` amax, `outer_scale_denominator` |
| routed experts | 20–23 | MXFP8 — `E4M3` codes, `U8` E8M0 scales, block 32 |
| attention (q/k/v/o and q/k norms) | all 24 | BF16 |
| embedding, `lm_head`, vision tower | — | BF16 |
| `mtp.safetensors` DSpark draft | 3 | BF16 |

Byte census: `U8` 10.320 GB + `E4M3` 5.351 GB + BF16 3.854 GB + `F32` ≈ 1 MB = **19.526 GB**,
5.92 bits per weight. `quant_method: inkling2`.

Two structural facts that a cost model has to respect: there are 24 layers but the middle 12 are
applied three times per token, so layer *applications* are 48; and the draft is a separate file
with its own `mtp_config`, so "MTP on" and "MTP off" are different executions of the same
weights, not an option that changes nothing.

**Flagged to the owner.** `_PRECISIONS` (`orchestrate/task_contract.py:47`) has no exact member
for this mixed layout. `mlx_affine_q4_mixed_bf16` is the closest registered name and is what the
bring-up task declares; this intake names the layout that actually ships
(`nvfp4-mxfp8-mixed-bf16`). The two names disagree on purpose, and resolving that disagreement
belongs to the owner, not to this review.

## Admission

**Admit oMLX 0.8.2** for a bounded engine trial. It is the only implementation of the
architecture, it reads the original checkpoint without requantization, and all five of its
shipped Metal kernels — `attention`, `lowbit`, `oqh`, `quant_matmul`, `sparse_index` — report
available on this host. The limit worth stating up front: the DMG carries those kernels
prebuilt, so a trial here moves requests and configuration, not kernels.

**Admit MLX 0.32.4** because `nvfp4` and `mxfp8` are first-class dtypes there. That is what
makes the publisher's checkpoint a real arm rather than a re-quantization exercise.

**Admit both checkpoints as measured arms**, and record that they are not one model at two bit
widths. The official build keeps BF16 attention, embedding, head and draft, with NVFP4 experts
on layers 0–19 and MXFP8 on 20–23. The `oQ4e-mtp` build keeps the NVFP4 codes on layers 0–19 but
drops layers 20–23 to affine 4-bit and moves attention, embedding and head to affine 8-bit. An
absolute latency gap between the two is therefore a layout difference as much as a precision
difference, and any arm-to-arm claim has to be paired inside one window set.

**Defer `mlx-lm`.** No `inkling2_loop` on `main` at this revision, and taking the open pull
request now would put a second, unpinned implementation of the same architecture beside oMLX's
inside a single comparison. Revisit if it merges and the two can be cross-checked against each
other.

**Defer `Inkling-2-Mini-4bit`.** It ships no MTP draft, so a decode comparison against the
mtp-enabled arms is not apples-to-apples. It stays available as an explicit mtp-off control only
if the two mtp arms cannot be separated by the profile.

Admission is permission to try. Nothing here is evidence of a gain.

## Host facts measured while this review was open

- The two checkpoints are already cached, so the lane is not blocked on a download.
- `sudo -n` is unavailable for general commands on this host: only a fixed-argument
  `/usr/local/sbin/ane-powermetrics <interval_ms> <samples>` wrapper is passwordless, and every
  other `sudo -n` path is still refused. Energy measurement is therefore reachable through the
  wrapper and nowhere else.

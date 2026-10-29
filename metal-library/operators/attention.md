<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Attention and Q/K/V consumers

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [image-c011-complete-image-block](#image-c011-complete-image-block) | qwen_image21 | mlx, msl | adapt |
| [clef-vision-fused-rope-and-native-head-dim-sdpa](#clef-vision-fused-rope-and-native-head-dim-sdpa) | clef_flash | mlx, msl | reference |
| [image-fc25-dense-image-attention](#image-fc25-dense-image-attention) | qwen_image21 | mlx, msl | reference |

## image-c011-complete-image-block

image c011 complete image block

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Full image-path composition for32QwenImage2.1 blocks, affineQ4/group64 seven projections, BF16 activations,32x128heads. Accepts text K/V,mod1/mod2 and FP32RoPE arrays; this is a Python composition of custom MSL kernels and native MLXSDPA, not one whole-step mx.compile function.

- `enginetailor/models/qwen_image21/engine.py`: `create`, `create_model`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-complete-image-block`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## clef-vision-fused-rope-and-native-head-dim-sdpa

clef vision fused rope and native head dim sdpa

Family: `clef_flash`. Backend: mlx, msl. Reuse: `reference`.

Contract: Retained M4 branch only, not currentmain. Stock BF1627-block vision tower; fused q/kRoPE and forced fusedSDPA atnative head dim72 rather thanzero-pad80. Very shortvector-SDPA sequences unsupported; originalprocessor minimum patches matters.

- `metal-library/history/clef-vision-vis009/enginetailor/models/clef_flash/vis009.py.txt`: `_rope_program`, `_rope`, `_sdpa`, `create_vision`, `create`

Context and evidence: Source header reports a48-row imagewatch and stock-decoder paired evidence; not new qualification. Later vis014 ANE path can be inactive beside m4a012 due shared ANE byte accounting; preserve this counterexample. Source exists in Git branch, not physical main file.

Inspect metadata with `python -m orchestrate.metal_library show clef-vision-fused-rope-and-native-head-dim-sdpa`.

Evidence owners: `https://github.com/qhy991/EngineTailor/pull/106`.

## image-fc25-dense-image-attention

image fc25 dense image attention

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `reference`.

Contract: Upstream mflux attention with supplied dense projection weights. Reuse upstream fused Q/K norm/RoPE only when eligible, else original norm/RoPE; preserve text+image K/V concatenation, head reshape, SDPA scale and compute-to-stream precision conversion.

- `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/candidate/engine.py`: `_dense_image_attention`

Context and evidence: fc25 is an archived experimental snapshot distinct from current C011. The two-resolution exact-RGB exploratory measurements belong to the complete snapshot; stable gain and full qualification remain unverified, and no per-mechanism attribution is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-fc25-dense-image-attention`.

Evidence owners: `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md`.

## Related mechanisms with another primary function

- [image-c011-qk-projection-norm-rope](../operators/projection.md#image-c011-qk-projection-norm-rope)

- [image-c011-value-text-concat](../operators/projection.md#image-c011-value-text-concat)

- [qwen3-qkv-projection-fusion](../operators/projection.md#qwen3-qkv-projection-fusion)

- [qwen3-fixed-msl-qk-norm-rope](../operators/normalization.md#qwen3-fixed-msl-qk-norm-rope)

- [qwen3-tg32-msl-joint-qk-seam](../operators/normalization.md#qwen3-tg32-msl-joint-qk-seam)

- [tts-predictor-stock-rounding-qk-norm-rope](../operators/normalization.md#tts-predictor-stock-rounding-qk-norm-rope)

- [minicpm-explicit-state-decoder-block](../execution/graphs.md#minicpm-explicit-state-decoder-block)

- [minicpm-full-step-compiled-forward](../execution/graphs.md#minicpm-full-step-compiled-forward)

- [qwen3-m4-explicit-state-decoder-block](../execution/graphs.md#qwen3-m4-explicit-state-decoder-block)

- [tts-talker-block-compile](../execution/graphs.md#tts-talker-block-compile)

- [tts-talker-whole-step-compile](../execution/graphs.md#tts-talker-whole-step-compile)

- [minicpm-official-dspark-draft-network](../execution/speculation.md#minicpm-official-dspark-draft-network)

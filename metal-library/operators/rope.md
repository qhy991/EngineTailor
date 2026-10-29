<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# RoPE and positional transforms

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [d3-partial-half-split-rope](#d3-partial-half-split-rope) | d3lite | mlx, msl | direct |
| [qwen3-rope-cast-parity](#qwen3-rope-cast-parity) | qwen3 | mlx | adapt |
| [qwen3-rope-table-memoization](#qwen3-rope-table-memoization) | qwen3 | mlx | adapt |
| [qwen3-single-pass-msl-rope](#qwen3-single-pass-msl-rope) | qwen3 | mlx, msl | adapt |
| [asr-qk-qk-norm-rope](#asr-qk-qk-norm-rope) | qwen3_asr | mlx, msl | reference |

## d3-partial-half-split-rope

d3 partial half split rope

Family: `d3lite`. Backend: mlx, msl. Reuse: `direct`.

Contract: Float[B,H,T,D], int32 positions[B,T], FP32 inverse frequencies. Positive even rotary_dim<=D; rotates half-split pairs and copies unrotated tail.

- `enginetailor/models/d3lite/kernels.py`: `half_split_rope`

- `enginetailor/models/d3lite/native/rope_half_split.metal`: complete source

Context and evidence: Does not implement multimodal multi-axis positions. New target must preserve position producer and original cast/order contract.

Inspect metadata with `python -m orchestrate.metal_library show d3-partial-half-split-rope`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.

## qwen3-rope-cast-parity

qwen3 rope cast parity

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: NeoX half-split rotation, explicit BF16 cos/sin and rotate/multiply/add order; preserve partial dimensions, offset, base and scale.

- `enginetailor/models/mlx/runner.py`: `_oracle_ordered_rope`

- `enginetailor/models/mlx/m4/kernels.py`: `_oracle_ordered_rope`

- `enginetailor/models/mlx/variants.py`: `_variant_oracle_rope`, `_variant_oracle_norm_rope`

Context and evidence: RoPE-only remedy is source-reported rejected; the uniform norm+RoPE composition has separate historical evidence. Not a multimodal multi-axis position implementation.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-rope-cast-parity`.

Evidence owners: `recipes/cross-backend-norm-rope-cast-parity.md`.

## qwen3-rope-table-memoization

qwen3 rope table memoization

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Instance-owned position-only tables, dtype and maximum-row identity, growth granularity1024; request offset chooses rows, never memoize activations or question-dependent values.

- `enginetailor/models/mlx/runner.py`: `_cached_table_rope`

- `enginetailor/models/mlx/m4/kernels.py`: `_cached_table_rope`

- `enginetailor/models/mlx/variants.py`: `_variant_cached_rope_tables`, `_variant_cached_norm_rope`

Context and evidence: Source distinguishes ungated table-only isolation from historically gated joint norm/RoPE composition; table memory and lifetime must be repriced for each target.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-rope-table-memoization`.

Evidence owners: `recipes/parity-seam-table-memoization.md`.

## qwen3-single-pass-msl-rope

qwen3 single pass msl rope

Family: `qwen3`. Backend: mlx, msl. Reuse: `adapt`.

Contract: B1 NeoX BF16/128, prepared runner position tables, captured fallback for unsupported geometry.

- `enginetailor/models/mlx/fusion_kernels.py`: `_rope_kernel`, `parity_rope`

Context and evidence: Retained experimental source; not proof of an independently admitted new end-to-end selection.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-single-pass-msl-rope`.

Evidence owners: `enginetailor/models/mlx/fusion_kernels.py`, `runs/m4-joint-qk-norm-rope/RESULT.md`.

## asr-qk-qk-norm-rope

msl_qk_norm_rope

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-8045e5e5/enginetailor/models/qwen3_asr/msl_qk_norm_rope.py.txt`: `_kernel`, `qk_norm_rope`

Context and evidence: BF16 decode Q/K norm-RoPE M1 with native fullKV and capacity256/512. Reported quality/control/semantics passed; exploratory timing mixed, no gain admission inferred. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-qk-qk-norm-rope`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/8045e5e54deb02986121fb705dc7173b184920dd/enginetailor/models/qwen3_asr/msl_qk_norm_rope.py`.

## Related mechanisms with another primary function

- [image-c011-qk-projection-norm-rope](../operators/projection.md#image-c011-qk-projection-norm-rope)

- [minicpm-local-compile-and-position-tables](../operators/normalization.md#minicpm-local-compile-and-position-tables)

- [minicpm-reference-cast-boundaries](../operators/normalization.md#minicpm-reference-cast-boundaries)

- [qwen3-compiled-parity-seams](../operators/normalization.md#qwen3-compiled-parity-seams)

- [qwen3-fixed-msl-qk-norm-rope](../operators/normalization.md#qwen3-fixed-msl-qk-norm-rope)

- [qwen3-tg32-msl-joint-qk-seam](../operators/normalization.md#qwen3-tg32-msl-joint-qk-seam)

- [tts-predictor-stock-rounding-qk-norm-rope](../operators/normalization.md#tts-predictor-stock-rounding-qk-norm-rope)

- [clef-vision-fused-rope-and-native-head-dim-sdpa](../operators/attention.md#clef-vision-fused-rope-and-native-head-dim-sdpa)

- [image-fc25-dense-image-attention](../operators/attention.md#image-fc25-dense-image-attention)

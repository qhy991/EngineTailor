<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# KV, state and memory ownership

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [clef-allocator-cache-limit-policy](#clef-allocator-cache-limit-policy) | clef_flash | mlx | adapt |
| [mlx-session-lazy-graph-state-ownership](#mlx-session-lazy-graph-state-ownership) | qwen3 | mlx | adapt |
| [tts-reference-residual-vq-addition](#tts-reference-residual-vq-addition) | qwen3_tts | mlx | adapt |
| [image-fc25-block-scope-weight-lifetime](#image-fc25-block-scope-weight-lifetime) | qwen_image21 | mlx | reference |

## clef-allocator-cache-limit-policy

clef allocator cache limit policy

Family: `clef_flash`. Backend: mlx. Reuse: `adapt`.

Contract: Sets MLX cache limit to1GiB atengine load. This controls allocator caching, not total process/CoreML residency or an exact peak guarantee.

- `enginetailor/models/clef_flash/engine.py`: `load`

Context and evidence: Historical first task FAIL remains FAIL; later independent reassessment recorded ENABLE. Do not generalize one cache setting or the later label to other hardware/workloads.

Inspect metadata with `python -m orchestrate.metal_library show clef-allocator-cache-limit-policy`.

Evidence owners: `runs/clef-mlx-cache-1g-v2/RESULT.md`, `runs/clef-cache-1g-reassessment-v3/RESULT.md`, `enginetailor/models/clef_flash/engine.py`.

## mlx-session-lazy-graph-state-ownership

mlx session lazy graph state ownership

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: One fresh cache per request; chunk-prefill then final-token geometry, explicitly evaluate prediction and cache state before synchronization/scalar retirement.

- `enginetailor/models/mlx/runtime.py`: `MlxSession`, `MlxSession.append_logits`, `MlxSession.materialize_logits`, `MlxSession.top1`

- `enginetailor/models/mlx/m4/runtime.py`: `MlxSession`, `MlxSession.append_logits`, `MlxSession.top1`

Context and evidence: Infrastructure/source reference for scheduling and valid timing boundaries; no separate optimization result is assigned to the whole session wrapper.

Inspect metadata with `python -m orchestrate.metal_library show mlx-session-lazy-graph-state-ownership`.

Evidence owners: `enginetailor/models/mlx/runtime.py`, `enginetailor/models/mlx/m4/runtime.py`.

## tts-reference-residual-vq-addition

tts reference residual vq addition

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: Residual VQ uses zeros_like(first)+first and sequential additions, preserving codebook lookup dtype and BF16 intermediate rounding.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `apply_reference_seams`

Context and evidence: Requires original rvq_first/rvq_rest .vq object layout; not a free-standing arbitrary quantizer implementation.

Inspect metadata with `python -m orchestrate.metal_library show tts-reference-residual-vq-addition`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## image-fc25-block-scope-weight-lifetime

image fc25 block scope weight lifetime

Family: `qwen_image21`. Backend: mlx. Reuse: `reference`.

Contract: Retain per-request compiled output-block list only inside upstream inference_projections context; clear before/after. Use the original image path for unsupported shapes/blocks, evaluate each block before releasing temporary decoded arrays, preserve upstream step schedule.

- `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/candidate/engine.py`: `StreamingOutputTransformer._stream_image_forward`, `StreamingOutputTransformer.inference_projections`

Context and evidence: fc25 is an archived experimental snapshot distinct from current C011. The two-resolution exact-RGB exploratory measurements belong to the complete snapshot; stable gain and full qualification remain unverified, and no per-mechanism attribution is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-fc25-block-scope-weight-lifetime`.

Evidence owners: `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md`.

## Related mechanisms with another primary function

- [clef-q4-decode-layout-and-gpu-mlp](../operators/projection.md#clef-q4-decode-layout-and-gpu-mlp)

- [d3-fp16-projection-copy-lifetime](../operators/projection.md#d3-fp16-projection-copy-lifetime)

- [image-c011-output-with-next-weight-decode](../operators/projection.md#image-c011-output-with-next-weight-decode)

- [image-fc25-block-local-dense-weights](../operators/projection.md#image-fc25-block-local-dense-weights)

- [minicpm-padded-batched-m1-projections](../operators/projection.md#minicpm-padded-batched-m1-projections)

- [qwen3-gate-up-fusion-and-weight-release](../operators/projection.md#qwen3-gate-up-fusion-and-weight-release)

- [minicpm-packed-residual-rmsnorm](../operators/normalization.md#minicpm-packed-residual-rmsnorm)

- [tts-reference-codec-rmsnorm-cast](../operators/normalization.md#tts-reference-codec-rmsnorm-cast)

- [qwen3-rope-table-memoization](../operators/rope.md#qwen3-rope-table-memoization)

- [clef-packed-lookahead-eight-lane-gdn](../operators/gdn.md#clef-packed-lookahead-eight-lane-gdn)

- [d3-gdn-recurrence](../operators/gdn.md#d3-gdn-recurrence)

- [d3-vendored-gdn-stock-reference](../operators/gdn.md#d3-vendored-gdn-stock-reference)

- [tts-reference-first-codec-convolution](../operators/convolution.md#tts-reference-first-codec-convolution)

- [clef-m4-fused-gpu-ane-handoff-and-merge](../operators/mlp.md#clef-m4-fused-gpu-ane-handoff-and-merge)

- [clef-ane-load-time-program-cache-and-sealing](../execution/graphs.md#clef-ane-load-time-program-cache-and-sealing)

- [d3-layer-and-whole-forward-compilation](../execution/graphs.md#d3-layer-and-whole-forward-compilation)

- [minicpm-explicit-state-decoder-block](../execution/graphs.md#minicpm-explicit-state-decoder-block)

- [minicpm-full-step-compiled-forward](../execution/graphs.md#minicpm-full-step-compiled-forward)

- [qwen3-m4-explicit-state-decoder-block](../execution/graphs.md#qwen3-m4-explicit-state-decoder-block)

- [tts-predictor-fifteen-step-compile](../execution/graphs.md#tts-predictor-fifteen-step-compile)

- [tts-talker-block-compile](../execution/graphs.md#tts-talker-block-compile)

- [tts-talker-whole-step-compile](../execution/graphs.md#tts-talker-whole-step-compile)

- [tts-whole-codec-frame-compile](../execution/graphs.md#tts-whole-codec-frame-compile)

- [minicpm-official-dspark-accept-verify-schedule](../execution/speculation.md#minicpm-official-dspark-accept-verify-schedule)

- [minicpm-tapped-causal-block-and-prefix-rollback](../execution/speculation.md#minicpm-tapped-causal-block-and-prefix-rollback)

- [clef-prefill-specialization-with-stock-fallback](../execution/scheduling.md#clef-prefill-specialization-with-stock-fallback)

- [qwen3-m4-lazy-prefix-prefill](../execution/scheduling.md#qwen3-m4-lazy-prefix-prefill)

- [qwen3-token-lookahead-kv-presizing](../execution/scheduling.md#qwen3-token-lookahead-kv-presizing)

- [tts-nonstreaming-prefix-and-frame-schedule](../execution/scheduling.md#tts-nonstreaming-prefix-and-frame-schedule)

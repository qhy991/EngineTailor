<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Projection and quantization

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [clef-m4-mpp-projection-gemm](#clef-m4-mpp-projection-gemm) | clef_flash | mlx, msl | adapt |
| [clef-q4-decode-layout-and-gpu-mlp](#clef-q4-decode-layout-and-gpu-mlp) | clef_flash | mlx, msl | adapt |
| [clef-steel-projection-split-and-width-two-mapping](#clef-steel-projection-split-and-width-two-mapping) | clef_flash | mlx, msl | adapt |
| [d3-fp16-projection-copy-lifetime](#d3-fp16-projection-copy-lifetime) | d3lite | mlx | adapt |
| [minicpm-padded-batched-m1-projections](#minicpm-padded-batched-m1-projections) | minicpm | mlx | adapt |
| [qwen3-gate-up-fusion-and-weight-release](#qwen3-gate-up-fusion-and-weight-release) | qwen3 | mlx | adapt |
| [qwen3-m-scoped-w8-projections](#qwen3-m-scoped-w8-projections) | qwen3 | mlx | adapt |
| [qwen3-qkv-projection-fusion](#qwen3-qkv-projection-fusion) | qwen3 | mlx | adapt |
| [qwen3-w8-tied-embedding-lmhead](#qwen3-w8-tied-embedding-lmhead) | qwen3 | mlx | adapt |
| [qwen3-w8-transformer-projections](#qwen3-w8-transformer-projections) | qwen3 | mlx | adapt |
| [tts-predictor-fused-projection-swiglu-m2](#tts-predictor-fused-projection-swiglu-m2) | qwen3_tts | mlx, msl | adapt |
| [tts-predictor-row4-packed-m1](#tts-predictor-row4-packed-m1) | qwen3_tts | mlx, msl | adapt |
| [tts-reference-biased-projection](#tts-reference-biased-projection) | qwen3_tts | mlx | adapt |
| [image-c011-gate-proj-packing](#image-c011-gate-proj-packing) | qwen_image21 | mlx, msl | adapt |
| [image-c011-mlp-down-gated-residual](#image-c011-mlp-down-gated-residual) | qwen_image21 | mlx, msl | adapt |
| [image-c011-mpp-swiglu](#image-c011-mpp-swiglu) | qwen_image21 | mlx, msl | adapt |
| [image-c011-output-with-next-weight-decode](#image-c011-output-with-next-weight-decode) | qwen_image21 | mlx, msl | adapt |
| [image-c011-qk-projection-norm-rope](#image-c011-qk-projection-norm-rope) | qwen_image21 | mlx, msl | adapt |
| [image-c011-value-text-concat](#image-c011-value-text-concat) | qwen_image21 | mlx, msl | adapt |
| [asr-down-input-shared-body](#asr-down-input-shared-body) | qwen3_asr | mlx, msl | reference |
| [asr-down-input-shared-header](#asr-down-input-shared-header) | qwen3_asr | mlx, msl | reference |
| [asr-down-input-unshared-body](#asr-down-input-unshared-body) | qwen3_asr | mlx, msl | reference |
| [asr-down-input-unshared-header](#asr-down-input-unshared-header) | qwen3_asr | mlx, msl | reference |
| [asr-down-prefetch2](#asr-down-prefetch2) | qwen3_asr | mlx, msl | reference |
| [asr-down-splitk4](#asr-down-splitk4) | qwen3_asr | mlx, msl | reference |
| [asr-down-tm2](#asr-down-tm2) | qwen3_asr | mlx, msl | reference |
| [asr-down-tm8](#asr-down-tm8) | qwen3_asr | mlx, msl | reference |
| [asr-encoder-fc1-fragments](#asr-encoder-fc1-fragments) | qwen3_asr | mlx, msl | reference |
| [asr-encoder-fc1-lut](#asr-encoder-fc1-lut) | qwen3_asr | mlx, msl | reference |
| [asr-encoder-fc2-residual](#asr-encoder-fc2-residual) | qwen3_asr | mlx, msl | reference |
| [asr-encoder-oproj-residual](#asr-encoder-oproj-residual) | qwen3_asr | mlx, msl | reference |
| [asr-encoder-qkv](#asr-encoder-qkv) | qwen3_asr | mlx, msl | reference |
| [asr-gateup-simd-split](#asr-gateup-simd-split) | qwen3_asr | mlx, msl | reference |
| [asr-head-interleaved](#asr-head-interleaved) | qwen3_asr | mlx, msl | reference |
| [asr-head-prefetch2](#asr-head-prefetch2) | qwen3_asr | mlx, msl | reference |
| [asr-head-tm2](#asr-head-tm2) | qwen3_asr | mlx, msl | reference |
| [asr-head-top1](#asr-head-top1) | qwen3_asr | mlx, msl | reference |
| [asr-norm-gateup](#asr-norm-gateup) | qwen3_asr | mlx, msl | reference |
| [asr-oproj-residual](#asr-oproj-residual) | qwen3_asr | mlx, msl | reference |
| [asr-position-trim](#asr-position-trim) | qwen3_asr | mlx, msl | reference |
| [asr-prefill-bf16](#asr-prefill-bf16) | qwen3_asr | mlx, msl | reference |
| [asr-prefill-down](#asr-prefill-down) | qwen3_asr | mlx, msl | reference |
| [asr-prefill-gateup](#asr-prefill-gateup) | qwen3_asr | mlx, msl | reference |
| [asr-prefill-silu](#asr-prefill-silu) | qwen3_asr | mlx, msl | reference |
| [asr-text-prefill-qkv](#asr-text-prefill-qkv) | qwen3_asr | mlx, msl | reference |
| [image-fc25-block-local-dense-weights](#image-fc25-block-local-dense-weights) | qwen_image21 | mlx, msl | reference |
| [image-fc25-wide-mpp-projection](#image-fc25-wide-mpp-projection) | qwen_image21 | mlx, msl | reference |

## clef-m4-mpp-projection-gemm

clef m4 mpp projection gemm

Family: `clef_flash`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Metal4 MPP matmul2d with metal_tensor descriptors,64x64x64 tiles,4 SIMD groups, cooperative accumulator store to correctly aligned threadgroup FP32 scratch. FP16 inputs/weights and BF16 outputs; installed SDK operand APIs and barriers are part of ABI.

- `enginetailor/models/clef_flash/m4a012.py`: `_g20_linear`, `_single_linear`, `create_linear`, `_MPP_HEADER`, `_MPP_BODY`, `_MPP_SOURCE`, `_MPP_HI_SOURCE`

Context and evidence: M4-only in current configured frontier. Do not compile this merely because source is visible; M1Pro and other SDKs require an explicitly qualified alternative.

Inspect metadata with `python -m orchestrate.metal_library show clef-m4-mpp-projection-gemm`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`, `recipes/metal-mpp-cooperative-operand-contract.md`.

## clef-q4-decode-layout-and-gpu-mlp

clef q4 decode layout and gpu mlp

Family: `clef_flash`. Backend: mlx, msl. Reuse: `adapt`.

Contract: AffineQ4 group64 packed words/scales/biases. Half-precision decoded layouts, padded64-row inputs, original MLX affine dequant expression, BF16 model boundary. Fixed Clef widths/tiling require tail and layout review on another model.

- `enginetailor/models/clef_flash/a04.py`: `_c14_create_mlp`, `_DOWN_DECODE_SOURCE`, `_MLP_DECODE_SOURCE`, `_PAD_SOURCE`

- `enginetailor/models/clef_flash/m4a012.py`: `_c14_create_mlp`

Context and evidence: A04 GPU share decodes each call; M4 successor caches selected FP16 up/down matrices during install. Preserve the different weight lifetimes rather than treating the two wrappers as one portfolio.

Inspect metadata with `python -m orchestrate.metal_library show clef-q4-decode-layout-and-gpu-mlp`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## clef-steel-projection-split-and-width-two-mapping

clef steel projection split and width two mapping

Family: `clef_flash`. Backend: mlx, msl. Reuse: `adapt`.

Contract: FP16 GEMM inputs/decoded Q4 weights, FP32 accumulators, BF16 projection outputs. Projection sites choose wn2 versus ordinary mapping; k/v use full-width decode while q/o/GDN sites may use halves. Original grid assumes aligned K/N and padded64 rows.

- `enginetailor/models/clef_flash/a04.py`: `_g20_linear`, `_single_linear`, `create_linear`, `_GEMM_SOURCE`, `_WN2_SOURCE`, `_WN2_HI_SOURCE`, `_GEMM_HI_SOURCE`, `_PROJ_DECODE_SOURCE`

Context and evidence: High-half input ordering intentionally schedules its decode after the low-half GEMM through MLX tape dependencies. Embedded Steel and source headers are required assets; adaptation must not silently reorder the arithmetic or change tails.

Inspect metadata with `python -m orchestrate.metal_library show clef-steel-projection-split-and-width-two-mapping`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## d3-fp16-projection-copy-lifetime

d3 fp16 projection copy lifetime

Family: `d3lite`. Backend: mlx. Reuse: `adapt`.

Contract: One evaluated F16 weight-copy portfolio shared by all arms of a Model instance, reject nonfinite conversion before measurement. Activations convert to F16 for matmul and results round to BF16.

- `enginetailor/models/d3lite/engine.py`: `Model.f16_weights`, `Arm._linear`, `load`

Context and evidence: Changes arithmetic and residency. Do not copy without conversion counts, memory accounting, own-model quality and production-boundary measurement.

Inspect metadata with `python -m orchestrate.metal_library show d3-fp16-projection-copy-lifetime`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.

## minicpm-padded-batched-m1-projections

minicpm padded batched m1 projections

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: Nested project_rows pads owned [rows,K] storage to K+1, exposes noncontiguous batched [rows,1,K] views, shares weight view; only tapped multi-row path; all pad/view/copy cost stays in consumer.

- `enginetailor/models/minicpm/candidate.py`: `LocalSeams.step_call`, `LocalSeams.verify`

Context and evidence: Preserves native single-row GEMV arithmetic by preventing M8 folding, not a generic batch speedup. Default DSpark remains manual OFF even where a source pair was admitted.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-padded-batched-m1-projections`.

Evidence owners: `recipes/mlx-padded-batch-retains-m1-projection-reduction.md`, `runs/minicpm-dspark-batched-m1-projections/RESULT.md`.

## qwen3-gate-up-fusion-and-weight-release

qwen3 gate up fusion and weight release

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Concatenate gate/up on output rows; materialize once, delete redundant BF16 halves only when their ownership/rollback is no longer needed; keep SwiGLU and down projection.

- `enginetailor/models/mlx/runner.py`: `_fused_gate_up_mlp`

- `enginetailor/models/mlx/candidate_gemv_projection.py`: `install`

- `enginetailor/models/mlx/variants.py`: `_variant_cached_norm_rope_gate_up`

Context and evidence: Runner describes historical accepted composition plus a bounded resident-memory reduction, not an independently attributed steady-state speedup. Same fusion did not hold M4 paired admission; preserve the different target results.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-gate-up-fusion-and-weight-release`.

Evidence owners: `recipes/projection-weight-fusion.md`, `runs/m4-projection-fusion/RESULT.md`, `enginetailor/models/mlx/runner.py`.

## qwen3-m-scoped-w8-projections

qwen3 m scoped w8 projections

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Hold BF16 and packed weights; M==1 takes W8, larger M takes BF16; scope both Linear calls and fused gate/up MLP, preserve group size and transformed-weight ownership.

- `enginetailor/models/mlx/candidate_w8_scoped.py`: `_tokens_in_forward`, `_packed_from`, `_attach_packed`, `_attach_fused_gate_up`, `_make_scoped_linear_call`, `_make_scoped_gate_up_mlp`, `_assert_scoped_dispatch`, `install`

- `enginetailor/models/mlx/runner.py`: `_install_scoped_w8_projections`

Context and evidence: Historical source reports admitted composition and extra memory from dual residency. M is real tokens per forward, not a prefill/decode label alone.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-m-scoped-w8-projections`.

Evidence owners: `recipes/weight-only-w8-scoped-by-m-metal.md`.

## qwen3-qkv-projection-fusion

qwen3 qkv projection fusion

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Memoize concatenated q/k/v weights and split QKV output; preserve GQA reshape, q/k norms, RoPE offset, cache update and public SDPA. The short-context selector is fixed to128 in this retained variant.

- `enginetailor/models/mlx/runner.py`: `_fused_qkv_attention`

- `enginetailor/models/mlx/variants.py`: `_variant_fused_qkv_all`, `_variant_fused_qkv_gate_up_all`, `_variant_fused_qkv_short_context`

Context and evidence: Retained variants report universal QKV and QKV+gate/up quality rejection; the short-context composition is explicitly gate-tailored rather than a neutral default. M4 report rejects its paired gain. Availability is not admission.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-qkv-projection-fusion`.

Evidence owners: `recipes/projection-weight-fusion.md`, `runs/m4-projection-fusion/RESULT.md`.

## qwen3-w8-tied-embedding-lmhead

qwen3 w8 tied embedding lmhead

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: The same table serves token lookup and logits projection; prove lookup and as_linear hit the same packed parameters; install scoped transformer roles first.

- `enginetailor/models/mlx/candidate_w8_lmhead.py`: `table_group_size`, `_tied_embedding`, `_assert_table_quantization_faithful`, `_quantize_tied_table`, `install`

- `enginetailor/models/mlx/runner.py`: `_install_w8_lmhead_table`

Context and evidence: A model-wide precision change, not an isolated output-head optimization. Historical Qwen source results do not justify quantizing another model table without its own gate.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-w8-tied-embedding-lmhead`.

Evidence owners: `recipes/weight-only-w8-scoped-by-m-metal.md`.

## qwen3-w8-transformer-projections

qwen3 w8 transformer projections

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Affine weight-only8-bit, source group-size policy, packed weight/scales/biases consistency; covers q/k/v/o, fused gate/up and down; tied table excluded in this stage.

- `enginetailor/models/mlx/candidate_w8_transformer.py`: `quant_group_size`, `_quantize_linear`, `_quantize_fused_gate_up`, `_make_w8_linear_call`, `_make_w8_gate_up_mlp`, `_assert_quantized_matmul_consistent`, `install`

Context and evidence: Unscoped source reports a prefill penalty despite decode benefits. Candidate installs the prior accepted seams/fusion first so A/B does not compare different starting portfolios.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-w8-transformer-projections`.

Evidence owners: `recipes/weight-only-w8-scoped-by-m-metal.md`.

## tts-predictor-fused-projection-swiglu-m2

tts predictor fused projection swiglu m2

Family: `qwen3_tts`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed BF16 M2 hidden1024/intermediate3072; M2 fused gate/up+SwiGLU, then original down matmul. Kernel run chooses non-M1 branch but qualification is only M in{1,2}.

- `experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py`: `_fused_projection_swiglu`, `run`

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `install_944`

Context and evidence: This is one part of k944 bundle; do not assign whole-bundle E2E gain to this M2 component separately.

Inspect metadata with `python -m orchestrate.metal_library show tts-predictor-fused-projection-swiglu-m2`.

Evidence owners: `experiments/qwen3_tts_m4_e2e/RESULT.md`, `experiments/qwen-tts-predictor-mlp-m4-10h-v2-20261014/RESULT.md`.

## tts-predictor-row4-packed-m1

tts predictor row4 packed m1

Family: `qwen3_tts`. Backend: mlx, msl. Reuse: `adapt`.

Contract: B1 BF16 M1 hidden1024/intermediate3072; gate/up rows packed in groups of4, down[1024,3072] row4 packed contiguous once, explicit lane reduction and compiled prepared call; applies at five Predictor MLPs.

- `experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py`: `_run_prepared_m1`, `prepare_benchmark`

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `install_944`

Context and evidence: k944 is a source-reported confirmed M4 operator frontier; final research E2E trial on8utterances reports exact outputs and about1.7% gain, but explicitly not the registered full TTS quality gate. Whole-model default/admission must not be inferred.

Inspect metadata with `python -m orchestrate.metal_library show tts-predictor-row4-packed-m1`.

Evidence owners: `experiments/qwen3_tts_m4_e2e/RESULT.md`, `experiments/qwen-tts-predictor-mlp-m4-10h-v2-20261014/RESULT.md`.

## tts-reference-biased-projection

tts reference biased projection

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: small_to_mtp_projection retains original BF16 stored weight/bias; FP32 operands, addmm+bias, one final cast for every shape.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `apply_reference_seams`

Context and evidence: Derived FP32 operands are formed inside the call; no weight-cast hoisting or performance benefit is asserted.

Inspect metadata with `python -m orchestrate.metal_library show tts-reference-biased-projection`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## image-c011-gate-proj-packing

image c011 gate proj packing

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed affineQ4/group64 gate and projection arrays:24576x512 packed words and24576x64 BF16 scales/biases; interleave32-row groups and evaluate prepared arrays once. It retains a packed copy beside original arrays.

- `enginetailor/models/qwen_image21/engine.py`: `_pack_gate_proj`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-gate-proj-packing`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## image-c011-mlp-down-gated-residual

image c011 mlp down gated residual

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed12288->4096 affineQ4/group64 projection; BF16[1,T,K], T multiple64 in64..4096. Preserve BF16 GEMM,tanh,product rounding before residual addition and caller-contiguous input.

- `enginetailor/models/qwen_image21/engine.py`: `_residual_output`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-mlp-down-gated-residual`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## image-c011-mpp-swiglu

image c011 mpp swiglu

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: MLX custom MSL/Metal4MPP64x64x64; BF16[1,T,K] and decoded packed gate/proj weights; T in64..4096 and multiple64. SwiGLU arithmetic/rounding is part of the epilogue contract.

- `enginetailor/models/qwen_image21/engine.py`: `_swiglu`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-mpp-swiglu`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## image-c011-output-with-next-weight-decode

image c011 output with next weight decode

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed4096->4096 output projection. In-call affineQ4 dequantization feeds BF16 MPP; output tile groups also decode packed gate/proj Q4 into next-consumer BF16 weights. Caller must retain returned decoded weight until the SwiGLU consumer finishes.

- `enginetailor/models/qwen_image21/engine.py`: `_output_projection`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-output-with-next-weight-decode`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## image-c011-qk-projection-norm-rope

image c011 qk projection norm rope

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed Q/K4096 projections,32heads of128, per-head norm weights and epsilon1e-6. MPP64x128x64 integrates head-wide normalization, RoPE and optional text-key concatenation; BF16 activations with FP32 cosine/sine.

- `enginetailor/models/qwen_image21/engine.py`: `_qk_projections`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-qk-projection-norm-rope`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## image-c011-value-text-concat

image c011 value text concat

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed4096->4096 value projection into B1/H32/D128 heads; fuse image-value layout and text-value concatenation. Text KV and image rows share BF16 storage and exact attention order.

- `enginetailor/models/qwen_image21/engine.py`: `_value`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-value-text-concat`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## asr-down-input-shared-body

shared-body

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-b8cc518c/research/qwen3-asr-apxinf/fragments/shared-body.metal.txt`: complete source

Context and evidence: Decode down-input SwiGLU shared/unshared fragments, B1/M1 K6144 N2048. Header/body depend on MLX-generated ABI/BF16 helpers, not complete standalone Metal translation units. Collection README says STOP_INCOMPLETE, local numerics only, A/A failed and A/B notrun. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-input-shared-body`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/b8cc518cd4e6618750749efe00f16ba49b54aab9/research/qwen3-asr-apxinf/fragments/shared-body.metal`.

## asr-down-input-shared-header

shared-header

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-b8cc518c/research/qwen3-asr-apxinf/fragments/shared-header.metal.txt`: complete source

Context and evidence: Decode down-input SwiGLU shared/unshared fragments, B1/M1 K6144 N2048. Header/body depend on MLX-generated ABI/BF16 helpers, not complete standalone Metal translation units. Collection README says STOP_INCOMPLETE, local numerics only, A/A failed and A/B notrun. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-input-shared-header`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/b8cc518cd4e6618750749efe00f16ba49b54aab9/research/qwen3-asr-apxinf/fragments/shared-header.metal`.

## asr-down-input-unshared-body

unshared-body

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-b8cc518c/research/qwen3-asr-apxinf/fragments/unshared-body.metal.txt`: complete source

Context and evidence: Decode down-input SwiGLU shared/unshared fragments, B1/M1 K6144 N2048. Header/body depend on MLX-generated ABI/BF16 helpers, not complete standalone Metal translation units. Collection README says STOP_INCOMPLETE, local numerics only, A/A failed and A/B notrun. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-input-unshared-body`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/b8cc518cd4e6618750749efe00f16ba49b54aab9/research/qwen3-asr-apxinf/fragments/unshared-body.metal`.

## asr-down-input-unshared-header

unshared-header

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-b8cc518c/research/qwen3-asr-apxinf/fragments/unshared-header.metal.txt`: complete source

Context and evidence: Decode down-input SwiGLU shared/unshared fragments, B1/M1 K6144 N2048. Header/body depend on MLX-generated ABI/BF16 helpers, not complete standalone Metal translation units. Collection README says STOP_INCOMPLETE, local numerics only, A/A failed and A/B notrun. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-input-unshared-header`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/b8cc518cd4e6618750749efe00f16ba49b54aab9/research/qwen3-asr-apxinf/fragments/unshared-header.metal`.

## asr-down-prefetch2

Candidate K6144 down GEMV with two-block loads and native accumulation order.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate K6144 down GEMV with two-block loads and native accumulation order.

The BM4/TM4/TN4 mapping follows MLX 0.31.2 at commit
68cf2fddd8de5edd8ab3d926391772b2e2cedad8. The original model owns weights.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_down_prefetch2.py.txt`: `make_down_prefetch2`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-prefetch2`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_down_prefetch2.py`.

## asr-down-splitk4

Fixed candidate BF16 K6144 down GEMV with four FP32 K partitions.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Fixed candidate BF16 K6144 down GEMV with four FP32 K partitions.

Each partition retains the BM4/TM4/TN4 scalar mapping from MLX 0.31.2,
commit 68cf2fddd8de5edd8ab3d926391772b2e2cedad8. Partitioning changes
FP32 summation order. The caller owns the original weight and residual.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_down_splitk4.py.txt`: `make_down_splitk4`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-splitk4`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_down_splitk4.py`.

## asr-down-tm2

Candidate-only BF16 down GEMV with two output rows per SIMD lane.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate-only BF16 down GEMV with two output rows per SIMD lane.

The native per-row reduction follows MLX 0.31.2, commit
68cf2fddd8de5edd8ab3d926391772b2e2cedad8, gemv.metal. Only the
output work per thread changes. The caller retains the residual addition.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_down_tm2.py.txt`: `make_down_tm2`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-tm2`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_down_tm2.py`.

## asr-down-tm8

Candidate-only BF16 down GEMV with eight output rows per SIMD lane.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate-only BF16 down GEMV with eight output rows per SIMD lane.

The native per-row reduction follows MLX 0.31.2, commit
68cf2fddd8de5edd8ab3d926391772b2e2cedad8, gemv.metal. Only the
output work per thread changes. The caller retains the residual addition.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_down_tm8.py.txt`: `make_down_tm8`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-down-tm8`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_down_tm8.py`.

## asr-encoder-fc1-fragments

Candidate audio fc1/GELU with native-style float2 fragment storage.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate audio fc1/GELU with native-style float2 fragment storage.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_encoder_fc1_fragments.py.txt`: `make_encoder_fc1_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-encoder-fc1-fragments`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_encoder_fc1_fragments.py`.

## asr-encoder-fc1-lut

Candidate audio fc1 with an exact native BF16-domain GELU lookup.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate audio fc1 with an exact native BF16-domain GELU lookup.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_encoder_fc1_lut.py.txt`: `make_encoder_fc1_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-encoder-fc1-lut`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_encoder_fc1_lut.py`.

## asr-encoder-fc2-residual

Native-order audio split-K fc2 with rounded bias/residual epilogue.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Native-order audio split-K fc2 with rounded bias/residual epilogue.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_encoder_fc2_residual.py.txt`: `make_encoder_fc2_residual`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-encoder-fc2-residual`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_encoder_fc2_residual.py`.

## asr-encoder-oproj-residual

Native-order audio split-K output projection with rounded bias/residual epilogue.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Native-order audio split-K output projection with rounded bias/residual epilogue.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_encoder_oproj_residual.py.txt`: `make_encoder_oproj_residual`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-encoder-oproj-residual`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_encoder_oproj_residual.py`.

## asr-encoder-qkv

Separate-owner audio QKV with native-order split-K and three contiguous outputs.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Separate-owner audio QKV with native-order split-K and three contiguous outputs.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_encoder_qkv.py.txt`: `make_encoder_qkv`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-encoder-qkv`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_encoder_qkv.py`.

## asr-gateup-simd-split

Candidate BF16 gate/up producer with one projection per SIMD group.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate BF16 gate/up producer with one projection per SIMD group.

K traversal and BF16 activation rounding follow MLX 0.31.2 at
68cf2fddd8de5edd8ab3d926391772b2e2cedad8. Original modules own the weights.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_gateup_simd_split.py.txt`: `make_gateup_simd_split`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-gateup-simd-split`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_gateup_simd_split.py`.

## asr-head-interleaved

Full BF16 tied-head GEMV with interleaved SIMD row ownership.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Full BF16 tied-head GEMV with interleaved SIMD row ownership.

MLX 0.31.2 native BM8/TM4/TN4 arithmetic is preserved per output row.
Only the assignment of the 32 group rows to eight SIMD groups changes.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_head_interleaved.py.txt`: `make_head_interleaved`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-head-interleaved`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_head_interleaved.py`.

## asr-head-prefetch2

Candidate K2048 tied-head GEMV with two-block loads and native accumulation order.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate K2048 tied-head GEMV with two-block loads and native accumulation order.

The BM8/TM4/TN4 mapping follows MLX 0.31.2 at commit
68cf2fddd8de5edd8ab3d926391772b2e2cedad8. The original model owns weights.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_head_prefetch2.py.txt`: `make_head_prefetch2`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-head-prefetch2`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_head_prefetch2.py`.

## asr-head-tm2

BF16 tied-head GEMV with two rows per SIMD and native K/reduction order.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: BF16 tied-head GEMV with two rows per SIMD and native K/reduction order.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_head_tm2.py.txt`: `make_head_tm2`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-head-tm2`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_head_tm2.py`.

## asr-head-top1

Candidate tied-head selection with BF16 rounding before maximum reduction.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate tied-head selection with BF16 rounding before maximum reduction.

The GEMV mapping follows MLX 0.31.2 commit
68cf2fddd8de5edd8ab3d926391772b2e2cedad8: BM8, TM4, TN4, TG256.
The original embedding remains the sole weight owner.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_head_top1.py.txt`: `make_head_top1`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-head-top1`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_head_top1.py`.

## asr-norm-gateup

BF16 decode RMSNorm and gate/up fusion with original parameter owners.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: BF16 decode RMSNorm and gate/up fusion with original parameter owners.

Reduction and rounding follow MLX 0.31.2 at
68cf2fddd8de5edd8ab3d926391772b2e2cedad8.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_norm_gateup.py.txt`: `make_norm_gateup`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-norm-gateup`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_norm_gateup.py`.

## asr-oproj-residual

K2048 BF16 attention projection with the rounded residual epilogue.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: K2048 BF16 attention projection with the rounded residual epilogue.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_oproj_residual.py.txt`: `make_oproj_residual`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-oproj-residual`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_oproj_residual.py`.

## asr-position-trim

Fuse BF16 positional addition and collection of full chunks plus a tail.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Fuse BF16 positional addition and collection of full chunks plus a tail.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_position_trim.py.txt`: `make_position_trim`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-position-trim`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_position_trim.py`.

## asr-prefill-bf16

Candidate prefill gate/up GEMM with BF16 staging and FP32 fragments.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate prefill gate/up GEMM with BF16 staging and FP32 fragments.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_prefill_bf16.py.txt`: `make_prefill_gateup`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-prefill-bf16`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_prefill_bf16.py`.

## asr-prefill-down

Short-prefill split-K down/residual with serpentine MMA issue order.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Short-prefill split-K down/residual with serpentine MMA issue order.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_prefill_down.py.txt`: `make_prefill_down_residual`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-prefill-down`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_prefill_down.py`.

## asr-prefill-gateup

Candidate prefill gate/up GEMM with shared input tiles and BF16 epilogue.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate prefill gate/up GEMM with shared input tiles and BF16 epilogue.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_prefill_gateup.py.txt`: `make_prefill_gateup`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-prefill-gateup`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_prefill_gateup.py`.

## asr-prefill-silu

Prefill SiLU/product fusion with native BF16 intermediate rounding.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Prefill SiLU/product fusion with native BF16 intermediate rounding.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_prefill_silu.py.txt`: `make_prefill_silu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-prefill-silu`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_prefill_silu.py`.

## asr-text-prefill-qkv

M2 text-prefill QKV with separate owners and native split-K2 order.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: M2 text-prefill QKV with separate owners and native split-K2 order.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_text_prefill_qkv.py.txt`: `uses_splitk2`, `make_text_prefill_qkv`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-text-prefill-qkv`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_text_prefill_qkv.py`.

## image-fc25-block-local-dense-weights

image fc25 block local dense weights

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `reference`.

Contract: Prepare eligible bias-free affine QuantizedLinear weights as BF16 one transformer block at a time. Keep original Q4 checkpoint representation, evaluate output before deleting temporary dense weights, and do not relabel resident/dense computation as a nativeQ4 GEMM.

- `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/candidate/engine.py`: `_can_decode`, `_decode_weight`, `StreamingOutputTransformer._stream_image_forward`

Context and evidence: fc25 is an archived experimental snapshot distinct from current C011. The two-resolution exact-RGB exploratory measurements belong to the complete snapshot; stable gain and full qualification remain unverified, and no per-mechanism attribution is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-fc25-block-local-dense-weights`.

Evidence owners: `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md`, `recipes/affine-q4-dense-preparation-preserves-loader-cast.md`.

## image-fc25-wide-mpp-projection

image fc25 wide mpp projection

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `reference`.

Contract: Only BF16[1,2304,K] at(N,K)=(4096,4096),(12288,4096),(4096,12288) selects Metal4MPP128x64 with8SIMD groups,FP32 accumulator,BF16 store; all other shapes use native x@weight.T. Do not transfer to the later fc27small-image extension.

- `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/candidate/engine.py`: `_wide_mpp_projection`

Context and evidence: fc25 is an archived experimental snapshot distinct from current C011. The two-resolution exact-RGB exploratory measurements belong to the complete snapshot; stable gain and full qualification remain unverified, and no per-mechanism attribution is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-fc25-wide-mpp-projection`.

Evidence owners: `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md`.

## Related mechanisms with another primary function

- [clef-a04-gpu-ane-int8-column-split](../operators/mlp.md#clef-a04-gpu-ane-int8-column-split)

- [clef-m4-error-ranked-mixed-precision-neurons](../operators/mlp.md#clef-m4-error-ranked-mixed-precision-neurons)

- [clef-steel-gate-swiglu-epilogue](../operators/mlp.md#clef-steel-gate-swiglu-epilogue)

- [minicpm-prefill-final-row-head](../execution/scheduling.md#minicpm-prefill-final-row-head)

- [llamacpp-external-q4-and-swiglu-profiles](../reference/baseline.md#llamacpp-external-q4-and-swiglu-profiles)

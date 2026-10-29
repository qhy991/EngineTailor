<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Normalization and numeric boundaries

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [minicpm-local-compile-and-position-tables](#minicpm-local-compile-and-position-tables) | minicpm | mlx | adapt |
| [minicpm-packed-residual-rmsnorm](#minicpm-packed-residual-rmsnorm) | minicpm | mlx, msl | adapt |
| [minicpm-reference-cast-boundaries](#minicpm-reference-cast-boundaries) | minicpm | mlx | adapt |
| [qwen3-compiled-parity-seams](#qwen3-compiled-parity-seams) | qwen3 | mlx | adapt |
| [qwen3-fixed-msl-qk-norm-rope](#qwen3-fixed-msl-qk-norm-rope) | qwen3 | mlx, msl | adapt |
| [qwen3-norm-weight-cast-memoization](#qwen3-norm-weight-cast-memoization) | qwen3 | mlx | adapt |
| [qwen3-rmsnorm-cast-parity](#qwen3-rmsnorm-cast-parity) | qwen3 | mlx | adapt |
| [qwen3-single-pass-msl-rmsnorm](#qwen3-single-pass-msl-rmsnorm) | qwen3 | mlx, msl | adapt |
| [qwen3-tg32-msl-joint-qk-seam](#qwen3-tg32-msl-joint-qk-seam) | qwen3 | mlx, msl | adapt |
| [tts-predictor-stock-rounding-qk-norm-rope](#tts-predictor-stock-rounding-qk-norm-rope) | qwen3_tts | mlx, msl | adapt |
| [tts-reference-codec-rmsnorm-cast](#tts-reference-codec-rmsnorm-cast) | qwen3_tts | mlx | adapt |
| [image-c011-norm-adaptive-modulation](#image-c011-norm-adaptive-modulation) | qwen_image21 | mlx, msl | adapt |
| [asr-fullstep-residual-rms](#asr-fullstep-residual-rms) | qwen3_asr | mlx, msl | reference |
| [asr-qproj-rms](#asr-qproj-rms) | qwen3_asr | mlx, msl | reference |
| [asr-text-prefill-qkv-rms](#asr-text-prefill-qkv-rms) | qwen3_asr | mlx, msl | reference |
| [image-fc25-modulation-before-broadcast](#image-fc25-modulation-before-broadcast) | qwen_image21 | mlx | reference |

## minicpm-local-compile-and-position-tables

minicpm local compile and position tables

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: BF16 hidden2048, bounded4096 tables and1024 growth, instance-owned restorations; array table rows represent moving positions; shape-specialized half slices are not shapeless-safe.

- `enginetailor/models/minicpm/candidate.py`: `LocalSeams`, `LocalSeams.bind`, `LocalSeams.table`, `LocalSeams.norm_call`, `LocalSeams.rope_call`, `LocalSeams.close`

Context and evidence: Historical recipe reports combined local compilation+table preparation admission without separate attribution. Current source must be bound to its own final receipt before selecting it.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-local-compile-and-position-tables`.

Evidence owners: `runs/minicpm-local-parity-compile/RESULT.md`, `recipes/compile-fusion-of-parity-mandated-seams.md`.

## minicpm-packed-residual-rmsnorm

minicpm packed residual rmsnorm

Family: `minicpm`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed BF16 [1,1,2048], TG256, one contiguous output allocation containing rounded residual and normalized row; retain both BF16 cast boundaries and both live consumers.

- `enginetailor/models/minicpm/candidate.py`: `_make_packed_residual_norm`, `LocalSeams.step_call`

Context and evidence: Raw source and admitted historical evidence are available. Logical buffer packing is not proof of physical bandwidth reduction or the cause of an earlier retention issue.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-packed-residual-rmsnorm`.

Evidence owners: `recipes/minicpm-packed-residual-ownership.md`, `runs/minicpm-packed-residual-ownership/RESULT.md`.

## minicpm-reference-cast-boundaries

minicpm reference cast boundaries

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: Llama/MiniCPM norm casts normalized values BEFORE BF16 weight multiply; explicit separately rounded NeoX products/add; install only on owned model instances.

- `enginetailor/models/minicpm/engine.py`: `_reference_order_norm`, `_reference_order_rope`, `_install_reference_boundaries`

Context and evidence: Preserve model-specific difference from Qwen norm order. This is original-path numeric alignment, not a universal faster norm.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-reference-cast-boundaries`.

Evidence owners: `recipes/cross-backend-norm-rope-cast-parity.md`, `runs/minicpm-local-parity-compile/RESULT.md`.

## qwen3-compiled-parity-seams

qwen3 compiled parity seams

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Compile the SAME ordered parity arithmetic, leaving memo fills/table growth outside; maintain geometry, casts and per-instance class restoration.

- `enginetailor/models/mlx/runner.py`: `_compiled_rmsnorm_body`, `_compiled_rope_body`, `_compiled_weight_rmsnorm`, `_compiled_table_rope`, `_assert_order_preserving`

- `enginetailor/models/mlx/candidate_compile_seams.py`: `install`

- `enginetailor/models/mlx/m4/kernels.py`: `_compiled_rmsnorm_body`, `_compiled_rope_body`, `_compiled_weight_rmsnorm`, `_compiled_table_rope`

Context and evidence: Runner/external installer and M4 source share mechanisms but are separately scoped historical implementations; source-reported gains are not a new baseline measurement.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-compiled-parity-seams`.

Evidence owners: `recipes/compile-fusion-of-parity-mandated-seams.md`, `runs/m4-compile-parity-seams/RESULT.md`.

## qwen3-fixed-msl-qk-norm-rope

qwen3 fixed msl qk norm rope

Family: `qwen3`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Fixed B1/T1 BF16, Q16/K8 heads, dim128, TG256 and matching epsilon; uses prepared FP32 norm weights and accepted RoPE tables; ineligible states retain captured attention.

- `enginetailor/models/mlx/candidate_metal_qk_norm_rope.py`: `_kernel_source`, `_metal_kernel`, `metal_qk_norm_rope`, `_routing_state`, `_candidate_attention`, `_attention_dispatch`, `install`

- `enginetailor/models/mlx/variants.py`: `_variant_metal_qk_norm_rope`

Context and evidence: File/registry report accepted default for historical Qwen product. Kernel depends on model instances, prepared tables and preserved fallback; MSL body is reusable source but current callable is model-bound.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-fixed-msl-qk-norm-rope`.

Evidence owners: `enginetailor/models/mlx/candidate_metal_qk_norm_rope.py`, `recipes/cross-backend-norm-rope-cast-parity.md`.

## qwen3-norm-weight-cast-memoization

qwen3 norm weight cast memoization

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Weight is immutable for the engine lifetime; retain FP32 reduction and weight-multiply boundary, release memo with model.

- `enginetailor/models/mlx/runner.py`: `_cached_weight_rmsnorm`

- `enginetailor/models/mlx/m4/kernels.py`: `_cached_weight_rmsnorm`

- `enginetailor/models/mlx/variants.py`: `_variant_cached_norm_weight`

Context and evidence: Retained isolation is explicitly rejected as a useful standalone lever; retain as a counterexample and as part of a broader accepted composition.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-norm-weight-cast-memoization`.

Evidence owners: `recipes/parity-seam-table-memoization.md`, `enginetailor/models/mlx/variants.py`.

## qwen3-rmsnorm-cast-parity

qwen3 rmsnorm cast parity

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: Normalize and multiply the weight in FP32, then cast once; preserve epsilon and reduction order. This is NOT MiniCPM/Llama cast-before-weight semantics.

- `enginetailor/models/mlx/runner.py`: `_oracle_ordered_rmsnorm`

- `enginetailor/models/mlx/m4/kernels.py`: `_oracle_ordered_rmsnorm`

- `enginetailor/models/mlx/variants.py`: `_variant_oracle_rmsnorm`, `_variant_public`

Context and evidence: Standalone norm remedy has held-out failure records; norm+RoPE composition is the source-reported accepted public seam. Do not transfer the cast order merely because the operator is RMSNorm.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-rmsnorm-cast-parity`.

Evidence owners: `recipes/cross-backend-norm-rope-cast-parity.md`.

## qwen3-single-pass-msl-rmsnorm

qwen3 single pass msl rmsnorm

Family: `qwen3`. Backend: mlx, msl. Reuse: `adapt`.

Contract: BF16 width128/1024 and shape-dependent thread geometry; preserve public runner arithmetic; fallback imports runner compiled norm.

- `enginetailor/models/mlx/fusion_kernels.py`: `_norm_kernel`, `parity_rmsnorm`

Context and evidence: Current file labels the implementation experimental; raw-bit seam checks and complete registered workload determine admission. Dependency on runner does not exclude it from reference reuse.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-single-pass-msl-rmsnorm`.

Evidence owners: `enginetailor/models/mlx/fusion_kernels.py`, `runs/m4-joint-qk-norm-rope/RESULT.md`.

## qwen3-tg32-msl-joint-qk-seam

qwen3 tg32 msl joint qk seam

Family: `qwen3`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Q16/K8, BF16 dim128, TG32 candidate; real cache offset/table slices and native GQA remain in the attention consumer.

- `enginetailor/models/mlx/fusion_kernels.py`: `_qk_norm_rope_kernel`, `parity_qk_norm_rope`

- `enginetailor/models/mlx/candidate_fusion.py`: `_attention_dispatch`, `install`

Context and evidence: This current candidate source explicitly says pending exactness/paired context-tier admission. Do not borrow the earlier TG256 default result for this distinct TG32 implementation.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-tg32-msl-joint-qk-seam`.

Evidence owners: `enginetailor/models/mlx/candidate_fusion.py`, `runs/m4-joint-qk-norm-rope/RESULT.md`.

## tts-predictor-stock-rounding-qk-norm-rope

tts predictor stock rounding qk norm rope

Family: `qwen3_tts`. Backend: mlx, msl. Reuse: `adapt`.

Contract: BF16 B1/T1, Q16 heads/K8 heads, D128; preserves stock's five BF16 roundings, FP32 norm weights prepared once, supplied BF16 cos/sin128, other lengths use native path and original cache owner.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `build_qk_norm_rope_stock`, `install_predictor_qk_norm_rope`

- `enginetailor/models/qwen3_tts/mlx/qk_norm_rope_stock.metal`: complete source

Context and evidence: Five Predictor attention sites; source says Graft2026-10-21. Model/codec frame promotion note is not a universal operator qualification.

Inspect metadata with `python -m orchestrate.metal_library show tts-predictor-stock-rounding-qk-norm-rope`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## tts-reference-codec-rmsnorm-cast

tts reference codec rmsnorm cast

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: Nested ReferenceCodecNorm casts normalized values to BF16 before multiplying the original norm weight; requires speech_tokenizer DecoderRMSNorm module replacement.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `apply_reference_seams`

Context and evidence: Do not replace this with a different model's FP32-weight-multiply boundary. Nested class is owned by apply_reference_seams.

Inspect metadata with `python -m orchestrate.metal_library show tts-reference-codec-rmsnorm-cast`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## image-c011-norm-adaptive-modulation

image c011 norm adaptive modulation

Family: `qwen_image21`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Weightless/biasless image norms width4096,epsilon1e-6, BF16 input and modulation. First boundary computes norm/modulation; second combines attention-gated residual with the next norm/modulation; preserve view/row-contiguity and rounding.

- `enginetailor/models/qwen_image21/engine.py`: `_boundaries`

Context and evidence: Current engine source explicitly describes research C011 installed on32image blocks, with block-level evidence and one512x512image observation; gate.py has not qualified it. No standalone gain or new-target qualification is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-c011-norm-adaptive-modulation`.

Evidence owners: `enginetailor/models/qwen_image21/README.md`.

## asr-fullstep-residual-rms

msl_residual_rms

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-19b7f552/enginetailor/models/qwen3_asr/msl_residual_rms.py.txt`: `_kernel`, `residual_rms`

Context and evidence: Correctness-capability STOP/archive-only/defaultOFF; full explicit-state decode graph, nativeKVgrowth and TG256 residual/RMS, not accepted performance. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-fullstep-residual-rms`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/19b7f552c76ea465ba1e08e8a251bbaa76cb487c/enginetailor/models/qwen3_asr/msl_residual_rms.py`.

## asr-qproj-rms

Candidate-only BF16 query projection/RMSNorm with two sequential row batches per SIMD.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate-only BF16 query projection/RMSNorm with two sequential row batches per SIMD.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_qproj_rms.py.txt`: `make_qproj_rms`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-qproj-rms`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_qproj_rms.py`.

## asr-text-prefill-qkv-rms

M2 split-K QKV accumulation with native D128 Q/K normalization order.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: M2 split-K QKV accumulation with native D128 Q/K normalization order.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_text_prefill_qkv_rms.py.txt`: `make_text_prefill_qkv_rms`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-text-prefill-qkv-rms`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_text_prefill_qkv_rms.py`.

## image-fc25-modulation-before-broadcast

image fc25 modulation before broadcast

Family: `qwen_image21`. Backend: mlx. Reuse: `reference`.

Contract: For image token counts1024or2304, project the timestep plus a zero row, then broadcast only row0 modulation and output scale. Maintain upstream batch geometry and precision; algebraically pruning that row can change backend matrix reduction behavior.

- `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/candidate/engine.py`: `StreamingOutputTransformer._stream_image_forward`

Context and evidence: fc25 is an archived experimental snapshot distinct from current C011. The two-resolution exact-RGB exploratory measurements belong to the complete snapshot; stable gain and full qualification remain unverified, and no per-mechanism attribution is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-fc25-modulation-before-broadcast`.

Evidence owners: `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md`, `recipes/mlx-row-pruning-shape-fidelity.md`.

## Related mechanisms with another primary function

- [image-c011-mlp-down-gated-residual](../operators/projection.md#image-c011-mlp-down-gated-residual)

- [image-c011-qk-projection-norm-rope](../operators/projection.md#image-c011-qk-projection-norm-rope)

- [tts-reference-biased-projection](../operators/projection.md#tts-reference-biased-projection)

- [asr-qk-qk-norm-rope](../operators/rope.md#asr-qk-qk-norm-rope)

- [qwen3-rope-cast-parity](../operators/rope.md#qwen3-rope-cast-parity)

- [image-fc25-dense-image-attention](../operators/attention.md#image-fc25-dense-image-attention)

- [clef-prefill-gdn-conv-and-gated-norm](../operators/gdn.md#clef-prefill-gdn-conv-and-gated-norm)

- [d3-gdn-fused-operand-preparation](../operators/gdn.md#d3-gdn-fused-operand-preparation)

- [d3-gdn-normalization-and-gated-output-boundaries](../operators/gdn.md#d3-gdn-normalization-and-gated-output-boundaries)

- [tts-reference-first-codec-convolution](../operators/convolution.md#tts-reference-first-codec-convolution)

- [tts-reference-silu-swiglu-cast](../operators/mlp.md#tts-reference-silu-swiglu-cast)

- [tts-reference-residual-vq-addition](../execution/state.md#tts-reference-residual-vq-addition)

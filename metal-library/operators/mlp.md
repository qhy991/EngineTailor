<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# MLP and activation

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [clef-a04-gpu-ane-int8-column-split](#clef-a04-gpu-ane-int8-column-split) | clef_flash | ane, mlx, msl | adapt |
| [clef-m4-error-ranked-mixed-precision-neurons](#clef-m4-error-ranked-mixed-precision-neurons) | clef_flash | ane, mlx | adapt |
| [clef-m4-fused-gpu-ane-handoff-and-merge](#clef-m4-fused-gpu-ane-handoff-and-merge) | clef_flash | ane, mlx, msl | adapt |
| [clef-steel-gate-swiglu-epilogue](#clef-steel-gate-swiglu-epilogue) | clef_flash | mlx, msl | adapt |
| [tts-predictor-msl-swiglu](#tts-predictor-msl-swiglu) | qwen3_tts | mlx, msl | adapt |
| [tts-reference-silu-swiglu-cast](#tts-reference-silu-swiglu-cast) | qwen3_tts | mlx | adapt |
| [asr-encoder-fc1-gelu](#asr-encoder-fc1-gelu) | qwen3_asr | mlx, msl | reference |
| [asr-encoder-gelu-lookup](#asr-encoder-gelu-lookup) | qwen3_asr | mlx, msl | reference |
| [tts-predictor-compiled-activation-seam](#tts-predictor-compiled-activation-seam) | qwen3_tts | mlx | reference |

## clef-a04-gpu-ane-int8-column-split

clef a04 gpu ane int8 column split

Family: `clef_flash`. Backend: ane, mlx, msl. Reuse: `adapt`.

Contract: Clef4096 hidden/12288 intermediate.5632 ANE columns perMLP, per-output-channel int8 weights,512-token tiles, 1x1 CoreML convolutions and K-split down projection. Normalize SwiGLU factors before product, restore scales in FP32 on GPU.

- `enginetailor/models/clef_flash/a04.py`: `_Q4View`, `_MLPView`, `_int8_per_channel`, `_ane_mlp_program`, `_to_channels_first_tiles`, `_from_channels_first_gpu`, `create_mlp`

Context and evidence: M1 Pro target-specific bundle. Original GPU arithmetic, int8 errors and resident CoreML weights all matter. No new-target latency, fit or quality guarantee.

Inspect metadata with `python -m orchestrate.metal_library show clef-a04-gpu-ane-int8-column-split`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## clef-m4-error-ranked-mixed-precision-neurons

clef m4 error ranked mixed precision neurons

Family: `clef_flash`. Backend: ane, mlx. Reuse: `adapt`.

Contract: Rank neurons by weight-norm-weighted expected int8 error;5632 lowest int8ANE,next1248 FP16ANE,remaining5408 GPU. Stable sort and per-weight recomputation; one CoreML program perlayer,128-token tiles.

- `enginetailor/models/clef_flash/m4a012.py`: `_row_stats`, `_column_stats`, `_split_neurons`, `_int8_per_channel`, `_ane_mlp_program`, `create_mlp`

Context and evidence: Selection depends on checkpoint weights, not neuron position alone. Model/device-specific memory residency and quantization quality must be re-established.

Inspect metadata with `python -m orchestrate.metal_library show clef-m4-error-ranked-mixed-precision-neurons`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## clef-m4-fused-gpu-ane-handoff-and-merge

clef m4 fused gpu ane handoff and merge

Family: `clef_flash`. Backend: ane, mlx, msl. Reuse: `adapt`.

Contract: One kernel writes GPU FP16 padded rows plus channels-first ANE tiles; queue packed/y work with mx.async_eval, predict all layer tiles in one CoreML batch, then FP32 scale restoration and sum directly to request-owned BF16 output.

- `enginetailor/models/clef_flash/m4a012.py`: `create_mlp`, `_HANDOFF_SOURCE`, `_MERGE_OUTPUT_SOURCE`

- `enginetailor/models/clef_flash/ane.py`: `Async`

Context and evidence: Owns shared GPU/ANE synchronization and output lifetime. Not a standalone elementwise kernel; preserve submission order, materialization waits and per-layer batching.

Inspect metadata with `python -m orchestrate.metal_library show clef-m4-fused-gpu-ane-handoff-and-merge`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## clef-steel-gate-swiglu-epilogue

clef steel gate swiglu epilogue

Family: `clef_flash`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Steel BlockMMA gate-projection epilogue applies explicit half-rounded sigmoid/SiLU and multiply by up;64x32x32 tiling with padded inputs. Retain embedded Apple MIT notices and BF16/FP16 boundary order.

- `enginetailor/models/clef_flash/a04.py`: `_c14_create_mlp`, `_A13_GATE_SOURCE`, `_A13_STEEL_HEADER`

- `enginetailor/models/clef_flash/m4a012.py`: `_c14_create_mlp`, `_A13_GATE_SOURCE`, `_A13_STEEL_HEADER`

Context and evidence: This is a constituent of the retained C14/A04/M4 bundles, not a separately measured whole-model win. It depends on quantized MLP module fields.

Inspect metadata with `python -m orchestrate.metal_library show clef-steel-gate-swiglu-epilogue`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## tts-predictor-msl-swiglu

tts predictor msl swiglu

Family: `qwen3_tts`. Backend: mlx, msl. Reuse: `adapt`.

Contract: Matching BF16 gate/up shapes; one MSL FP32-SiLU/BF16-round/multiply pass, math_mode=safe; installs only on Predictor MLPs.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `build_msl_swiglu`

Context and evidence: Source explicitly says unqualified; documented M1/M2 consumer filter favored the existing local MLX compiler.

Inspect metadata with `python -m orchestrate.metal_library show tts-predictor-msl-swiglu`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## tts-reference-silu-swiglu-cast

tts reference silu swiglu cast

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: FP32 sigmoid/SiLU followed by cast to original activation dtype before BF16 multiplication; uses mlx-audio Talker/CodePredictor/Decoder classes.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `reference_silu`, `reference_swiglu`, `apply_reference_seams`

Context and evidence: Source reports captured parity seams; this is a correctness repair, not an independently qualified whole-TTS speedup.

Inspect metadata with `python -m orchestrate.metal_library show tts-reference-silu-swiglu-cast`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## asr-encoder-fc1-gelu

Candidate audio fc1 with native-derived Steel geometry and rounded erf-GELU.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate audio fc1 with native-derived Steel geometry and rounded erf-GELU.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_encoder_fc1_gelu.py.txt`: `make_encoder_fc1_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-encoder-fc1-gelu`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_encoder_fc1_gelu.py`.

## asr-encoder-gelu-lookup

Candidate exact native BF16 GELU lookup with the native fc1 unchanged.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate exact native BF16 GELU lookup with the native fc1 unchanged.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_encoder_gelu_lookup.py.txt`: `make_encoder_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-encoder-gelu-lookup`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_encoder_gelu_lookup.py`.

## tts-predictor-compiled-activation-seam

tts predictor compiled activation seam

Family: `qwen3_tts`. Backend: mlx. Reuse: `reference`.

Contract: Original layer0 BF16 weights, contiguous M=1 or2, gate/up[3072,1024], down[1024,3072]; compilation only covers fixed-order activation seam and leaves GEMM shapes unchanged.

- `experiments/qwen-tts-predictor-mlp-m4-20261014/final/worker/solution/kernel.py`: `_activate_and_multiply`, `run`, `prepare_benchmark`

- `experiments/qwen-tts-predictor-mlp-m4-20261014/worker/solution/kernel.py`: `run`, `prepare_benchmark`

Context and evidence: Final operator snapshot reports same-source confirmed operator gain; early E2E A/A and A/B blocks were invalidated by swap, so that operator result is not a whole-TTS admission.

Inspect metadata with `python -m orchestrate.metal_library show tts-predictor-compiled-activation-seam`.

Evidence owners: `experiments/qwen-tts-predictor-mlp-m4-20261014/final/worker/RESULT.md`, `experiments/qwen-tts-predictor-mlp-m4-20261014/VALIDATION.md`, `experiments/qwen3_tts_m4_e2e/RESULT.md`.

## Related mechanisms with another primary function

- [clef-q4-decode-layout-and-gpu-mlp](../operators/projection.md#clef-q4-decode-layout-and-gpu-mlp)

- [image-c011-mlp-down-gated-residual](../operators/projection.md#image-c011-mlp-down-gated-residual)

- [image-c011-mpp-swiglu](../operators/projection.md#image-c011-mpp-swiglu)

- [qwen3-gate-up-fusion-and-weight-release](../operators/projection.md#qwen3-gate-up-fusion-and-weight-release)

- [tts-predictor-fused-projection-swiglu-m2](../operators/projection.md#tts-predictor-fused-projection-swiglu-m2)

- [tts-predictor-row4-packed-m1](../operators/projection.md#tts-predictor-row4-packed-m1)

- [clef-vision-fused-rope-and-native-head-dim-sdpa](../operators/attention.md#clef-vision-fused-rope-and-native-head-dim-sdpa)

- [image-c011-complete-image-block](../operators/attention.md#image-c011-complete-image-block)

- [d3-gdn-fused-operand-preparation](../operators/gdn.md#d3-gdn-fused-operand-preparation)

- [d3-gdn-normalization-and-gated-output-boundaries](../operators/gdn.md#d3-gdn-normalization-and-gated-output-boundaries)

- [image-fc25-compiled-output-block](../execution/graphs.md#image-fc25-compiled-output-block)

- [minicpm-explicit-state-decoder-block](../execution/graphs.md#minicpm-explicit-state-decoder-block)

- [minicpm-full-step-compiled-forward](../execution/graphs.md#minicpm-full-step-compiled-forward)

- [qwen3-m4-explicit-state-decoder-block](../execution/graphs.md#qwen3-m4-explicit-state-decoder-block)

- [minicpm-official-dspark-draft-network](../execution/speculation.md#minicpm-official-dspark-draft-network)

- [llamacpp-external-q4-and-swiglu-profiles](../reference/baseline.md#llamacpp-external-q4-and-swiglu-profiles)

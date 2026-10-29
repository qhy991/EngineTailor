<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Convolution

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [d3-zero-history-causal-convolution](#d3-zero-history-causal-convolution) | d3lite | mlx, msl | direct |
| [tts-reference-first-codec-convolution](#tts-reference-first-codec-convolution) | qwen3_tts | mlx | adapt |
| [asr-conv1-bias-gelu](#asr-conv1-bias-gelu) | qwen3_asr | mlx, msl | reference |
| [asr-conv1-direct](#asr-conv1-direct) | qwen3_asr | mlx, msl | reference |
| [asr-conv1-flat-bias-gelu](#asr-conv1-flat-bias-gelu) | qwen3_asr | mlx, msl | reference |
| [asr-conv1-group1024-bias-gelu](#asr-conv1-group1024-bias-gelu) | qwen3_asr | mlx, msl | reference |
| [asr-conv2-fused](#asr-conv2-fused) | qwen3_asr | mlx, msl | reference |
| [asr-conv2-unfold](#asr-conv2-unfold) | qwen3_asr | mlx, msl | reference |
| [asr-conv3-unfold](#asr-conv3-unfold) | qwen3_asr | mlx, msl | reference |

## d3-zero-history-causal-convolution

d3 zero history causal convolution

Family: `d3lite`. Backend: mlx, msl. Reuse: `direct`.

Contract: BF16 x[1,L,C], weight[C,S,1], FP32 tap-order accumulation and BF16 output. Zero history only; cached decode convolution requires another state protocol.

- `enginetailor/models/d3lite/kernels.py`: `causal_conv`

- `enginetailor/models/d3lite/native/causal_depthwise_conv.metal`: complete source

Context and evidence: Preserve ApxInf tap order. It is a candidate primitive, not an implementation of arbitrary streaming convolution.

Inspect metadata with `python -m orchestrate.metal_library show d3-zero-history-causal-convolution`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.

## tts-reference-first-codec-convolution

tts reference first codec convolution

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: BF16 B1 NLC input width512, weight[1024,3,512], bias[1024], stride1/padding0/dilation1/groups1; original outer causal padding owns history; FP32 conv+bias then BF16 cast.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `apply_reference_seams`

Context and evidence: A source-bound reference seam, not a generalized convolution or accepted speedup.

Inspect metadata with `python -m orchestrate.metal_library show tts-reference-first-codec-convolution`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## asr-conv1-bias-gelu

Candidate conv1 bias/GELU fusion; pinned math helpers retain their license below.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate conv1 bias/GELU fusion; pinned math helpers retain their license below.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_conv1_bias_gelu.py.txt`: `make_bias_gelu`, `make_conv1_bias_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-conv1-bias-gelu`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_conv1_bias_gelu.py`.

## asr-conv1-direct

Candidate-only conv1 matrix convolution with a BF16-preserving epilogue.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate-only conv1 matrix convolution with a BF16-preserving epilogue.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_conv1_direct.py.txt`: `make_fused_conv`, `make_conv1_bias_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-conv1-direct`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_conv1_direct.py`.

## asr-conv1-flat-bias-gelu

Candidate conv1 contiguous-address bias/GELU fusion; pinned math helpers retain their license below.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate conv1 contiguous-address bias/GELU fusion; pinned math helpers retain their license below.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_conv1_flat_bias_gelu.py.txt`: `make_bias_gelu`, `make_conv1_bias_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-conv1-flat-bias-gelu`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_conv1_flat_bias_gelu.py`.

## asr-conv1-group1024-bias-gelu

Candidate conv1 contiguous-address bias/GELU fusion; pinned math helpers retain their license below.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate conv1 contiguous-address bias/GELU fusion; pinned math helpers retain their license below.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_conv1_group1024_bias_gelu.py.txt`: `make_bias_gelu`, `make_conv1_bias_gelu`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-conv1-group1024-bias-gelu`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_conv1_group1024_bias_gelu.py`.

## asr-conv2-fused

Candidate conv2d2 gather fused with FP32 SIMD-group matrix accumulation.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate conv2d2 gather fused with FP32 SIMD-group matrix accumulation.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_conv2_fused.py.txt`: `make_fused_kernel`, `make_conv2_fused`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-conv2-fused`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_conv2_fused.py`.

## asr-conv2-unfold

Candidate BF16 conv2d2 patch materialization over original weight owners.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate BF16 conv2d2 patch materialization over original weight owners.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_conv2_unfold.py.txt`: `make_unfold_kernel`, `make_conv2_unfold`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-conv2-unfold`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_conv2_unfold.py`.

## asr-conv3-unfold

Candidate BF16 conv2d3 patch materialization over original weight owners.

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Candidate BF16 conv2d3 patch materialization over original weight owners.

- `metal-library/history/asr-msl-portfolio/enginetailor/models/qwen3_asr/msl_conv3_unfold.py.txt`: `make_unfold_kernel`, `make_conv3_unfold`

Context and evidence: Source candidate only in retained local task ref. Individual acceptance not established by source presence; read matched run RESULT before assigning an outcome. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-conv3-unfold`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/04fe449f35a960f33545a06c9478fa246bf05b0a/enginetailor/models/qwen3_asr/msl_conv3_unfold.py`.

## Related mechanisms with another primary function

- [clef-prefill-gdn-conv-and-gated-norm](../operators/gdn.md#clef-prefill-gdn-conv-and-gated-norm)

- [d3-gdn-fused-operand-preparation](../operators/gdn.md#d3-gdn-fused-operand-preparation)

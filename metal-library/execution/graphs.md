<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Graph compilation and capture

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [clef-ane-load-time-program-cache-and-sealing](#clef-ane-load-time-program-cache-and-sealing) | clef_flash | ane, mlx | adapt |
| [d3-layer-and-whole-forward-compilation](#d3-layer-and-whole-forward-compilation) | d3lite | mlx | adapt |
| [minicpm-explicit-state-decoder-block](#minicpm-explicit-state-decoder-block) | minicpm | mlx | adapt |
| [minicpm-full-step-compiled-forward](#minicpm-full-step-compiled-forward) | minicpm | mlx | adapt |
| [qwen3-m4-explicit-state-decoder-block](#qwen3-m4-explicit-state-decoder-block) | qwen3 | mlx | adapt |
| [tts-predictor-fifteen-step-compile](#tts-predictor-fifteen-step-compile) | qwen3_tts | mlx | adapt |
| [tts-talker-block-compile](#tts-talker-block-compile) | qwen3_tts | mlx | adapt |
| [tts-talker-whole-step-compile](#tts-talker-whole-step-compile) | qwen3_tts | mlx | adapt |
| [tts-whole-codec-frame-compile](#tts-whole-codec-frame-compile) | qwen3_tts | mlx | adapt |
| [asr-fullstep-engine](#asr-fullstep-engine) | qwen3_asr | mlx, msl | reference |
| [asr-fullstep-mlx-model](#asr-fullstep-mlx-model) | qwen3_asr | mlx, msl | reference |
| [asr-qk-mlx-model](#asr-qk-mlx-model) | qwen3_asr | mlx, msl | reference |
| [image-fc25-compiled-output-block](#image-fc25-compiled-output-block) | qwen_image21 | mlx | reference |

## clef-ane-load-time-program-cache-and-sealing

clef ane load time program cache and sealing

Family: `clef_flash`. Backend: ane, mlx. Reuse: `adapt`.

Contract: coremltools9 MIL,CPU_AND_NE,FP16 tensor inputs. Content-addressed .mlpackage cache includes weight/shape key plus helper format and CoreML version; temporary-directory rename publishes complete package; seal rejects later builds.

- `enginetailor/models/clef_flash/ane.py`: `compile_program`, `weights_key`, `Async`, `seal`

Context and evidence: Preparation belongs to model load, not request timing. CoreML memory is outside MLX accounting, so both must be counted; do not assume cache presence proves a live program is on ANE.

Inspect metadata with `python -m orchestrate.metal_library show clef-ane-load-time-program-cache-and-sealing`.

Evidence owners: `enginetailor/models/clef_flash/README.md`, `enginetailor/models/clef_flash/a04.py`, `enginetailor/models/clef_flash/m4a012.py`, `enginetailor/models/clef_flash/protocol_contract.py`, `enginetailor/models/clef_flash/qualify.py`.

## d3-layer-and-whole-forward-compilation

d3 layer and whole forward compilation

Family: `d3lite`. Backend: mlx. Reuse: `adapt`.

Contract: Options compile=none/layer/model. Weights are materialized before capture. One complete noncausal classification forward, no decode/KV, last-position255-code FP32 readout; ids/count remain live array inputs.

- `enginetailor/models/d3lite/engine.py`: `Arm.__init__`, `Arm._layer`, `Arm._forward`, `Arm.probabilities_array`

Context and evidence: Source-reported promoted point uses model compilation with several other changes. Not evidence that this boundary or attention semantics transfers to an autoregressive target.

Inspect metadata with `python -m orchestrate.metal_library show d3-layer-and-whole-forward-compilation`.

Evidence owners: `enginetailor/models/d3lite/README.md`, `EXPERIENCE.md`, `orchestrate/gate_registry.py`, `enginetailor/models/d3lite/gate_final.py`.

## minicpm-explicit-state-decoder-block

minicpm explicit state decoder block

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: B1 single-token BF16 and native allocated KV; pass index/cos/sin/weights/state explicitly; native allocation/growth and offset publication remain outside.

- `enginetailor/models/minicpm/candidate.py`: `LocalSeams.block_call`

Context and evidence: The local source preserves fallback and records trial counters. An accepted block result does not establish full-step compile or all cache shapes.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-explicit-state-decoder-block`.

Evidence owners: `runs/minicpm-decoder-block-compile/RESULT.md`, `recipes/fixed-contract-vla-megagraph-ladder.md`.

## minicpm-full-step-compiled-forward

minicpm full step compiled forward

Family: `minicpm`. Backend: mlx. Reuse: `adapt`.

Contract: 42-layer untied-head MiniCPM; immutable weights in engine closure; tokens, native-capacity KV, moving index and table rows remain explicit; every returned KV array is published only after successful pure construction.

- `enginetailor/models/minicpm/candidate.py`: `LocalSeams.step_call`

Context and evidence: Current file describes experimental full-step arithmetic; historical independently admitted scope is source-bound. Compile call count is not evidence of one physical kernel or CUDA graph replay.

Inspect metadata with `python -m orchestrate.metal_library show minicpm-full-step-compiled-forward`.

Evidence owners: `runs/minicpm-full-step-compile/RESULT.md`, `recipes/iterative-denoise-graph-replay.md`.

## qwen3-m4-explicit-state-decoder-block

qwen3 m4 explicit state decoder block

Family: `qwen3`. Backend: mlx. Reuse: `adapt`.

Contract: B1/L1/BF16, None mask, native allocated KV; all weights/state/index/table rows explicit; native capacity/growth and Python publication outside the pure compiled boundary.

- `enginetailor/models/mlx/m4/kernels.py`: `_decoder_block_body`, `_decoder_block_call`, `install`

Context and evidence: M4 source describes inherited block ENABLE; larger full-step variants have distinct STOP records. Packaging/extraction is not itself a new gain measurement.

Inspect metadata with `python -m orchestrate.metal_library show qwen3-m4-explicit-state-decoder-block`.

Evidence owners: `runs/m4-decoder-block-compile/RESULT.md`, `recipes/compile-fusion-of-parity-mandated-seams.md`.

## tts-predictor-fifteen-step-compile

tts predictor fifteen step compile

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: Compiles15 residual codebook steps, scratch KV local to one frame; Talker/requestKV/EOS outside; sampled RNG explicitly captured as input/output; teacher and sampled trajectories separate.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `build_compiled_predictor`

- `enginetailor/models/qwen3_tts/mlx/generate.py`: `generate`

Context and evidence: README reports bytewise measured outputs but predictor-only trial failed its five-pair all-positive rule; do not promote that trial to a WIN.

Inspect metadata with `python -m orchestrate.metal_library show tts-predictor-fifteen-step-compile`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## tts-talker-block-compile

tts talker block compile

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: scope=block; one hot B1/T1 decoder block, full native-capacity KV arrays and array offset; native prefill/growth; returns updated KV, Python publishes state after call.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `CompiledTalker`

- `enginetailor/models/qwen3_tts/mlx/runtime.py`: `run`

Context and evidence: Stateful model-bound prototype. Validity masks/full-capacity attention require numerical checks, not just shape compatibility.

Inspect metadata with `python -m orchestrate.metal_library show tts-talker-block-compile`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## tts-talker-whole-step-compile

tts talker whole step compile

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: scope=talker; all28 Talker blocks plus norm/head in one hot-step callable; immutable model closure, explicit fullKV and array offset; native prefill/growth remains fallback.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `CompiledTalker`

- `enginetailor/models/qwen3_tts/mlx/runtime.py`: `run`

Context and evidence: Separate compilation scope from block and frame; no independent device/performance requalification performed by this inventory.

Inspect metadata with `python -m orchestrate.metal_library show tts-talker-whole-step-compile`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## tts-whole-codec-frame-compile

tts whole codec frame compile

Family: `qwen3_tts`. Backend: mlx. Reuse: `adapt`.

Contract: Talker+first-code sampling+15 predictor steps+nextinput+KV publication; per-request seen-token state/RNG reset; EOS returned tohost, final EOS/capped-frame predictor work timed then discarded.

- `enginetailor/models/qwen3_tts/mlx/kernels.py`: `CompiledFrame`

- `enginetailor/models/qwen3_tts/mlx/generate.py`: `generate`

Context and evidence: README records M1Pro Graft T2 promoted source point with k944+stock-rounding QK; explicitly not registered TTS admission. Preserve terminal-frame work and fresh-request state.

Inspect metadata with `python -m orchestrate.metal_library show tts-whole-codec-frame-compile`.

Evidence owners: `enginetailor/models/qwen3_tts/mlx/README.md`, `enginetailor/models/qwen3_tts/README.md`, `tasks/qwen3-tts.md`.

## asr-fullstep-engine

engine

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-19b7f552/enginetailor/models/qwen3_asr/engine.py.txt`: `PreparedAudio`, `prepare_audio`, `Session`, `Engine`

Context and evidence: Correctness-capability STOP/archive-only/defaultOFF; full explicit-state decode graph, nativeKVgrowth and TG256 residual/RMS, not accepted performance. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-fullstep-engine`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/19b7f552c76ea465ba1e08e8a251bbaa76cb487c/enginetailor/models/qwen3_asr/engine.py`.

## asr-fullstep-mlx-model

mlx_model

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-19b7f552/enginetailor/models/qwen3_asr/mlx_model.py.txt`: `load_official_qwen3_asr`

Context and evidence: Correctness-capability STOP/archive-only/defaultOFF; full explicit-state decode graph, nativeKVgrowth and TG256 residual/RMS, not accepted performance. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-fullstep-mlx-model`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/19b7f552c76ea465ba1e08e8a251bbaa76cb487c/enginetailor/models/qwen3_asr/mlx_model.py`.

## asr-qk-mlx-model

mlx_model

Family: `qwen3_asr`. Backend: mlx, msl. Reuse: `reference`.

Contract: Historical source; retain the original ABI and input/state ownership.

- `metal-library/history/asr-8045e5e5/enginetailor/models/qwen3_asr/mlx_model.py.txt`: `load_official_qwen3_asr`

Context and evidence: BF16 decode Q/K norm-RoPE M1 with native fullKV and capacity256/512. Reported quality/control/semantics passed; exploratory timing mixed, no gain admission inferred. Source bytes are preserved from the retained Git object; source presence is not acceptance or new-target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-qk-mlx-model`.

Evidence owners: `https://github.com/qhy991/EngineTailor/blob/8045e5e54deb02986121fb705dc7173b184920dd/enginetailor/models/qwen3_asr/mlx_model.py`.

## image-fc25-compiled-output-block

image fc25 compiled output block

Family: `qwen_image21`. Backend: mlx. Reuse: `reference`.

Contract: Compile one image block with explicit dense gate/proj/output/attention weights and text KV as inputs. Preserve adaptive normalization,tanh gates,residuals and dtype transitions. This is block compilation, not complete-denoise-step replay.

- `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/candidate/engine.py`: `_compile_output_block`

Context and evidence: fc25 is an archived experimental snapshot distinct from current C011. The two-resolution exact-RGB exploratory measurements belong to the complete snapshot; stable gain and full qualification remain unverified, and no per-mechanism attribution is inferred.

Inspect metadata with `python -m orchestrate.metal_library show image-fc25-compiled-output-block`.

Evidence owners: `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/README.md`.

## Related mechanisms with another primary function

- [tts-predictor-row4-packed-m1](../operators/projection.md#tts-predictor-row4-packed-m1)

- [minicpm-local-compile-and-position-tables](../operators/normalization.md#minicpm-local-compile-and-position-tables)

- [qwen3-compiled-parity-seams](../operators/normalization.md#qwen3-compiled-parity-seams)

- [image-c011-complete-image-block](../operators/attention.md#image-c011-complete-image-block)

- [tts-predictor-compiled-activation-seam](../operators/mlp.md#tts-predictor-compiled-activation-seam)

- [image-fc25-block-scope-weight-lifetime](../execution/state.md#image-fc25-block-scope-weight-lifetime)

- [minicpm-tapped-causal-block-and-prefix-rollback](../execution/speculation.md#minicpm-tapped-causal-block-and-prefix-rollback)

- [image-fc25-source-bound-construction](../execution/scheduling.md#image-fc25-source-bound-construction)

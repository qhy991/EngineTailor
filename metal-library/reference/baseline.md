<!-- Generated from metal-library/catalog.json; edit the catalogue, then render. -->

# Original models and external backends

[Library index](../README.md)

| Implementation | Model | Backend | Reuse |
|---|---|---|---|
| [jev-upstream-original-classifier](#jev-upstream-original-classifier) | jev | mlx | reference |
| [llamacpp-external-q4-and-swiglu-profiles](#llamacpp-external-q4-and-swiglu-profiles) | llamacpp | msl | reference |
| [asr-current-mps-original](#asr-current-mps-original) | qwen3_asr | mps | reference |

## jev-upstream-original-classifier

jev upstream original classifier

Family: `jev`. Backend: mlx. Reuse: `reference`.

Contract: Original upstream binary classifier and request adaptation; no custom optimized kernel is selected.

- `enginetailor/models/jev/engine.py`: `Engine`

Context and evidence: Baseline/context only; not a performance WIN or transferred target qualification.

Inspect metadata with `python -m orchestrate.metal_library show jev-upstream-original-classifier`.

## llamacpp-external-q4-and-swiglu-profiles

llamacpp external q4 and swiglu profiles

Family: `llamacpp`. Backend: msl. Reuse: `reference`.

Contract: External clean llama.cpp candidate dafeb464e descending030ebb558, Qwen3.5-2B Q4_K_M exact GGUF/build; fallback/q4/swiglu/combined toggle GGML_METAL_QWEN35_Q4_K_DISABLE and GGML_METAL_SWIGLU_F32_4_DISABLE.

- `enginetailor/models/llamacpp/metal_contract.py`: `Runtime`, `runtime_from_env`, `verify_runtime`

Context and evidence: This repository retains adapter and selectors, not the underlying external MSL implementations. Do not call these local bundled kernels or infer other quantization/device support. The native optimized implementation is external; only its local contract context is bundled.

Inspect metadata with `python -m orchestrate.metal_library show llamacpp-external-q4-and-swiglu-profiles`.

Evidence owners: `enginetailor/models/llamacpp/README.md`.

## asr-current-mps-original

asr current mps original

Family: `qwen3_asr`. Backend: mps. Reuse: `reference`.

Contract: Current-tree original MPS adapter; the retained custom MLX/MSL code is indexed separately as historical source.

- `enginetailor/models/qwen3_asr/reference.py`: complete source

Context and evidence: Baseline/context only; not a performance WIN or transferred target qualification.

Inspect metadata with `python -m orchestrate.metal_library show asr-current-mps-original`.

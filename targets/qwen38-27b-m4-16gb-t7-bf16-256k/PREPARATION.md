# Preparation and current blockers

Issue: https://github.com/qhy991/EngineTailor/issues/114

The controller role read the project tracking README, CONTRIBUTING, PHILOSOPHY,
ARCHITECTURE, TARGET-LIFECYCLE, ECOSYSTEM-INTAKE, AGENT-OPTIMIZATION,
WORKLOAD-COVERAGE and relevant engine-design/hillclimb skills. The original
checkout and its unrelated untracked work remain untouched. A separate managed
worktree contains this preparation.

## Verified facts and conditional calculations

The official [model API](https://huggingface.co/api/models/Qwen/Qwen3.8-27B?blobs=true) resolves revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
Its 18 safetensors files total 55563006776 declared bytes; this metadata
is not a completed local download or checksum verification.
The [fixed configuration](https://huggingface.co/Qwen/Qwen3.8-27B/raw/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json)
sets a 262144-position native window, 64 layers, 16 full-attention layers,
4 KV heads and head dimension 256. BF16 full-attention KV at 262144 positions is
2 * 16 * 4 * 256 * 2 * 262144 = 17179869184 bytes (16GiB).
One layer's KV is 1GiB. A full BF16 hidden slab is 2.5GiB; one full MLP
intermediate is 8.5GiB. These are logical sizes, not measured runtime peaks.

[Samsung T7 specifications](https://download.semiconductor.samsung.com/resources/brochure/T7_Series_Brochure.pdf)
state USB 3.2 Gen 2 and up to 1050MB/s read / 1000MB/s write. Actual sustained
rates and filesystem are unknown. The earlier generic 3GB/s example does not
apply to this drive. Paper bandwidth does not establish a runtime result.

## Storage preflight

Read-only `diskutil list external physical` returned no devices; `diskutil list`
listed only the internal physical disk and synthesized APFS volumes. USB inventory
showed no T7/Samsung storage. There is no identified device to pass to mountDisk.
The owner authorized mounting, but software cannot mount an absent device.
No format, partition change, user-file removal or disk-write benchmark occurred.
No 55GB snapshot download has started.

## Base refresh refusal and proposed correction

The canonical local main was fast-forwarded to reviewed origin/main. Normal
`bash scripts/make_base.sh` refused exactly these missing shared inventory paths:

- recipes/affine-q4-dense-preparation-preserves-loader-cast.md
- recipes/native-control-family-alarm-is-not-hardware-diagnosis.md
- recipes/resident-dense-layer-gain-needs-model-lifetime-bound.md

All three already exist in main and recipes/INDEX.md. Their text describes
reusable conditional mechanisms and explicitly limits historical evidence.
This preparation proposes adding their paths to the sorted shared inventory,
without changing their contents or widening target/runtime source projection.
AGENTS requires owner review of a shared-substrate inventory update. Preserve
the failure and obtain that review before publishing the refreshed base.

## Reuse and design disposition

`hoist-weight-preparation-across-causal-prefill-tiles` motivates comparing
layer-major and token-chunk-major prefill. Its AWQ/RTX4090 observations do not
transfer to BF16/M4. `full-context-fp8-kv-per-row-scale` supplies capacity accounting
and full-history semantic-check lessons; its FP8 implementation is excluded.
`mps-sdpa-shape-cache-retention` must be checked before choosing an MPS reference.
The current MLX and llama.cpp gates pin different models; no gate PASS transfers.

This is preparation, not a running model experiment, accepted engine, measured
speedup or 256K qualification. Exact source adapters, real-input corpus, frozen
originals and canonical ecosystem intake remain manager preparation obligations.

## Preparation validation

The corrected exact inventory passed isolated projection validation. The first
CPU smoke attempt failed because the selected macOS27 SDK advertised architecture
names the installed linker could not parse. Selecting the already installed
MacOSX26.5 SDK through process-local SDKROOT resolved that preparation failure.
The repeated `make_base.sh --check --source-ref HEAD` completed structural smoke,
portable CPU substrate rehearsal and CHECK PASS. The base ref was not changed.
This proves the prepared projection is valid; it is not a Qwen3.8, Metal, T7 or
256K inference result. Normal publication still awaits owner inventory review.

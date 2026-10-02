# Qwen3.5 SGLang TP2 provider plugin

This is target-specific Capsule content, not shared ENGINETAILOR infrastructure. It
contains exactly two public Plugin SDK 1.3 entrypoints:

- `MODEL_PLAN`: the canonical `qwen35_moe` model-plan compiler/reader;
- `ENGINE_PROVIDER`: the `sglang-qwen35-tp2` Runtime Host provider.

The plan binds the qualified checkpoint, pinned SGLang revision, schema-v4
reference and gate receipt, provider environment, TP2/NCCL topology, backend
choices, capacity, and context limits. The provider realizes that plan through
a localhost SGLang child process; it never selects physical devices or changes
the plan. Accelerator leasing and `CUDA_VISIBLE_DEVICES` remain Host/control
plane responsibilities.

Build reproducibly with:

```bash
./build-wheel.sh /absolute/output/wheelhouse
```

Two clean builds currently produce wheel SHA-256
`f5c5df761a3d116b9fb12360bbc104bc76dd6b84839b14604110a66c6865b197`.
The wheel is an input to the signed plugin-package and Capsule supply-chain
statements. No publisher private key belongs in this directory.

`materialize-inputs.py` also emits the canonical unsigned plugin-package
manifest. It binds both explicit entrypoints, Plugin SDK 1.3, Runtime ABI 1.8,
the complete wheelhouse lock, and the exact provider wheel. The current
manifest SHA-256 is
`17e4725004aade11e6033d7fb1a21b8e56076a6893d8891a86affd3215dc2cc9`.
The release owner signs those bytes with `sign-plugin-package`; target agents
must never create, copy, or retain the publisher private key.

The materializer also emits `release-request.json`. This canonical, unsigned
request binds the manifest, complete wheelhouse lock, entrypoints, Runtime ABI,
requested Ed25519 publisher role, output name, and the exact post-signing
sequence through Export-V3, Capsule/OCI signing, and Runtime Host admission.
It is coordination metadata, not a signature, qualification receipt, or WIN.

Provider admission is exact-cell only: model/revision, B200 hardware,
workload, served name, capacity, context length, SM100/CUDA 13.0 capability,
FlashInfer/DeepGEMM support, TP2, and NCCL must all match. Process startup also
requires exactly two distinct `CUDA_VISIBLE_DEVICES` entries already selected
and leased by the Host/control plane; the plugin never chooses physical GPUs.

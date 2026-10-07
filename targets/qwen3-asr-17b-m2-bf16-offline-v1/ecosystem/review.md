# Qwen3-ASR M2 ecosystem review

Broad retrieval is partial, not exhaustive. Pinned sources and local dependency versions
are in broad.json. Model weights come from ModelScope and have a separate official
per-file manifest. No candidate is an accepted speedup.

- mlx: admit bounded graph, fusion, SDPA, memory and host-dispatch trials after stock
  profile and trusted gate. Local device probe confirms M2 support; it proves no gain.
- sglang-omni: admit the reviewed native MLX forward as an initial reuse candidate,
  preserving file-level notices and mapping original checkpoint at the input boundary.
  Review actual public runtime selection before external timing. Official preprocessing
  reuse and standalone callable timing must not be described as unmodified HTTP serving.
  Full SGLang/Omni server dependency and equivalent BF16 converted weights remain
  separate qualification work; no CUDA or 4-bit result is a matched baseline.
- qwen-reference: admit only unmodified official model/processor as reference and
  preprocessing owner. Optimizers may not edit it or its acceptance interpretation.
- mlx-qwen3-asr: defer until profile identifies a mechanism missing from selected
  native MLX forward; requires license, conversion and fixed-input quality review.
- qwen-asr-c: defer CPU/streaming design; this target is offline BF16 Metal, with
  no repeated-prefix audio workload to justify its encoder cache.
- qwen-asr-rust: defer runtime migration; FFI/kernel timing benefit unmeasured on
  this target and conversion/license boundaries need review.

Common graph scopes (local subgraph, decoder block, complete decode step), encoder
and LM attention, projection/MLP, KV allocation, sampling and synchronization remain
open until measured. Multi-device communication is inapplicable to this single-Metal
contract. Quantization changes precision and cannot replace the BF16 baseline.

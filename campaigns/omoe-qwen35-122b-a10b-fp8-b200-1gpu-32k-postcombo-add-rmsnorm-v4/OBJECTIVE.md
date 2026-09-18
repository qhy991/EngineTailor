# Qwen3.5 post-combination add/RMSNorm v4

## Smallest falsifiable claim

On exact source A `77c88f4e7002eb660d2b03e59eedb345eb156a72`, the existing Qwen3.5
`[B,1,3072]` inference tensors can be consumed through contiguous `[B,3072]`
metadata aliases by installed `flashinfer.norm.gemma_fused_add_rmsnorm` without
copying or changing storage.  Replacing the 96 eligible explicit BF16
residual-add plus zero-centered RMSNorm seams should improve one-load paired
B16/B32 32K graph-decode aggregate throughput by at least 3%, while each row
remains at least 0.98x A and the unchanged full FP8 gate passes.

This v4 changes exactly one authority from archived v3: under
`torch.inference_mode()`, storage identity is owned by public observable facts,
not private autograd view-tracking metadata.  `Tensor._base` and `_is_view()`
are diagnostics only and may be `None`/`False`.  The authoritative alias
contract is identical data pointer, identical untyped-storage pointer,
identical storage offset and nbytes, expected shape/stride/contiguity/dtype,
full byte identity before mutation, and mutation observed through both tensor
objects.  No clone, copy, new storage, second residual authority, or
graph-external output reset/restore is permitted.

## Immutable authorities

- source A: `77c88f4e7002eb660d2b03e59eedb345eb156a72`;
- model: exact snapshot
  `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B-FP8/snapshots/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`;
- Python: `$HOME/.venvs/sglang-qwen35-122b/bin/python`;
- hardware: exactly one leased NVIDIA B200 on literal physical GPU2;
- physical GPU3 is forbidden to enumerate, query, select, or use;
- target: `omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-decode-add-rmsnorm-v1`;
- accepted A: aggregate `1118.093460934 tok/s`, B16 `829.910300`, B32
  `1352.989070`;
- archived v3 commit: `031d52c06`;
- archived v3 RESULT SHA-256:
  `6391b5628219026cb57f7b5c568a4daa45da97c85913ea8ca056a079006df4b9`;
- archived production gate SHA-256:
  `63181ded69f58e5c04f11e02e747a6834640c560410616a91d612ab12394010a`;
- archived fresh 96-site probe SHA-256:
  `1f89d8966ba5c2185d8fcd7310b57acfba9b39945c0389655e6f34e0fc2917ab`;
- archived paired failure SHA-256:
  `1ec212e0e9396269b24e57f1a27057804edb5d90e7c14471aa790524170eb1eb`;
- archived inference-mode adjudication SHA-256:
  `436241e347c377586a200257b8820ef376c2597765b3e2d709ede0541d1266a7`.

V3 production replay and fresh projection may be inherited only after these
archived hashes, source A, model, and installed vendor identities are
revalidated.  They remain admission evidence and never count as v4 product
performance.

## Ordered experiment

1. Before runtime edits or full-model load, selectively load the exact
   embedding and representative producer-shaped BF16 tensors on physical GPU2.
   Execute the alias construction, public storage checks, FlashInfer mutation,
   and `A,A,B,B,C,C` overwrite proof inside the same
   `torch.inference_mode()` context used by production.  Record `_base` and
   `_is_view()` only as non-authoritative diagnostics.  Require zero device
   allocation, copy, adapter, or kernel from alias construction.
2. If that gate is green, reuse the archived v3 source census and fresh
   96-site projection after hash/source/vendor validation.  Do not claim a new
   projection win or rerun it merely to seek a better sample.
3. Implement one default-OFF candidate in the existing model loop and graph
   decoder.  Public storage identity checks must replace the rejected v3
   `_base` guard.  Reference, negative-control, and layer-logit paths must see
   zero fused calls.  Warm and capture must each prove exactly 12,288 fused
   calls, the 36/12/48 producer partition per 128 steps, stable storage/pointer
   ledgers, and zero Python replay entry.
4. With one checkpoint load, separately capture A (`selector=0`) and B
   (`selector=1`) graphs from the same real post-32768 snapshots.  Run five
   order-balanced paired samples for B16 and B32.  Reject foreign GPU2 compute
   processes before and after each timed block.  Preserve all CUDA and wall
   samples, arm order, token/state/self-replay hashes, selector state, source
   identity, and memory evidence.
5. WIN requires aggregate B/A `>=1.03`, B16 and B32 each `>=0.98`, every A
   floor, candidate-on full FP8 gate PASS, then a source-default flip with
   `ANE_QWEN35_ADD_RMSNORM=0` rollback followed by the configured default
   benchmark and unchanged full gate.  Before all gates pass, source default
   remains OFF.

## Failure and retry semantics

This campaign has one mechanism and one product attempt.  Scientific failures
such as wrong storage, copy/allocation, stale bytes, wrong call partition,
capture failure after the inference-mode preflight, correctness drift, or a
missed paired/gate bar terminate the task and restore exact A.  Evidence-harness
bootstrap errors and derived diagnostic/classifier errors do not become model
failures when immutable raw evidence proves the registered scientific clause;
they may be corrected without changing data, candidate, samples, or judges.
No favorable performance retry, package mutation, second direction, relaxed
judge, sub-bar ENABLE, or GPU other than physical 2 is allowed.

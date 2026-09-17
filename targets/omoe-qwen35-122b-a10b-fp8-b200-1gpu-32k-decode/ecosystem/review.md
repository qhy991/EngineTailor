# Ecosystem review — native OMoE Qwen3.5-122B 1GPU 32K decode

Reviewed 2026-08-08 against the fixed target in `broad.json`. Discovery used
official repository revisions, the installed environment, the checkpoint
manifest, the prior process-local SubCUDA reachability census, and the local
KernelWiki pages for grouped GEMM, fused MoE, Gated DeltaNet, block-FP8 GEMM,
CLC, register pressure, and MoE load imbalance.

## Target feasibility

- The B200 exposes 183359 MiB. Checkpoint inspection accounts for about 112.25
  GiB of FP8 text tensors, 1.54 GiB of BF16 text tensors, and the untied BF16
  LM head in the non-prefixed set; the complete text-generation residency is
  about 115.2 GiB.
- Twelve full-attention layers with B=32, T=32768, two KV heads, head_dim=256,
  K+V and BF16 elements require about 24 GiB. B=16 requires about 12 GiB.
- The target is feasible only with streaming native-FP8 loading, no vision/MTP,
  no full BF16 weight mirror, bounded workspaces, and measured graph-pool
  memory. Capacity remains a gate, not an assumption.

## Decisions

- `pytorch-2.11`: admitted. It is the minimal OMoE runtime and CUDA-Graph glue.
  Every graph pool and temporary must be included in peak-memory evidence.
- `safetensors-0.8`: admitted. It is the loader substrate, but the worker must
  prove selective reads and absence of retained duplicate copies.
- `flashinfer-0.6.14`: admitted. It is the fastest path to a correct initial
  attention/GDN/MoE backend. The exact generated cubin, graph legality, scale
  convention, and real B16/B32 routing schedule remain unproven.
- `deepgemm`: admitted conditionally. Block-FP8 and grouped-GEMM mechanisms fit,
  but the installed `0.1.4.post1` artifact has no pinned source revision. No
  paper or promotion claim may use it until source/binary closure and scale
  encoding are recorded. The SGLang PR 16622 failure mode makes this a
  correctness-critical check.
- `cutlass-sm100`: admitted as a bounded alternative after the baseline NCU
  census. KernelWiki reports CLC persistent grouped GEMM as appropriate for
  dynamic variable-M, while also warning about small-M underfill, routing skew,
  TMA alignment, and tail imbalance.
- `triton-3.6`: admitted for routing, permutation/reduction, cache/state, and
  graph-safe fusion prototypes. Generated SASS, not Triton source appearance,
  is authoritative.
- `transformers-5.12.1`: admitted only for architecture semantics and frozen
  oracle fixtures. It is not a benchmark backend and must be unloaded before
  native OMoE execution.
- `sglang-reference`: deferred as an integration candidate and retained as an
  external oracle only. Calling its model runner, scheduler, or server from the
  OMoE path is explicitly disallowed. Its PR 13731 and PR 16622 are useful
  primary evidence for SM100 FP8 MoE support and scale-safety risk.
- `vllm-reference`: deferred. The SM100 grouped-GEMM and small-M PRs are design
  evidence, but importing vLLM runtime code is unnecessary and outside scope.
- `tensorrt-llm-reference`: deferred. Generated MoE mechanisms may be consumed
  through the admitted FlashInfer artifact, but the full runtime is outside the
  native OMoE target.

## First-task consequence

The first worker must implement P0, not optimize a kernel: a tensor-manifest
audit, streaming FP8 loader, memory estimator, and CPU/meta smoke that proves
all required text tensors and excludes vision/MTP. It must not allocate a B200
until the estimator predicts both B16 and B32 fit with a conservative workspace
margin. NCU/PTX/SASS work begins only after an end-to-end native path passes the
oracle and graph-state gates.

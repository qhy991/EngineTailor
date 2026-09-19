---
slug: enginetailor-model-runtime-isolation
verdict: REFACTOR_COMPLETE_UNQUALIFIED
change_class: protected_infrastructure
integration_policy: owner_review
gate_status: NOT_RUN
performance_status: NOT_MEASURED
---

# Qwen3, Qwen3.5 dense and Flux VAE: code-only runtime organization

The owner requested continuing the model refactor. Their explicit code-only
scope remains in effect: no model downloads, GPU jobs or full-model/performance
qualification were required or performed. This is not a performance WIN/ENABLE
or a qualified deployment receipt.

## Source and scope

- Base: ec2dccf0a62dec91a1bcfe52ad37e1d30973b9e5.
- Refactor: 9cab5890118807be6d3e7b5126c6dfe01cd60b99.
- Branch: task/enginetailor-model-runtime-isolation.

Qwen3 now has an independent BF16 B=1 target with explicit weights, prefill,
static decode, request state and local-snapshot CLI. The compatibility adapter
routes unsupported precision/backend combinations to preserved original B=1
bodies, with an inspectable reason. It preserves existing profiler overrides.

Qwen3.5 dense now separates HybridCache and 16 candidate prefill/decode
functions. Frozen reference helpers, constructor and FP8 preparation remain in
the original module. This is phase/state separation, NOT a claim of complete
standalone target isolation. MoE and SGLang TP2 are unchanged.

Flux VAE candidate preparation, compile caches and decode live in an independent
runtime accepting an already loaded upstream VAE. The frozen oracle stays in
its original wrapper; old candidate entrypoints use the same new implementation.

Identical Llama/Qwen request lifetime and greedy generation are shared once in
omoe.sequence; snapshot SHA256 verification is shared in omoe.checkpoint. Existing
public import names and export/source-layout compatibility remain available.
Reference-dependent checkpoint I/O and Qwen3.5 cache keep trusted change-policy
protection after relocation.

## Checks actually performed

- Combined affected CPU/compatibility suite: 123 passed.
- Final frozen-reference/shared-code/export/protection checks: 4 passed.
- Release and module-layout checks: 10 passed.
- Scoped new/changed infrastructure E/F/I lint: passed.
- Projection: exactly 517 files in the reviewed inventory; no base ref moved.
- 19 reference/helper AST digests match the immutable base. Original model gates
  and the named benchmark/run entrypoints are byte-for-byte unchanged.
- Original Qwen3 B=1 bodies have fixed semantic AST digests. Independently
  reviewed Qwen3.5 moved bodies match after only normalizing the explicit
  runtime namespace; HybridCache AST is identical to its original class.

The existing Flux up3/mid-attention test modules were skipped in the local
CPU environment because Triton/cuDNN dependencies are absent. New fake tests
check their routing/cache contracts; these are not CUDA numerical evidence.

Commands:

    python -m pytest -q tests/test_qwen3_target.py tests/test_qwen35_execution_layout.py tests/test_flux_runtime_layout.py tests/test_model_runtime_organization.py tests/test_llama_target.py tests/test_llama_target_closure.py tests/test_execution_plan_runtime.py tests/test_export_engine.py
    python -m pytest -q tests/test_model_runtime_organization.py
    python -m unittest tests.test_release_is_scrubbed tests.test_module_layout_is_consistent -q

## Review and remaining limits

Cross-review covered exact extraction, runtime namespace behavior, oracle
ownership, private compile caches, paged attention compatibility, profiler
hooks and transitive source closures. No changes were made to reference math,
acceptance thresholds or workload timing protocols.

No full-model quality, actual GPU capture/fusion, FP8 accuracy or latency claim
is made. Pi05, WallOSS, Oasis, MLX and external providers were not migrated by
this batch. No target publication or source promotion to main occurs here;
main receives only the provenance archive. No optimization recipe is claimed.

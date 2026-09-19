---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: "orchestrate/change_policy.py,omoe/sequence.py,omoe/checkpoint.py,omoe/models/llama/b300_bf16_b1/engine.py,omoe/models/llama/b300_bf16_b1/generate.py,omoe/models/llama/b300_bf16_b1/run.py,omoe/models/llama/b300_bf16_b1/README.md,omoe/models/qwen3/model.py,omoe/models/qwen3/target_adapter.py,omoe/models/qwen3/legacy_b1.py,omoe/models/qwen35/model.py,omoe/models/qwen35/cache.py,omoe/models/qwen35/prefill.py,omoe/models/qwen35/decode.py,omoe/models/qwen35/README.md,omoe/models/flux/model_vae.py,omoe/models/flux/runtime.py,omoe/models/flux/README.md,omoe/models/README.md,orchestrate/exporter/profiles.py,base-manifest.paths,base-manifest.exclude,docs/TARGET-ENGINE-MIGRATION.md,docs/MODEL-RUNTIME-REFACTOR.md,tests/test_qwen3_target.py,tests/test_qwen35_execution_layout.py,tests/test_flux_runtime_layout.py,tests/test_model_runtime_organization.py,omoe/models/qwen3/b300_bf16_b1/__init__.py,omoe/models/qwen3/b300_bf16_b1/weights.py,omoe/models/qwen3/b300_bf16_b1/forward.py,omoe/models/qwen3/b300_bf16_b1/engine.py,omoe/models/qwen3/b300_bf16_b1/generate.py,omoe/models/qwen3/b300_bf16_b1/run.py,omoe/models/qwen3/b300_bf16_b1/README.md"
integration_policy: owner_review
model: "Qwen3, Qwen3.5 dense, FLUX.1 VAE source organization"
hardware: "CPU structural checks; deployment hardware remains target-specific"
accelerator_count: 1
workload: "Code-only refactor of model execution; no full-model GPU trial"
primary_metric: structural_contract_failures
metric_direction: lower
benchmark_command: "python -m pytest -q tests/test_qwen3_target.py tests/test_qwen35_execution_layout.py tests/test_flux_runtime_layout.py tests/test_model_runtime_organization.py"
benchmark_repeats: 1
noise_budget: "Not applicable to source organization"
win_bar: "Maintenance SLA: zero scoped CPU contract failures; reference AST unchanged; public callers and declared import closures preserved; no performance claim"
headroom_citation: "docs/TARGET-ENGINE-MIGRATION.md: family packages still mix trusted references, preparation and multiple execution paths"
budget_limit: "8h active work / one coherent code-refactor batch"
gate_module: omoe.models.qwen3.gate
gate_command: "python -m omoe.models.qwen3.gate 128"
precision: bf16
fp8_baseline_attr:
---

# TASK: Continue model-local runtime organization

The owner explicitly requested continuing to other models after the Llama
code-only extraction. Their previous scope remains in force: do not download
weights, start GPU jobs or make full-model/performance qualification a delivery
precondition. The registered GPU gate above is the prospective quality entry,
NOT a claim that this maintenance task will execute it or qualify all families.
No WIN/ENABLE, speedup or production-qualification receipt is issued here.

This is the existing protected-infrastructure owner-review workflow, outside
ordinary optimization campaign dispatch. Source edits live on task/<slug>, from
an exact immutable base carrying the preceding Llama refactor. The parent agent
coordinates bounded independent family work and reviews the resulting changes.

## Deliveries

1. Qwen3: an independent BF16 B=1 target with visible weight preparation,
   prefill/decode and generation. Preserve Q/K normalization and the existing
   residual arithmetic. Keep legacy options/FP8/batched/serving modes callable;
   do not route unsupported existing modes through a narrower target silently.
2. Qwen3.5 dense: make hybrid cache ownership, candidate prefill and static
   decode legible in separate owned modules, preserving recurrent DeltaNet and
   attention state semantics, existing options and the original trusted oracle.
   Do not claim a new fully isolated engine if the reference/configuration seam
   still participates in construction; document exactly what has moved.
3. FLUX VAE: isolate candidate preparation, compilation and decode from the
   frozen reference wrapper, with a usable runtime module that does not import
   the old oracle module. Preserve variants, shape policy and negative controls.
4. Update actual source maps, exporter/profile closures and exact projection
   inventory; preserve all public entrypoints. Archive exact outcome evidence
   as code-only maintenance, without runtime promotion or qualified publication.

## Constraints

No oracle, gate, benchmark or input semantics change. Do not write a universal
BaseEngine. Reuse the existing shared checkpoint/DecodeGraph helpers where
appropriate. No private duplicate scheduler, no unsupported model claims.
Workers edit only their assigned subset of the exact source list. Any necessary
scope addition is recorded before edits. Do not rewrite unrelated local files.

## Checks

Use focused CPU/tiny/fake contracts, existing affected tests and static oracle
comparison. Prefer exact extraction over numerical rewriting. Verify that the
normal public calls reach the new execution, not only new modules in isolation.
Check environment/plan behavior, cache lifetimes, closure and export paths.
Clearly report CUDA-dependent checks unrun rather than hiding or fabricating
results. Do not repeat the full repository suite after each small edit.

## Shared-consumer scope clarification

Qwen3 and Llama now have identical contiguous request lifecycle and greedy
pending-token code. Extract these existing implementations into omoe/sequence.py,
retaining old module re-exports. Move the existing snapshot hash checker into
shared checkpoint I/O and use it in both CLIs. This is genuine two-consumer
reuse, not a universal model superclass. Preserve legacy profiler overrides
through explicit compatibility routing rather than bypassing instrumentation.

## Trusted dependency protection

The shared checkpoint reader and the relocated Qwen3.5 HybridCache are reached
by reference execution. Preserve their trusted ownership by adding their exact
paths to the existing change-policy protection list; candidate-only forward,
request and capture modules remain optimization surfaces. This is part of
keeping the original oracle boundary intact during relocation.

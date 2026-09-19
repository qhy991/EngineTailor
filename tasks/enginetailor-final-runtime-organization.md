---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: "tasks/enginetailor-llama-b1-isolation.md,tasks/enginetailor-model-runtime-isolation.md,tasks/enginetailor-action-runtime-isolation.md,tasks/enginetailor-final-runtime-organization.md,omoe/models/mlx/runner.py,omoe/models/mlx/contracts.py,omoe/models/mlx/snapshot.py,omoe/models/mlx/variants.py,omoe/models/mlx/runtime.py,omoe/models/mlx/README.md,omoe/models/qwen35/model_moe.py,omoe/models/qwen35/state_moe.py,omoe/models/qwen35/README.md,omoe/models/qwen35/SGLANG-TP2.md,omoe/models/llamacpp/README.md,omoe/models/omdepth/README.md,omoe/models/kimi/README.md,omoe/models/README.md,orchestrate/change_policy.py,base-manifest.paths,base-manifest.exclude,docs/TARGET-ENGINE-MIGRATION.md,docs/REFACTOR-COMPLETION.md,tests/test_mlx_runtime_layout.py,tests/test_qwen35_moe_layout.py,tests/test_final_runtime_organization.py"
integration_policy: owner_review
model: "MLX, Qwen3.5 MoE and external adapter organization"
hardware: "CPU structural checks; existing deployment targets unchanged"
accelerator_count: 1
workload: "Code-only action/rollout path refactor; no full-model GPU trial"
primary_metric: structural_contract_failures
metric_direction: lower
benchmark_command: "python -m pytest -q tests/test_mlx_runtime_layout.py tests/test_qwen35_moe_layout.py tests/test_final_runtime_organization.py"
benchmark_repeats: 1
noise_budget: "Not applicable to source organization"
win_bar: "Maintenance SLA: zero scoped CPU contract failures, frozen reference ASTs unchanged, existing public callers and ownership preserved; no performance claim"
headroom_citation: "docs/TARGET-ENGINE-MIGRATION.md: action and rollout families need model-local execution/state ownership, not an LLM token interface"
budget_limit: "8h active work / one coherent refactor batch"
gate_module: omoe.models.mlx.gate
gate_command: "python -m omoe.models.mlx.gate"
precision: bf16
fp8_baseline_attr:
---

# TASK: Complete model runtime organization

Owner explicitly requests completion of the remaining code refactor, without weights downloads, GPU runs or repeated broad testing. This protected-infrastructure owner-review task starts at 13562ccc749dc09e265e1bd3f6495156b5316a9c and consolidates the earlier deliveries. It is not a performance campaign or a qualified runtime promotion.

MLX: separate cohesive candidate/runtime and snapshot/contracts responsibilities while retaining runner public names, mutable patch seams, lazy imports and evaluation/timing semantics. Preserve all oracle/gate/benchmark functions and variant behavior.

Qwen3.5 MoE: separate weights/state ownership from the shared frozen reference/candidate math, keeping existing exports and backend/graph callers compatible. Do not split frozen math merely for uniformity.

External adapters: complete local navigation and explicit pinned source/input/output/entrypoint ownership for llama.cpp, SGLang TP2, OMDepth and Kimi. Existing contracts and gates remain authoritative; no fake engine implementations.

Parent coordinates bounded disjoint family workers, cross-consumer dependency review, exact projection inventory, final documentation and consolidated source branch. Update this exact scope before new paths. Keep frozen reference ASTs, thresholds, protocols and historical target pins unchanged. Run only relevant CPU/fake checks and structural reviews. No main runtime promotion or target publication; archive immutable completion evidence on main.

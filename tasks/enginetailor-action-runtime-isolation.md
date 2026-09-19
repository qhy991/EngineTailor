---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: "omoe/models/oasis/context.py,omoe/models/pi05/model.py,omoe/models/pi05/runtime.py,omoe/models/pi05/README.md,omoe/models/oasis/model.py,omoe/models/oasis/runtime.py,omoe/models/oasis/graphs.py,omoe/models/oasis/README.md,omoe/models/walloss/runtime.py,omoe/models/walloss/contracts.py,omoe/models/walloss/swiglu.py,omoe/models/walloss/flow.py,omoe/models/walloss/README.md,omoe/models/README.md,orchestrate/change_policy.py,base-manifest.paths,base-manifest.exclude,docs/TARGET-ENGINE-MIGRATION.md,docs/ACTION-ROLLOUT-REFACTOR.md,tests/test_pi05_runtime_layout.py,tests/test_oasis_runtime_layout.py,tests/test_walloss_runtime_layout.py,tests/test_action_runtime_organization.py"
integration_policy: owner_review
model: "Pi05, WallOSS and Oasis runtime organization"
hardware: "CPU structural checks; existing deployment targets unchanged"
accelerator_count: 1
workload: "Code-only action/rollout path refactor; no full-model GPU trial"
primary_metric: structural_contract_failures
metric_direction: lower
benchmark_command: "python -m pytest -q tests/test_pi05_runtime_layout.py tests/test_oasis_runtime_layout.py tests/test_walloss_runtime_layout.py tests/test_action_runtime_organization.py"
benchmark_repeats: 1
noise_budget: "Not applicable to source organization"
win_bar: "Maintenance SLA: zero scoped CPU contract failures, frozen reference ASTs unchanged, existing public callers and ownership preserved; no performance claim"
headroom_citation: "docs/TARGET-ENGINE-MIGRATION.md: action and rollout families need model-local execution/state ownership, not an LLM token interface"
budget_limit: "8h active work / one coherent refactor batch"
gate_module: omoe.models.pi05.gate
gate_command: "python -m omoe.models.pi05.gate"
precision: bf16
fp8_baseline_attr:
---

# TASK: Separate action and rollout runtime responsibilities

The user asked to continue the code refactor. Their explicit no-download,
no-GPU/full-model-testing delivery scope persists. The registered gate above is
prospective qualification metadata, not a claim that it qualifies all families
or must run for this source maintenance delivery. No optimization WIN/ENABLE,
performance claim or qualified deployment receipt is issued here.

This is protected-infrastructure owner-review work, not an ordinary GPU
optimization campaign. The task worktree starts at the exact preceding code
commit. Parent coordinates bounded independent family work, source review,
focused CPU checks and evidence archival. Do not modify main runtime source.

## Family deliveries

- Pi05: separate the candidate vision/prefix/action/denoise orchestration and
  candidate-only helper code from the frozen reference. Keep public methods,
  compile/graph fallback ordering, quantization contexts, RNG and break-stage
  controls unchanged. Existing loader, Gemma backbone, graph and compiler stay
  where they are unless a precise scope amendment is recorded first.
- Oasis: separate candidate denoiser dispatch/installation and capture lifetime
  from frozen rollout/noise/DDIM/output semantics. Keep reversible shadows,
  context/glue integration, warmup/graph keepalive and current variants intact.
- WallOSS: split the already independent but large runtime into meaningful
  preparation/execution/finalization, reversible native-SwiGLU installation and
  shared result/contracts. Keep runtime entrypoints, registry identities,
  mutable statistics/hooks and graph-executor ownership compatible.

Do not force these into the dense-LLM sequence API or invent a universal
BaseEngine. Do not duplicate real execution bodies while calling the move a
refactor. A compatibility entry should reach the one new implementation.
Do not claim full standalone export if construction or reference helper reuse
still remains. Retain rejected/conditional choices unchanged in this structural
pass; any portfolio deletion needs separate archival/caller evidence.

## Constraints and checks

Frozen oracle bodies and transitive local helpers remain exactly unchanged.
Gate, benchmark, loader, inputs, action/rollout numerical bars and timing
protocols are not modified. Explicitly preserve no-grad/inference/autocast
contexts and try/finally restoration, not only tensor formulas.

Use exact extraction and meaningful small/fake CPU contracts at public entry
points. Static AST/digest checks bind the source base without requiring a full
Git history in future CI. No GPU jobs, packages, model downloads or repeated
whole-repository tests. Update documentation and exact source inventories;
new reference-dependent modules must retain trusted protection if any are moved.

Only the exact listed source paths may change. Workers own disjoint subsets.
Parent records source review, unrun hardware validation, commit and report, and
archives immutable evidence before any cleanup. Published base/target refs and
existing artifact schemas are not changed by this batch.

## Oasis dependency clarification

The temporal-context capture currently imports _CapturedDenoiser from model.py.
Retarget that exact import to graphs.py so the independent candidate denoiser
closure does not pull in the oracle module. No context math/state policy changes.

## Precision metadata scope

The scalar bf16 field belongs to the registered prospective Pi05 gate only;
this is a cross-family maintenance contract, not a new shared numerical target.
Oasis keeps its existing FP16 autocast and each family keeps its own quality
contract. No inference precision is changed or qualified by this task.

---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: "AGENTS.md,CLAUDE.md,base-manifest.exclude,base-manifest.paths,omoe/substrate.py,omoe/models/llama/gate.py,omoe/models/llama/gate_hf.py,omoe/models/llama/bench.py,orchestrate/change_policy.py,orchestrate/campaign/lifecycle.py,orchestrate/reproduce_campaign.py,scripts/make_base.sh,tests/test_minimal_substrate.py,tests/test_campaign_target_lifecycle.py,tests/test_reproduce_campaign.py,environments/requirements-substrate.txt,README.md,docs/SUBSTRATE.md,docs/ARCHITECTURE.md,docs/TARGET-LIFECYCLE.md,docs/reproduction/README.md,docs/TARGET-ENGINE-MIGRATION.md"
integration_policy: owner_review
model: "Reusable substrate and existing Llama worked example"
hardware: "CPU structural checks on Apple M4; no target GPU qualification"
accelerator_count: 1
workload: "Synthetic BF16 Llama B=1 prefill, decode, generation and governed source projection"
primary_metric: structural_contract_failures
metric_direction: lower
benchmark_command: "python -m pytest -q tests/test_minimal_substrate.py tests/test_campaign_target_lifecycle.py tests/test_reproduce_campaign.py tests/test_checkpoint.py tests/test_smoke.py"
benchmark_repeats: 1
noise_budget: "Not applicable to infrastructure correctness"
win_bar: "Maintenance SLA: zero scoped failures; actual projected smoke, full Llama fixture and projected CPU suite pass; frozen definitions and shared loader identity preserved. No performance claim."
headroom_citation: "docs/ARCHITECTURE.md: stale pre-package base exclusions retain unrelated families"
budget_limit: "8h active maintenance / one coherent migration"
gate_module: omoe.models.llama.gate
gate_command: "python -m omoe.models.llama.gate"
precision: bf16
fp8_baseline_attr:
---

# Minimal complete substrate maintenance

Owner requests implementing the minimal complete starting substrate first.
This is protected infrastructure maintenance at dispatch source
`b145a70af63c46963d120efc04ca460234cf943f`, not a GPU optimization campaign.
The real-model gate is recorded as the unchanged target authority and NOT_RUN;
the CPU fixture must not be reported as target qualification or a WIN.

Keep one existing complete Llama path, its frozen reference, reusable op
checks, task contracts, independent verification, durable campaign lifecycle
and recipes. Remove unrelated target/runtime/evidence dependencies from the
generated base only. Preserve all main source and archives. Validate the
projection itself and retain exact source/manifest receipts. Existing campaign
pins are immutable; the existing MLX reproduction entry must continue using
the explicit existing-target lifecycle instead of broadening generic base.

No target forward/oracle math, acceptance threshold, real-model timing protocol,
or imported loader implementation may change. Directly import the existing
shared checkpoint functions by identity. Provide a portable complete CLI,
dependencies, concrete phase measurements and a path from base to one target.
Keep changes on the isolated maintenance branch until reviewed checks finish.

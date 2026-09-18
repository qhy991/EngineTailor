---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: "omoe/bench_llamacpp_metal.py,omoe/gate_llamacpp_metal.py,omoe/llamacpp_metal_contract.py,omoe/smoke_llamacpp_metal.py,omoe/testdata/qwen35_m2_teacher_forced.txt,orchestrate/change_policy.py,orchestrate/gate_registry.py,orchestrate/task_contract.py,orchestrate/verify.sh,orchestrate/verify_config.py,tasks/qwen35-2b-m2-llamacpp-phase0-owner-review.md,tests/test_llamacpp_metal_adapter.py,tests/test_task_contract.py"
integration_policy: owner_review
model: "Qwen3.5-2B Q4_K_M GGUF sha256:57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8"
hardware: "MacBook Air Mac14,2; Apple M2 10-core GPU; 16 GB unified memory; Metal 3"
workload: "Phase-0 acceptance only; pinned llama.cpp dafeb464e, native kill-switch fallback versus selected single-token Metal profile"
primary_metric: phase0_llamacpp_metal_invariants_passed
metric_direction: higher
benchmark_command: "python3 -m unittest tests.test_llamacpp_metal_adapter tests.test_task_contract tests.test_campaign_control_plane.VerifyConfigTests tests.test_glm52_remote.RegistryCompatibilityTests"
benchmark_repeats: 1
guardrail_command: "python3 -m unittest tests.test_llamacpp_metal_adapter tests.test_task_contract"
noise_budget: "zero invariant failures; no performance WIN may be claimed by this task"
metric_level: L2
cell: "17"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: Q35-M2-P0-LLAMACPP-METAL-GATE
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "decode-m1-gemv-vs-e2e-hbm,weight-only-w8-scoped-by-m-metal"
direction_id: "q35-m2-p0-llamacpp-metal-gate"
direction_policy_version: 1
win_bar: "ENABLE SLA = focused control-plane tests green, target smoke PASS, faithful GATE PASS at >=98% top-1, and candidate-only CONTROL PASS; this task cannot claim a latency WIN"
headroom_citation: "campaigns/qwen35-2b-m2-llamacpp-omoe/SEED-EVIDENCE.md: preliminary tg128 13.22 versus 9.95 tok/s (+33%) and exact-shape operator ratios 1.17-1.75x are blocked by the missing OMoE execution adapter and thermal board"
budget_limit: "one owner-review implementation, <=8h wall, no performance candidates and no self-extension"
gate_module: omoe.gate_llamacpp_metal
gate_command: "env ANE_LLAMA_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/llama-qwen35-m2 ANE_LLAMA_BUILD_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/llama-qwen35-m2/build-m2-opt ANE_MODEL_DIR=$HOME/Documents/Codex/2026-08-11/gei-w/work/models/Qwen_Qwen3.5-2B-Q4_K_M.gguf ANE_LLAMACPP_PROFILE=combined python3 -m omoe.gate_llamacpp_metal"
precision: q4_k_m
fp8_baseline_attr: ""
---

# TASK: owner-review the pinned GGUF + llama.cpp + Metal acceptance substrate

This is the Phase-0 bootstrap for cell 17, not an ordinary candidate and not a
performance result. The owner directive and exact target live in
`campaigns/qwen35-2b-m2-llamacpp-omoe/OBJECTIVE.md`. Implement only the source
surface declared above.

## Fixed trust boundary

- Verify the exact model name, size, SHA-256, llama.cpp baseline ancestry,
  candidate commit, clean checkout, build directory, Darwin arm64 host, and
  required binaries before a model load.
- The candidate binary at `dafeb464e` contains both selected paths and their
  native kill switches. Profiles are only `fallback`, `q4`, `swiglu`, and
  `combined`; no free-form environment or command is accepted.
- The fixed teacher-forced fixture is a whole-file protected judge input.
  Native fallback produces the same-quant log-probability reference. Faithful
  acceptance requires `Same top p >=98%`.
- The derived negative control may corrupt candidate observations only. It must
  preserve the model, fixture, fallback observations, forced inputs, and
  execution binary, and must drive same-top below 5%.
- The Paris/fixed-output probe uses temperature zero, seed 1234, fixed context,
  and exact candidate-versus-fallback output comparison.
- The target smoke is deliberately independent of the generic CUDA/PyTorch
  package smoke. Existing gates retain their historical smoke and serialized
  contract shape unchanged.

## Thermal board

The benchmark adapter emits raw JSON for balanced `3xABBA + 3xBAAB`, preserves
every arm and thermal snapshot, computes per-block and median paired throughput
ratios, and runs a balanced prompt-processing guardrail. `--quick` is structural
self-test only and cannot support a WIN. The authoritative task command omits
`--quick`, uses tg128, and requires >=5% decode gain, directional consistency,
and prompt throughput not worse than 3%.

## Required review sequence

1. Compile this task with `python3 -m orchestrate.task_contract ... --strict`.
2. Run the exact focused unit-test command.
3. Run `bash -n orchestrate/verify.sh` and review the complete protected diff.
4. Run target-specific smoke with the exact gate environment.
5. Run faithful gate, then mechanically derived `--negative-control`.
6. Run the quick board only to validate parsing, schema, order, and raw evidence.
7. Commit the reviewed Phase-0 substrate. Do not claim ENABLE until the exact
   committed branch repeats steps 1-6.

After owner landing, freeze this surface. Ordinary campaign workers may only
select one registered profile and run the exact gate/board; attempts to edit
these files are guard failures.

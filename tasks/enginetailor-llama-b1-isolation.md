---
task_contract_version: 2
change_class: protected_infrastructure
source_change_paths: "tests/fixtures/llama_target_pre_refactor.py,tests/fixtures/checkpoint_pre_refactor.py,omoe/__init__.py,orchestrate/exporter/profiles.py,tests/test_export_engine.py,omoe/models/README.md,omoe/checkpoint.py,omoe/backends/decode_graph.py,omoe/models/qwen3/loader.py,omoe/models/qwen3/graph_decode.py,omoe/models/llama/model.py,omoe/models/llama/target_adapter.py,omoe/models/llama/b300_bf16_b1/__init__.py,omoe/models/llama/b300_bf16_b1/weights.py,omoe/models/llama/b300_bf16_b1/forward.py,omoe/models/llama/b300_bf16_b1/engine.py,omoe/models/llama/b300_bf16_b1/generate.py,omoe/models/llama/b300_bf16_b1/run.py,omoe/models/llama/b300_bf16_b1/README.md,tests/test_checkpoint.py,tests/test_decode_graph.py,tests/test_llama_target.py,tests/test_llama_target_cuda.py,tests/test_llama_target_closure.py,tests/test_module_layout_is_consistent.py,base-manifest.paths,base-manifest.exclude,docs/LLAMA-TARGET-DESIGN.md,docs/TARGET-ENGINE-MIGRATION.md,docs/LLAMA-TARGET-IMPLEMENTATION.md"
integration_policy: owner_review
model: "Llama-3.1-8B-Instruct; checkpoint identity must be pinned before GPU qualification"
hardware: "1x NVIDIA B300"
accelerator_count: 1
workload: "BF16 batch=1 greedy; PP contexts=4096,8192; TG contexts=4096,8192 decode_steps=64; five repeats; gate teacher steps=128"
primary_metric: tg4k_bf16_ms_tok
metric_direction: lower
benchmark_command: "python -m omoe.models.llama.bench --pp 4096,8192 --tg 4096,8192 --decode 64 --path fast --repeats 5 --seed 0 --noise-pct 0.5 --noise-ms 0.3 --require-noise --json-out benchmark.json"
benchmark_repeats: 5
guardrail_command: "python -m omoe.models.llama.gate 128"
noise_budget: "Existing per-row max-min <= max(0.5% median,0.3ms); fresh paired A/A calibration required before interpreting any A/B"
win_bar: "Structural-maintenance SLA: independent gate PASS and each PP/TG paired median latency <=101% of the exact source baseline under unchanged timing; no speedup or optimization WIN claimed; inconclusive noise is not acceptance"
headroom_citation: "docs/LLAMA-TARGET-DESIGN.md sections 2,8,9: measured source coupling and timing boundaries; structural maintenance, not a kernel speedup hypothesis"
budget_limit: "8h active implementation and verification / one structural candidate; remote unavailability recorded separately"
gate_module: omoe.models.llama.gate
gate_command: "python -m omoe.models.llama.gate 128"
precision: bf16
fp8_baseline_attr:
---

# TASK: Implement the approved Llama standalone target design

## Ownership and dispatch

This is the user-authorized protected-infrastructure maintenance workflow, not
an ordinary performance campaign. The user's approval covers implementing the
reviewed design. `owner_review` does not bypass the oracle guard: protected I/O
changes receive explicit semantic review, and frozen oracle ASTs remain exact.
No automatic source integration, `main` promotion or target publication occurs
before the independent quality/performance qualification.

The design commits are the immutable input. The worker worktree records that
exact commit in `.task-base`; .task-contract.json is compiled from this file.
The caller/manager retains the active completion goal. A GPU campaign is not
started merely to rename or extract infrastructure; once accelerator trials
are possible, all runs use the host's mandatory GPU broker.

## Scope

Implement docs/LLAMA-TARGET-DESIGN.md stages A-C: shared checkpoint I/O and
single-request graph mechanism, target weights/forward/request state/generation,
legacy candidate adapters and standalone CLI. Add meaningful CPU and optional
CUDA contracts. Preserve all frozen oracle bodies/class bindings, existing gate
semantics, benchmarks and timing boundaries. Keep Qwen/Llama legacy imports
working with one implementation of shared I/O/capture.

Only the exact listed paths may change. Standalone export qualification and
artifact profile work is a follow-up bounded task after this runtime slice is
verified; the manager must complete it to satisfy the overall design, and must
not treat this task alone as completion of the user's goal.

## Verification and evidence

Start with CPU smoke, unchanged-loader comparison and existing affected tests.
Validate multiple borrowed caches, prefix adoption, graph/capacity/lifetime,
pending-token semantics, environment isolation, and clean import closure.
Use an independent reviewer for oracle changes and source-path reachability.

For real B300 qualification, first record pinned checkpoint file hashes and
source, complete selected environment, broker job id/state, and exact baseline
commit. Run unchanged gate + negative control and the pinned benchmark before
and after. Preserve graph capture within the existing benchmark interval.
Record standalone-path reachability and compare standalone output under the
same teacher inputs. Record warm replay separately if measured.

If remote hardware is unavailable, finish independently useful CPU implementation
and report GPU acceptance as pending. Do not fabricate a GATE PASS, WIN, model
revision, baseline or runtime receipt. Keep the task and parent goal incomplete.

## Completion

Report exact files, tests and unresolved qualification in RESULT.md. Commit
source only after CPU structural checks and independent review. The manager
owns subsequent export/publication and final completion. Never modify unrelated
untracked files, download new weights, or install target dependencies silently.

## Owner amendment: hardware

The user explicitly changed the execution host to B300-M2 because B200 is no
longer available. First target is single B300 (sm_103), BF16, B=1. Package
paths use b300_bf16_b1. The earlier B200 design/source supplies implementation
semantics only; all device qualification and baseline measurements must be
new on B300. Never relabel B200 measurements. This amendment precedes any GPU
run and is included in the recompiled task contract.

## Owner amendment: code-refactoring delivery, no model download required

The user explicitly prioritizes code refactoring and permits skipping full-model
GPU qualification and repeated tests in this delivery. Complete a coherent
shared-core + standalone target + compatible caller refactor with focused CPU
checks. Do not download weights or make full GPU gates/performance reruns a
completion prerequisite. The original GPU command/metric block remains the
future qualification protocol only, not a claim of checks executed now.
No performance, B300 model-quality or qualified-publication claim is allowed.
This explicit owner instruction supersedes the earlier delivery requirement
for independent full-model qualification. Publishable qualified receipts remain
unissued. Retain a clear record of unrun GPU validation.

## Infrastructure closure amendment

The shared root namespace and existing exporter source profiles are included
in the authorized refactor scope: lazy public re-exports preserve omoe's API
without importing unrelated plan code into the standalone target, and export
profiles must include the new transitive source dependencies. Existing issued
artifact schemas and oracle semantics remain unchanged.

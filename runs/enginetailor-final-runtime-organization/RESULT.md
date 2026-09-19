---
slug: enginetailor-final-runtime-organization
verdict: REFACTOR_COMPLETE_UNQUALIFIED
change_class: protected_infrastructure
integration_policy: owner_review
gate_status: NOT_RUN
performance_status: NOT_MEASURED
---

# Complete MLX, MoE and external adapter organization

Owner explicitly requested completion of the code refactor without weight
fetches, GPU trials or repeated broad model testing. All previous runtime
batches are ancestors of this task; their current task specifications are also
consolidated here. This is maintenance, not optimization WIN/ENABLE.

- Base: 13562ccc749dc09e265e1bd3f6495156b5316a9c
- Source commit: e9f2d1c20c08599cce104b11a9094e2e4d0bb13e
- Branch: task/enginetailor-final-runtime-organization

## Delivered

MLX runner delegates workload/results to contracts, checkpoint identity to
snapshot, candidate declarations to variants and session/cache ownership to
runtime. Candidate install/restore, arithmetic and measurement remain in the
original runner. All 69 original top-level function/class ASTs are unchanged.
Existing public imports, live installation/import/session hooks and in-place
registry mutation remain valid. Rebinding copied private globals on runner
does not change the new owning module; documentation names that limitation.

Qwen3.5 MoE weight/state classes moved verbatim, with original imports retained.
The complete model class is unchanged. State reset, fixed shapes, allocations,
BF16 recurrent state and graph snapshot compatibility are retained. New trusted
state and MLX measurement dependencies receive whole-file protection.

External llama.cpp, SGLang TP2, OMDepth and Kimi have concrete source/entrypoint,
input/output, provenance and qualification guides. Their existing adapters
were already the correct execution seam: no new fake runtime layer was added.
OMDepth's missing revision/hash enforcement and Kimi's operator-only scope are
explicit. Historical B200 contracts are not relabeled B300.

Final source map, migration status and Chinese completion record are updated.
The exact prospective base inventory is 533 files; full-tree adapter navigation
and its tests are excluded where they depend on excluded provider artifacts.
No base/target publication ref or artifact schema changed.

## Checks actually performed

Parent's combined scoped check:

    python -m pytest -q tests/test_mlx_runtime_layout.py tests/test_qwen35_moe_layout.py tests/test_final_runtime_organization.py tests/test_module_layout_is_consistent.py tests/test_release_is_scrubbed.py

25 passed, 101 subtests passed; one existing pynvml deprecation warning.
The retained log is sanitized without altering the result.

MLX worker also ran:

    python -m pytest -q tests/test_gate_mlx.py tests/test_bench_mlx_product.py tests/test_bench_mlx_stock.py tests/test_bench_mlx_product_ab.py

58 passed in 0.23s, exit 0 (worker tool output chunk 50920a; no separate raw log
was saved). This is a worker-reported executed check, not an independently
repeated run. Cross-review independently inspected moved definitions/seams.

Parent independently compared 10 oracle modules, 54 roots and reachable local
helpers against original release source 8f99aac: unchanged. Parent independently
compared all 69 MLX definitions and all three MoE classes with the immediate
base: unchanged. Scoped Ruff and whitespace checks pass. All 26 changed paths
are admitted by the compiled task. Projection was materialized with the real
exclusion shell semantics using a temporary index, without moving refs.

This is not a full automatic guard PASS: protected infrastructure relocation
and imports were reviewed as the task explicitly permits. GPU/model gates,
Metal execution, latency and deployment qualification were NOT_RUN. No weights,
dependencies or environment changes were made.

## Completion

The agreed code organization across native models and external adapters is
complete. Existing frozen helper reuse in dense/action/rollout paths is an
explicit design boundary, not an unfinished mechanical migration. Main gets
only the immutable provenance archive. The consolidated task branch remains
available for review; target-specific numerical/performance qualification is a
separate future activity, not a prerequisite added to this delivery.

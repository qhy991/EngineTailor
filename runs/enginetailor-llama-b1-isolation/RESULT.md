---
slug: enginetailor-llama-b1-isolation
verdict: REFACTOR_COMPLETE_UNQUALIFIED
change_class: protected_infrastructure
integration_policy: owner_review
model: Llama-3.1-8B-Instruct
hardware: B300 intended deployment; checks performed on CPU
precision: bf16
gate_status: NOT_RUN
performance_status: NOT_MEASURED
---

# Llama standalone target: code-only refactor complete

The owner approved the detailed target design, changed the intended accelerator
from unavailable B200 to B300-M2, then explicitly requested code refactoring
without making model download, full-model GPU gates or performance reruns a
delivery prerequisite. This is not a WIN/ENABLE performance result and must
not be used as a qualified model or deployment receipt.

## Source

- Immutable source base: cde9bd5768029ba830facf0eab862b6dba03ba51.
- Refactor source commit: ec2dccf0a62dec91a1bcfe52ad37e1d30973b9e5.
- Task branch: task/enginetailor-llama-b1-isolation.
- Shared checkpoint I/O and B=1 CUDA capture/replay now have one implementation.
- Llama target owns prepared weights, ordered forward, request state, immutable
  binding, greedy generation and an explicit local-snapshot CLI.
- Existing Qwen/Llama loader, graph and candidate interfaces remain compatible;
  paged Llama serving uses the same eager forward under its original storage
  lifecycle. Root public plan symbols remain available through lazy imports.
- Existing exporter source profiles and exact base inventory include the new
  transitive dependencies. Published refs/artifact schemas are not changed.

## Checks actually performed

The affected CPU/compatibility suite passed 101 tests and 3 subtests. It covers
checkpoint equivalence against a frozen pre-refactor source fixture, tiny BF16
candidate math, borrowed/interleaved/prefix/paged caches, capture sequencing
with an explicitly simulated CUDA interface, lifecycle and no new decoder
reference cycle, independent import closure, execution plans and exports.
Release/module-layout checks passed 10 tests. New/edited infrastructure passed
scoped E/F/I lint. The projected file inventory exactly matches 499 paths.

Frozen Llama/Qwen oracle ASTs and ambient model bindings were compared directly
to the immutable source base: no differences. Llama gate, HF gate, benchmark
and KVCache files were compared byte-for-byte: unchanged. This limited check
is not an assertion that the automatic oracle guard would accept protected
infrastructure edits without the required maintenance review.

Commands:

    python -m pytest -q tests/test_checkpoint.py tests/test_decode_graph.py tests/test_llama_target.py tests/test_llama_target_closure.py tests/test_execution_plan_runtime.py tests/test_export_engine.py
    python -m unittest tests.test_release_is_scrubbed tests.test_module_layout_is_consistent -q

## Independent review fixes

Corrected warmup scratch-index stream ordering, preserved the complete paged
serving path, removed a new decoder callback reference cycle, and made cleanup
failure invalidate calls while preserving resource ownership for a retry.

## Explicitly not performed

No 8B weights were downloaded or loaded. No full-model GPU gate, HF check,
negative control, real CUDA capture qualification, latency measurement or
qualified publication was performed. The optional real-CUDA fixture test is
not a passed hardware result.

The broker environment probe gpuq-6b59f572f017 was queued, then cancelled after
the owner clarified code-only scope: terminal state cancelled, exit 130,
reason cancel requested. Its GPU payload never ran. No shared environment was
modified and no model service was started.

No reusable optimization recipe is claimed: this is source organization and
state-ownership maintenance, not a measured optimization experiment. Keep the
source worktree for review; do not clean it or promote qualified runtime source
on the strength of these CPU checks alone.

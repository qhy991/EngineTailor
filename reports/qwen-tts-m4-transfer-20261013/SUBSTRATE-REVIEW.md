# Substrate inventory repair for M4 TTS preparation

2026-10-13. Author: root; independent CPU reviewer: root/metal_transfer_evidence.

The new-campaign preflight failed because four existing committed paths were
not classified. No target source was changed by this repair.

Exclude `orchestrate/campaign/hmz_flame_runtime.py`: this optional executor pins
a concrete Astra/Claude provider pair. Full-file and reverse-reference review
found no shared-substrate consumer. Its dependency on shared hmz_runtime is
one-way. Generic hmz_executor invokes hmz_runtime, whose dynamic flow selects
hmz_flow for goal and the external SDK for ralph_loop.

Include these reusable mechanism recipes in the exact path inventory:

- metal-mpp-cooperative-operand-contract
- metal-shader-registration-history
- mlx-row-pruning-shape-fidelity

The independent reviewer approved this classification after reading the files,
manifests, shared runtime/executor and dynamic-flow implementation. Historical
target evidence remains excluded. This review does not approve flame runtime
behavior, TTS numerical acceptance, or any optimization gain.

## Concurrent-main reconciliation

While projection was running, independent work committed a9cd164a to include
the flame runtime, and e60c6de7 repaired the recipe index's misclassification
of campaign evidence links. Both commits were reread. The same independent
reviewer approved keeping the alternate inclusion: the runtime has no model,
hardware, weights or experiment-data dependency, and optional SDK imports are
lazy. The pinned agent pair restricts executor configuration, not target state.
Remove only this task's exclusion and preserve the concurrent inventory choice.
The original review above remains historical; this section is the final choice.

Concurrent commit cb9d9d9f subsequently removed the inventory inclusion before
our reconciliation landed. Restore the originally reviewed exclusion so the
two manifests agree at the actual current tip. Both classifications were
reviewed as defensible; this final reconciliation uses exclusion and avoids
reapplying the other task's reverted inclusion.

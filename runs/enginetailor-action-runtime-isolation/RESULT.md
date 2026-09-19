---
slug: enginetailor-action-runtime-isolation
verdict: REFACTOR_COMPLETE_UNQUALIFIED
change_class: protected_infrastructure
integration_policy: owner_review
gate_status: NOT_RUN
performance_status: NOT_MEASURED
---

# Pi05, Oasis and WallOSS: code-only action/rollout runtime organization

The user requested continuing the model refactor. The previously explicit
code-only scope persists: no weight download, GPU workload, full-model gate or
performance rerun is a delivery prerequisite. This is not an optimization
WIN/ENABLE, shared numerical target or qualified deployment receipt.

## Source

- Base: 9cab5890118807be6d3e7b5126c6dfe01cd60b99.
- Refactor: 13562ccc749dc09e265e1bd3f6495156b5316a9c.
- Branch: task/enginetailor-action-runtime-isolation.

Pi05 candidate orchestration and candidate-only helpers live in runtime.py,
with old signatures and live model-module bindings retained. Frozen computation
stages, constructor, Gemma, KVBuffer, graph/compiler executors remain in place.
It is not a standalone exported model.

OasisDenoiserRuntime owns candidate shadows/context/glue/caches; graphs.py owns
the original captured denoiser. OasisRollout inherits the same candidate code
while its constructor, noise/DDIM/rollout/output oracle stays unchanged. The
context capture import now targets graphs instead of the oracle module. Full
rollout still depends on upstream/reference infrastructure.

WallOSS separates contracts, reversible native-SwiGLU installation and flow
execution. Public runtime remains the sole registry and mutable statistics
owner; real function objects are re-exported so identities and source-visible
contracts remain usable. The old oracle wrapper is byte-for-byte unchanged.

## Checks actually performed

- Focused CPU/fake suite: 25 passed, 1 skipped.
- Release/module-layout checks: 10 passed.
- Scoped syntax/undefined-name lint: passed (intentional public re-exports kept).
- Frozen reference/helper AST bindings: 27 unchanged functions.
- Extracted candidate bodies, public signatures, original capture class and
  state/statistics contracts compared to the immutable base.
- Source projection matches the exact reviewed inventory of 527 files.
- Each family's loader/gate/benchmark files remain byte-for-byte unchanged.

Commands:

    python -m pytest -q tests/test_pi05_runtime_layout.py tests/test_oasis_runtime_layout.py tests/test_walloss_runtime_layout.py tests/test_action_runtime_organization.py tests/test_walloss_swiglu.py tests/test_walloss_native_gqa.py
    python -m unittest tests.test_release_is_scrubbed tests.test_module_layout_is_consistent -q

The skip is the native-GQA test module requiring unbundled vendor sources.
Fake/CPU tests are not CUDA correctness evidence. Cross-review covered scope,
restoration, negative controls, compile→graph→eager ordering, pristine shadow
construction, capture keepalive and registry/helper override ownership.

## Limits

No GPU jobs, downloads or environment changes were performed. No actual model
quality, native CUDA graph/fusion, FP8 behavior or latency result is claimed.
Pi05 and WallOSS keep their existing precision policies; Oasis keeps FP16
autocast. The task's prospective Pi05 gate metadata does not qualify the other
families. Existing variants and their historical verdicts are retained; no
new optimization recipe is inferred from source organization.

Main receives only the provenance archive, not unqualified runtime source.
Keep the task worktree for review. Qualified source publication remains separate.

---
id: mlx-explicit-state-compile-boundaries
op: e2e.pipeline
technique: graph-capture
bottleneck: host-graph-construction
hardware: Apple M1 Pro
regime: isolated Clef block0, B1, T1/128/512/2048
verdict: CONDITIONAL
effect: r01-r03 retained zero output/state error in eight frozen cases; no all-four-cell speed admission
evidence: docs/research/layer-optimization-20261013/evidence/clef/r01.json, r02.json, r03.json
source: archived candidate commits in docs/research/layer-optimization-20261013/CATALOG.json
date: 2026-10-13
preconditions: exact state ABI and native cast/order preserved, immutable checkpoint metadata, setup excluded but all per-call decode timed
failure-modes: treating compile as one physical kernel, hiding mutable cache state, omitting returned state completion, interpreting no speedup as established noninferiority
---
# Explicit state and weight inputs make compile scopes reviewable

GDN-only, MLP-only and complete-block compilation are distinct transformations. Explicit arrays and state returns expose ownership and allow each scope to be checked against frozen outputs. This is implementation evidence even when a speed condition is missed.

The three Clef candidates preserve eight synthetic output/state cases and the live-input/lifetime checks, but each misses the registered all-cell positive-gain rule. Keep them as source/evidence references, not default runtime variants or full-model qualification. They still depend on actual MLX/MLX-VLM modules.

A new implementation or feature target needs its own prospective acceptance contract. Do not convert old not_admitted into a speed pass or assume performance noninferiority from p>.05.

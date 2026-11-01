# Owner amendment 2026-11-01: price a GPU/ANE wavefront across layers

Campaign: jev-m1pro-20261101f. Registered by the owner.

The owner re-measured the overlap probe's in-forward falsifier
(`runs/jev-ane-overlap-probe/CORRECTION.md`). The regression comes from serialization on the layer
dependency chain, not from a lazy-graph drain. The reopen trigger is therefore GPU work that runs
during the ANE predict, which the RESULT's zero-copy trigger does not provide.

New direction `jev-ane-wavefront`, owner origin, read-only probe `tasks/jev-ane-wavefront-probe.md`,
180 minutes of worker wall. It runs after the in-flight task finishes. On GO, the candidate task
follows in this window if time remains, else first next window, with at least 240 minutes of worker
wall, and it may add `enginetailor/models/jev/ane.py` as the ground rules allow.

The interpreter note stands: `minicpm-ocr-env-coreml` serves the Core ML path, and a candidate that
needs it runs both bench arms and the gate under that interpreter.

No guardrail changes: the registered gate, the FP32 oracle, the stock anchors, the per-row guard and the
twin bench apply unchanged. Chunking changes numerics slightly, which is acceptable when `gate_final`
passes (owner 2026-10-27).

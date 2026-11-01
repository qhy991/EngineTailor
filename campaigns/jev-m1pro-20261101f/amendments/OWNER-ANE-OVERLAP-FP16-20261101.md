# Owner amendment 2026-11-01: run the ANE overlap probe first, against the FP16 tip

Campaign: jev-m1pro-20261101f. Registered by the owner.

`jev-ane-overlap` was queued in `jev-m1pro-20261101e` (`campaigns/jev-m1pro-20261101e/amendments/OWNER-ANE-OVERLAP-20261101.md`) but
the window closed before it could be dispatched. It runs first in this window, unchanged in scope: three
bridge variants, read-only, 150 minutes.

One thing changed. `jev-m1pro-20261101e` merged whole-forward FP16 (+14.65 %), so the GPU MLP is faster than the 70.75 ms
per layer r3 compared against. The probe measures the FP16 GPU MLP in the same process and decides GO or
NO-GO against it. On GO, the candidate task follows in this window if time remains, else first next window,
with at least 240 minutes of worker wall.

The environment note from the earlier amendment stands: `minicpm-ocr-env-coreml` serves variant B, and a
candidate that needs it must run both bench arms and the gate under that interpreter.

No guardrail changes: the registered gate, the FP32 oracle, the stock anchors, the per-row guard and the
twin bench apply unchanged.

# jev-m1pro-20261101f — owner amendments and outcome

Campaign `jev-m1pro-20261101f`, MiniCPM-OCR-Jev on Apple M1 Pro 16 GB, window
2026-11-01T11:23:43Z to 23:23:43Z. The window closed with 0 merges and escalated terminal with
the `jev-ane-wavefront` candidate preserved. On 2026-11-02 the owner applied swap tolerance #136
and merged that candidate (`runs/jev-ane-wavefront/RESULT.md`). The campaign state, events, plan
and the original amendment files stay on the laptop campaign clone (docs/ARCHIVE.md). The three
owner amendments follow in full, in the order they were registered.

Host-only amendment files (SHA-256):

- `amendments/OWNER-ANE-OVERLAP-FP16-20261101.md` `90f087c730fa88d828e3935d14350a5d2ff0eb70ea12d379d4fe4f503c59cae0`
- `amendments/OWNER-ANE-WAVEFRONT-20261101.md` `97b311bc835809db3bf4cf14e747b10606a074eec0cd19ec85810b5c947681db`
- `amendments/OWNER-SWAP-TOLERANCE-20261102.md` `fe23d1a7b95543544ea1e292658f637c5e2013099b4d6eda7439f05c17dae52b`

## Owner amendment 2026-11-01: run the ANE overlap probe first, against the FP16 tip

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

## Owner amendment 2026-11-01: price a GPU/ANE wavefront across layers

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

## Owner amendment 2026-11-02: apply the swap tolerance (#136) to this campaign and admit jev-ane-wavefront

Campaign: jev-m1pro-20261101f. Decided by the owner.

The campaign was dispatched from f87fc87, which predates main's owner amendment of 2026-10-30
(a2bd8d50 + d1b7512d, PR #136). Under the older rule, a block is void after any swap-out or any swap
growth. Under the amended rule, a block is void only when it has more than 1 GiB of swap-out traffic,
more than 256 MB of swap growth, or thermal pressure. The registered twin bench of `jev-ane-wavefront`
voided 16 of 16 blocks under the old rule, so it reported BENCH REJECT with no verdict.

The owner applies #136 to this campaign. Under it, the same 16 recorded blocks give this verdict
(`runs/jev-ane-wavefront/owner-rescore/rescore.json`, `rescore.py`, `rs_amended.py`):

- 13 of 16 blocks are valid. Blocks 1, 9 and 12 are void at 1.0-1.1 GB of swap-out traffic or 345 MB
  of swap growth. Every block is output-stable.
- Candidate: workload gain +12.43 %, exact one-sided Wilcoxon p = 1.2e-4, no cell regression. The
  bench rule admits it.
- A/A twin: -0.05 %, p = 0.79, usable.
- Rows: 655 +19.4 %, 1196 +17.0 %, 1177 +12.5 %, 1481 +10.0 %. The four short rows are within
  ±1.2 % and none is significantly slower.

Owner sampling at 2 s intervals (03:50-04:01) placed the swap-outs inside the candidate visits, while
the 24 Core ML programs load. They were not in baseline or twin visits. The paging can only slow the
candidate arm, so the gain is conservative.

The gain is above the 5 % WIN bar. `gate_final` passes on 9f8b7e0 under the coreml interpreter: 72
cases, worst error 0.0104 against 0.0249 for stock, mean KL 0.085x stock, and two byte-identical
runs. CONTROL PASS. The stock-interpreter fallback smoke is bit-identical. The bench measured
3b46632. 9f8b7e0 changes only rows with T > 2816, which no timing row reaches (max 2786).

The handoff was also blocked because `tests/test_jev.py` lies outside the task's
`source_change_paths`. That is a task-spec omission: the test covers the new module and changes no
semantics. The owner accepts it.

Unchanged: the gate, the FP32 oracle, the stock anchors, the per-row guard and the twin requirement.
Rollback: `JEV_ANE_WAVEFRONT=0`, or run under the stock interpreter (no coremltools), which takes the
stock path bit-exactly.

# Owner amendment 2026-11-02: apply the swap tolerance (#136) to this campaign and admit jev-ane-wavefront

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

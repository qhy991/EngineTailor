# OWNER NOTE — Stage 3 scope widened to any substantive optimization (dispatch overhead / glue included)

**Owner direction (chat, 2026-11-25 ~11:00Z):** *"可以包括，反正只要是实在的优化都可以进行探索"*. Yes, include it: any real
optimization may be explored.

This answers the manager's question of 2026-11-25T10:50Z. Native-s3-kernel-attribution-a measured about 1,900 dispatches per
verify cycle. Each carries about 2.2 µs of in-buffer non-kernel GPU time, and there are 1.8 ms per cycle of glue kernels:
52 s realistic, 103 s upper bound, of the 427 s suite. The Stage-3 authorization had carried forward the exclusion of "more
decode glue or host cuts (≤ 7%)". That exclusion rested on Stage 2's bound of about 1.2 µs per removed launch, and the
measurement revises that premise.

## Effect

- **Scope.** The Stage-3 scope (`OWNER-AUTHORIZATION-20261125-continuation-24h-stage3.md`, "Scope") now covers any
  substantive optimization of this target, including:
  - decode/verify dispatch-count reduction and glue fusion;
  - host-side cuts.

  The scope exclusions listed in `successor-draft/SUCCESSOR-PLAN.md` (prefill units, decode glue and host cuts) no longer
  bind as *scope*.
- **Evidence-closed directions stay closed on their evidence**, not on scope: the ANE split (ceiling 0.17%), windowed full
  attention (semantic FAIL), fixed-window decode SDPA, K′, the W wired limit. Re-running one needs new evidence that its
  precondition changed, as before.
- **Priority stays priced.** Directions are ordered by measured realistic suite seconds. Prefill (1.40× its floor, ≤ 5.4% of
  the suite) remains low.

## Unchanged

- The clock, the budget (10 Stage-3 dispatches, 1 worker) and the final reserve.
- Acceptance: the pinned native judge, `gate_native_judge`, oracle and gate semantics, thresholds.
- Immutable dispatched contracts.
- No real `promote-target` / `publish-target` / `qualify-target`.

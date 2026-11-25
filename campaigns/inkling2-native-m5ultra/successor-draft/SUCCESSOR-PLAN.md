# Successor stage draft: inkling2-native-m5ultra Stage 2 → Stage 3 (manager, 2026-11-25T06:25Z)

**Status: DRAFT.** It has not been reviewed or applied, and `campaign continue` has not been run. Files:
- `continuation-spec.draft.json`: source bindings computed from `e02a1307`;
- `budget.draft.json`;
- this plan.

The previous draft in this directory (stage 1 → `mtp-stage2`) was applied as Stage 2. See `continuation/spec.json` and git
history.

The spec validator (`orchestrate/campaign/continuation.py:validate_plan`) needs:
- a terminal parent with every task archived;
- no promotion;
- a committed authorization and budget;
- a ≥ 90 min final reserve;
- exactly one worker;
- the parent's archived read-only qualification task on the exact source. Here that is `native-final-qualification-s2d` on
  `e02a1307`.

## Starting point

- Stage-2 integration tip **`e02a1307`**, tree identical to `9207350d`.
- Judge trial 40: **ADMITTED 432.18 s**. That is −38.59% vs oMLX MTP-off (703.78 s) and −39.85% vs oMLX MTP-on (718.53 s).
  Semantic PASS 7/7, 0 garbled, GATE + CONTROL PASS.
- MTP depth 2 (DSpark draft) is on by default and token-identical to MTP-off.
- Suite split (trial 40 cells): prefill (sum of TTFT) 54.88 s, 12.7%; decode 377.30 s, 87.3%. TPOT: 13.2-13.6 ms at e1k, 12.0-14.2 ms at e10k, 15.3-16.5 ms at e100k.

## Where the gap to roofline is (from `native-stage2-timeline-a`)

<filled from the timeline RESULT: the per-phase roofline table, the three largest open GPU-time classes, and the
continue/stop answer.>

## Candidate directions (ordered after the timeline)

<filled after the timeline. The candidates already priced from Stage-2 evidence:>
1. **Decode/verify residue.** The ≈ 12.8 ms of the ≈ 32.8 ms e100k verify that is not attributed (before units 6-8). The
   timeline says whether it is GPU kernel time, host gaps or synchronization.
2. **Draft depth / acceptance.** Depth 2 was chosen in unit 2 on the old verify cost. The verify is now ≈ 2× cheaper, so a
   re-sweep of k ∈ {2, 3, 4} on the exact verify is cheap and bounded.
3. **e100k decode attention.** The context-dependent part of TPOT (e100k vs e1k ≈ +3-5 ms per token after unit 8).
4. **Exclusions carried forward** (do not re-run):
   - ANE split (measured ceiling 0.17%);
   - windowed full attention (semantic FAIL);
   - fixed-window decode SDPA;
   - K′;
   - the W wired limit;
   - another prefill unit: per-chunk GPU time is ≈ 99% of its per-class floors (`s2u7-salvage`), pending the timeline.

## Owner decisions this draft needs

1. **Clock and hours** (suggestion 12-16 h, one worker), or no Stage 3 if the timeline's continue/stop answer says the
   remaining priced gain is below the bar.
2. **Judge sequencing (protected infrastructure).** Trials 37 and 39 were voided because the semantic arm started while the
   SIGKILLed teacher-forced control arm still held ≈ 60 GB wired (PLAN 05:46Z, manager sampler). Options:
   - a settle-until-reclaimed wait (free and wired back to the pre-arm level) before each arm;
   - a footprint watch over the arm's process group, so the per-pid ceiling and the machine-wide swap guard cover the same
     scope;
   - running the always-ABORTED teacher-forced arms last, or under a scoped bound.
3. **Whether to promote `e02a1307` first** (real `promote-target`). `validate_plan` refuses a promoted parent: a real
   promotion makes Stage 3 an existing-target initialization instead.
4. **`max_consecutive_stops` for read-only tasks.** Every read-only qualification counts as a STOP: Stage 2 hit the limit
   twice, both times with a streak containing no scientific stop. Options: a budget-level exemption for
   `change_class: measurement`, or a higher limit.
5. **Contract template.** The case-block `regression_rule` is the judge admission rule (vs oMLX, TPOT recorded only). It is
   easily read as the integration rule vs the previous tip (OBSERVER-NOTE-20261125T0452). Add a separate
   `integration_rule` field, and have every unit pre-register a same-host reference where host drift is plausible.

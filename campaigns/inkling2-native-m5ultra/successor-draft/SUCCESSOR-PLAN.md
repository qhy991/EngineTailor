# Successor stage draft: inkling2-native-m5ultra Stage 2 → Stage 3 (manager, 2026-11-25T06:25Z)

**Status: DRAFT.** It has not been reviewed or applied, and `campaign continue` has not been run. The owner directed (08:35Z) that optimization continues as a new task. See "Owner direction" below. Files:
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

## Where the gap to roofline is (from `native-stage2-timeline-a`, `evidence/timeline-salvage/`)

- **Decode verify:**
  - e1k: 24.1 ms wall, 22.0 ms GPU, 8.6 ms floor;
  - e100k: 29.3 ms wall, 26.9 ms GPU, 11.6 ms floor;
  - that is **2.3-2.8× the floor**, with the GPU ≈ 91% busy. The gap is the in-chain efficiency of the expert qmv (9.2 vs
    3.6 ms) and the dense multirow gemv (8.3 vs 2.8 ms). It is not host time and not glue.
- **Prefill:** 1.40× its per-class floor. At most 16-23 s of the suite (3.6-5.4%).
- **Priced upper bounds on the 432 s suite:**
  - hard roofline ≈ 253 s (58%);
  - realistic ≈ 112 s (26%) at 60% of achievable bandwidth in the verify;
  - host ≤ 32 s (7.3%);
  - glue ≤ 1-12%.
- **Answer to the owner's question: keep optimizing only with a structural decode lever.** Another round of small-kernel
  and glue cuts is unlikely to clear the 3% bar per task.

## Owner direction (2026-11-25T08:35Z) and the headroom measurement it rests on

**Decision.** Keep optimizing, as a new task. Make the headroom tool a native EngineTailor tool, as a separate new task.

**Evidence.** `skills/metal-profile-report/scripts/mst_report.py` (main `53e81801`) on the observer's correlated e1k capture
(`mst-cycle-20261125T071707Z`), with an ablation work model. Report:
`~/Research/inkling2-native-external-evidence/mst-report-v2-validation-20261125/inkling2-e1k-verify-headroom.html`.

- **Cycle vs floor.** The untraced cycle is 23.89 ms, **2.78× its 8.60 ms floor** (9.29 GB at 1080.5 GB/s).
- **Where the 15.29 ms excess goes:**
  - kernels above the floor: 12.36 ms (81 %);
  - GPU idle: 2.93 ms (19 %), of which host late is 2.03 ms, mostly during `build`.
- **Roofline:** every class is bandwidth-bound (2–5 FLOP/B against a 103 FLOP/B ridge). Share of roof reached:

  | class | share of roof |
  |---|---|
  | experts | 43 % |
  | dense gemv | 37 % |
  | attention | 11 % |
  | draft | 51 % |
  | lm_head | 96 % |

- **Priced levers** (e1k measured, e10k assumed; e100k and prefill not projected):
  - experts 4.78 ms per cycle (≈ 47 s, 10.9 % of the suite);
  - dense gemv 4.73 ms (≈ 47 s, 10.8 %);
  - host late 2.03 ms (≈ 20 s, 4.6 %).
  - With every class at 60 % of its roof: 7.0 ms per cycle (≈ 69 s, 16 %).
  - Pipelining bound: 2.9 ms (≈ 29 s, 6.7 %).
- **Correction to the 07:21Z observer note.** The one-buffer packing costs no extra GPU time (both are 20.7 ms busy per
  cycle). The prototype parser dropped rows; one buffer per eval only adds host-late idle.

**Direction order for Stage 3.** It follows from the priced levers above.
1. Verify expert path, fused per visit.
2. Dense multirow gemv.
3. Pipelining the `build` window: submit the verify while it is being built.
4. e100k verify attention.
5. Depth re-sweep.

First, a named-kernel capture of the engine (attach before model load, or `capture --launch`) to aim items 1–2.

### Separate task: make the headroom tool native (draft scope)

1. **Package.** A module under `enginetailor/` with a CLI (`python -m enginetailor headroom report|compare|capture`).
   The skill keeps the method doc. Tests stay stdlib-only.
2. **A standard in-process driver.**
   - It writes `starts` + `cycle_log` per cycle, an untraced twin phase, and achievable-rate microbenchmarks.
   - It generalizes `evidence/timeline-salvage/scripts/timeline.py` beyond Inkling-2.
   - It also produces a work-model generator from the loaded model's shapes and dtypes: bytes and FLOPs per class.
3. **Trusted capture for workers.** xctrace aborts inside the hmz worker seatbelt. A capture request service, like the
   judge service, runs outside the seatbelt under the accelerator lock and returns exports with sha256. This is an
   orchestration change: owner review.
4. **Campaign integration.**
   - Task templates can require a headroom report as evidence for a priced lever.
   - `cli status --manager-json` surfaces the latest report's levers.
   - Backlog ceilings cite report sections.
5. **Measurement completeness.**
   - e100k decode and the prefill chunk as their own reports, so the suite projection has no assumed cells;
   - A/A replicate captures for `compare`.

## Candidate directions (ordered)

1. **Verify expert path fused per visit** (w13 → swiglu → w2 in one exact kernel over the deduplicated (row, expert) pairs).
   Price: 9.24 ms per cycle against a 3.56 ms floor.
   - Falsifier: a standalone fused kernel at M = 3 reaches < 1.3× the speed of the current chain.
   - Exactness: bit-equal to the current qmv path, as in units 3 and 6.
2. **Dense multirow gemv: concatenate same-input projections / fewer, larger gemvs** (q/k/v, gate_attn, router-adjacent).
   Price: 8.30 ms against 2.77 ms (≈ 360 GB/s effective).
   - First step: an M = 3 gemv microbenchmark at these shapes, isolated vs in-chain. If the isolated one reaches > 70% of
     bandwidth, the gap is chain latency, and merging launches is the lever.
3. **e100k verify attention:** ≈ 6.75 ms against 3.26 ms after unit 8.
4. **MTP acceptance and depth re-sweep** (k ∈ {2, 3, 4}) on the now-cheaper exact verify. It is bounded and cheap. Acceptance
   is 1.85-2.0 tokens per cycle.
5. **First, a Metal System Trace from outside the worker seatbelt** (manager-run or a spawn change). It gives named-kernel GPU
   time and inter-kernel idle inside the verify command buffers, and decides between 1/2 (kernel efficiency) and launch
   fusion.
6. **Exclusions carried forward** (do not re-run):
   - ANE split (ceiling 0.17%);
   - windowed full attention (semantic FAIL);
   - fixed-window decode SDPA;
   - K′;
   - the W wired limit;
   - another prefill unit (1.40× floor, ≤ 5.4%);
   - more decode glue or host cuts (≤ 7%).

**Suggested allocation for 12 h with one worker:**

| item | minutes |
|---|---|
| trace | 60 |
| expert fusion | 240 |
| dense gemv | 180 |
| depth sweep | 60 |
| replan slack | 60 |
| final qualification (two judge attempts) | 120 |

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
5. **Infrastructure fixes before Stage 3** (manager-owned under the 0716 delegation, item 4):
   - the hmz worker cleanup race (`evidence/timeline-salvage/README.md`);
   - a way to run xctrace from workers: `DEVELOPER_DIR` in `spawn.sh` `SESSION_ENV` is not enough under the seatbelt.
6. **Contract template.** The case-block `regression_rule` is the judge admission rule (vs oMLX, TPOT recorded only). It is
   easily read as the integration rule vs the previous tip (OBSERVER-NOTE-20261125T0452). Add a separate
   `integration_rule` field, and have every unit pre-register a same-host reference where host drift is plausible.

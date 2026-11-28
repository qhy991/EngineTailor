# MiniMax-H3 on the Apple M5 Ultra, stage 2: production-length ruler, oracle-referenced gate, attention precision

**Status:** opened by the owner on 2026-11-28. Sources:
- `campaigns/minimax-h3-native-m5ultra/OWNER-DECISION-20261128-ruler-first.md`;
- `-20261128c-R1-and-delegations.md`;
- proposal revision 1 at git `874db3f4`; revision 2's cost correction is in `PROPOSAL-20261128-ruler-and-stage2.html`.

Stage 1 is `campaigns/minimax-h3-native-m5ultra/`: stopped_incomplete, promoted to main as `8a01611f`, tip
`fa12c653`. Everything in its `OBJECTIVE.md` not changed below still holds: target, hardware, model, engine,
boundaries and the never-edit list.

## Target and seed

- Same model, hardware, engine and workload story as stage 1.
- **Seed** = main at stage-2 initialization. Its vendored h3.c is stage 1's qualified tip `fa12c653`. Measured
  against stock: −28.66% on the 22-frame suite (ruler v1, retired) and −2.92% on m4-water-107.
- Peak footprint at m4 is 11.9 GB.

## Goal

**Shorten the owner's production episode** (1 × 243 + 5 × 362 frames, 1344×768) through operator, kernel and runtime
work.
- The schedule knobs stay off: `--layers`, `--reuse`, `--core-reuse`, `--token-reduction`.
- From phase G on, outputs that are not byte-identical are admissible only through the calibrated oracle-referenced
  gate.

## Order (owner): ruler → gate → optimization → qualification

1. **R — ruler.**
   - p362 pricing run: done before init.
   - The owner freezes `p4-water-362` (D3, see `OWNER-FREEZE-p4-water-362.md`).
   - Two complete admission re-scores of the seed. The first is against stock and is the stage-start anchor. The
     second is measured against the first and is the A/A; it sets noise.m4 and noise.p362.
   - Kernel census at the m4 shape: does attention take ≥ 60%?
2. **G — oracle-referenced gate**, calibrated on m4 and p362, never on 22-frame cells.
   - Oracle (D5): BF16 weights/activations through the existing `--use-slower-bf16-*` paths, plus NAX BF16 attention
     with FP32 accumulation. Attention candidates also get an FP32 op-level reference.
   - Metrics:
     - **M2**, oracle-as-teacher single step (D4: allowed);
     - **M4**, op level at production N on real oracle-trajectory activations;
     - **M1**, frame level, as the guard.
   - Controls:
     - positive: stock, the bf16 fallbacks, an exact re-route, a BF16 flash attention;
     - negative: per-tensor int8 attention, 4/6-bit QK, single-block 1/2/5% perturbations, `--layers 46`.
   - Pass: at least one metric separates the worst positive from the best negative by ≥ 3× on p362.
   - The calibration report needs a fresh opus review. Then Layer O is wired into the judge through the infra
     procedure, with its own A/A.
   - **STOP** if no metric separates. Stage 2 then continues with byte-identical candidates only and closes early.
3. **O — optimization**, ranked by production share. int8 attention first: attention is ≈ 87% of a 362-frame run.
4. **Q — qualification.**
   - A complete admission re-score of the exact tip. It includes the p362 pair, so it is also the stage-end
     anchor.
   - Layer O on m4 and p362.
   - Visual review of every non-byte-identical change by **agy + Gemini** (D6).
   - Promotion.

## Acceptance (trusted judge; `orchestrate/minimax_h3_judge.py`, `infra/20261128-judge-admission-tier.md`)

**Two-stage production gate** (owner clarification 2026-11-28: 「从真正生产场景，该测试的还是要测试的」).

Tier `admission` runs one trial **sequentially in decision order, with early stopping**:
1. **Screen**: `m4-water-107` (1344×768×107) × 3 pairs. A candidate stops at the first pair that is not faster than
   the incumbent, so a loser pays ≈ 20 min. It also stops after 3 pairs if the median is not below −noise.m4.
2. **Guard**: the six 22-frame shots × 2 pairs (≈ 20 min). It stops at any cell above +√2·noise.cell, or a suite
   above +noise.cell.
3. **Production confirmation**: `p4-water-362` (1344×768×362, attention ≈ 87%) × 1 pair. Only screen winners pay
   for it.

A re-score of the lane tip itself runs all three without stopping. That covers the A/A, the stage-start and
stage-end anchors, and qualification.

**Every number is an increment over the incumbent:** `(1 + c) / (1 + c_inc) − 1`, with c = the median of the
cell's per-pair changes against the pinned stock baseline.
- The incumbent is the earliest complete exact ADMITTED row of the lane tip's vendored tree (the merged winner),
  else the earliest complete re-score of the lane tip.
- A candidate must descend from the lane tip, and its vendored bytes must be its commit's blobs.
- Runs that leave escaped processes, and failed candidate runs, are non-exact, so the trial is REJECTED.

**ADMITTED** = a complete trial with all of:
- every run byte-identical (from G on: or passing Layer O);
- m4 < −noise.m4 with all 3 pairs faster;
- the guard passing;
- **p362 below −noise.p362**, i.e. a production-shape gain beyond the p362 noise bar;
- an engine different from the incumbent's.

**Other verdicts:**
- **REJECTED**: a non-exact run; m4 > +noise.m4; a guard breach; or p362 > +noise.p362 (a production
  regression).
- **NOT_SIGNIFICANT**: everything else, including early stops, re-scores and sub-noise production gains (bundle
  small levers). The gate accepts it only with `--accept-neutral`, and only for a complete row: lane-tip
  re-scores, qualification, or the tier `admission-neutral`.
- `admission-neutral`: the same trial without early stopping, for a manager-designated enabling change. It is never
  ADMITTED and never an incumbent. After such a merge, the manager re-scores the lane tip before the next dispatch.

**No optional stopping**, per commit and per engine tree against the same incumbent.

**Noise.** noise.m4 and noise.p362 are provisional at 1% until the R-phase A/A. Then each is set to max(1%, 3 × the
A/A increment), and noise.cell stays 1.5%.

**Other tiers.**
- `milestone` (m4 × 1 pair, ≈ 20 min) is the worker's exploration screen. It also shows m4 over the incumbent.
- `anchor` (p362 × 1 pair) is the manager's diagnostic.
- `fast` and `full` remain for diagnosis only.

**WIN** = ADMITTED with an m4 gain over the incumbent ≥ 3%. **ENABLE** = ADMITTED below that.

**Campaign gate:** `enginetailor.models.minimax_h3.gate_judge`. It re-derives every number, the incumbent and the
verdict from the ledger, and requires the lane tip to be current.

## Boundaries (additions to stage 1)

- One worker and one GPU. The judge serializes.
- **No process creation in candidates.** The judge refuses a candidate that:
  - touches `h3_cli.c`, `h3_ffmpeg.c` or `h3_terminal.c` (the existing spawners); or
  - adds any process, session, dynamic-loading, ObjC-reflection or inline-asm construct, or `##` token pasting,
    anywhere in the vendored tree.
  - A real need goes through manager review outside the judge.
- Footprint ≤ 84 GB per process; at most 2 GB of swap growth per trial.
- A candidate that adds a concurrent GPU allocator, upload or context needs ≥ 8 consecutive exact pair-1-state s4 runs
  before judging (stage-1 determinism rule).
- The `anchor`, `fast` and `full` tiers are the manager's, as is the oracle freeze. Workers request only `milestone` and `admission`.
- Window: 84 h. Task cap 25. Estimated ≈ 58 GPU h (D7, priced from the measured p362 run: 78.5 min stock, a complete admission ≈ 3.9 h, an expected ≈ 79 min per candidate).

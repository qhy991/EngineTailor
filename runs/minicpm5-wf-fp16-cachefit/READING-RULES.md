# READING-RULES — minicpm5-wf-fp16-cachefit (issue #252, round 29 complement)

This run is the complementary half of round 29. The sibling run
`runs/minicpm5-wf-probe-8/` (ticket wavefront-gate-fix-308cdc2ecb69) owns the
per-layer attribution table and the configuration search. This run owns the
one experiment the owner's step-2 message named as the priority and the
sibling's scripts do not vary: **the MLX buffer-cache limit**, plus the
residency question that decides hybrid placement — how many fp16 programs can
**rotate** at zero swapouts, as opposed to load (probe-5's rule: loading is
not the failure; timing is).

The 256 MiB residency run predates this file by minutes; its void rule is not
mine — it is the owner's step-2 ruling ("swapouts 一动就作废重来"), stated
before either run existed, so no rule was written around a result. Every later
run (64 MiB, rotation-fit sweep) is covered by this file before its numbers
exist.

## Settled inputs this run cites and does not re-measure

- probe-2 (schedule, overlap, `gpu_k2` bit-exactness), probe-5 (42 int8
  programs hold at zero swapouts; int8 wavefront −32.53%), probe-6 (rotation
  cost ≈ 1.2 points end-to-end), probe-7 (real int8 free-running output is
  non-language), owner step-1 (fp16 42-program free-running passes: 15/16
  token-identical to `gpu_k2`, both long cells correct), owner step-2 (fp16
  staged timing VOID: +138,688 swapout pages during the timing stage),
  sibling all_f16 config (`swapouts_flat: false`, +199,916 pages; semantics
  pass), sibling attribution table (int8 catastrophic ~20/42 layers; fp16
  over budget only at the 2^8-overflow layers L01/L07/L08/L40/L41).

## Measurements and rules

1. **Cache-limit ladder (residency mode).** Engine + 42 fp16 programs, one
   pre-rotation pass (one predict per program), MLX cache limit 256 then 64
   MiB. Rule: pre-rotation swapout delta > 1024 pages ⇒ that cache limit
   **cannot hold** all-fp16 through timing; report the delta, do not run
   timing. If a limit holds, the full guarded staged run decides.
2. **Rotation-fit sweep (only if the ladder fails).** With the engine
   resident, rotate predict over the first k fp16 programs, k descending from
   41, and record the largest k whose rotation leaves swapouts unmoved. This
   is the operative fit bound for hybrid placement (b): a program only counts
   if it can be *used*, not only mapped. Rule: k is reported as measured;
   the hybrid arithmetic in RESULT uses this k, not probe-3/5's load-based
   figures.
3. **Guard honesty.** The whole-run `swapouts` counter is system-wide; a
   foreign process can move it. Every delta is recorded per stage in the
   receipt; a delta is attributed to the configuration only when it
   reproduces across both ladder points or is an order of magnitude above
   the machine's quiet background (observed ≤ a few hundred pages between
   runs on this host tonight).

## Verdict mapping

- Ladder holds at some limit ⇒ all-fp16 can be timed; run the guarded staged
  timing and report the real fp16 gain (the owner-estimated ~−28%).
- Ladder fails at both limits ⇒ all-fp16 is closed for timing on this 16 GiB
  M4 **by the rotation mechanism**, and RESULT states the mechanism and the
  hybrid ceiling from rule 2. The configuration search for what to do about
  it (int8 substitution, re-scaled overflow layers, GPU placement) belongs to
  the sibling run; this receipt feeds it, it does not duplicate it.

## Amendment, 2026-11-10 (owner review on PR #257)

The ladder rule as written conflated two quantities the rotation-fit sweep
kept separate: **first-touch** paging (the pre-rotation pass after a
compressed load) and **steady-state** paging (later passes). The owner's
reading is correct: a first-touch swap does not by itself close all-fp16,
because a run that voids first-touch rounds and keeps steady-state rounds
swapout-flat — the sibling's paced-load, phase-separated configuration —
times 42 programs cleanly (−27.92%). The corrected closure is
regime-dependent: 42 programs page in a three-arm interleaved measurement
(co-resident control arms), hold in a deployment-shaped one. K=20 is the
conservative interleaved budget, K=25 the pressure-dependent boundary. The
ladder's verdict on the cache-limit lever itself stands unchanged.

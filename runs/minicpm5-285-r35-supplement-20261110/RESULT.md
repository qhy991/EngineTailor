---
slug: minicpm5-285-r35-supplement
candidate_commit: dc3860234c23b3e9f6f02827bb285e1a88a0c758
verdict: OWNER_STOP
gate: PASS_AT_K37_THEN_OWNER_CLOSED
timing: VOID_SWAPOUTS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: long_cell_prefill_latency_ms
metric_before: null
metric_after: null
metric_direction: lower
metric_level: L0
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: fp16-ane-mlp-rescaled
direction_id: minicpm5-252-ane-fp16-kbudget
direction_outcome: OWNER_STOP_RESIDENCY
direction_reason_code: OWNER_RULING_AFTER_PARALLEL_MEASUREMENT
direction_reason: Round 35 (issue #285). The per-layer s_down refit was validated end to end (five saturation layers all clean at probe-8's exact readings; the full contingent acceptance battery at K=37 passed gate 431/433 + control + rollback + 37/37 census). Residency is the binding constraint and the owner ruled the practical ceiling K=34, archiving the parallel STOP record as #287. This archive supplements #287 with the measurements #287 did not take -- the task-mandated paced-path residency re-test at K=35/36/37 and the contingent step-4 battery -- plus one material data point that post-dates #287's merge reasoning -- a fresh-process K=37 engine-native activation that the shipped swapout guard aborted at +200,260 pages. Both residency readings (warm-cache probes flat, fresh-process abort) are recorded; the shipped guard fired in the production-shaped draw.
direction_evidence: RESULT.md
direction_reopen_trigger: Per #285/#287 -- K=37 reopens only when per-program residency bytes drop or the prefill working set shrinks. The validated refit implementation and its acceptance receipts are preserved in evidence/sdown-refit-implementation.patch and section 4 for that day.
summary: Round 35 measured, not assumed. The s_down refit is numerically clean (probe-8 reproduced digit-for-digit on the ANE arm; the contingent K=37 gate passed 431/433 with census 37/37 at worst corr 0.99999). K=37 residency is a razor's edge -- it held in three controlled warm-cache paced-load probes and aborted the shipped guard at +200k swapout pages in a fresh acceptance process. The owner ruled ceiling K=34 and archived #287; this archive is the supplementary measurement record. No runtime source was merged; the validated refit diff is preserved as a patch only.
---

# #285 round 35 — the s_down refit, measured to the owner's STOP

This is a read-only measurement archive. **No runtime source is merged.** The
owner's ruling on 2026-11-10 (issue #285 comment, #287 merged) closes the
round: the refit is numerically clean, residency is the bottleneck, the
practical ceiling remains **K=34**. This archive exists because the round's
task asked for two measurements #287 did not take — the paced-path residency
re-evaluation (step 3: "K=37 此前被判'装不下'，需要重新评估") and the
contingent acceptance battery (step 4, "若驻留可行") — and because one
material residency reading post-dates #287's merge.

Receipts named below live in the worktree under
`devlocal/minicpm5-285-r35-sdown/` (gitignored per AGENTS.md) and in
`evidence/` here for the durable artifacts.

## 1. What was measured, in the task's order

1. **Fit** (CPU, no device): per-layer `s_down` from the shipped production
   calibration capture (`calibration-activations.npz`, `retrieve-en-exception`
   T=2029). Reproduces probe-8's vector **exactly** — act_true to the cent:

   | layer | act_true | fitted | probe-8 | match |
   |---|---:|---:|---:|---|
   | L01 | 237.67 | 6 | 6 | yes |
   | L07 | 4212.52 | 1 | 1 | yes |
   | L08 | 134.50 | 6 | 6 | yes |
   | L40 | 840.17 | 4 | 4 | yes |
   | L41 | 517.58 | 4 | 4 | yes |

   Two clean layers also fit off 8 (new vs DESIGN.md, which flagged only
   L09): **L09 66.19 -> 7, L22 79.49 -> 7**. Both sit inside the shipped K=32
   set; a universal-fit delivery would re-fit two programs in the K=32 receipt
   (receipt-affecting, re-gated in section 4).

2. **G1 census, single layer then all five** (device, both Metal locks,
   isfinite first): the ANE arm (CPU_AND_NE, the deployment unit) reproduces
   probe-8's attr readings **digit-for-digit**; CPU_ONLY (diagnostic) is
   finite everywhere with corr >= 0.99964:

   | layer | s | ANE rel vs fp64 | probe-8 | ANE corr | CPU corr | row |
   |---|---:|---:|---:|---:|---:|---|
   | L01 | 6 | 0.00036818 | 0.00036818 | 0.99999996 | 0.999976 | PASS |
   | L07 | 1 | 0.00017157 | 0.00017157 | 0.99999999 | 0.999993 | PASS |
   | L08 | 6 | 0.00053383 | 0.00053383 | 0.99999986 | 0.999936 | PASS |
   | L40 | 4 | 0.00045303 | 0.00045303 | 0.99999990 | 0.999695 | PASS |
   | L41 | 4 | 0.00051780 | 0.00052 | 0.99999988 | 0.999916 | PASS |

   Bars, stated because they were argued mid-round: the deployment bar
   (rel <= 1e-3, corr >= 0.9999 vs the fp64 oracle) is probe-8's and is met
   exactly. The CPU_ONLY diagnostic arm carries **no rel bar**: the Core ML
   CPU backend accumulates these convs in fp16 and reads rel-RMSE 0.008-0.05
   on layers standard and re-scaled alike (round-34 census: the shipped
   standard layers read CPU corr 0.99988-0.99997), so the <=1e-3 target was
   never reachable on CPU_ONLY for any program in this lane. Its bar is
   finite + corr >= 0.99 (the lane's institutionalized census floor). L40's
   CPU corr 0.9997 is the fp16-accumulation floor for this layer's dynamic
   range (ref RMS 5.64, sink rows), not mis-execution — at the pre-refit
   s=8 it was **non-finite** on CPU and 0.80/0.71 on ANE; the refit takes
   both arms to finite, corr >= 0.9997 / rel 0.00045 on ANE.

   Byte guard: all five re-scaled programs compile to exactly **75,517,174
   B** (probe-8's measured re-scaled size; +15 B over the s=8 build's
   75,517,159).

3. **Residency re-test, K=35/36/37, shipped paced discipline** (the step-3
   re-evaluation). Probes replay the shipped activation load step-for-step
   (0.2 s/program, one charging predict, the 1024-page abort rule) with a
   per-program vm_stat ledger. Result: **all three budgets load with
   swapouts flat**, min reclaimable 0.083-0.089 GiB, then a one-time
   first-touch of +3,816 / +8,380 / +6,176 pages in the pre-rotation pass.
   Round 34's "K=37 does not fit" was a tight-loop artifact — the paced load
   itself held, in these probes.

4. **Contingent acceptance battery at K=37** (step 4, run because step 3
   held in the probes; the owner's STOP landed while these were finishing):
   registered **gate PASS 431/433** (en 261/262, zh 170/171; both long cells
   perfect 42/42 and 33/33; the two short-case mismatches at
   history-en-plan[7] and history-zh-plan[27] are the documented
   convention/tie steps, and [27] is one of the registered baseline's own
   mismatches); **negative control PASS**; **rollback (WAVEFRONT=0) PASS
   431/433**; activation **census 37/37 at worst corr 0.99999** (covers the
   two new L09/L22 s=7 programs); **K=32-fitted gate PASS 431/433** with the
   same two tie steps (the L09/L22 refit does not perturb the K=32 receipt).
   Engine-native timing draw #1: **VOID_SWAPOUTS (+33,408 pages)** with
   medians en 2786.4 vs 2043.4 ms / zh 2869.2 vs 1967.9 ms — bracketing
   only, not quotable.

## 2. The data point that decides the fork

After #287 merged, a second engine-native K=37 draw (fresh process, clean
boot: free 7.14 GiB, stored_compressed 0.65 GiB) had its **paced load
aborted by the shipped guard at +200,260 swapout pages** — the wavefront
fell back exactly as designed (`wavefront: swapouts moved during paced
load; falling back`, activation 106.4 s, then production prefill).

So K=37 residency has two honest readings, both recorded:

- **Warm-cache controlled probes (section 1.3): load swapouts flat at
  35/36/37.** Programs hot in page cache, machine settled, compressor
  already inflated by the day's earlier loads.
- **Production-shaped fresh process: the shipped guard fires.** The same
  paced load, in a new process on a machine showing 7.1 GiB free at boot,
  moved 3.1 GiB of swapouts and activation declined.

The shipped guard is the arbiter of what production experiences, and in the
production-shaped draw it **declined K=37**. That resolves the interpretive
fork against K=37 on this host and is consistent with the owner's ruling.
The K=32 delivery's own record stands beside it: the shipped K=32 path
leaves 0.086-0.106 GiB reclaimable after activation and its clean
engine-native draw was 1 in 9 — K=37 narrows that margin further
(0.083-0.089 GiB in the probes) and the fresh-process draw shows the guard
firing outright.

## 3. Where this leaves the direction

- **Numerics: solved and verified to probe-8's digit.** The five-layer
  saturation set is repaired by the per-layer fit; the fit reproduces from
  the production calibration capture with zero device time.
- **Residency: the ceiling the owner set (K=34) stands.** The refit changes
  per-program bytes by +15 B (2e-7 of the 75.5 MB program); it cannot move
  the residency line. Reopen conditions per #287: per-program residency
  bytes drop, or prefill working-set shrink.
- **Pool effect (untouched by this round, flagged by #287):** the refit
  raises the eligible pool 37 -> 42, so at any reachable K the *selection*
  of layers can now change (e.g. a contiguous prefix including repaired
  layers). Whether selection changes prefill time at fixed K is unmeasured
  and is a hypothesis, not a conclusion.

## 4. The parked implementation (not merged)

The validated refit-in-builder (calibration-driven `fit_scales`,
scale-keyed program names, `OVER_BUDGET` demoted from exclusion to ordering
tail, K=32 membership unchanged for K <= 37) is preserved as
`evidence/sdown-refit-implementation.patch` — 339 lines over
`enginetailor/models/minicpm/wavefront.py` + its config tests, the exact
code the section-1.4 battery ran against (ticket branch
`agent/sdown-refit-4fb62d352a0a`, commit `dc386023`). It is not proposed for
merge: the owner closed the round source-free, and the reopen conditions do
not include scale refits. It exists so the day residency drops, the
implementation + its receipts are one review away.

## 5. Side findings (recorded, not acted on)

1. **The shipped census cannot catch L01 at s=8.** L01's s=8 program reads
   corr 0.9994 (> the 0.99 bar) with rel-RMSE 7% — the `OVER_BUDGET` table
   is load-bearing, not a census cache (round 35's G1 bar does catch it:
   rel <= 1e-3 fails at 0.073). Suggested as its own ticket in #287.
2. **The 16384 ceiling is ~10x conservative** — the measured break is at
   2**15 (probe-8's own note; reproduced). The universal rule moves L09/L22
   to s=7; their census readings are unchanged from s=8 ("neither gain nor
   loss", confirmed independently in this round's probes).
3. **Auditability note:** `wf_acceptance.py` writes a fixed
   `acceptance.json` name; a later aborted draw overwrote the first draw's
   receipt. Per-draw output directories (as `run-kbudget.sh` does) are the
   fix. The first draw's numbers survive in its log and section 1.4.
4. **L08's refit rel-RMSE (0.0048 vs the GPU reference) is 1.15x the clean
   band top** — passes, recorded as the weakest of the five (identical
   reading in #287).

## 6. Reproduction

Scripts in `devlocal/minicpm5-285-r35-sdown/scripts/` (worktree):
`wf_fit.py` (fit), `wf_compile.py` (refit programs), `wf_g1.py` (census,
both compute units, fp64 + GPU references), `wf_residency.py` (paced-load
ledger), `run-acceptance.sh` (gate/control/rollback/timing/K=32 draws),
`wf_sem_free.py` + `run-sem-free.sh` (free-running semantic — **killed
unrun** when the owner closed the round; the teacher-forced gate and the
probe-8-protocol precedent carry the semantic evidence instead).

Environment: Apple M4 16 GiB, macOS 27.0.1, `/Users/haiyan-mini/Agent4Kernel/
clef-m4-ane-env` (mlx 0.32.3, mlx-lm 0.32.0, coremltools 9.0, numpy 2.5.4),
snapshot `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, both Metal locks via
`orchestrate.lock_run` for every device stage, desktop load documented
(load1 ~2-4 throughout; swapouts flat at rest per preflight).

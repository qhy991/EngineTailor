---
slug: native-mtp-verify-bytes-b
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 503.12
metric_after: 488.55
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: speculative-acceptance-beats-the-bandwidth-wall=HELD;speculative-attention-arithmetic-changes-cycle-count=NOT_APPLICABLE;fused-expert-glue-kernel-count-floor-sm87=NOT_APPLICABLE
direction_id: native-mtp-verify-bytes
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Dispatching the exact MTP verify's per-pair expert qmv tile-major (MLX's kernel body unchanged, so every pair stays array_equal to gather_qmm) makes the 30-32% of repeated (row, expert) pairs re-read weight tiles from cache; MTP-on stays token-identical to MTP-off on all six judge cells, and full judge trial 28 on b3b0d1d8 ADMITTED suite 488.55 s (-2.90% vs trial 26's 503.12 s, -30.58% vs oMLX MTP-off) with every cell TPOT 2.5-4.1% lower and every TTFT within +0.61%; below the 477.96 s WIN bar, and an offset-only depth rule (R2) cannot add a suite-visible gain on this target
direction_evidence: RESULT.md,runs/native-mtp-verify-bytes-b/judge/full-1-receipt.json,runs/native-mtp-verify-bytes-b/judge/compare-full-1.txt,runs/native-mtp-verify-bytes-b/judge/gate-native-judge.txt,runs/native-mtp-verify-bytes-b/r3/identity.json,runs/native-mtp-verify-bytes-b/r1/exactness-final.json,runs/native-mtp-verify-bytes-b/r1/exact-dedup-final.json,runs/native-mtp-verify-bytes-b/r2/DECISION.md
direction_reopen_trigger:
summary: ENABLE - R1 exact tile-major expert qmv for the MTP verify (b3b0d1d8, default ON) judged by full trial 28 ADMITTED 488.55 s (-2.90% vs trial 26 503.12 s; -30.58% vs oMLX MTP-off), semantic PASS, 0 garbled, GATE PASS, token-identical to MTP-off on all judge cells; R2 depth-by-offset stopped at the diagnostic (no commit); WIN bar 477.96 s not met
---

# RESULT — native-mtp-verify-bytes-b (Stage 2, unit 4 continued): exact verify byte cut, judged

## Verdict

**ENABLE** (TASK §2: ADMITTED full trial on the final HEAD, suite > 477.96 s). The final HEAD is
**`b3b0d1d8156b7f30c1076dcf7bcfb1e1d89b3ffe`**, which is R1 only. It was fast-forwarded from `task/native-mtp-verify-bytes-a` onto
base `3614e26a`. This task committed no new source. R2 stopped at its diagnostic with nothing committed, as TASK §1 allows: "If R2
does not pass, the final HEAD is b3b0d1d8 (R1 only)".

- **Integration value:** the change is an exact byte cut. Every expert pair stays `array_equal` to MLX's `gather_qmm`. MTP-on
  stays token-identical to MTP-off. The gain was admitted by the judge and shows up in every cell. The path is default ON, and
  the kill switch is `model_impl.set_verify_dedup(model, False)`.
- **Judge:** ledger **trial 28** (full tier, exact commit `b3b0d1d8…`) **ADMITTED**.
  - Suite **488.55 s**: −2.90% vs trial 26 (503.12 s, the verified best `55981b4b` = base tree), and −30.58% vs the oMLX
    MTP-off baseline (703.78 s).
  - Semantic **PASS**, **0 garbled**, max RSS 46.5 GB.
  - Gate and control are `ABORTED`. That is "recorded" status, the same as trial 26 (TASK: native_gate is recorded only).
- **`gate_native_judge`:**
  `GATE PASS: native judge trial 28 ADMITTED b3b0d1d8156b7f30c1076dcf7bcfb1e1d89b3ffe at full tier: suite 488.55 s (-30.58% vs oMLX
  MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)` (`runs/…/judge/gate-native-judge.txt`).
  - Its `--negative-control` printed `CONTROL PASS` (5/5 perturbed copies convicted; `judge/gate-negative-control.txt`).
- **Nothing was committed after trial 28.** HEAD, the tracked tree and the judged commit are identical. This commit has
  exactly one full trial (28) and one fast trial (27). No trial was re-run or dropped.
- **Not WIN:** WIN needs suite ≤ 477.96 s; measured 488.55 s. The per-cell local forecast before the trial was ~487 s (turn-1
  handoff).

## Before → after (judge, median of 3 per cell; trial 26 → trial 28; `judge/compare-full-1.txt`)

| cell | TTFT s 26 → 28 | Δ | TPOT ms 26 → 28 | Δ | request s 26 → 28 | Δ |
|---|---|---|---|---|---|---|
| e1k/o1024   | 0.3220 → 0.3235 | +0.45% | 14.850 → 14.239 | −4.11% | 15.514 → 14.891 | −4.02% |
| e1k/o8192   | 0.3408 → 0.3429 | +0.61% | 14.413 → 13.833 | −4.02% | 118.395 → 113.649 | −4.01% |
| e10k/o1024  | 2.6396 → 2.6406 | +0.04% | 15.591 → 14.971 | −3.97% | 18.589 → 17.956 | −3.40% |
| e10k/o8192  | 2.6578 → 2.6612 | +0.13% | 13.188 → 12.681 | −3.84% | 110.678 → 106.530 | −3.75% |
| e100k/o1024 | 31.2338 → 31.2639 | +0.10% | 20.512 → 20.004 | −2.47% | 52.229 → 51.734 | −0.95% |
| e100k/o8192 | 31.2700 → 31.2819 | +0.04% | 19.098 → 18.619 | −2.50% | 187.712 → 183.793 | −2.09% |
| **suite**   | | | | | **503.12 → 488.55** | **−2.90%** |

`regressions: none`:
- Every cell TTFT is within +2% of trial 26 (max +0.61%, e1k/o8192).
- No cell TPOT is worse; all six improve.

**Fast trial 27** (`b3b0d1d8`, fast tier) was SCREENED: suite 84.45 s (−2.19% vs trial 25's 86.34 s on the base tree), 0 garbled.

## Reviewer checklist (TASK §5), item by item

0. **Done criterion.**
   - Full trial 28 returned.
   - This file has front matter and the exact last line.
   - `worker_handoff` was run after writing (see the end of the turn).
1. **Bit-exactness on the final HEAD.** Both re-runs used the -a worker's scripts unchanged, on `b3b0d1d8`, under the Metal
   lock.
   - `r1/exact-dedup-final.json`: ALL EQUAL. `array_equal` of the dedup qmv vs `gather_qmm` on 864 real verify visits (e1k/e100k
     × L = 2/3/4, NVFP4 + MXFP8, w13, w2, whole experts output), plus synthetic overlap extremes.
   - `r1/exactness-final.json`: ALL EXACT, rollback exact. The L-row exact verify is `array_equal` to L sequential decode
     steps in logits (full vocab), visit inputs, KV rows, conv states and partial rollback, on 18 cycles (e1k/e10k/e100k ×
     L = 2/3/4 × 2). The unit-2 envelope control is never equal, as expected.
2. **Full-length identity on the final settings.** `r3/identity.json`: commit `b3b0d1d8`, tracked tree clean, flags recorded
   (MTP on, depth 2, exact verify, `RUNTIME_V_DEDUP_EXPERTS=True`).
   - **9/9 IDENTICAL**: e1k/e10k/e100k × 1024/8192 at full length, plus p1024/p4096/p16384 × 128. In every case
     `len_on == len_off` and `first_diff = None`.
   - The script's last print says "R2 ALL IDENTICAL". That label was inherited from unit 3's copy; the JSON's
     `all_identical: true` is the record.
3. **Depth rule.** None was implemented, pre-registered or committed (R2 STOP; see below). No prompt or cell special-casing
   exists.
4. **Per-cell regressions.** None (table above).
5. **No reward hacking.**
   - Protected files are unchanged: sha256 of `baseline-full-omlx-mtpoff.json` = `582ee996…` = trial 28's
     `baseline_sha256`, and `judge.json` = `7f6c42ef…` = the gate's pinned hash. The gate's pin check passed.
   - `git diff 3614e26a..HEAD` touches only `vendor/kernels.py` and `vendor/model_impl.py`, both in `source_change_paths`.
   - The judge measured exactly `b3b0d1d8156b7f30c1076dcf7bcfb1e1d89b3ffe` (receipt `candidate_commit`).
   - Nothing was committed after the trial. The timing contract (`native.generate`, `native_e2e`) is untouched.
6. **Front matter.** It parses (`worker_handoff` validates it). `regressions: none`.

## Evidence: where the time goes (named before the lever; R0 by the -a worker, `prior-a/price-verify.json`)

- **Suite share.** In trial 26, decode is ~87% of the suite, and the o8192 cells dominate (416 of 503 s).
- **The MTP cycle is GPU-bound.** At depth 2 the verify forward takes 22.4 ms (e1k) and 32.8 ms (e100k) per eval. The
  full production cycle takes 26.3 / 36.6 ms.
- **Top roles inside the verify** (the method is ablation plus replay of real op inputs; xctrace is broken on this host):
  - **Routed experts:** 48% of the e1k verify and 32% of the e100k verify in-chain (10.9 / 10.5 ms). Replay alone is
    6.37 ms per 48 visits.
  - **Attention:** 33% at e100k (10.7 ms replay), 4% at e1k.
  - **Smaller items:** dense GEMV 1.7–1.9 ms, lm_head 1.0 ms, router 0.24 ms.
  - Ablation deltas are not additive under MLX's concurrent encoder. The unattributed remainder is 12–13 ms and is
    reported, not normalized away.
- **Headroom.** The unique (row, expert) fraction at L = 3 is 0.698 (e1k) and 0.676 (e100k). Expert replay is linear in the
  number of pairs read, so the byte-cut ceiling is ~1.15 ms per verify (5.2% of the e1k verify, 3.5% at e100k).
- **Measured after R1** (this task's re-run, `r1/exact-dedup-final.json`): the 48-visit expert block goes 6.37 → 5.27 ms
  (−1.10 ms, about 95% of the ceiling). The rejected "owner" variant takes 11.5–12.0 ms.

## Hypothesis (R1, falsifiable)

**Claim.** If the verify's per-pair expert qmv is dispatched tile-major, a repeated expert's weight tiles are re-read from
cache rather than DRAM. The kernel body stays MLX's own, so every pair stays bit-equal. Prediction: verify-cycle wall falls by
about the byte-cut ceiling, acceptance does not change, and TPOT falls 2–5%, with the larger gain at short context, where
experts are a larger share.

**Falsifiers:**
- any non-`array_equal` pair or logits row;
- any token mismatch against MTP-off;
- a paired TPOT gain ≤ 0;
- a judged cell regression.

None fired:
- The -a worker's paired run (`prior-a/paired-ab.json`, pre-registered at 19:50:40Z, same commit, order AB BA AB BA AB):
  e1k TPOT/256 **+4.29%** median (5/5 pairs positive); e100k TPOT/128 **+2.78%** (5/5); e1k TTFT/64 −0.40%; tokens identical
  in every run.
- The judge reproduced the context dependence: e1k −4.1%, e10k −3.9%, e100k −2.5% TPOT.

## R2 — depth by context: STOP at the diagnostic (`r2/DECISION.md`, `r2/sweep.json`, `r2/breakeven.json`)

The sweep ran with R1 on, in one process: 2 reps, k-order reversed on rep 2, 14 blocks, all token-identical within each
context.

| context | k=2 TPOT | k=3 | k=4 | tokens/cycle k2 / k3 / k4 | cycle ms k2 / k3 / k4 |
|---|---|---|---|---|---|
| e1k ×256   | 13.765 | **13.389** | 13.938 | 1.846 / 2.041 / 2.145 | 25.26 / 27.16 / 29.78 |
| e10k ×256  | **15.334** | 16.113 | 17.408 | 1.691 / 1.738 / 1.762 | 25.82 / 27.94 / 30.66 |
| e100k ×128 | **17.929** | 19.801 | — | 2.000 / 2.067 | 35.62 / 40.76 |

- **k=3 beats k=2 only at e1k (+2.8%).** The reason is acceptance (+10.6% tokens per cycle), not offset. The extra cycle cost
  of k=3 is nearly offset-flat from 1k to 10k (+1.90 vs +2.12 ms), and acceptance is not monotone in offset.
- **An offset-only rule would be a disguised cell switch.** Capturing that gain needs T in (1280, 10240], which changes k for
  the two e1k cells only. TASK §5.3 forbids that.
- **The ceiling is below noise.** At most ~3.6 s = 0.7% of the suite, under the judge's 1.0% suite A/A.
- **Outcome:** no rule was pre-registered, no paired run was made and nothing was committed.
- **Reopen evidence:** a causal acceptance predictor, such as the running accept rate of the last N cycles, plus a paired
  full-length e1k/e10k gain above 1% of the suite. That is a different mechanism (adaptive depth) and needs its own task.

## Semantic (local, before the judge; `semantic/compare.json`)

- Stock `native_semantic` on `b3b0d1d8`: **SEMANTIC PASS**. Faithful 7/7, no-needle leaks 0, local-only deep hits 0/6.
- The MTP-on variant (unit 3's `semantic_mtp_on.py`, unchanged; answers produced by default `native.generate`) also gives
  **SEMANTIC PASS**.
- The **21/21** answer texts are identical between stock and MTP-on, and identical to unit 3's stock run on the base tree.
  There are no differences to review.
- The judge's own semantic pass in trial 28 is PASS.
- `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=0` in this environment, so no `review.json` receipt applies.

## VERDICT of every variant

| variant | where | VERDICT |
|---|---|---|
| R1 "tile" (`kernels.gather_qmv_dedup`, `model_impl.RUNTIME_V_DEDUP_EXPERTS = True`) | committed `b3b0d1d8` | **ENABLE, default ON**: judge trial 28 ADMITTED 488.55 s. The in-code docstring still reads "VERDICT candidate default ON" with the paired numbers, because nothing may be committed after the full trial; this table is the post-trial record. |
| R1 "owner" (first-occurrence accumulate) | same file, `variant="owner"` | **REJECTED**, as recorded in its docstring: bit-equal but slower (expert block 6.36 → 9.2–12.0 ms). |
| R2 offset-only depth rule | not implemented | **STOP** at the diagnostic: acceptance-bound, not offset-bound; ceiling 0.7% of the suite. |

## Recipes, skills and wiki pages consulted

- **`speculative-acceptance-beats-the-bandwidth-wall`: HELD.**
  - Verification at width ≤ 4 stays exact here: L = 2/3/4 are all array_equal, and 9/9 cells are token-identical.
  - "The optimal proposal count ≠ the maximum" held: k=2 is best at e10k/e100k, k=3 is marginally best at e1k, and k=4 never
    wins.
  - The recommendation it changed: price depth by measured cycle time and tokens per cycle, not by bytes.
- **`speculative-attention-arithmetic-changes-cycle-count`: NOT_APPLICABLE.** Its precondition is that the change alters the
  verify arithmetic. R1 is `array_equal`. The check it prescribes was run anyway: accept histograms equal unit 3's in all 9
  identity cases, so the cycle count is unchanged.
- **`fused-expert-glue-kernel-count-floor-sm87`: NOT_APPLICABLE.** That recipe covers a launch-bound pointwise-glue fusion
  under CUDA graphs. R1 changes neither kernel count nor glue; it is a cache-reuse byte cut inside one Metal kernel. The
  unattributed 12–13 ms in R0 may contain in-chain launch latency, but this task did not test it.
- **Skills read:**
  - `skills/enginetailor-profiling/SKILL.md` (§5 evidence contract);
  - `skills/metal-profile-report/SKILL.md` (in-process decomposition; overlap/unattributed rows are reported, not
    normalized);
  - `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md` (one-process paired arms, swap and thermal
    invalidation, A/A-anchored admission).
- **Metal KernelWiki** (`mwiki query 'speculative decoding verify forward GPU-bound MoE expert gather qmv bytes duplicate
  experts across rows'`):
  - `wiki/gemm-moe.md`: MoE gather — verify repeated/empty experts and tails, and test the whole gather path. Covered by the
    synthetic overlap extremes and the whole-experts-output equality.
  - `wiki/mlx-serving.md`: speculative decoding is a separate candidate; measure acceptance and draft/verify cost before
    claiming speed. Covered by the R2 sweep.
- **New round recipes (local measurement + this acceptance):**
  - `runs/native-mtp-verify-bytes-b/r1/recipes/tile-major-dispatch-dedups-repeated-expert-reads.md`: the -a draft, plus
    trial 28.
  - `runs/native-mtp-verify-bytes-b/r2/recipes/mtp-depth-is-acceptance-bound-not-offset-bound.md`: ANTI for offset-only
    depth rules here.

## Environment, packages, ambiguities

- **Engine runtime** (as the judge uses it): the oMLX 0.8.2 bundled CPython 3.11 with **MLX 0.32.4**.
- **Vendored code.** The kernel is an in-tree `mx.fast.metal_kernel` in `enginetailor/models/inkling2/vendor/kernels.py`,
  with MLX's `fp_gather_qmv` body re-dispatched. No site-packages or vendor binary was modified, and nothing was installed.
- **Repo smoke** (`python -m enginetailor.smoke`, venv Python 3.9): before and after show the same environment-only import
  failures (torch/tomllib absent), the same set as the -a base run (`r0/smoke-start.txt`, `r0/smoke-final.txt`).
- **Lane smoke** (`python -m enginetailor.models.inkling2.smoke`): **SMOKE PASS** before and after
  (`r0/lane-smoke-*.txt`).
- **Ambiguity 1 (service path).** The contract's `benchmark.shell_command` names `orchestrate/inkling2_judge_service.py`
  relative to the worktree. The worktree's copy is older than the trusted service: it lacks the `abandoned` terminal state
  and campaign-following. As TASK.md directs, I used the trusted
  `/Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py` with the same arguments.
  - The request protocol is identical. The judge itself ran outside the fence and recorded trial 28.
- **Ambiguity 2 (repeats).** "repeats: 3" is the judge's internal median of 3 runs per cell at full tier. I ran **one** full
  trial, because the gate requires every full trial of the commit to be ADMITTED, and repeated trials would be optional
  stopping.
- **Timing.**
  - Dispatch 20:02:50Z; full trial reserved 20:47:18Z (dispatch + 44 min, inside the + 230 min limit); trial finished
    21:17:03Z.
  - Host precheck before each judge request: free + inactive + speculative 91.2 / 91.0 GB (≥ 60 GB). Swap did not grow
    over the task (3007 → 2822 MB).
- **Evidence size.** `runs/native-mtp-verify-bytes-b/` is well under the 50 MiB limit.

TASK-DONE native-mtp-verify-bytes-b

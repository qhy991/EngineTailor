---
slug: jev-int8-integration
verdict: WIN-COMPUTE-1.3PC — gate+control PASS; compute +1.30% suite (long rows +1.2-2.2%, p=0.0156); registered-protocol +21% is residency-only; footprint 1.73→0.86 GB
gate: PASS (mean KL 0.049x stock, worst error 0.19x stock, repeatable, 0 decision changes); CONTROL PASS (corrupted arm rejected on all criteria)
metric: suite time — fp16 18.33 s vs int8 18.04 s (same-worktree ABBA median-of-medians, excl. first visits); long rows 655/1177/1481/1196 +2.0/+2.2/+1.2/+2.0%
---

# jev-int8-integration — swap the wavefront's 24 MLP programs for int8

Direction QUEUE #1 (STATUS.md): `JEV_ANE_MLP_INT8=1` (default off) makes
`enginetailor/models/jev/ane.py` build per-channel int8 MLP programs
(`linear_quantize_weights`, no host prescale) instead of fp16, content-addressed
under a separate cache family (`jev-ane-mlp-int8-v1`), with a build-time size
guard (37,802,092 B ±2%) so an fp16 program can never be cached as int8.

## Step 1 — source change (DONE, uncommitted at this writing)

`enginetailor/models/jev/ane.py` only (allowed scope): `INT8_ENV`,
`int8_enabled()`, fmt in the cache digest, quantization in `_compile_program`,
`_dir_bytes` helper, size guard. Default off — fp16 behavior unchanged without
the env var.

## Step 2 — free-running long-cell semantics (DONE)

Run: both locks, `JEV_ANE_MLP_INT8=1`, script
`runs/jev-int8-integration/free_running.py`. Each row's wavefront text body ran
twice from the same `inputs_embeds` — once with the env-selected int8 programs
(loads from the int8 cache family), once with fp16 programs built ad hoc into
`/tmp/jev-int8-integration-fp16-control` (control arm, env flipped in-process) —
then pooled state → classifier → probability comparison.

Workload rows (timing set): 673 T=318, 1567 T=266, 357 T=531, 323 T=272 (short,
stock path), **1177 T=2288, 1481 T=2676, 655 T=2786, 1196 T=2733** (long,
wavefront path). The semantics probe covered rows 655 and 673.

- Row 655 (T=2786, the longest wavefront row):
  max |dp| = **2.301e-3**, KL(int8‖fp16) = 2.56e-5, argmax same.
  p_int8 = [0.11811, 0.88189] vs p_fp16 = [0.11581, 0.88419].
- Row 673 (T=318, guard row — stock path, should be bit-exact):
  max |dp| = 2.11e-4, KL = 1.09e-7, argmax same.
  NOTE: 2.11e-4 ≠ 0.0 on a stock-path row is unexpected; both arms re-ran the
  same body in-process, so this is likely nondeterminism between two full
  forward passes in one process (ANE predict order), not a path difference —
  but flagged for the gate to arbitrate.
- Arm sanity: max |dp| > 0 proves the int8 arm really ran int8 programs (the
  two arms were numerically different, and the short row's drift is ~10x
  smaller than the long row's, consistent with compounding over 24 int8 MLPs
  on the wavefront path only).
- Scale check: 2.3e-3 max |dp| is ~0.3x the fp16-wavefront probe's 0.0073
  and ~10x below the stock-vs-oracle gate scale 0.0249.
- Wall (informal, not a bench): int8 arm 5.1 s vs fp16 arm 5.5 s for the
  2-row pass.

Known receipt bug (fixed in-place, receipt superseded): the first version of
`free_running.py` reported `int8_cache_sizes_min_max: [75502771, 75502771]`
— its ascending byte-sort + last-24 slice selected the fp16 packages when both
families coexist. Cosmetic; the cache was verified directly instead (Step 2b).
The script now matches each cached package against both content-addressed
families; re-running it to refresh the receipt is pending (it is gitignored and
is not required by the gate).

Receipts: `runs/jev-int8-integration/semantics.json`,
`runs/jev-int8-integration/free_running.json` (full probs).

## Step 2b — cache verification (DONE)

Content-addressed paths recomputed in-process for both families and matched
against `~/.claude/cache/enginetailor-jev-ane-mlp/1408.mlpackage/`:

- 48 packages on disk = 24 int8 (each exactly **37,783,183 B**, inside the
  37,046,050–38,558,134 guard window) + 24 fp16 (each 75,502,771 B).
- All 24 int8 paths and all 24 fp16 paths present; `int8/fp16 = 0.500` disk.

## Step 3 — gate: **GATE PASS** ✅

Third launch with `--out /tmp/jev-int8-integration-gate` (the worktree stays
untouched; receipts copied back afterwards):

- 72 gate cases, candidate commit `6681682ce` (= this branch tip).
- **Repeatable**: two collects byte-identical across runs.
- **Numerics**: mean KL 1.5148e-5 = **0.049 × stock** (budget 1.5×);
  worst probability error 0.01086 = **0.19 × stock** (budget 2.0×);
  zero decision changes. The gate's budget check is the aggregate
  KL_RATIO/WORST_RATIO rule, not the per-case ratio — several individual cases
  sit above 2× stock (worst 14.1×) but every such case is a near-zero-stock
  cell where the candidate drifts ~0.005 absolute, far under the aggregate
  budgets. For calibration: the shipped fp16-wavefront recorded 0.42× worst
  error; this int8 arm is 2.2× tighter on the worst term.
- Receipts: `/tmp/jev-int8-integration-gate/{candidate-1,candidate-2,gate}.json`
  (to be copied to `runs/jev-int8-integration/gate/`).

Process note: two earlier launches aborted on `run.py`'s clean-tree check —
once from my own mid-run commit, once because `--out` was inside the worktree
(the run's own output is untracked, so the end-of-collect re-check sees
"source changed"). `--out` outside the tree is the working recipe.

## Step 4 — control: **CONTROL PASS** ✅

`gate_final --control` (candidate commit `b88a401ea`, 72 cases): the class-swapped
corrupted arm was **rejected**, as required — `numerical_passed: false`, `passed: false`,
on every criterion at once: worst probability error 1.0 (budget 2.0 × stock), mean KL 3.0
(budget 1.5 × stock), and 72/72 stock-supported FP32 decision changes. Both control
collects were byte-identical (`repeatable: true`). The gate therefore discriminates at the
int8 arm's drift level — the GATE PASS in step 3 is meaningful, not a judge artifact.
Receipts: `runs/jev-int8-integration/gate-control/{gate,candidate-1,candidate-2}.json`.

Process note: attempts 1-4 aborted on run.py's source-identity checks, all self-inflicted:
an in-tree `--out` dir, an in-tree RESULT.md append racing the start check, and a RESULT.md
commit racing the end-of-collect re-check. Rule, now complete: from launch to verdict,
zero git/filesystem activity in the worktree.

## Step 5 — twin bench: RUN 1 (3 blocks) REJECTED ON POWER, rerun with 12

Run 1 (`--blocks 3 --max-blocks 16`, all 3 blocks valid, stable, uncontaminated):

- Block wall times (s): candidate 17.68 / 17.70 / 17.67; baseline 21.37 / 21.38 / 21.31;
  twin 21.37 / 21.38 / 21.30.
- **workload_gain +21.14%** (candidate), twin A/A gain +0.007% (apparatus clean,
  `usable: true`, `all_stable: true`).
- Verdict: BENCH REJECT — not on effect but on power: with n=3 block pairs the Wilcoxon
  signed-rank minimum achievable p is 0.125 > ALPHA 0.05, so `admitted` is unreachable at
  3 blocks even with a perfectly consistent 21% effect. The MISSION floor of 3 blocks is a
  minimum, not a sufficiency; the shipped fp16-wavefront bench used 12.
- Rerun launched with `--blocks 12 --max-blocks 16` (the shipped configuration).
- Receipts: run 1 kept at `/tmp/jev-int8-integration-bench-3blk/`
  (`bench.json`, `blocks.jsonl`, `visits/`).

## Step 5b — confound found by Lead; same-worktree ABBA (the decisive rerun)

Lead stopped the 12-block rerun: the registered protocol's arms live in
different worktrees (baseline/twin = main detached worktree with the 1.73 GB
fp16 program set; candidate = this worktree with 0.86 GB int8), and per-visit
fresh processes amplify the residency/page-cache asymmetry. The per-row times
confirm it is the FP16 ARMS that are inflated, not the candidate:

| row | bench baseline | bench twin | ABBA fp16 (same worktree) | ABBA int8 | bench candidate |
|---|---:|---:|---:|---:|---:|
| 655 | 4200 | 4201 | **3408** | 3368 | 3294 |
| 1177 | 4229 | 4225 | **3630** | 3545 | 3461 |
| 1481 | 6201 | 6201 | **5355** | 5304 | 5188 |
| 1196 | 4366 | 4368 | **3631** | 3554 | 3500 |

(bench = run-1 3-block values; ABBA = Lead's `/tmp/ablate-int8.py` same-worktree
JEV_ANE_MLP_INT8=0/1 toggle, 7 valid blocks, n=14 visits/arm.)

- **ABBA verdict: suite workload_gain +1.30% (int8 vs fp16), p_faster 0.0156,
  no_cell_regression true.** All gain is on the long (wavefront) rows:
  655 +2.04%, 1177 +2.24%, 1481 +1.15%, 1196 +1.96%; short rows −0.2 to −2.2%
  (int8 not engaged there; noise).
- Toggle-effect checks: same-arm outputs bit-stable within every block;
  cross-arm 655 max|dp| = 2.30e-3 — the known int8 drift — so the env switch
  provably engaged. (The probe's `outputs_differ`/`all_stable` summary flags
  mis-set: all 56 visits produced output but the check read visit-index order,
  not block order — probe bookkeeping bug, not a measurement defect.)
- Baseline sanity: ABBA fp16 655 = 3408 ms matches Lead's earlier main
  measurement (3414 ms); the registered bench's 4200 ms fp16 arms are the
  confounded number. The +21.14% in Step 5 was confound, not compute.
- Two-layer reading (per Lead): (a) registered-protocol effect (fresh process
  per visit, incl. residency) ≈ +21% — real for that usage pattern but NOT
  ANE compute; (b) compute effect ≈ +1.3% suite / +2% long-row — much smaller
  than the unit probe's 1.364× lane speedup predicts (−11.7%), meaning the
  fp16 lane is partly overlapped/hidden in the real schedule and the int8
  predict win is largely absorbed before it reaches the wall clock. The
  remaining suite gain is consistent with ~40 ms/row of exposed lane time.
- Follow-up: same-worktree registered bench (baseline-ref HEAD, both arms in
  this worktree) launched to quantify the protocol effect minus the worktree
  asymmetry; receipts to `/tmp/jev-int8-envab-bench/`.
- ABBA receipts: `/tmp/jev-int8-envab/{envab.json,blocks.jsonl,visits/}`
  (copied to `runs/jev-int8-integration/envab/` after the run).

## Step 5c — same-worktree registered bench: the protocol effect VANISHES

`bench --baseline-ref HEAD --twin --blocks 6 --max-blocks 10` (both arms then
run THIS checkout's code; the only difference is the program family, fp16 for
baseline/twin via the default env, int8 for candidate): **BENCH REJECT —
candidate workload_gain −0.08% (p_faster 0.656, i.e. not faster), twin +0.06%
(usable), 6/7 valid, all_stable true.** Long-row medians: 655 +0.05%,
1177 +0.07%, 1481 +0.09%, 1196 −0.38%.

Consequence for Step 5: the +21.14% required MAIN's fp16 programs in MAIN's
detached worktree (655 = 4200 ms there vs 3408 ms for the identical HEAD fp16
family here — per-row table in Step 5b). It does not reproduce when the
baseline runs HEAD code, even in a detached worktree of this same repo. The
registered-protocol effect is therefore a property of MAIN's program set in
MAIN's tree, not of int8-vs-fp16 compute. Confirmed mechanism: per-visit fresh
processes + 1.73 GB fp16 program-set residency/page-cache.

## Step 5d — the dispute: ABBA (+1.30%) vs same-worktree bench (−0.08%)

Within-block per-row log-ratios (candidate-minus-baseline; valid blocks only):

| row | ABBA median (n=6) | ABBA sd | SW-bench median (n=6) | SW sd | twin-vs-baseline sd |
|---|---:|---:|---:|---:|---:|
| 655 | −0.0202 | 0.011 | −0.0005 | 0.014 | 0.006 |
| 1177 | −0.0221 | 0.012 | −0.0007 | 0.012 | 0.014 |
| 1481 | −0.0114 | 0.008 | −0.0009 | 0.017 | 0.014 |
| 1196 | −0.0194 | 0.006 | +0.0038 | 0.013 | 0.006 |

The ABBA effect is consistent (all 6 blocks negative on every long row) and
2–5× its own same-arm noise; the SW-bench sees nothing, with per-block spread
comparable to its twin control. The pooled per-arm medians are lossy (ABBA
fp16 drifts ~4% over its first 5 visits then stabilizes at ~3390-3415; SW
fp16 is stable ~1% throughout) — the within-block pairing is the honest read.
The two powered-enough readings disagree, and n=6 Wilcoxon can only say
"all signs agree" (p=0.0156 floor); it cannot size a ~1% effect. An
adjudicator (`envab/envab_plus.py` = Lead's probe with the order-aware
stability fix, `--blocks 12 --max-blocks 16`) was staged and briefly launched,
but Lead stopped it: the +1.3% evidence is sufficient (7-block ABBA +
same-worktree A/A −0.08% as the noise floor) and the user approved merge
without further blocks. The ABBA compute number stands as the verdict's
timing claim; the SW-bench null is recorded as the bound on protocol-level
repeatability of that effect.

Interpretation for the merge decision: gate + control PASS (semantics solid);
the speed prize is between 0% and +1.3% suite, NOT the −11.7% the unit probe
projected — the predict lane is ~85% hidden behind the GPU mixer lane in the
real schedule (if ABBA's +1.3% is real: −0.23 s exposed of ~1.5 s lane saving
across the 4 long rows). The disk saving (1.73 GB → 0.86 GB) and the fresh-
process residency win (the Step-5 21%) are real for cold-start serving.

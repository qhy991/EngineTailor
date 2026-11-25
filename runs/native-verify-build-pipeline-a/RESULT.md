---
slug: native-verify-build-pipeline-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 351.90
metric_after: 332.59
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 418a7856ab2ea8835bc3d9647254a7ccfa730a9b
judge_trials: "fast 49 SCREENED 60.19 s; full 50 ADMITTED 332.59 s"
recipe_outcomes: none
direction_id: native-verify-build-pipelining
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Submitting the exact MTP verify in pieces (mx.async_eval of the running hidden state every 4 of 48 layer visits, RUNTIME_V_SPLIT_SUBMIT) hides the 1.31 ms per e1k cycle of GPU idle priced by the R0 reorder oracle without changing a graph node or kernel; it was array_equal and token-identical, paired e1k TPOT +7.56 % in 5/5 pairs, and full judge trial 50 was ADMITTED at 332.59 s (-5.49 % vs R 351.90 s) with every TPOT -5.5..-7.4 % and every TTFT <= R."
direction_evidence: RESULT.md,runs/native-verify-build-pipeline-a/r0/price.json,runs/native-verify-build-pipeline-a/r1/sweep.json,runs/native-verify-build-pipeline-a/judge/integration-check.json
summary: "R1 split submission of the exact verify (async_eval every 4 visits) is bit-exact and token-identical to base; full judge trial 50 ADMITTED 332.59 s (-5.49 % vs R 351.90 s, WIN bar 334.30 s), TPOT -5.5..-7.4 % in all six cells, TTFT sums 0.993-0.999 x R."
---

# native-verify-build-pipeline-a: submit the verify while it is still being built (Stage 3, unit 5)

## Conclusions (numbers first)

1. **WIN.** Candidate `418a7856ab2ea8835bc3d9647254a7ccfa730a9b`, one rung commit on base `e66f4336`.
   - **Full judge trial 50: ADMITTED, 332.59 s.** That is −19.31 s (**−5.49 %**) against R (trial 47, 351.90 s), and
     −52.74 % against the oMLX MTP-off baseline (703.78 s).
     - Semantic PASS (faithful 7/7, no-needle leaks 0, deep-probe local-only hits 0/6), 0 garbled, max RSS 42.62 GB.
     - 332.59 s ≤ 334.30 s, so it meets the WIN bar.
   - **The integration rule holds.** Every TTFT sum per prompt length is ≤ 1.02 × R (0.993 / 0.999 / 0.999 × R). Every
     cell's TPOT is ≤ R (−5.47 % to −7.35 %). Every single cell's TTFT is also ≤ R.
   - `gate_native_judge --runtime-worktree .` prints **GATE PASS** on trial 50. The negative control prints CONTROL PASS.
2. **The mechanism held as priced.** These are paired, same-session measurements.
   - The R0 reorder oracle priced the recoverable GPU idle at **1.31 ms per e1k cycle**.
   - R1 at N = 4 took the e1k cycle from **18.70 to 17.30 ms** (−1.40 ms).
   - Paired e1k TPOT/256 went from 10.157 to 9.392 ms: **+7.56 %, 5/5 pairs positive**.
   - e100k TPOT/128 improved **+5.75 %**. e1k TTFT changed by −0.24 %.
3. **Exact.**
   - The graph and kernels are unchanged; only command-buffer boundaries move.
   - Logits, taps, every visit's K/V rows and every conv-state row are `array_equal` over 26 verify cycles × 4 values of N
     (677 arrays per cycle), and over 36 decode steps.
   - The final HEAD is byte-identical to trial 47's text on all six judge cells at full length (3/3 repeats).
   - On the gate prompts ×128, MTP on == MTP off == the switch off.
4. **Expected vs measured.**
   - The TASK expected −0.8 to −1.6 ms per e1k cycle (TPOT −4 to −8 % at e1k) and a suite change of −2.5 to −5 %.
   - Measured: −1.40 ms, TPOT −7.35 % at e1k/o1024 and −5.5 % at e100k, suite −5.49 %. This is at the top of the
     forecast, because the encode-window idle was hidden as well as the build gap.

## Evidence before coding (R0, `runs/native-verify-build-pipeline-a/r0/price.json`)

Wall share by host phase is the evidence that fits this lever. It moves submission boundaries, not kernels, so a top-kernel
table does not price it.

The headroom citation is the manager capture `manager-s3-tip2-e1k-1` of `a0d621d8` (named shader timeline, 135 cycles):
- build window: 3.67 ms wall, 2.01 ms GPU busy, **1.67 ms idle**;
- encode: 13.91 / 12.89 ms, **1.03 ms idle**;
- host: 0.34 ms idle per verify cycle.

R0 re-measured it untraced on base `e66f4336` (e1k, MTP depth 2, default packing):

| measurement | e1k | e100k |
|---|---|---|
| cycle (median of 396 / 58 cycles) | **18.56 ms** | 23.84 ms |
| build: `draft.propose` + draft `async_eval` + `_verify_forward` graph build | 3.00 ms (16.2 %) | 3.03 ms |
| encode: `mx.async_eval(target, …)` | 13.14 ms (70.8 %) | 18.50 ms |
| wait: `target.tolist()` | 2.09 ms (11.3 %) | 2.02 ms |
| host: accept, rollback, `draft.queue` | 0.41 ms (2.2 %) | 0.42 ms |
| build breakdown | draft propose 0.17 + draft submit 0.49 + verify build 2.32 ms | |
| verify build per visit (48 visits) | 0.035-0.068 ms, sum 2.25 ms, outside visits 0.07 ms | |
| one command buffer, GPU commit→done | draft **2.64 ms**, verify **15.41 ms** (verify host encode alone 5.03 ms) | (OOM in prefill, not needed) |
| hook price | +0.03 ms/cycle | |
| sync probe | draft done 2.40 ms after t0 vs build end 3.03 ms → host-observed gap 0.63 ms (0.78 ms latency-corrected); a 1 ms injected host delay → +0.89 ms cycle (the build is on the critical path) | |
| **reorder oracle** (verify graph built before the draft submit; tokens identical) | **X = 1.31 ms** recoverable (pairs 1.29 / 1.28 / 1.34 / 1.34) | |

The falsifier ("< 0.8 ms per e1k cycle recoverable") did **not** fire: 1.31 ms.
- Ambiguity recorded: the host-observed gap alone is 0.63 ms (0.78 ms latency-corrected), which is below 0.8.
- The decision was taken on the oracle, which measures the whole recoverable idle (build gap plus encode-window idle)
  directly.
- A perfect overlap predicts an e1k cycle of 17.24 ms (+7.09 % TPOT). R1 measured 17.30 ms.

## R1: split submission (`RUNTIME_V_SPLIT_SUBMIT`, commit 418a7856)

**Change.** In `vendor/model_impl.py`, `Inkling2TextModel.__call__`, an `mx.async_eval(h)` of the running hidden state runs
after every `_V_SPLIT_VISITS = 4` layer visits.
- It fires only when all of these hold: `verify == "exact"`, one batch row, and 1 < L ≤ 8 rows.
- It never fires on the last visit; the caller submits the logits and taps.
- Split points sit between layer calls, so no `mx.compile` region spans one.
- Prefill (`verify` False), the single-token decode and the generic verify never reach it.
- There is one kill switch, `set_verify_split(False)`. The VERDICT docstring is at the constant.

**Split points.** 11 per verify (after visits 4, 8, …, 44 of 48).

**Checks** (`r1/check.json`):
- e1k: 17 cycles × 677 arrays, `array_equal` for N ∈ {4, 8, 12, 24}: 17/17 each.
- e100k: 9 cycles × 677 arrays: 9/9 each.
- Decode: 36 steps, all equal.
- Tokens ×128 at e1k: identical across MTP off, A (switch off), B4, B8, B12 and B24.

**Paired sweep** (pre-registered, TASK §6: AB BA AB BA AB, one process, one warm-up per arm). Raw e1k TPOT/256 (ms), in pair
order:

| N | A (off) | B (on) | gain per pair % | median | e100k TPOT/128 median | e1k TTFT B−A | pass |
|---|---|---|---|---|---|---|---|
| **4** | 10.157, 10.155, 10.144, 10.165, 10.162 | 9.386, 9.387, 9.402, 9.396, 9.392 | 7.592, 7.561, 7.322, 7.563, 7.575 | **+7.563** | +5.751 % | −0.236 % | yes |
| 8 | 10.139, 10.145, 10.142, 10.147, 10.134 | 9.392, 9.405, 9.389, 9.397, 9.392 | 7.367, 7.291, 7.423, 7.396, 7.319 | +7.367 | +3.689 % | +0.049 % | yes |
| 12 | 10.138, 10.114, 10.106, 10.135, 10.129 | 9.399, 9.400, 9.395, 9.419, 9.393 | 7.287, 7.069, 7.036, 7.069, 7.266 | +7.069 | +5.756 % | −0.360 % | yes |
| 24 | 10.127, 10.122, 10.114, 10.123, 10.142 | 9.608, 9.566, 9.574, 9.572, 9.568 | 5.120, 5.492, 5.345, 5.440, 5.661 | +5.440 | +3.133 % | −0.228 % | yes |

N = 4, raw e100k TPOT/128 (ms):
- A: 12.163, 12.232, 12.215, 12.257, 12.242;
- B: 11.486, 11.529, 11.519, 11.496, 11.518.

The pick rule chose the best median that passes, **N = 4**.

**Untraced e1k cycle phases (N = 4).** The verify's encode now happens inside the build window, because submission starts
during the build.

| arm | build | encode | wait | host | cycle |
|---|---|---|---|---|---|
| A (off) | 3.03 | 13.16 | 2.09 | 0.42 | 18.70 ms |
| B (on) | 13.64 | 1.20 | 2.09 | 0.37 | **17.30 ms** (−1.40 ms) |

At e100k: A 3.11 / 18.60 / 2.03 / 0.43 vs B 19.27 / 0.96 / 2.04 / 0.37.

**R2 (cheaper build) was skipped.** The B cycle (17.30 ms) already equals the oracle's perfect-overlap price
(18.60 − 1.31 = 17.29 ms). The Python build is hidden behind GPU work now, so cutting it cannot shorten the cycle.

## Identity (HEAD 418a7856; `runs/native-verify-build-pipeline-a/identity/summary.md`)

| cell | tokens | == trial 47 text, rep 0/1/2 |
|---|---|---|
| e1k/o1024 | 1024 | T/T/T |
| e10k/o1024 | 1024 | T/T/T |
| e100k/o1024 | 1024 | T/T/T |
| e1k/o8192 | 8192 | T/T/T |
| e10k/o8192 | 8192 | T/T/T |
| e100k/o8192 | 8192 | T/T/T |

Gate prompts p1024, p4096 and p16384, ×128 tokens: HEAD MTP on == HEAD MTP off == switch-off MTP on == switch-off MTP off,
on all three. **ALL IDENTICAL.**

## Judge trials

**Fast trial 49** (`native-verify-build-pipeline-a-fast-1`), SCREENED. Suite 60.19 s vs the base's fast trial 46 at 62.56 s
(−3.8 %).

| cell | TTFT s (49 / 46) | TPOT ms (49 / 46) |
|---|---|---|
| e1k/o1024 | 0.2459 / 0.2452 | 9.677 / 10.456 |
| e10k/o1024 | 1.9579 / 1.9544 | 10.182 / 10.954 |
| e100k/o1024 | 24.6134 / 24.6266 | 12.765 / 13.516 |

**Full trial 50** (`native-verify-build-pipeline-a-full-1`), **ADMITTED 332.59 s**. Medians of 3, vs R = trial 47:

| cell | TTFT s (cand / R) | TTFT ratio | TPOT ms (cand / R) | TPOT change | request s (cand / R) |
|---|---|---|---|---|---|
| e1k/o1024 | 0.2518 / 0.2535 | 0.993 | 9.678 / 10.446 | −7.35 % | 10.15 / 10.93 |
| e1k/o8192 | 0.2704 / 0.2725 | 0.992 | 9.387 / 10.115 | −7.19 % | 77.16 / 83.12 |
| e10k/o1024 | 1.9565 / 1.9573 | 1.000 | 10.181 / 10.965 | −7.15 % | 12.37 / 13.17 |
| e10k/o8192 | 1.9746 / 1.9783 | 0.998 | 8.742 / 9.374 | −6.75 % | 73.58 / 78.76 |
| e100k/o1024 | 24.6213 / 24.6319 | 1.000 | 12.766 / 13.504 | −5.47 % | 37.67 / 38.45 |
| e100k/o8192 | 24.6338 / 24.6562 | 0.999 | 11.844 / 12.551 | −5.63 % | 121.66 / 127.46 |

Raw TTFT samples (s):
- candidate: e1k/o1024 0.2369, 0.2518, 0.2560; e1k/o8192 0.2696, 0.2704, 0.2726;
- R: e1k/o1024 0.2392, 0.2535, 0.2538; e1k/o8192 0.2728, 0.2710, 0.2725.

The e1k/o1024 TTFT keeps its repeat-position bimodality (repeat 0 follows the warm-up), as in every earlier trial.

The trial's `gate` and `control` columns read ABORTED: the swap/free-memory guard fired during the teacher-forced gate. This
is the same as trials 45, 47 and 48. The workload coverage marks them "recorded only"; they are not admission inputs.

**Integration rule** (`runs/native-verify-build-pipeline-a/judge/integration-check.json`):

| prompt length | TTFT sum cand | TTFT sum R | ratio | bar 1.02 × R | holds |
|---|---|---|---|---|---|
| e1k | 0.5223 s | 0.5261 s | 0.9928 | 0.5366 s | yes |
| e10k | 3.9310 s | 3.9356 s | 0.9988 | 4.0143 s | yes |
| e100k | 49.2552 s | 49.2881 s | 0.9993 | 50.2739 s | yes |

TPOT ≤ R in 6/6 cells. **The rule holds, so `regressions: none`.** Suite 332.59 s ≤ 334.30 s, so the verdict is **WIN**.

## Gate

- `PYTHONSAFEPATH=1 …/.venv/bin/python …/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py
  --runtime-worktree .`, run from the control checkout under the lock (`judge/gate.txt`), prints:
  `GATE PASS: native judge trial 50 ADMITTED 418a7856… at full tier: suite 332.59 s (-52.74% vs oMLX MTP-off), semantic
  PASS, 0 garbled (1 admitted full trial(s), none contrary)`.
- `--negative-control` prints: `CONTROL PASS: every perturbed copy of the judge evidence was convicted`
  (`judge/gate-negative-control.txt`).
- Ambiguity recorded: the lane's own copy, `python -m enginetailor.models.inkling2.gate_native_judge` (inherited unchanged
  from base), prints `GATE FAIL: judge config … changed` (`judge/gate-worktree-copy.txt`).
  - The cause is the stale judge-config pin, the same failure unit 4 recorded (main re-pinned it in `a35b12ea`).
  - It is not a verdict on the candidate. The protected file was not edited.

## Smoke

- Lane smoke `python -m enginetailor.models.inkling2.smoke`: **SMOKE PASS** before and after the edit (`r1/lane-smoke-commit.log`)
  and on HEAD this turn (`t2/lane-smoke.log`).
- Global `python -m enginetailor.smoke`: exits 1 at import, for environment reasons only.
  - The FAIL set is identical to R0's on base (`r0/smoke-global.log` vs `t2/smoke-global.log`, `diff` empty).
  - The venv is Python 3.9.6: there is no `torch` (107 import FAILs), no `tomllib` and no `itertools.pairwise`.
  - The environment is shared and immutable; nothing was installed.

## Knowledge used

- **Skills:**
  - `skills/enginetailor-launch-graph/SKILL.md`: "prove you are launch-bound" led to the injected-delay probe (+0.89 ms per
    1 ms of host delay, so the build is on the critical path); "close the gap between replays" and "paired, opposite-order
    A/B on an idle, pinned GPU" shaped the protocol.
  - `skills/enginetailor-profiling/SKILL.md`: wall gap before kernels.
  - `skills/metal-profile-report/SKILL.md`: "Decompose an overlapped MLX engine in-process" (P/W modes, hook price
    measured at +0.03 ms/cycle).
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`: "stage times exclude overlap: they locate
    cost, they do not prove what overlap could recover". That is why the decision used the reorder oracle rather than
    summing stage times.
- **KernelWiki** (`r0/kernelwiki-query{1,2}.txt`): `mlx-async-evaluation`, `fusion`, `metal-profiling`. These are
  hypotheses only, not acceptance.
- **Recipes:** the TASK lists none (`recipe_ids: []`). This task produced a local recipe, not independently accepted:
  `runs/native-verify-build-pipeline-a/r1/recipes/mlx-split-submit-speculative-verify.md`.
- **Prior note:** `OBSERVER-NOTE-20261125T0721Z`: one command buffer per eval made things worse. This rung keeps MLX's
  packing and only adds submission points.

## Variants and VERDICTs

- `RUNTIME_V_SPLIT_SUBMIT` / `_V_SPLIT_VISITS = 4` (`vendor/model_impl.py`): **candidate default ON**, with the VERDICT
  docstring at the constant. N ∈ {8, 12, 24} are sweep values of the same switch, not separate code paths.
- No rejected variant was added to the source.
- Vendor: the in-tree vendored oMLX 0.8.2 text engine; runtime MLX 0.32.4 (oMLX-bundled CPython 3.11). Nothing installed.

## Self-check (TASK §5)

0. Done criterion: full trial 50 of the final HEAD returned; RESULT has front matter; the final line marker and
   `worker_handoff` are below.
1. `array_equal` holds for logits, taps, K/V and conv state: 26 cycles × 4 N × 677 arrays, plus 36 decode steps. The split
   points and the before/after phases are in the R1 tables above.
2. Token identity holds on the six full-length cells (3/3 repeats) and the gate prompts. MTP on == MTP off.
3. Prefill is unchanged: `git diff e66f4336..418a7856` is +42 lines in `vendor/model_impl.py`, gated by `verify == "exact"`
   only.
4. The integration rule was checked per prompt length (TTFT sums) and per cell (TPOT) against trial 47:
   `regressions: none`.
5. No protected file was touched (the diff names one file). The judge measured the exact HEAD `418a7856`. Nothing was
   committed after the full trial.
6. The front matter parses (TASK §4 check).

## Next (for the manager; not self-dispatched)

- After this rung the verify cycle is GPU-bound: build+encode hidden, wait 2.09 ms, host 0.37 ms.
- Further cycle wins need GPU work cuts: kernels/bytes in the verify (15.4 ms one-buffer) or the draft (2.6 ms).
- A possible next lever is the 0.37 ms host phase plus the 2.09 ms wait tail. One way to recover part of them is to submit
  the next draft before `tolist()` returns (true lookahead). That needs a rollback-safe design, and is a separate direction.

TASK-DONE native-verify-build-pipeline-a

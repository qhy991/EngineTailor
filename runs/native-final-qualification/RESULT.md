---
slug: native-final-qualification
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 602.47
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only exact-tip qualification STOP (no source change) with gate PASS - native judge trial 19 on 7a64f9e3 is ADMITTED at suite 602.47 s (-14.39% vs oMLX MTP-off 703.78 s), and its TTFT is within 1% of trial 18 in 6/6 cells and more than 1% above trial 17 in 6/6 cells, so the pre-registered reading is host drift since trial 17, not trial 18's change.
direction_evidence: RESULT.md,runs/native-final-qualification/judge-rows.json,runs/native-final-qualification/gate.txt
summary: Exact-tip 7a64f9e3 full native-judge trial 19 ADMITTED at 602.47 s (-14.39% vs oMLX MTP-off), semantic PASS, 0 garbled, GATE PASS + CONTROL PASS; TTFT drift reading = host drift since trial 17.
---

# RESULT native-final-qualification: read-only exact-tip qualification of 7a64f9e3

**Outcome.** One full-tier native-judge trial was requested on the exact integration tip
`7a64f9e38786e727f6f568f7d6005fa0f126a6e5`. It became **ledger trial 19**: **ADMITTED**, suite **602.47 s**
(**-14.39%** vs the stored oMLX MTP-off baseline of 703.78 s), semantic PASS (faithful 7/7), 0 garbled.
- The registered gate prints **GATE PASS** and its negative control prints **CONTROL PASS**.
- Verdict is **STOP** by construction: this is an `archive_only` measurement and integrates no source. Gate is **PASS**.
- No source was edited and no commit was made. The worker loaded no model; the judge service loaded it. Only one judge
  request was submitted. HEAD is unchanged at the dispatch base `7a64f9e3`.

## Contract reconciliation

- `.task-contract.json` has no warnings. The benchmark, gate and win bar were used exactly as declared: tier `full`,
  3 repeats inside the judge, metric `suite_request_latency_s`, direction lower.
- The benchmark argv in the contract is relative (`python3 orchestrate/inkling2_judge_service.py ...`); TASK.md step 3
  gives the absolute controller path. Both resolve to the same queue (`/tmp/enginetailor-inkling2-native-judge-501`).
  I used the absolute controller copy, the one the owner's service drains.
- **Gate entry point.** The tip tree `7a64f9e3` does not contain `enginetailor/models/inkling2/gate_native_judge.py`
  (`git ls-tree` finds 0 matches), so the canonical argv run from this worktree fails on import
  (`No module named ...`). That is an import failure, not a verdict.
  - The gate lives in the controller checkout `/Users/infini-studio/Research/EngineTailor-internal`: last commit `174c46e5`,
    file clean, sha256 `d3c2c558...0e22`. TASK.md step 5 names it by that path.
  - I ran it by path (GATE and CONTROL), and also as the canonical `python -m` from the controller checkout with
    `--runtime-worktree` set to this worktree. Both print GATE PASS.
  - All of these attempts are in `runs/native-final-qualification/gate.txt`.
- The contract's `hmz_protect` files were only read: the judge config, through the gate's hash pin, and the baselines,
  through the judge. None was modified.

## Timeline (UTC, 2026-11-24)

| time | event |
|---|---|
| 08:27:00 | dispatch (`.task-started`) |
| 08:27:2x | host precheck (`runs/native-final-qualification/host-precheck.txt`) |
| 08:28:25 | judge request queued, `native-final-qualification-1` (submitted 1 min 25 s after dispatch; limit 15 min) |
| 08:28:26 | reserved by the owner's judge service (pid 3155); judge child `native_e2e` pid 70390 started 08:28:48 |
| 09:04:23 | receipt `done`: trial 19, ADMITTED (judge wall 2157.1 s) |
| 09:06-09:09 | gate + negative control under `lock_run --lock /tmp/enginetailor-metal.lock` |
| 09:09:55 | host post-check (`runs/native-final-qualification/host-postcheck.txt`) |

## Host pre-check and post-check

**Pre-check** (08:27Z, before submission, taken without the Metal lock as TASK step 2 directs):
- free + inactive + speculative = **65.98 GB**: free 1.40, inactive 64.58, speculative 0.00. That is at least 60 GB,
  so no wait was needed.
- Swap used 2905.12 MB of 4096 MB. `memory_pressure` reports 73% free.
- **Model processes:** none other than the owner's judge-queue daemon (pid 3155, `inkling2_judge_service.py`, started
  2026-11-23T20:53Z). The daemon holds no model.
- **Tooling note:** `ps` and `top` are denied by this worker's sandbox, sandboxed or not. I used `pgrep` and `libproc`
  `proc_pidinfo` instead. The top-10 resident list was taken during the trial: the only large process was the judge's
  own child, pid 70390, at 19.15 GB (ppid 3155).

**Post-check** (09:09:55Z):
- free + inactive + speculative = 87.58 GB. Swap used 3109.94 MB (+205 MB over the trial). `memory_pressure` reports
  91% free. No inkling2/oMLX model process remains.
- A MiniMax-H3 bench from another session (`h3`, pid 88206) started at 09:09:45Z through `lock_run` on the shared Metal
  lock. That was after trial 19 ended (09:04:23Z) and after my gate runs, so it did not overlap the measurement.
- The judge's own `free_gb_before` counts `vm_stat` "Pages free" only. It was 13.42 GB for trial 19, against 49.68 and
  46.51 GB for trials 17 and 18: less memory was strictly free before this trial, the rest being inactive / file cache.

## Judge rows (ledger `trials.jsonl`; copied to `runs/native-final-qualification/judge-rows.json`)

| field | trial 17 (`3f71add3`) | trial 18 (`347720db`) | **trial 19 (`7a64f9e3`, this)** |
|---|---|---|---|
| round | native-decode-primitive-cut-a-full-1 | native-decode-residual-cut-a-full-1 | **native-final-qualification-1** |
| utc / wall | 06:27:34Z / 2135.2 s | 07:32:05Z / 2128.3 s | 08:28:26Z / 2157.1 s |
| verdict | ADMITTED | ADMITTED | **ADMITTED** |
| suite s (vs 703.78) | 601.31 (-14.56%) | 600.97 (-14.61%) | **602.47 (-14.39%)** |
| semantic arm | PASS (faithful 7/7, leaks 0, local-only 0/6) | PASS (same) | **PASS (faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6)** |
| garbled | 0 | 0 | **0** |
| gate arm (recorded only) | ABORTED: swap grew 3.61 GB | ABORTED: free 0.1 GB while swapping (+1.84 GB) | ABORTED: free 0.11 GB while swapping (+1.71 GB) |
| control arm (recorded only) | ABORTED: free 0.76 GB while swapping (+0.98 GB) | ABORTED: swap grew 2.28 GB | ABORTED: free 0.18 GB while swapping (+0.72 GB) |
| e2e max footprint / min free / swap growth | 45.79 / 3.04 / 0.0 GB | 45.79 / 1.01 / 0.0 GB | 45.75 / 1.09 / 0.0 GB |
| semantic max footprint / min free / swap growth | 74.97 / 0.81 / 0.02 GB | 74.93 / 0.30 / 1.44 GB | 74.90 / 0.17 / 0.07 GB |
| gate-generate max footprint / min free / swap growth | 32.73 / 19.12 / 0.0 GB | 32.74 / 16.16 / 0.0 GB | 32.76 / 14.88 / 0.0 GB |
| gate / control max footprint | 0.08 / 0.08 GB | 0.08 / 0.08 GB | 0.08 / 0.08 GB |
| free_gb_before (Pages free) / omlx servers | 49.68 / 0 | 46.51 / 0 | 13.42 / 0 |
| evaluators sha256 | 3af20d87... | 3af20d87... | 3af20d87... (= runtime worktree digest) |
| baseline sha256 | 582ee996... | 582ee996... | 582ee996... (pinned full baseline) |
| overlay sha256 | 6585071048a4... | 46647e66ea11... | **6585071048a4...** (= trial 17; the tree is byte-identical to `3f71add3`) |

On the gate and control arms:
- Their ABORTED status is the judge's memory guard. They are recorded only, and admission does not use them, per the
  contract's correctness protocol: "native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate
  teacher-forced + negative control recorded only". All three trials abort the same way.
- The 0.08 GB footprints show the arms tripped the guard at start-up, after the semantic arm had left the machine
  near 0.2 GB free. That is a host memory-state effect, not a candidate signal.

**Per cell, trial 19.** The median of 3 is in the receipt; changes are against the oMLX MTP-off baseline.

| cell | TTFT s | vs oMLX TTFT | TPOT ms | vs oMLX TPOT | request s | vs oMLX request | prefill tok/s | garbled |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.3347 | -11.93% | 17.490 | -10.58% | 18.228 | -10.60% | 3060 | 0 |
| e1k/o8192 | 0.3558 | -6.36% | 17.562 | -10.81% | 144.209 | -10.77% | 2878 | 0 |
| e10k/o1024 | 2.6988 | -13.78% | 17.887 | -10.83% | 20.997 | -11.26% | 3794 | 0 |
| e10k/o8192 | 2.7131 | -13.60% | 18.135 | -9.83% | 151.260 | -9.90% | 3774 | 0 |
| e100k/o1024 | 31.8768 | -33.30% | 22.202 | -12.48% | 54.589 | -25.94% | 3212 | 0 |
| e100k/o8192 | 31.6879 | -33.67% | 22.158 | -13.04% | 213.190 | -16.89% | 3232 | 0 |

**Admission arithmetic, re-derived by the gate:**
- Every cell's TTFT is far below the +2% limit. The closest cell is e1k/o8192 at -6.36%, so `regressions: none`.
- The suite change of -14.39% clears the -3% bar: 602.47 s < 682.67 s.
- Semantic is PASS and garbled is 0.
- The judge receipt matches the ledger row.
- The evaluator digest recomputed from this worktree equals the judge-recorded `3af20d87...`.
- This is the only measured full-tier trial of `7a64f9e3`, so there is no contrary trial and no optional stopping.

## Drift table (pre-registered reading, TASK step 4)

`runs/native-final-qualification/drift.txt`, produced by `runs/native-final-qualification/drift.py`:
- TTFT is the median of the judge's `ttft_s_samples`, taken from each trial's evidence `e2e.json`. The script checks that
  it equals the ledger `ttft_s`.
- TPOT is the judge median.

| cell | TTFT17 s | TTFT18 s | TTFT19 s | 19 vs 17 | 19 vs 18 | TPOT17 ms | TPOT18 ms | TPOT19 ms | 19 vs 17 | 19 vs 18 |
|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.3284 | 0.3351 | 0.3347 | +1.90% | -0.14% | 17.382 | 17.319 | 17.490 | +0.62% | +0.99% |
| e1k/o8192 | 0.3473 | 0.3593 | 0.3558 | +2.47% | -0.97% | 17.547 | 17.497 | 17.562 | +0.08% | +0.37% |
| e10k/o1024 | 2.6468 | 2.6970 | 2.6988 | +1.96% | +0.07% | 17.730 | 17.708 | 17.887 | +0.88% | +1.01% |
| e10k/o8192 | 2.6686 | 2.7176 | 2.7131 | +1.66% | -0.17% | 18.136 | 18.085 | 18.135 | -0.00% | +0.27% |
| e100k/o1024 | 31.2583 | 31.8343 | 31.8768 | +1.98% | +0.13% | 22.008 | 21.998 | 22.202 | +0.88% | +0.93% |
| e100k/o8192 | 31.2783 | 31.8398 | 31.6879 | +1.31% | -0.48% | 22.228 | 22.173 | 22.158 | -0.31% | -0.07% |

**Counts:**
- |19 - 18| ≤ 1% in **6/6** cells.
- 19 - 17 > +1% in **6/6** cells.
- |19 - 17| ≤ 1% in 0/6 cells.

**Reading (pre-registered rule): HOST DRIFT since trial 17, not caused by trial 18's change.**
- Trial 19 runs the same tree and the same overlay (`6585071048a4...`) as trial 17. Yet its TTFT reproduces trial 18's
  level (within ±0.97%), not trial 17's. So trial 18's +1.8..+3.5% TTFT on a byte-identical prefill was not a property
  of `347720db`'s decode-only change.
- **Measured:** the 6/6 + 6/6 split above.
- **Inferred, not measured:** the cause. Candidates are the host's state since about 06:30Z: memory or file-cache
  occupancy, which the judge's own "Pages free" fell from ~47-50 GB to 13.4 GB, and/or thermal or power state. No
  profiler or thermal trace was taken; this task is read-only and has one trial.
- **Context:**
  - The shift is about +1.3..+2.5% against a stated TTFT A/A of about 1% (`docs/CALIBRATION.md` 2026-11-23).
  - TPOT moved at most +1.0%.
  - The suite moved +0.19% vs trial 17 and +0.25% vs trial 18, inside the 1.0% suite reference-run spread.
  - None of this endangers admission: the TTFT margin to the +2% bar is at least 8 points in every cell.

## Gate and control output (`runs/native-final-qualification/gate.txt`)

```
$ PYTHONSAFEPATH=1 .../.venv/bin/python .../EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
native judge gate: commit 7a64f9e38786e727f6f568f7d6005fa0f126a6e5; ledger rows 19; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 19 ADMITTED 7a64f9e38786e727f6f568f7d6005fa0f126a6e5 at full tier: suite 602.47 s (-14.39% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)

$ ... gate_native_judge.py --runtime-worktree . --negative-control
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
```

The canonical `python -m enginetailor.models.inkling2.gate_native_judge`, run from the controller checkout with
`--runtime-worktree` set to this worktree, prints the same GATE PASS line (exit 0).

## Smoke

- `python -m enginetailor.smoke` exits 1, in the same way earlier campaign tasks recorded on base:
  - 107 import FAILs are `No module named 'torch'`. This is the MLX-only venv; torch is absent by design.
  - 2 more come from the Python 3.9 stdlib: `itertools.pairwise` in `plugin_sdk` and `tomllib` in
    `tools/closure_inventory`.
  - Its import table is line-for-line identical to `runs/native-decode-primitive-cut-a/evidence/smoke-turn2.txt` in the
    controller checkout.
- The lane smoke the supervisor uses, `python -m enginetailor.models.inkling2.smoke`, prints
  `SMOKE PASS: inkling2 lane arms=3 prompts=3 suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48`.
- Logs: `runs/native-final-qualification/smoke.txt` and `smoke-inkling2.txt`.
- No source changed, so the smoke can't have been affected by this task.

## Evidence, hypothesis, levers

- **Levers:** none. This is a measurement-class task with `source_change_paths` empty, so it chose no lever, needed no
  profiling and wrote no variants (no VERDICT docstrings apply).
- **Top wall share** (from the judge's per-cell request latencies): the two o8192 decode-heavy cells and e100k/o8192
  account for 508.7 of the 602.5 s suite (84%). Decode TPOT at 17.5-22.2 ms dominates. The e100k prefills (31.7-31.9 s
  TTFT) are the largest single-phase cost.
- **Hypothesis** (pre-registered by TASK): TTFT +1% above trial 17 and within 1% of trial 18 in at least 5/6 cells means
  host drift. It **held**, at 6/6 and 6/6.
- **Reopen trigger:** this STOP is the protocol outcome, not a negative result. A re-qualification would be warranted
  if, on the same tip, a later full trial were not ADMITTED, or if TTFT drift crossed the +2% per-cell bar vs oMLX. That
  would take a further shift of about 6 points in the closest cell (e1k/o8192).

## Skills, recipes and wiki pages used

- **Skills:**
  - `skills/enginetailor-acceptance/SKILL.md`: the gate is the sole authority, and recorded-only arms are not admission
    arms.
  - `skills/enginetailor-measurement-design/SKILL.md`: a pre-registered pass line has to be compared with A/A
    resolution. The ~1% TTFT A/A frames the +1.3..+2.5% drift as real but sub-admission.
- **Recipes:** none (TASK `recipe_ids` is empty; `recipe_outcomes: none`).
- **Metal KernelWiki** (`mwiki query 'prefill TTFT drift between identical runs host state thermal'`, CPU-only):
  - `wiki/measurement.md`: record power and thermal state with every result, and interleave repeats against drift.
  - `wiki/llamacpp-metal-tuning.md`: use anchor runs to detect thermal drift.

  These are hypotheses about the drift's cause and were not tested here.
- **Missing capability:** `ps` and `top` are denied in the worker sandbox, so the host check used `pgrep` and `libproc`
  instead.

## Artifacts (untracked, orchestrator-owned)

All of these are under `runs/native-final-qualification/`:
- `host-precheck.txt` and `host-postcheck.txt`
- `judge-request.log` and `judge-receipt.json`
- `judge-rows.json`, with trials 17, 18 and 19
- `drift.py`, `drift.txt` and `drift.json`
- `gate.txt`, `smoke.txt` and `smoke-inkling2.txt`

The trial's evidence directory is owned by the judge:
`/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-final-qualification-1/`.

TASK-DONE native-final-qualification

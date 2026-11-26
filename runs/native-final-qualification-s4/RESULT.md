---
slug: native-final-qualification-s4
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 305.30
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-final-qualification-s4
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Full-tier native judge trial 71 on the exact Stage-4 tip dd4cfdf3 ADMITTED at 305.30 s (-56.62% vs oMLX MTP-off 703.78 s), +0.28% vs trial 69 and +0.41% vs trial 70 on the same tree, inside the ~1% A/A suite noise.
direction_evidence: RESULT.md,runs/native-final-qualification-s4/judge-rows.json,runs/native-final-qualification-s4/gate.txt
summary: Exact-tip final qualification of dd4cfdf3 - judge trial 71 ADMITTED 305.30 s full tier, semantic PASS, 0 garbled, no TTFT regression; gate_native_judge GATE PASS (2 admitted, none contrary) and CONTROL PASS (5/5 convicted).
---

# RESULT native-final-qualification-s4: read-only exact-tip final qualification of dd4cfdf3

**Outcome (measured):**
- One full-tier native judge request on the exact Stage-4 integration tip `dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d` became ledger **trial 71**, **ADMITTED**:
  - suite_request_latency_s **305.30 s**, which is **−56.62 %** vs the oMLX MTP-off baseline (703.78 s);
  - semantic PASS (faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6), 0 garbled;
  - every cell's TTFT is 29–49 % below baseline;
  - `status: measured`.
- The trusted `gate_native_judge` gives **GATE PASS**: 2 admitted full trials of this commit (70 and 71), none contrary. Its **negative control** gives **CONTROL PASS**: all 5 perturbed copies were convicted.
- No second request was made: request 1 returned a measured verdict, and TASK §0 forbids a second one after that.
- Verdict `STOP` with `gate: PASS`, as the read-only/archive-only contract prescribes. No source was edited, nothing was committed, and the worker loaded no model.

## 1. Base and boundaries

- `git rev-parse HEAD` = `dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d` = `.task-base`.
- No commits, no tracked-file edits. `git status` shows only the dispatch-owned untracked files plus RESULT.md and `runs/**`.
- No `omlx-server` started. No installs, no sudo, no pushes. No protected file touched (`hmz_protect` baselines and `judge.json` were only read, by the gate through its sha256 pins).
- **Timing.**
  - Dispatch: 2026-11-26T15:20:53Z.
  - First request queued: **15:21:56Z**, about 1 min after dispatch (bar: ≤ 10 min).
  - Receipt finished: 15:41:50Z (judge wall 1193.1 s).
  - Dispatch-pinned deadline: 17:10:52Z. It was not extended.
- **Lock note (decision).** The registered benchmark is a queue client: it drops a request file and polls a receipt. The judge service takes `/tmp/enginetailor-metal.lock` itself (`orchestrate/inkling2_native_judge.py:189`).
  - Wrapping the client in `lock_run.py` on the same lock would have made the judge block behind the waiting client, a deadlock that lasts until the client times out.
  - So the client ran in the foreground **without** `lock_run`, and all timed work ran under the judge's own lock.
  - The read-only `gate_native_judge` runs did use `lock_run.py --lock /tmp/enginetailor-metal.lock`.
  - One more detail: the client was given `--timeout 570` so that it stayed within one 10-min tool call. It exited with `wait_timeout` while the trial ran, and I then polled the receipt file in the foreground until it was terminal. The request id was never resubmitted.

## 2. Host pre/post check

The full output is in `runs/native-final-qualification-s4/host-precheck.txt` and `host-postcheck.txt`.

| | pre (15:21:16Z, before request 1) | post (15:42:10Z) |
|---|---|---|
| Pages free | 4,814,243 × 16 KiB = **78.87 GB** (≥ 40 GB required) | 4,577,653 × 16 KiB = 74.98 GB |
| vm.swapusage | total 5120 M, used 3502.38 M | total 6144 M, used 5175.81 M |
| memory_pressure | free 92 % | free 93 % |
| top-10 RSS / model processes | `ps` denied in the worker sandbox (`operation not permitted`) | same |
| fallback (TASK §1.2) | capture service `status.json` `current: null`; native judge service `running` (pid 93285, until 2026-11-27T01:02Z), no pending or reserved requests | capture `current: null`, judge `running` |

- Verdict: PRECHECK PASS, with no wait needed.
- Swap grew 1.67 GB across the trial. The judge's own per-arm record (§4) attributes the growth to the judge's teacher-forced gate/control arms: swap +0.95 / +0.54 GB, aborted as recorded-only. The e2e and semantic arms show 0.0 GB swap growth.

## 3. Request receipts

Request 1 is the only request (`runs/native-final-qualification-s4/receipt-1.json`, client log `request-1-client.log`).

```
id native-final-qualification-s4-1  candidate dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d  tier full
queued 15:21:56Z -> reserved 15:21:57Z (pid 93285) -> done 15:41:50Z
trial 71  verdict ADMITTED  trial_status measured
reason "suite -56.62%; semantic PASS (gate=ABORTED control=ABORTED, recorded)"
suite_request_latency_s 305.3035975420207  baseline_suite_s 703.78  suite_change -0.5661945529256007
semantic PASS  garbled 0  max_rss_gb 43.49
evidence /Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-final-qualification-s4-1
```

Second request (`-2`): **not made**, because request 1 was measured (receipt `done`, ledger `status: measured`).

## 4. Judge row (trial 71), per cell and per arm

Full rows for this task and for reference trials 69, 70 and 66 are in `runs/native-final-qualification-s4/judge-rows.json`.

Row identity:
- schema `enginetailor.inkling2-native-trial.v1`, engine `enginetailor-native`, tier `full`, utc 2026-11-26T15:21:57Z, wall 1193.1 s;
- baseline_sha256 `582ee996…85a0`, evaluators_sha256 `3af20d87…5673` (equal to the runtime worktree's recomputed digest), overlay_sha256 `67682cff…a436`;
- omlx_servers_before 0.

**Per cell.** The judge's medians of 3 samples, with change vs the oMLX MTP-off baseline:

| cell | TTFT s | ΔTTFT vs oMLX | TPOT ms | ΔTPOT | prefill tok/s Δ | request s | Δrequest | garbled |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2501 | −34.18 % | 8.828 | −54.87 % | +51.9 % | 9.282 | −54.48 % | 0 |
| e1k/o8192 | 0.2684 | −29.38 % | 8.567 | −56.49 % | +41.6 % | 70.442 | −56.41 % | 0 |
| e10k/o1024 | 1.9372 | −38.11 % | 9.116 | −54.55 % | +61.6 % | 11.285 | −52.30 % | 0 |
| e10k/o8192 | 1.9526 | −37.82 % | 7.957 | −60.44 % | +60.8 % | 67.124 | −60.02 % | 0 |
| e100k/o1024 | 24.5549 | −48.62 % | 11.395 | −55.08 % | +94.6 % | 36.212 | −50.87 % | 0 |
| e100k/o8192 | 24.5853 | −48.53 % | 10.545 | −58.62 % | +94.3 % | 110.958 | −56.75 % | 0 |

- TPOT samples (ms): e1k/o1024 [8.858, 8.816, 8.828]; e1k/o8192 [8.519, 8.567, 8.598]; e10k/o1024 [9.116, 9.109, 9.144]; e10k/o8192 [7.957, 7.955, 7.992]; e100k/o1024 [11.340, 11.395, 11.427]; e100k/o8192 [10.532, 10.545, 10.588].
- Cells with TTFT > +2 % vs the oMLX baseline: **none**, so `regressions: none`.

**Per arm.** The judge's memory watch and settle record. Memory baseline before the trial: free 73.38 GB, swap 3.41 GB, compressor 1.10 GB, wired 4.73 GB.

| arm | result | max footprint GB | max swap growth GB | min free GB | settle before arm (settled / waited s / free GB / swap GB / compressor GB / wired GB) |
|---|---|---|---|---|---|
| e2e (6 cells × 3) | measured (decides the verdict) | 43.49 | 0.0 | 0.24 | — |
| gate_generate | ran | 29.79 | 0.0 | 9.45 | true / 4.0 / 41.82 / 3.38 / 1.00 / 4.54 |
| gate (teacher-forced, recorded only) | **ABORTED**: `MemoryError: machine free memory 0.11 GB while swapping (+0.95 GB)` | 0.08 | 0.95 | 0.09 | true / 4.0 / 37.72 / 3.38 / 1.00 / 4.52 |
| control (judge's, recorded only) | **ABORTED**: `MemoryError: machine free memory 0.67 GB while swapping (+0.54 GB)` | 0.08 | 0.54 | 0.10 | true / 8.1 / 71.22 / 4.64 / 0.10 / 4.53 |
| semantic (admission) | **PASS**: faithful 7/7, no-needle leaks 0, local-only hits 0/6 | 74.99 | 0.0 | 0.24 | true / 6.1 / 68.09 / 5.15 / 0.05 / 4.49 |

How to read the arms:
- The judge's internal teacher-forced `gate`/`control` arms aborted on memory, exactly as in trials 66, 69 and 70. They are **recorded only**: the judge's admission rests on semantic PASS, 0 garbled, TTFT ≤ +2 % and suite gain > 3 %.
- These arms are distinct from the restating `gate_native_judge` GATE/CONTROL in §6, which both PASS.
- Every arm settled before it ran (settled true, 4–8 s).
- One fact without an inferred cause: the e2e arm's min free memory was 0.24 GB in trial 71 vs 9.54 GB in trial 70, with 0.0 GB swap growth in both, and the arm did not abort.

## 5. Drift table

`runs/native-final-qualification-s4/drift.txt`, generated by `runs/native-final-qualification-s4/drift.py`.

How the numbers are built:
- TTFT is the median of `ttft_s_samples` from each trial's `e2e.json`; TPOT is the median of `tpot_ms_samples`.
- Drift = (trial 71 − ref) / ref.
- Trials 69 (`07231829`) and 70 (`dd4cfdf3`) are the same tree as the tip. Trial 66 (`50ddec91`) is the previous tip.

```
deciding trial 71 (native-final-qualification-s4-1, dd4cfdf3) ADMITTED suite 305.30 s (-56.62% vs oMLX MTP-off 703.78 s)
ref trial 69 (native-prefill-glue-r2-d-full-1, 07231829) ADMITTED suite 304.46 s; deciding vs ref suite +0.28%
ref trial 70 (native-s4-attainable-roofline-a-full-1, dd4cfdf3) ADMITTED suite 304.05 s; deciding vs ref suite +0.41%
ref trial 66 (native-verify-small-kernel-latency-b-full-1, 50ddec91) ADMITTED suite 305.91 s; deciding vs ref suite -0.20%

cell           TTFT_s  vsOMLX    d69%    d70%    d66% |  TPOT_ms    d69%    d70%    d66% |    req_s    d69%    d70%    d66%
e1k/o1024      0.2501 -34.18%   +0.37   +0.72   -2.21 |    8.828   +0.38   +0.40   +0.27 |    9.282   +0.38   +0.42   +0.27
e1k/o8192      0.2684 -29.38%   -0.26   +0.42   -2.76 |    8.567   +0.52   +0.70   +0.52 |   70.442   +0.51   +0.70   +0.51
e10k/o1024     1.9372 -38.11%   +0.14   +0.34   -2.78 |    9.116   +0.31   +0.46   +0.17 |   11.285   +0.47   +0.63   -0.17
e10k/o8192     1.9526 -37.82%   +0.04   +0.14   -2.96 |    7.957   +0.08   +0.25   +0.00 |   67.124   +0.08   +0.25   -0.09
e100k/o1024   24.5549 -48.62%   +0.05   +0.13   -2.32 |   11.395   +0.17   +0.44   +0.25 |   36.212   +0.07   +0.23   -1.51
e100k/o8192   24.5853 -48.53%   +0.13   +0.03   -2.28 |   10.545   +0.33   +0.47   +0.25 |  110.958   +0.29   +0.37   -0.32
cells with TTFT > +2% vs oMLX baseline: none
```

Reading the table:
- **Measured.** On the same tree, trial 71 is +0.28 % (vs 69) and +0.41 % (vs 70) on the suite. Per-cell TTFT drift is −0.26..+0.72 % and TPOT drift is +0.08..+0.70 %.
- Every same-tree drift is inside the calibrated noise: TTFT ~1 % A/A, and a 1.0 % suite move between two reference runs (docs/CALIBRATION.md 2026-11-23).
- Against the previous tip (trial 66), TTFT is −2.2..−3.0 % in every cell (the Stage-4 prefill-glue integration), TPOT is ±0.5 %, and the suite is −0.20 %.
- **Inference (not measured here):** trial 71 is uniformly 0.1–0.7 % slower than trial 70 on the same commit. That pattern fits host-state variation, but this task has no paired evidence that attributes it.

## 6. Gate and control

Output of the trusted control-checkout entry, run under `lock_run.py`. Saved verbatim in `runs/native-final-qualification-s4/gate.txt`. The first `lock_run` attempt in that file was a zsh word-splitting error (exit 127, nothing ran); it was re-run correctly, and the file holds the clean re-run.

```
$ PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
native judge gate: commit dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d; ledger rows 71; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 70 ADMITTED dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d at full tier: suite 304.05 s (-56.80% vs oMLX MTP-off), semantic PASS, 0 garbled (2 admitted full trial(s), none contrary)
exit=0

$ ... gate_native_judge.py --runtime-worktree . --negative-control
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```

- How the gate reads multiple trials: it requires **every** measured full-tier trial of the commit to be ADMITTED (no optional stopping), and that now covers trials 70 and 71. Its headline line names the fastest admitted trial (70, 304.05 s).
- This task's deciding, newly measured trial is **71 at 305.30 s**, and that is the `metric_after` reported here.
- The front matter's `gate: PASS` follows the TASK §2 rule: the deciding trial is ADMITTED, and both GATE PASS and CONTROL PASS hold.

## 7. Smoke and environment (reported, not caused by this task)

Evidence: `runs/native-final-qualification-s4/smoke.txt`, `smoke-diagnosis.txt`.

`python -m enginetailor.smoke` on the unchanged dispatch tip **exits 2, not PASS**, for two reasons that predate this task:
1. **Structural, on the tip.** `smoke._import_all` imports `enginetailor.headroom.__main__`. That module runs `sys.exit(main())` at import, with no `__name__` guard.
   - `main()` parses smoke's empty argv and fails with "report needs --trace, --xml or --gpu-xml".
   - The resulting `SystemExit(2)` is not caught by `except Exception`, so the walk aborts before the op-harness and recipe steps.
   - Reproduced alone: `python -c "import enginetailor.headroom.__main__"` exits 2.
2. **Environment-only.** 31 modules fail on `No module named 'torch'` in the shared venv. This is already recorded as environment-only in `campaigns/inkling2-native-m5ultra/PLAN.md:1173`.
   - The same venv also lacks `mlx` and `pytest`.
   - The judge runs the engine in its own pinned environment, and this task loads no model.
   - Because `pytest` is absent, the CPU lane tests (`tests/test_inkling2_gate_native_judge.py`, `tests/test_inkling2_judge_service.py`) **could not be run**. This is a missing capability, not a result.

The task is read-only (`source_change_paths: []`), so neither defect was touched. Suggested bounded fix for a later source task: guard `enginetailor/headroom/__main__.py` with `if __name__ == "__main__":`, or make smoke skip `*.__main__` modules. The torch/pytest gap is a manager Phase-0 venv decision.

## 8. Skills, recipes and wiki consulted

- Skills read:
  - `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md`: owner/locks, A/A and coverage on the exact candidate. This is what prompted the lock-deadlock check in §1.
  - `skills/enginetailor-acceptance/SKILL.md`: the no-optional-stopping reading of a second measured trial.
  - `skills/enginetailor-profiling` and `skills/metal-profile-report`: not applied. This task measures nothing beyond the registered judge, and no lever was chosen.
- Recipes: none (TASK `recipe_ids: none`), so `recipe_outcomes: none`.
- Metal KernelWiki (`mwiki query 'run-to-run e2e latency drift same commit repeated trials A/A noise MLX' --limit 5`, CPU-only): top hits `mlx-serving`, `mlx-regression-probes`, `mlx-kv-cache`, `mlx-float32-precision`, `mlx-quantized-attention`.
  - None addresses same-commit A/A drift directly. `mlx-kv-cache` and `mlx-serving` are background for the cold-cache, batch-1 setting.
  - They were used as context only, not as acceptance.

## 9. Hypothesis, judgement, reopen

- **Claim tested (falsifiable).** "The exact Stage-4 tip dd4cfdf3 is ADMITTED by an independent full-tier native judge trial and restated GATE PASS + CONTROL PASS." Result: **held** (trial 71).
- **Verdict.** STOP (read-only measurement; nothing to merge; `archive_only`).
- **What would reopen it.** Any of the following would void or re-question this qualification:
  - a later measured full-tier trial of `dd4cfdf3` that is not ADMITTED;
  - a change to `judge.json`, the pinned baselines or the evaluator digest;
  - a new integration tip.
- **Frontier-closure proposal (for root review, not self-authorized).**
  - The exact tip now has two independent ADMITTED full trials (70: 304.05 s, 71: 305.30 s; spread 0.41 %) plus GATE PASS and CONTROL PASS. That supports `promote-target --dry-run` on `dd4cfdf3` as the Stage-4 closure step in the owner authorization.
  - The smoke defect in §7(1) should be resolved, or explicitly waived by the manager, before any promotion that requires smoke PASS.
- **Variants.** None created: no source change, so no VERDICT docstrings.

TASK-DONE native-final-qualification-s4

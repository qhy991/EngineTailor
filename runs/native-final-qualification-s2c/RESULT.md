---
slug: native-final-qualification-s2c
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 432.29
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-final-qualification-s2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: STOP with gate FAIL; the one full judge trial on exact tip e02a1307 (trial 39) measured suite 432.29 s (-38.58% vs oMLX MTP-off, +0.10% vs trial 36 on the same tree) but ended NO_RESULT (memory_abort in the semantic stage, machine swap +2.13 GB), so there is no ADMITTED row for the exact tip and gate_native_judge prints GATE FAIL (CONTROL PASS).
direction_evidence: RESULT.md,runs/native-final-qualification-s2c/judge-rows.json,runs/native-final-qualification-s2c/gate.txt,runs/native-final-qualification-s2c/drift.txt,runs/native-final-qualification-s2c/host-precheck.txt
direction_reopen_trigger: a single new full-tier native judge trial on e02a1307 that reaches status measured and verdict ADMITTED (semantic PASS). This needs the root/manager to change the judge's memory sequencing first. The gate/control lanes leave the machine at ~0.1 GB free and +4.5 GB swap before the semantic stage starts.
summary: Exact-tip e02a1307 full native-judge trial 39 measured 432.29 s (-38.58% vs oMLX, +0.10% vs trial 36 same tree, every cell TTFT <= +0.37% vs trial 36) but the judge recorded NO_RESULT (semantic-stage memory_abort, swap +2.13 GB); GATE FAIL, CONTROL PASS.
---

# native-final-qualification-s2c: read-only exact-tip final qualification of the Stage-2 tip e02a1307

**Verdict: STOP. Gate: FAIL.**

- This was a read-only measurement task: no source edit, no commit, no model loaded by the worker, and exactly one judge request.
- The judge measured the e2e suite cleanly, and the numbers reproduce trial 36 on the same tree.
- The trial still ended `NO_RESULT` because of a host-memory abort in the semantic stage. With no ADMITTED row for the exact tip, `gate_native_judge` reports GATE FAIL.
- TASK.md forbids a second request, so this task cannot qualify the tip.

## 1. Base

- `git rev-parse HEAD` = `e02a1307ba8f5c3a05f3eb4457152f2e6608d42a` (== `.task-base`). The worktree has no tracked change and there is no worker commit.
- Judge request id `native-final-qualification-s2c-1`, tier `full`, candidate `e02a1307ba8f5c3a05f3eb4457152f2e6608d42a`.
- Submitted 2026-11-25T05:15:33Z, which is 65 s after dispatch (05:14:28Z), inside the 10-min submit window.
- Judge receipt finished_utc 2026-11-25T05:38:08Z. Judge `wall_s` 1354.0.

## 2. Host pre/post check

Precheck (2026-11-25T05:14:49Z, no Metal lock; `runs/native-final-qualification-s2c/host-precheck.txt`):
- free+inactive+speculative = **89.57 GB** (rule ≥ 85 GB: **met**).
- `memory_pressure`: 93% free. Swap 3175.25 MB used of 4096 MB.
- Last model-process exit was trial 38, receipt finished 05:05:11Z. That is 10 min before submission, so the 5-min rule was **met**.
- Native judge queue `status: running` (pid 29546, until 2026-11-25T09:34:14Z). No request was in its inbox without a receipt, so no other judge trial was in flight.
- **Deviation:** `ps` and `top` are "operation not permitted" in this worker sandbox, even unsandboxed. The top-10-by-RSS list could not be collected. The judge's own precheck recorded `free_gb_before 81.98` and `omlx_servers_before 0`.

Postcheck (2026-11-25T05:44:22Z; `host-postcheck.txt`):
- free 90.89 GB; free+inactive+speculative 94.07 GB; compressor 0.39 GB.
- Swap 3446.31 MB used of 5120 MB. The swap file grew from 4096 to 5120 MB during the trial.

## 3. Judge row (trial 39), per cell, native arm vs stored oMLX MTP-off baseline

The ledger row is in `runs/native-final-qualification-s2c/judge-rows.json`, together with the rows of trials 36 and 38.

| field | value |
|---|---|
| trial / round | 39 / native-final-qualification-s2c-1 |
| status / verdict | **memory_abort / NO_RESULT** |
| reason | `machine swap grew 2.13 GB during the trial` (raised in the **semantic** stage) |
| suite_request_latency_s | **432.29 s** (baseline 703.78 s, **-38.58%**, under the 682.67 s bar) |
| semantic | `null` (stage aborted; no verdict) |
| garbled | 0 |
| gate / control (judge lanes) | ABORTED / ABORTED (recorded only, as in trials 36–38) |
| max_rss_gb | 42.6 (ceiling 84) |
| evaluators_sha256 | 3af20d87…5673 (same as trials 36/38) |

| cell | TTFT s (native) | TTFT vs oMLX | TPOT ms (native) | TPOT vs oMLX | request latency s | latency vs oMLX | prefill tok/s | garbled |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2625 | -30.93% | 13.613 | -30.41% | 14.188 | -30.42% | 3901 | 0 |
| e1k/o8192 | 0.2791 | -26.55% | 13.173 | -33.10% | 108.175 | -33.06% | 3669 | 0 |
| e10k/o1024 | 1.9992 | -36.13% | 14.187 | -29.27% | 16.508 | -30.23% | 5122 | 0 |
| e10k/o8192 | 2.0135 | -35.88% | 12.017 | -40.25% | 100.449 | -40.17% | 5086 | 0 |
| e100k/o1024 | 25.1305 | -47.41% | 16.552 | -34.75% | 42.063 | -42.93% | 4075 | 0 |
| e100k/o8192 | 25.1653 | -47.32% | 15.351 | -39.75% | 150.907 | -41.17% | 4069 | 0 |

No cell has TTFT > +2% vs the oMLX baseline, so `regressions: none`.

Memory telemetry per stage. These are judge-recorded fields: footprint = watched PID `phys_footprint`, free = vm_stat `Pages free`, swap growth is measured from the start of each stage.

| stage | trial 36 (ADMITTED) | trial 37 (NO_RESULT) | trial 38 (ADMITTED) | **trial 39 (NO_RESULT)** |
|---|---|---|---|---|
| free_gb_before | 57.09 | 63.25 | 81.78 | **81.98** |
| e2e footprint / min free / swap+ | 42.58 / 13.86 / 0.0 | 42.57 / 18.22 / 0.0 | 42.60 / 19.65 / 0.0 | **42.60 / 20.58 / 0.0** |
| gate_generate | 28.66 / 28.02 / 0.0 | 28.81 / 30.65 / 0.0 | 28.82 / 34.25 / 0.0 | **28.81 / 34.91 / 0.0** |
| gate lane | 0.08 / 0.08 / 4.05 ABORT | 0.08 / 0.10 / 3.48 ABORT | 0.08 / 0.09 / 4.41 ABORT | **0.08 / 0.08 / 4.49 ABORT** |
| control lane | 0.08 / 0.10 / 3.92 ABORT | 0.08 / 0.10 / 3.39 ABORT | 0.08 / 0.09 / 2.21 ABORT | **0.08 / 0.08 / 0.92 ABORT (free 2.78 GB)** |
| semantic | 74.94 / 1.54 / 0.0 PASS | 13.46 / 0.08 / 2.65 ABORT | 75.04 / 1.59 / 0.0 PASS | **13.67 / 0.10 / 2.13 ABORT** |

Measured facts:
- The engine stages ran clean in all four trials: e2e at ≥ 13.9 GB free with no swap growth, and gate_generate likewise.
- The gate/control lanes (`lane_python`, `native_gate judge`) abort in **every** trial.
  - Their own watched PID footprint is 0.08 GB, yet machine free drops to ~0.08 GB and swap grows 1–4.5 GB.
  - So the memory is held outside the watched PID.
- The semantic stage starts right after. It passed in 36/38 at ~75 GB footprint. It aborted in 37/39 at ~13.5 GB footprint, with free already at ~0.1 GB.

Inference (not measured here): the semantic abort is a host/judge-sequencing memory condition left over from the gate/control lanes, not a property of the candidate.
- The candidate's own stages never swapped.
- Trials 37 and 39 aborted with free_gb_before 63.25 and 81.98 GB. The TASK.md precheck (≥ 85 GB free+inactive+speculative) therefore does not predict the outcome: it was met here and the trial still aborted.

## 4. Drift table (`runs/native-final-qualification-s2c/drift.txt`)

TTFT is the median of `ttft_s_samples` from each trial's `e2e.json`. TPOT and latency are the judge-ledger medians of 3.

```
cell           TTFT_s   dT36%   dT38% TTFTvsBase% |  TPOT_ms   dP36%   dP38% |    lat_s   dL36%   dL38%
e1k/o1024      0.2625   +0.37   +0.68      -30.93 |   13.613   +0.08   -0.43 |   14.188   +0.21   -0.33
e1k/o8192      0.2791   +0.09   +0.16      -26.55 |   13.173   -0.07   -0.85 |  108.175   -0.07   -0.85
e10k/o1024     1.9992   +0.21   -0.18      -36.13 |   14.187   -0.03   -1.43 |   16.508   -0.03   -1.30
e10k/o8192     2.0135   -0.12   -0.05      -35.88 |   12.017   +0.20   -1.68 |  100.449   +0.19   -1.65
e100k/o1024   25.1305   -0.17   -0.31      -47.41 |   16.552   +0.13  -15.50 |   42.063   -0.05   -7.04
e100k/o8192   25.1653   -0.08   +0.01      -47.32 |   15.351   +0.22  -15.64 |  150.907   +0.19  -13.38

suite 432.29 s: vs trial 36 +0.10%, vs trial 38 -6.36%, vs oMLX MTP-off baseline 703.78 s -38.58%
cells with TTFT > +2% vs oMLX baseline: none
```

Against trial 36 (same tree, 9207350d), every cell's TTFT, TPOT and latency is within ±0.4% and the suite is within +0.10%. All of this is inside the documented A/A noise (TTFT ~1%, suite 1.0%).

Against trial 38 (previous tip af5b9d2a, same host), the TTFT columns are unchanged (prefill path identical). Decode is faster at 100k (TPOT -15.5%/-15.6%), which matches the verify-attention-exact change integrated at e02a1307.

## 5. Gate and control (`runs/native-final-qualification-s2c/gate.txt`, run under `/tmp/enginetailor-metal.lock`)

```
native judge gate: commit e02a1307ba8f5c3a05f3eb4457152f2e6608d42a; ledger rows 39; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
  - no measured full-tier native judge trial for e02a1307ba8f5c3a05f3eb4457152f2e6608d42a (rows: trial 39 memory_abort)
GATE FAIL: no admissible native judge verdict for e02a1307ba8f5c3a05f3eb4457152f2e6608d42a; submit it with orchestrate/inkling2_judge_service.py --engine native request --tier full
exit=1

native judge gate: commit e02a1307ba8f5c3a05f3eb4457152f2e6608d42a; ledger rows 39; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```

The task gate needs trial ADMITTED **and** GATE PASS **and** CONTROL PASS. Here it is NO_RESULT + GATE FAIL + CONTROL PASS, so **gate: FAIL**.

## 6. Judgment and handoff

- **STOP (read-only).** The bounded acceptance rule was not met. The cause is an inconclusive measurement: the judge withheld a verdict after a memory abort.
- This is not a falsified candidate.
  - The e2e numbers that *were* measured are within noise of trial 36 on the same tree.
  - They are far below the 682.67 s bar, with 0 garbled and no TTFT regression.
  - The semantic verdict is missing, so the trial cannot count as admission. Per §1 the judge row is authoritative.
- **Do not count this as qualification of e02a1307.** The only ADMITTED evidence for this tree is still trial 36 on 9207350d (431.88 s). `gate_native_judge` binds to the exact commit, so it does not cover e02a1307.
- **Reopen trigger** (for root review; this task makes no new request): one new full-tier native trial on e02a1307 that ends `measured` + ADMITTED.
  - 2 of the last 3 full trials (37, 39) aborted the same way while passing the TASK precheck, so another identical retry has roughly a coin-flip chance.
  - Proposal for the judge owner (I did not modify the judge, and it is protected): before the semantic stage, wait until vm_stat free is back to a threshold and swap has stopped growing. Alternatively, investigate why the `lane_python` gate/control lanes push the machine to 0.08 GB free while their own PID uses 0.08 GB; a child process or file mapping outside the watched PID is likely. This is a hypothesis and was not measured here.

## 7. Skills, recipes, wiki

- No speedup lever was in scope (change_class measurement, archive_only, no model load), so I did not run profiling or query the KernelWiki. No wiki page ids were used.
- Recipe ids: none (TASK `recipe_ids: none`).
- Memory consulted: `EXPERIENCE.md` line 1043 (`native-final-qualification`, the earlier exact-tip STOP/gate=PASS pattern), plus the judge ledger rows 36–39.
- Evidence files (untracked, orchestrator-owned):
  - `host-precheck.txt`, `host-postcheck.txt`
  - `judge-request.log` (receipt), `judge-submit-utc.txt`
  - `judge-rows.json`, `drift.txt` (generated by `make_drift.py`)
  - `gate.txt`

## 8. Boundaries honored

- No source edit and no commit. HEAD == `.task-base`.
- No model load by the worker and no `omlx-server`. Exactly one judge request.
- No install, no push, no sudo. No protected file touched. CUDA_VISIBLE_DEVICES lease `0` untouched.

TASK-DONE native-final-qualification-s2c

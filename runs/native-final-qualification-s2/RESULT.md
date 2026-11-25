---
slug: native-final-qualification-s2
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 459.83
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
recipe_outcomes: none
direction_id: native-final-qualification-s2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: STOP (read-only) because exact-tip judge trial 37 of af5b9d2a came back NO_RESULT (memory_abort, host swap grew 2.65 GB in the semantic phase) after a clean e2e phase measuring suite 459.83 s, so the tip is not qualified, and TTFT moved > 1% vs trial 34 in 4 of 6 cells, not >= 5.
direction_evidence: RESULT.md,runs/native-final-qualification-s2/judge-rows.json,runs/native-final-qualification-s2/gate.txt
summary: Exact-tip full judge trial 37 of af5b9d2a is NO_RESULT (memory_abort in the semantic/gate/control phases under host memory pressure); clean e2e suite 459.83 s (-34.66% vs oMLX MTP-off, +1.49% vs trial 34); GATE FAIL, CONTROL PASS.
---

# native-final-qualification-s2: exact-tip final qualification of af5b9d2a

Read-only measurement task. No source edit, no commit and no model load by the worker. Exactly **one** judge
request was made: `native-final-qualification-s2-1`. HEAD = `.task-base` = `af5b9d2a926e5c7f7e1589bce57fbc068b658f84`
(checked before and after).

## Outcome

| item | value |
|---|---|
| ledger trial | **37**, round `native-final-qualification-s2-1`, tier full, arm native |
| candidate | `af5b9d2a926e5c7f7e1589bce57fbc068b658f84` (overlay `c933234c…`, evaluators `3af20d87…`) |
| judge status / verdict | `memory_abort` / **NO_RESULT** — "machine swap grew 2.65 GB during the trial" |
| suite_request_latency_s (e2e phase) | **459.83 s**: −34.66% vs the oMLX MTP-off baseline 703.78 s, +1.49% vs trial 34 (453.10 s) |
| semantic / gate / control inside the judge | `null` / ABORTED / ABORTED, all aborted by the judge's memory guard |
| garbled | 0 (e2e) |
| judge wall | 1436.4 s (reserved 04:08:23Z, finished 04:32:19Z) |
| `gate_native_judge` | **GATE FAIL**: "no measured full-tier native judge trial … (rows: trial 37 memory_abort)" |
| `gate_native_judge --negative-control` | **CONTROL PASS**: 5/5 perturbed copies convicted |

TASK §2 sets `gate` to PASS only if the trial is ADMITTED **and** GATE PASS **and** CONTROL PASS. The trial is
NO_RESULT, not ADMITTED, so **gate: FAIL**. Verdict **STOP** as TASK prescribes for this read-only task. No second
request was made (TASK §3).

### What happened (measured vs inferred)

Measured, from the per-phase guards in the trial-37 ledger row:

| phase | max footprint GB | min free GB | swap growth GB | result |
|---|---|---|---|---|
| e2e (timed suite) | 42.57 | 18.22 | **0.00** | completed, 18/18 records |
| gate-generate | 28.81 | 30.65 | 0.00 | completed (p1024/p4096/p16384 TTFT 0.349/0.795/3.219 s) |
| semantic | 13.46 | **0.08** | **2.65** | aborted (MemoryError) → verdict reason |
| gate | 0.08 | 0.10 | 3.48 | aborted |
| control | 0.08 | 0.10 | 3.39 | aborted |

- Free memory went to ≈0.1 GB while the judge's own process held only 0.08–13.46 GB. The pressure was therefore not
  this candidate's footprint.
- Host free+inactive+speculative was 89.80 GB at the worker precheck (04:07Z). The judge read `free_gb_before` = 63.25 GB
  at trial start (04:08:23Z). It was 93.39 GB at the postcheck (04:32:46Z).
- Swap used: 3037.94 MB before, 3209.38 MB after.

Inferred, not measured: another process on the host took most of the unified memory for a window during the semantic,
gate and control phases, then released it. The worker sandbox denies `ps` and `top` ("operation not permitted"), so the
process could not be identified. This is a measurement-environment failure, not evidence against the tip. The e2e phase
itself ran with zero swap growth and 18 GB minimum free, so its timings are clean. The judge still did not admit them,
and they are recorded below as numbers only.

## Host pre/post check

- **Pre (04:07Z, no lock):** `runs/native-final-qualification-s2/host-precheck.txt`.
  - free+inactive+speculative 89.80 GB (≥ 60 GB, OK); swap used 3037.94 MB / 4096 MB.
  - `memory_pressure`: 93% free.
  - Process top-10 by RSS: **unavailable**, `ps` is denied by the worker sandbox.
  - Native judge queue was idle (no pending request); `omlx_servers_before` = 0 per the judge row.
- **Post (04:32:46Z):** `runs/native-final-qualification-s2/host-postcheck.txt`.
  - free+inactive+speculative 93.39 GB; swap used 3209.38 MB; `memory_pressure` 92% free.
  - No pending requests in the native queue.

## Judge row per cell (trial 37, arm native; changes vs the stored oMLX MTP-off baseline)

| cell | TTFT s | prefill tok/s | TPOT ms | request s | garbled | TTFT vs oMLX | TPOT vs oMLX | request vs oMLX |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2599 | 3940 | 13.602 | 14.175 | 0 | −31.61% | −30.46% | −30.48% |
| e1k/o8192 | 0.2780 | 3684 | 13.235 | 108.690 | 0 | −26.84% | −32.78% | −32.75% |
| e10k/o1024 | 1.9941 | 5135 | 14.317 | 16.641 | 0 | −36.29% | −28.62% | −29.67% |
| e10k/o8192 | 2.0156 | 5080 | 12.153 | 101.557 | 0 | −35.81% | −39.58% | −39.51% |
| e100k/o1024 | 25.1561 | 4071 | 19.482 | 45.086 | 0 | −47.36% | −23.20% | −38.83% |
| e100k/o8192 | 25.1724 | 4068 | 18.131 | 173.684 | 0 | −47.30% | −28.84% | −32.30% |

- No cell's TTFT is above the oMLX baseline, so `regressions: none`.
- The suite gain (−34.66%) clears the > 3% bar numerically.
- Admission failed only on the memory guard, before semantic was judged.
- Full rows for trials 37, 34 and 36: `runs/native-final-qualification-s2/judge-rows.json`. Receipt:
  `runs/native-final-qualification-s2/receipt.json`.

## Drift table (`runs/native-final-qualification-s2/drift.txt`)

TTFT = median of `ttft_s_samples` (3 repeats, from each trial's `e2e.json`); TPOT = median of `tpot_ms_samples`.
R = trial 37 (this task), trial 34 = `9adf985b` (tree == `af5b9d2a`), trial 36 = `9207350d`.

| cell | TTFT 37 | TTFT 34 | TTFT 36 | 37 vs 34 | 36 vs 37 | TPOT 37 | TPOT 34 | TPOT 36 | 37 vs 34 | 36 vs 37 |
|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2599 | 0.2581 | 0.2615 | +0.69% | +0.62% | 13.602 | 13.417 | 13.601 | +1.38% | −0.01% |
| e1k/o8192 | 0.2780 | 0.2754 | 0.2789 | +0.96% | +0.31% | 13.235 | 13.041 | 13.181 | +1.49% | −0.41% |
| e10k/o1024 | 1.9941 | 1.9621 | 1.9949 | +1.63% | +0.04% | 14.317 | 14.118 | 14.191 | +1.41% | −0.88% |
| e10k/o8192 | 2.0156 | 1.9841 | 2.0160 | +1.58% | +0.02% | 12.153 | 11.994 | 11.994 | +1.32% | −1.30% |
| e100k/o1024 | 25.1561 | 24.6152 | 25.1735 | +2.20% | +0.07% | 19.482 | 19.214 | 16.530 | +1.40% | −15.15% |
| e100k/o8192 | 25.1724 | 24.6356 | 25.1864 | +2.18% | +0.06% | 18.131 | 17.884 | 15.317 | +1.38% | −15.52% |

- Suite: 37 = 459.83 s, 34 = 453.10 s, 36 = 431.88 s. 37 vs 34: +1.49%; 36 vs 37: −6.08%.
- TTFT(37) > 1% above TTFT(34) in **4 of 6** cells. The two e1k cells are +0.69% and +0.96%.
- Numbers only, recorded as the PREREG asks. The rule in
  `campaigns/inkling2-native-m5ultra/evidence/PREREG-verify-attention-drift-20261125T0410Z.md` requires R to be ADMITTED.
  Here R is NO_RESULT. Applying the rule is the manager's call, and this worker does not apply it.

## Gate and control output (`runs/native-final-qualification-s2/gate.txt`)

Both commands ran under `lock_run --lock /tmp/enginetailor-metal.lock` at HEAD `af5b9d2a`:

```
$ PYTHONSAFEPATH=1 .venv/bin/python enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
native judge gate: commit af5b9d2a926e5c7f7e1589bce57fbc068b658f84; ledger rows 37; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
  - no measured full-tier native judge trial for af5b9d2a926e5c7f7e1589bce57fbc068b658f84 (rows: trial 37 memory_abort)
GATE FAIL: no admissible native judge verdict for af5b9d2a926e5c7f7e1589bce57fbc068b658f84; submit it with orchestrate/inkling2_judge_service.py --engine native request --tier full
rc=1
$ PYTHONSAFEPATH=1 .venv/bin/python enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
rc=0
```

## Procedure notes and deviations

- **Request command.** I used the registered TASK §3 command plus the client-only flag `--timeout 570`, which bounds
  the waiting client so it fits the 10-minute tool-call limit. The request payload (id, candidate, tier) is unchanged.
  I then polled the same receipt in the foreground until it reached `done`. There was no resubmission.
  - Submitted at 04:08:21Z, about 1 min after dispatch (≤ 10 min).
- **Accelerator lock.** The judge service runs each request under its own `/tmp/enginetailor-metal.lock`
  (`orchestrate/inkling2_judge.py:560`). Wrapping the request client in `lock_run` on that same file would have kept the
  service from acquiring it and deadlocked the trial. So the client ran unwrapped, and the timed work ran under the
  judge's lock. Gate, control and smoke ran under `lock_run`.
- **Smoke.** `python -m enginetailor.models.inkling2.smoke` → `SMOKE PASS: inkling2 lane arms=3 prompts=3 …`
  (`lane-smoke.txt`).
  - The repo-wide `python -m enginetailor.smoke` exits rc=1 in the shared venv (Python 3.9.6, no torch/mlx/tomllib).
  - Its 108 FAIL lines are byte-identical to the set `native-prefill-glue-b` recorded at its base and final HEAD
    (`smoke.txt`).
  - This is an environment limitation; nothing was edited.
  - Smoke was run after the trial, not before, so a CPU import sweep could not perturb the timed suite.
- **Process listing.** `ps` and `top` are denied in the worker sandbox, so the TASK's "top 10 processes by RSS" and
  "no other model process" checks were replaced by memory counters and the judge's own `omlx_servers_before = 0`.

## Knowledge sources used

- Skills read: `enginetailor-measurement-design` (scope: measurement integrity, A/A noise vs drift; no lever was chosen,
  this is a read-only task).
- Not applicable to a read-only trial, so not used for a lever: `enginetailor-profiling`, `metal-profile-report`,
  `apple-ane`.
- Metal KernelWiki query `'uniform TTFT shift host drift memory pressure swap during benchmark'`
  (`kernelwiki-query.txt`). Pages consulted: `measurement` (fixed load, phase-separated timing) and `mlx-deployment`
  (measure prefill, decode and memory separately). These are hypotheses only and changed no decision.
- Recipes: none (TASK `recipe_ids` is empty).

## Reopen trigger / next decision (for the manager)

- The tip `af5b9d2a` has no admissible exact-tip qualification. Its only full trial (37) was aborted by the judge's
  memory guard while the host, not the candidate, was out of memory.
- Evidence that would settle it: one more full-tier trial of `af5b9d2a` on a host whose free memory stays ≥ 60 GB
  through all judge phases (semantic/gate/control included). Ideally, check that no other model process or worker is
  scheduled in the window.
- That trial would be a new request and needs the manager's authorization. This task's one-request budget is spent.
- The per-cell numbers above remain usable as a same-host, clean-e2e-phase observation, but not as an ADMITTED R.

TASK-DONE native-final-qualification-s2

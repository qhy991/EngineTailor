---
slug: native-final-qualification-s3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 320.91
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-final-qualification-s3
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: STOP (read-only) with gate PASS; the one full native judge trial on exact Stage-3 tip 74875921 (ledger trial 58) is ADMITTED at suite 320.91 s (-54.40% vs oMLX MTP-off 703.78 s), +0.11% vs trial 54 on the byte-identical tree (320.57 s), with semantic PASS, 0 garbled, GATE PASS and CONTROL PASS.
direction_evidence: RESULT.md,runs/native-final-qualification-s3/judge-rows.json,runs/native-final-qualification-s3/gate.txt
summary: Exact-tip 74875921 full native judge trial 58 ADMITTED at 320.91 s (-54.40% vs oMLX MTP-off; +0.11% vs trial 54 same tree; -0.35% vs trial 52 previous tip); every cell TTFT 28.7-48.6% below baseline; semantic PASS 7/7, 0 garbled; GATE PASS, CONTROL PASS.
---

# native-final-qualification-s3: exact-tip final qualification of the Stage-3 tip 74875921 (read-only)

## Outcome
- **Candidate:** `7487592175273268d7ce25c0ae2ceed8422997f6`, commit message
  `campaign(inkling2-native-m5ultra): integrate native-verify-gpu-residual-a [ENABLE]`.
  - `git rev-parse HEAD` printed exactly this commit.
  - Its tree `e09b7714fee0bff2687d120391cb19a707738a64` equals the tree of `1f3a5d9a` (trial 54).
  - I merged nothing, committed nothing, edited no tracked file and loaded no model.
- **One judge request:** id `native-final-qualification-s3-1`, tier `full`.
  - Dispatched 22:10:47Z.
  - Submitted at 22:11:50Z, about 1 min after dispatch and inside the 10-min limit. Reserved at 22:11:51Z.
  - Finished at 22:32:24Z. Judge wall time 1233.1 s.
- **Ledger trial 58:** status `measured`, verdict **ADMITTED**, reason `suite -54.40%; semantic PASS (gate=ABORTED
  control=ABORTED, recorded)`.
- **Suite:** `suite_request_latency_s` = **320.91 s** (320.9129818759684) against the oMLX MTP-off baseline of 703.78 s
  (suite_change −54.40%). The win bar requires < 682.67 s.
- **Gate:** `gate_native_judge` (control-checkout module) prints **GATE PASS**, and `--negative-control` prints **CONTROL PASS**.
- **Verdict:** STOP, because the task is read-only and archive-only. Gate is PASS.

The first request returned a measured verdict, so under TASK §0 no second request (`-s3-2`) was made. One owner-budgeted
attempt is unused.

## Host pre/post check
Full output is in `host-precheck.txt`, `host-postcheck.txt` and `host-during.log` under `runs/native-final-qualification-s3/`.

| | pre (22:11:47Z) | post (22:32:58Z) |
|---|---|---|
| Pages free | **82.10 GB** (≥ 40 GB: OK) | 83.26 GB |
| inactive / speculative | 8.54 / 0.04 GB | 7.55 / 0.00 GB |
| wired | 4.99 GB | 4.99 GB |
| swap used | 3578.44 MB | 4225.50 MB |
| memory_pressure | 92% free | 92% free |

- **No model process alive.** `ps` is denied in this fenced shell (`operation not permitted`), so the top-10-by-RSS list could not be observed. The TASK fallback was used instead:
  - the capture service (`/tmp/enginetailor-metal-capture-501/status.json`) showed `status: running, current: null`;
  - the native judge queue was `running` (pid 93285, until 2026-11-26T08:42:39Z) with no pending request (58 requests, 58 receipts);
  - wired memory was 5.0 GB, so no resident model allocation was present;
  - the judge row records `omlx_servers_before = 0`.
  - No wait was needed and nothing was killed.
- **During the trial,** a 60 s sampler (`host-during.log`) saw:
  - wired memory at 25.6–46.8 GB in the e2e arm (22:22–22:27Z);
  - a drop to 5.05 GB at 22:28:42Z (gate/control arms aborting);
  - about 82.5 GB in the semantic arm (22:29–22:31Z);
  - swap rising from 3.51 to 4.28 GB across the gate/control window.
  - The judge recorded 0.0 GB swap growth for the e2e and semantic admission arms against its per-arm settle baselines.
- Swap ended about +0.65 GB above the precheck. Wired and free memory returned to their pre-trial levels.

## Request receipt (`runs/native-final-qualification-s3/receipt.json`)
```
status done, finished_utc 2026-11-25T22:32:24Z, trial 58, round native-final-qualification-s3-1, tier full, arm native,
candidate_commit 7487592175273268d7ce25c0ae2ceed8422997f6, verdict ADMITTED, trial_status measured,
suite_request_latency_s 320.9129818759684, baseline_suite_s 703.78, suite_change -0.5440152009492052,
gate ABORTED, control ABORTED, semantic PASS, garbled 0, max_rss_gb 42.92,
evidence /Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-final-qualification-s3-1
```
Client log: `runs/native-final-qualification-s3/request-1.client.log`. It printed `{"status": "queued", ...}`. The wait itself is described under "Notes" below.

## Judge row per cell (trial 58, e2e arm, median of 3)

| cell | TTFT s (samples) | prefill tok/s | TPOT ms (samples) | request latency s | peak GB | garbled | TTFT vs oMLX | TPOT vs oMLX | RL vs oMLX |
|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2508 (0.2377, 0.2513, 0.2508) | 4082.4 | 9.294 (9.297, 9.294, 9.285) | 9.75 | 20.55 | 0 | −33.99% | −52.49% | −52.19% |
| e1k/o8192 | 0.2710 (0.2709, 0.2715, 0.2710) | 3779.1 | 9.008 (9.001, 9.014, 9.008) | 74.06 | 21.84 | 0 | −28.69% | −54.25% | −54.18% |
| e10k/o1024 | 1.9551 (1.9571, 1.9524, 1.9551) | 5237.7 | 9.619 (9.603, 9.635, 9.619) | 11.80 | 22.42 | 0 | −37.54% | −52.04% | −50.14% |
| e10k/o8192 | 1.9756 (1.9746, 1.9756, 1.9764) | 5183.3 | 8.388 (8.387, 8.393, 8.388) | 70.68 | 23.73 | 0 | −37.08% | −58.29% | −57.90% |
| e100k/o1024 | 24.5882 (24.5882, 24.5767, 24.5923) | 4164.6 | 12.252 (12.249, 12.265, 12.252) | 37.12 | 39.29 | 0 | −48.55% | −51.70% | −49.63% |
| e100k/o8192 | 24.6057 (24.6000, 24.6057, 24.6136) | 4161.6 | 11.342 (11.348, 11.342, 11.327) | 117.50 | 40.60 | 0 | −48.49% | −55.49% | −54.19% |

No cell's TTFT is above the oMLX baseline. The largest value is −28.69% against the +2% admission limit, so
`regressions: none`.

## Judge row per arm (trial 58), with each arm's settle record

| arm | result | max footprint GB | max swap growth GB | min free GB | settle (waited s / free GB / swap GB / wired GB) | admission role |
|---|---|---|---|---|---|---|
| e2e | 320.91 s suite | 42.92 | 0.00 | 20.77 | baseline: free 76.11, swap 3.49, wired 4.66 | admission (latency, TTFT) |
| gate-generate | completed | 29.13 | 0.00 | 34.55 | 4.0 / 63.86 / 3.38 / 4.65 (settled) | recorded |
| gate (teacher-forced) | ABORTED: `MemoryError: machine swap grew 3.36 GB during the trial` | 0.08 | 3.36 | 0.09 | 4.0 / 63.86 / 3.38 / 4.61 (settled) | recorded only |
| control (negative) | ABORTED: `MemoryError: machine free memory 0.1 GB while swapping (+0.79 GB)` | 0.08 | 0.79 | 0.10 | 8.1 / 78.68 / 3.43 / 4.70 (settled) | recorded only |
| semantic | **SEMANTIC PASS**: faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6 (199.5 s) | 75.05 | 0.00 | 1.97 | 6.0 / 67.59 / 4.21 / 4.67 (settled) | admission |

- **Other row fields:**
  - free_gb_before 76.11; max_rss_gb 42.92; omlx_servers_before 0;
  - baseline_sha256 `582ee996…85a0`; evaluators_sha256 `3af20d87…5673`; overlay_sha256 `41d0940f…7252`.
  - These three digests equal trial 54's.
  - schema `enginetailor.inkling2-native-trial.v1`.
- **Arm order** from the evidence-file mtimes under `/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-final-qualification-s3-1/`:
  e2e (done 22:27:58Z) → gate-generate (22:28:13Z) → gate (22:28:18Z) → control (22:28:42Z) → semantic (22:32:23Z).
- Every arm reports `settled: true`.
  - The gate and control ABORT pattern matches trial 54 (`swap grew 2.55 GB` / `free 0.11 GB while swapping`).
  - Both arms are recorded only and do not enter admission.

Full rows for trials 58 (this task), 54 (same tree) and 52 (previous tip) are in `runs/native-final-qualification-s3/judge-rows.json`.

## Drift table (`runs/native-final-qualification-s3/drift.txt`)
- TTFT is the median of each trial's e2e `summary[cell].ttft_s_samples`, and TPOT is the judge row's `cells[cell].tpot_ms`.
- Trial 54 is `1f3a5d9a`, a byte-identical tree. Trial 52 is `924b4b39`, the previous tip.

| cell | TTFT 58 | TTFT 54 | TTFT 52 | ΔTTFT vs 54 | ΔTTFT vs 52 | TPOT 58 | TPOT 54 | TPOT 52 | ΔTPOT vs 54 | ΔTPOT vs 52 |
|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2508 | 0.2522 | 0.2528 | −0.53% | −0.80% | 9.294 | 9.278 | 9.322 | +0.17% | −0.30% |
| e1k/o8192 | 0.2710 | 0.2745 | 0.2727 | −1.30% | −0.65% | 9.008 | 8.996 | 9.044 | +0.13% | −0.39% |
| e10k/o1024 | 1.9551 | 1.9606 | 1.9563 | −0.28% | −0.07% | 9.619 | 9.598 | 9.651 | +0.22% | −0.33% |
| e10k/o8192 | 1.9756 | 1.9774 | 1.9787 | −0.09% | −0.16% | 8.388 | 8.374 | 8.419 | +0.17% | −0.37% |
| e100k/o1024 | 24.5882 | 24.6224 | 24.6154 | −0.14% | −0.11% | 12.252 | 12.231 | 12.290 | +0.17% | −0.31% |
| e100k/o8192 | 24.6057 | 24.6416 | 24.6305 | −0.15% | −0.10% | 11.342 | 11.322 | 11.392 | +0.18% | −0.44% |

- **Suite:** trial 58 = 320.91 s; trial 54 = 320.57 s (+0.11%); trial 52 = 322.04 s (−0.35%).
- **Per-cell request latency vs trial 54:** −0.03% … +0.16%.
- **Same-tree result:** every per-cell TTFT and TPOT delta vs trial 54 is within ±1.30%, and the suite moved +0.11%. That is inside
  the documented A/A noise (TTFT ~1%, suite 1.0%).
  - TPOT is uniformly +0.13..+0.22% vs trial 54, a small common-mode shift. It is consistent with host state; it is not a code difference, since the tree is identical.
- **Vs the previous tip (trial 52):** TPOT is −0.30..−0.44% in all six cells. This reproduces the size of the
  verify-gpu-residual-a integration gain recorded in PLAN (trial 54: TPOT −0.47..−0.62% vs trial 52), with a slightly smaller magnitude.

## Gate and control output (`runs/native-final-qualification-s3/gate.txt`)
Both commands are the TASK §1 step 5 commands, run from the worktree under
`/Users/infini-studio/Research/EngineTailor-internal/orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`:
```
$ PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
native judge gate: commit 7487592175273268d7ce25c0ae2ceed8422997f6; ledger rows 58; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 58 ADMITTED 7487592175273268d7ce25c0ae2ceed8422997f6 at full tier: suite 320.91 s (-54.40% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
exit=0

$ PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control
native judge gate: commit 7487592175273268d7ce25c0ae2ceed8422997f6; ledger rows 58; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```
- **Recorded only, not the gate authority:** the contract's canonical argv `python -m enginetailor.models.inkling2.gate_native_judge`,
  run from the worktree, resolves to the lane's own copy of the module. That copy prints
  `GATE FAIL: native judge evidence unavailable: ValueError: judge config … changed: sha256 5e9eb3ca… != pinned 7f6c42ef…` (exit 1).
  - This is the stale config pin that TASK §1 step 5 warns about (PLAN Stage 3, 20:19Z).
  - The lane copy (sha256 `d3c2c558…`) pins an older judge.json digest. The control-checkout copy (sha256 `fd60c304…`) pins the live
    `5e9eb3ca…` and verifies every file that config pins.
  - The TASK names the control-checkout module as the gate to run, so GATE PASS above is the gate result.
  - The lane copy's stale pin is an orchestrator-side sync item. This read-only task did not edit it.
- The gate counts only `status == measured` full-tier rows for the exact commit. Trial 58 is the only such row for 74875921:
  "1 admitted, none contrary".

## Notes on contract interpretation and environment
- **Repeats.** `benchmark_repeats: 3` is honoured inside the judge's full tier: each cell is the median of 3 samples (listed above). Exactly one request was submitted.
- **Benchmark command path.**
  - The contract argv uses the relative `orchestrate/inkling2_judge_service.py`. TASK §1 step 3 uses the control-checkout path, and I used that.
  - Both copies write to the same queue (`/tmp/enginetailor-inkling2-native-judge-501`). Their `request()` client code is identical. The diff is confined to the service-side `campaign_deadline` resolver.
  - The id, candidate, tier and `--wait` flag were exactly as registered.
- **Waiting.**
  - The exact registered command (default `--timeout` 4 h) ran in the foreground. It printed `queued`.
  - The tool's 590 s call limit then terminated the client (exit 143). The queued request is owned by the service, and the client's termination does not affect it.
  - I then polled the receipt file in the foreground, with a 60 s host sampler, until `status: done`. Nothing was left running in the background.
- **Accelerator lock.**
  - The judge request was **not** wrapped in `lock_run.py`. The queue service runs each request under the judge's own accelerator lock (`inkling2_native_judge.py` takes `/tmp/enginetailor-metal.lock`), so a worker-side wrapper on the same lock would deadlock the service.
  - The gate, the control and smoke did run under the lock.
- **Smoke (environment note).** `python -m enginetailor.smoke` exits 1 here (`runs/native-final-qualification-s3/smoke.txt`).
  - The shared venv `/Users/infini-studio/Research/EngineTailor-internal/.venv` is a bare Python 3.9.6 environment for the stdlib-only gate verifier.
  - Stage 1 shows import FAIL/SKIP lines for absent `torch`/`numpy`/`mlx`/`cudnn`, plus `enginetailor.plugin_sdk` (`itertools.pairwise` is Python ≥ 3.10).
  - The tip is unchanged, and s2b/s2d recorded the same result. This is an environment limitation, not a candidate defect, and it does not affect a read-only ledger gate.
  - The judge runs the model in its own environment outside the fence. No install was attempted.
- **Precision label.** `mlx_affine_q4_mixed_bf16` is the closest registered name for the NVFP4/MXFP8 + BF16 layout. The intake's risk note at `orchestrate/task_contract.py:47` applies. It is copied from the contract unchanged.
- **Skills and libraries used.**
  - `skills/enginetailor-measurement-design/SKILL.md`: I read the symptom table and §1. I used it to frame same-tree drift against the A/A noise floor rather than as a performance claim.
  - The profiling, metal-profile-report and apple-ane skills do not apply: no lever was chosen, no code was written and no model was loaded.
  - Metal KernelWiki query (CPU-only): `'exact-tip requalification A/A drift same tree end-to-end latency noise'`.
    - Top hits: `llamacpp-metal-tuning`, `mlx-float32-precision`, `mlx-serving`, `llamacpp-serving`, `mlx-regression-probes`.
    - None addresses judge A/A drift directly. `llamacpp-metal-tuning` ("control thermal drift") was the only page summary consulted.
- **Recipe ids:** none (TASK `recipe_ids` is empty).
- **Transferable observation** (local measurement plus judge acceptance on one tree, transfer is a hypothesis):
  `runs/native-final-qualification-s3/recipes/exact-tip-requalification-same-tree.md`.

## Measured facts vs inference
- **Measured:**
  - trial 58 ADMITTED at 320.91 s for exact commit 74875921;
  - suite +0.11% vs trial 54 on the same tree, and −0.35% vs trial 52 (previous tip);
  - GATE PASS and CONTROL PASS;
  - the gate/control arms ABORTED on swap (recorded only), while the e2e and semantic admission arms recorded 0.0 GB swap growth.
- **Inferred, not proven:** the uniform +0.13..+0.22% TPOT offset vs trial 54 comes from host state, since the trees are identical. It is below the A/A noise floor.
- **Unknown:** whether the teacher-forced gate/control arms would complete on a host with more free memory. They have aborted on
  swap in every recent trial. They are recorded only and do not bear on admission.

## Handoff
- The exact Stage-3 tip `74875921` now has an ADMITTED full-tier row (trial 58), GATE PASS and CONTROL PASS. This is the
  evidence `promote-target` asks this task to supply. One of the two owner-budgeted attempts was used.
- Promotion itself, and the lane copy's stale `gate_native_judge` config pin, are the root's call.
- **Early frontier-closure note for root review (not acted on):** Stage 3 is now qualified on its exact tip. Closure of the campaign is the root's or trusted service's decision. This worker did not create `campaign.closed`.

TASK-DONE native-final-qualification-s3

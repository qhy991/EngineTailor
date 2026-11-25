---
slug: native-final-qualification-s2d
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 432.18
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-final-qualification-s2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: STOP (read-only) with gate PASS; the one full native judge trial on exact tip e02a1307 (ledger trial 40) is ADMITTED at suite 432.18 s (-38.59% vs oMLX MTP-off 703.78 s), +0.07% vs trial 36 on the same tree (431.88 s), with semantic PASS, 0 garbled, GATE PASS and CONTROL PASS.
direction_evidence: RESULT.md,runs/native-final-qualification-s2d/judge-rows.json,runs/native-final-qualification-s2d/gate.txt
summary: Exact-tip e02a1307 full native judge trial 40 ADMITTED at 432.18 s (-38.59% vs oMLX MTP-off; +0.07% vs trial 36 same tree; -6.39% vs trial 38 previous tip); every cell TTFT 27-47% below baseline; semantic PASS 7/7, 0 garbled; GATE PASS, CONTROL PASS.
---

# native-final-qualification-s2d: exact-tip final qualification of e02a1307 (read-only)

## Outcome
- **Candidate:** `e02a1307ba8f5c3a05f3eb4457152f2e6608d42a` (`integrate native-verify-attention-exact-confirm [ENABLE]`).
  `git rev-parse HEAD` printed exactly this commit. No merge, no commit and no tracked-file edit were made.
- **One judge request**, id `native-final-qualification-s2d-1`, tier `full`. The queue reserved it at 2026-11-25T05:49:50Z
  (about 1 min after dispatch at 05:48:37Z) and it finished at 06:15:53Z. Judge wall time 1563.5 s.
- **Ledger trial 40:** status `measured`, verdict **ADMITTED**, reason `suite -38.59%; semantic PASS (gate=ABORTED
  control=ABORTED, recorded)`.
- **Suite:** `suite_request_latency_s` = **432.18 s** against the oMLX MTP-off baseline of 703.78 s
  (suite_change -38.59%). The win bar requires < 682.67 s.
- **Gate:** `gate_native_judge` prints **GATE PASS**, and `--negative-control` prints **CONTROL PASS**.
- **Verdict:** STOP, because the task is read-only and archive-only. The gate is PASS.

This is the task's second and last qualification attempt for this tip. The first, s2c (trial 39), ended `memory_abort` / NO_RESULT. No retry was made in this task.

## Host pre/post check
Full output: `runs/native-final-qualification-s2d/host-precheck.txt`, `host-postcheck.txt` and `host-during.log`.

| | pre (05:49:13Z) | post (06:16:09Z) |
|---|---|---|
| free + inactive + speculative | **91.52 GB** (≥ 85 GB: OK) | 90.82 GB |
| wired | 5.18 GB | 4.61 GB |
| swap used | 3060.38 MB | 3313.69 MB |
| memory_pressure | 93% free | 93% free |

- The previous judge trial (s2c, trial 39) finished at 05:38Z, 11 min before submit. No judge model process had exited in the last 5 min.
- The queue service was `running` (pid 29546, until 2026-11-25T09:34:14Z).
- **Ambiguity:** `ps` and `top` are denied in this fenced worker shell (`operation not permitted`). So the top-10-by-RSS list
  and a direct "no other model process" check could not be observed. Instead, wired memory was 5.2 GB, so no resident
  model allocation was present, and the judge row records `omlx_servers_before = 0`. No process was killed.
- A 60 s sampler during the trial (`host-during.log`) saw wired memory cycle between 24 and 54 GB.
  - Swap rose by about +0.59 GB at the gate/control → semantic transition (06:11:58 → 06:12:58Z), then fell back.
  - The judge recorded semantic_max_swap_growth 0.0 GB.

## Judge row per cell (trial 40, e2e arm, median of 3)

| cell | TTFT s | prefill tok/s | TPOT ms (samples) | request latency s | garbled | TTFT vs oMLX | TPOT vs oMLX | RL vs oMLX |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2598 | 3941.8 | 13.607 (13.554, 13.607, 13.615) | 14.18 | 0 | -31.64% | -30.43% | -30.45% |
| e1k/o8192 | 0.2768 | 3699.6 | 13.173 (13.142, 13.177, 13.173) | 108.18 | 0 | -27.16% | -33.10% | -33.06% |
| e10k/o1024 | 1.9963 | 5129.5 | 14.172 (14.169, 14.230, 14.172) | 16.49 | 0 | -36.22% | -29.35% | -30.28% |
| e10k/o8192 | 2.0138 | 5084.8 | 12.018 (12.049, 12.018, 12.016) | 100.46 | 0 | -35.86% | -40.25% | -40.16% |
| e100k/o1024 | 25.1592 | 4070.1 | 16.541 (16.465, 16.567, 16.541) | 42.06 | 0 | -47.35% | -34.79% | -42.94% |
| e100k/o8192 | 25.1750 | 4067.5 | 15.338 (15.360, 15.338, 15.336) | 150.81 | 0 | -47.30% | -39.81% | -41.21% |

No cell's TTFT is above the oMLX baseline. The largest value is -27.16% against an admission limit of +2%, so `regressions: none`.

## Judge row per arm (trial 40)

| arm | result | max footprint GB | max swap growth GB | min free GB | admission role |
|---|---|---|---|---|---|
| e2e | 432.18 s suite | 42.60 | 0.00 | 18.68 | admission (latency, TTFT) |
| gate-generate | completed | 28.84 | 0.00 | 33.00 | recorded |
| gate (teacher-forced) | ABORTED: `MemoryError: machine swap grew 3.63 GB` | 0.08 | 3.63 | 0.08 | recorded only |
| control (negative) | ABORTED: `MemoryError: machine swap grew 3.02 GB` | 0.08 | 3.02 | 0.08 | recorded only |
| semantic | **SEMANTIC PASS**: faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6 (209 s) | 74.99 | 0.00 | 1.62 | admission |

- Other row fields:
  - free_gb_before 80.85;
  - max_rss_gb 42.6;
  - baseline_sha256 `582ee996…5a0`;
  - evaluators_sha256 `3af20d87…5673`;
  - overlay_sha256 `c61482d3…6338`;
  - schema `enginetailor.inkling2-native-trial.v1`.
- **Arm order** is the same as in trial 39: e2e → gate-generate → gate → control → semantic, according to the evidence-file mtimes under
  `/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-final-qualification-s2d-1/`.
- In trial 39 the semantic arm aborted 18 s after it started (+2.13 GB swap). This time it ran to completion with no swap growth.

Full rows for trials 40, 36 and 38 are in `runs/native-final-qualification-s2d/judge-rows.json`. The receipt is copied to `runs/native-final-qualification-s2d/receipt.json`.

## Drift table (`runs/native-final-qualification-s2d/drift.txt`)
TTFT is the median of each trial's e2e `ttft_s_samples`. TPOT is the judge's per-cell `tpot_ms`.
- Trial 36: `9207350d`, a tree byte-identical to e02a1307.
- Trial 38: `af5b9d2a`, the previous tip, same host.

| cell | TTFT 40 | TTFT 36 | TTFT 38 | ΔTTFT vs 36 | ΔTTFT vs 38 | TPOT 40 | TPOT 36 | TPOT 38 | ΔTPOT vs 36 | ΔTPOT vs 38 |
|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.260 | 0.262 | 0.261 | -0.66% | -0.35% | 13.607 | 13.601 | 13.671 | +0.05% | -0.46% |
| e1k/o8192 | 0.277 | 0.279 | 0.279 | -0.74% | -0.67% | 13.173 | 13.181 | 13.286 | -0.06% | -0.85% |
| e10k/o1024 | 1.996 | 1.995 | 2.003 | +0.07% | -0.33% | 14.172 | 14.191 | 14.392 | -0.14% | -1.53% |
| e10k/o8192 | 2.014 | 2.016 | 2.015 | -0.11% | -0.04% | 12.018 | 11.994 | 12.223 | +0.20% | -1.68% |
| e100k/o1024 | 25.159 | 25.173 | 25.208 | -0.06% | -0.19% | 16.541 | 16.530 | 19.587 | +0.07% | -15.56% |
| e100k/o8192 | 25.175 | 25.186 | 25.164 | -0.05% | +0.04% | 15.338 | 15.317 | 18.198 | +0.14% | -15.72% |

- **Suite:** trial 40 = 432.18 s; trial 36 = 431.88 s (+0.07%); trial 38 = 461.67 s (-6.39%).
- **Trial 39 for reference:** its e2e arm measured 432.29 s (+0.10% vs 36).
- **Same-tree result:** three e2e measurements of this tree (36, 39, 40) agree within 0.10%. All per-cell TTFT and TPOT deltas vs trial 36 are within ±0.74%. That is inside the documented A/A noise: TTFT ~1%, suite 1.0%.
- **Vs the previous tip:** the gain is concentrated in e100k decode (TPOT -15.6% / -15.7%). This is what the verify-attention-exact integration targets.

## Gate and control output (`runs/native-final-qualification-s2d/gate.txt`)
Both commands ran under `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`:
```
$ PYTHONSAFEPATH=1 .venv/bin/python enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
native judge gate: commit e02a1307ba8f5c3a05f3eb4457152f2e6608d42a; ledger rows 40; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 40 ADMITTED e02a1307ba8f5c3a05f3eb4457152f2e6608d42a at full tier: suite 432.18 s (-38.59% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
exit=0

$ PYTHONSAFEPATH=1 .venv/bin/python enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```
- The contract's canonical argv, `python -m enginetailor.models.inkling2.gate_native_judge` run from the worktree, prints the same GATE PASS line (exit 0).
- The gate module in the worktree is byte-identical to the one in the internal checkout.
- The gate counts only `status == measured` full-tier rows. Trial 39 (`memory_abort`) is therefore neither admitted nor contrary, and trial 40 is the only admitted row: "1 admitted, none contrary".

## Notes on contract interpretation and environment
- **Repeats.** `benchmark_repeats: 3` is honoured inside the judge's full tier: each cell is the median of 3 samples, as listed above. Exactly one request was submitted.
- **Accelerator lock.** The judge request was **not** wrapped in `lock_run.py`.
  - The queue service runs each request under the judge's own accelerator lock, according to the `orchestrate/inkling2_judge_service.py` docstring.
  - A worker-side wrapper on the same lock could deadlock the service.
  - The gate and its control (ledger reads) did run under the lock.
- **Waiting.** The request was submitted with `--wait --timeout 560`, which returned `wait_timeout` after 560 s. The receipt
  file was then polled in the foreground until `status: done`. Nothing ran in the background.
- **Smoke (environment note).** `python -m enginetailor.smoke` exits 1 here (`runs/native-final-qualification-s2d/smoke.txt`).
  - The shared venv `/Users/infini-studio/Research/EngineTailor-internal/.venv` is a bare Python 3.9.6 environment, used for the stdlib-only gate verifier, without `torch`, `numpy`, `mlx` or `tomllib`.
  - Stage 1 reports 108 import FAIL/SKIP lines, all `ModuleNotFoundError` for those packages.
  - The tip is unchanged and the s2b worker recorded the same result. This is an environment limitation, not a candidate defect, and it does not affect a read-only ledger gate.
  - The judge runs the model in its own environment, outside the fence. No install was attempted.
- **Skills and libraries used.**
  - `skills/enginetailor-measurement-design/SKILL.md`: read the symptom table. The row "every block voided … an arm-blind invalidation rule cannot attribute it" matches the trial-39 swap abort.
  - The worker prompt says to read the profiling and metal-profile skills before coding a speedup. That does not apply here: no lever was chosen and no code was written.
  - Metal KernelWiki query `'swap growth wired memory not released after process kill unified memory'`: the top hits were `llamacpp-deployment`, `quantization`, `llamacpp-fa-paths`, `mlx-deployment` and `mlx-kv-cache`. None addresses the judge's arm-transition swap. `mlx-deployment` ("measure prefill, decode and memory separately") was the only page consulted.
- **Recipe ids:** none (TASK `recipe_ids` is empty).
- **Transferable observation** (hypothesis plus local measurement, not a source mechanism): `runs/native-final-qualification-s2d/recipes/exact-tip-requalification-after-swap-abort.md`.

## Measured facts vs inference
- **Measured:**
  - trial 40 ADMITTED at 432.18 s;
  - same-tree e2e agreement within 0.10% across trials 36, 39 and 40;
  - the gate/control arms ABORTED on swap in both trials 39 and 40, while the semantic arm passed in trial 40 with 0.0 GB swap growth.
- **Inferred, not proven:** trial 39's semantic abort was caused by host state at the control → semantic transition, not by the candidate. The arm order was unchanged, and only the swap trajectory differed.
- **Unknown:** whether a later re-run would abort again. The judge does not wait for wired memory to fall before it starts the semantic arm.

## Handoff
- The exact tip `e02a1307` now has an ADMITTED full-tier row (trial 40) and GATE PASS / CONTROL PASS. That is the evidence `promote-target` asks this task to supply.
- Promotion itself is the root's call.

TASK-DONE native-final-qualification-s2d

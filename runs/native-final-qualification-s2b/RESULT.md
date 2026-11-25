---
slug: native-final-qualification-s2b
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 461.67
metric_direction: lower
metric_level: L2
recipe_outcomes: none
direction_id: native-final-qualification-s2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: STOP (read-only, no source change) — judge trial 38 ADMITTED the exact tip af5b9d2a at suite 461.67 s (-34.40% vs oMLX MTP-off 703.78 s) with GATE PASS and CONTROL PASS, and TTFT moved up > 1% vs trial 34 in 6 of 6 cells.
direction_evidence: RESULT.md,runs/native-final-qualification-s2b/judge-rows.json,runs/native-final-qualification-s2b/gate.txt
summary: Exact-tip final qualification of af5b9d2a: full native judge trial 38 ADMITTED, suite 461.67 s (-34.40% vs oMLX MTP-off), semantic PASS 7/7, 0 garbled, every cell TTFT -26.7..-47.3% vs oMLX, GATE PASS + CONTROL PASS; TTFT +1.01..+2.41% vs trial 34 on the same tree in 6/6 cells (recorded for the manager's prereg rule, not applied here).
---

# RESULT native-final-qualification-s2b — read-only exact-tip final qualification of af5b9d2a

Read-only measurement (`change_class: measurement`, `integration_policy: archive_only`). No source edit, no commit,
no model load by the worker, exactly **one** judge request. Worker HEAD = `.task-base` =
`af5b9d2a926e5c7f7e1589bce57fbc068b658f84` (checked before and after; `git status` shows only the dispatch-owned
untracked files).

## Verdict

- **Judge trial 38** (`native-final-qualification-s2b-1`, full tier, native arm, candidate `af5b9d2a`):
  **ADMITTED**, suite_request_latency_s **461.67 s** vs stored oMLX MTP-off baseline **703.78 s** (**-34.40%**; bar
  < 682.67 s), semantic **PASS** (faithful 7/7, no-needle leaks 0, local-only deep hits 0/6), garbled **0**, every cell
  TTFT well below +2% of oMLX (worst -26.67%).
- **gate_native_judge: GATE PASS** (trial 38, 1 admitted full trial, none contrary). **Negative control: CONTROL PASS**
  (5/5 perturbations convicted).
- RESULT verdict **STOP** (read-only by construction); front-matter `gate: PASS` because ADMITTED ∧ GATE PASS ∧ CONTROL PASS.
- Not applied here (manager-owned): the pre-registered drift rule in
  `campaigns/inkling2-native-m5ultra/evidence/PREREG-verify-attention-drift-20261125T0410Z.md` (Amendment 2: R = this
  trial). The numbers it asks for are in the drift table below.

## Timeline (UTC)

| event | time |
|---|---|
| dispatch (`.task-started`) | 04:36:25 |
| host precheck | 04:36:45 / recheck 04:37:33 |
| request queued / reserved by judge pid 29546 | 04:37:40 / 04:37:41 (≈1 min after dispatch, inside the 10-min window) |
| trial finished (receipt `done`) | 05:05:11 (judge wall 1650.4 s) |
| gate + control | 05:05:47 |
| post-trial host check | 05:05:57 |

The first `--wait` client hit the 9 m 50 s tool timeout while the trial was running (exit 143, client only). The request
was already queued and reserved, so it was **not** resubmitted; the receipt was polled read-only until `done`.

## Host pre/post check (`runs/native-final-qualification-s2b/host-precheck.txt`)

| check | pre (04:36:45 / 04:37:33) | post (05:05:57) |
|---|---|---|
| free + inactive + speculative | 92.05 GB / **92.30 GB** (floor 85 GB → OK) | 91.04 GB |
| free | 87.94 / 88.25 GB | 83.72 GB |
| vm.swapusage used | 3105.38 MB of 4096 MB | 3439.50 MB of 5120 MB |
| memory_pressure | free 92% | free 93% |
| model processes | none (pgrep: only campaign loop/supervisor, manager tmux, judge service pid 29546) | — |

- `ps`/`top` are blocked by the worker sandbox ("operation not permitted"), so the top-10-by-RSS listing could not be
  produced; `pgrep -lf` stood in for the process check (recorded verbatim in the file).
- Last judge ledger write before dispatch was 04:32:19Z (trial 37 finalisation). That is > 5 min before the 04:37:40
  submission, and no worker model process was alive.
- The judge's own `free_gb_before` = 81.78 GB (its metric, not free+inactive+speculative). `omlx_servers_before` = 0.

## Judge row, per arm (ledger trial 38; full row in `judge-rows.json`)

| arm | result | memory telemetry |
|---|---|---|
| e2e (native_e2e, full, 3 repeats) | suite 461.67 s, 0 garbled | max footprint 42.6 GB, swap growth 0.0 GB, min free 19.65 GB |
| semantic (native_semantic) | **SEMANTIC PASS**: faithful 7/7, no-needle 0, local-only deep 0/6 | max footprint 75.04 GB, swap growth 0.0 GB, min free 1.59 GB |
| gate (in-trial teacher-forced, recorded only) | ABORTED: `MemoryError: machine swap grew 4.41 GB during the trial` | min free 0.09 GB |
| control (in-trial, recorded only) | ABORTED: `MemoryError: machine swap grew 2.21 GB during the trial` | min free 0.09 GB |

The in-trial gate/control ABORT is the same as in every full trial (34, 36, 37). By the judge contract they are
recorded only and are not admission inputs. `evaluators_sha256` 3af20d87…5673, `baseline_sha256` 582ee996…85a0,
schema `enginetailor.inkling2-native-trial.v1`.

## Judge row, per cell (trial 38, medians of 3; change vs stored oMLX MTP-off baseline)

| cell | TTFT s | TTFT vs oMLX | TPOT ms (samples) | TPOT vs oMLX | request s | req vs oMLX | prefill tok/s | garbled |
|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2607 | -31.39% | 13.671 (13.671, 13.764, 13.658) | -30.11% | 14.235 | -30.19% | 3927.8 | 0 |
| e1k/o8192 | 0.2787 | -26.67% | 13.286 (13.344, 13.280, 13.286) | -32.52% | 109.104 | -32.49% | 3674.6 | 0 |
| e10k/o1024 | 2.0028 | -36.01% | 14.392 (14.392, 14.449, 14.392) | -28.25% | 16.726 | -29.31% | 5112.8 | 0 |
| e10k/o8192 | 2.0146 | -35.84% | 12.223 (12.255, 12.222, 12.223) | -39.23% | 102.133 | -39.16% | 5083.0 | 0 |
| e100k/o1024 | 25.2076 | -47.25% | 19.587 (19.587, 19.590, 19.572) | -22.78% | 45.247 | -38.61% | 4062.3 | 0 |
| e100k/o8192 | 25.1637 | -47.32% | 18.198 (18.254, 18.197, 18.198) | -28.58% | 174.224 | -32.08% | 4069.3 | 0 |

`regressions: none`: no cell's TTFT is above the oMLX baseline, let alone > +2%.

## Drift table (`runs/native-final-qualification-s2b/drift.txt`)

TTFT = median of `ttft_s_samples` from each trial's judge-written `e2e.json`; TPOT = ledger `tpot_ms` (median of 3).
T34 = `9adf985b` (same tree as `af5b9d2a`), T36 = `9207350d` (verify-attention candidate), T38 = this trial.

| cell | TTFT T38 s | TTFT T34 s | TTFT T36 s | **TTFT T38 vs T34** | **TTFT T36 vs T38** | TPOT T38 | TPOT T34 | TPOT T36 | **TPOT T38 vs T34** | **TPOT T36 vs T38** |
|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2607 | 0.2581 | 0.2615 | +1.01% | +0.31% | 13.671 | 13.417 | 13.601 | +1.89% | -0.51% |
| e1k/o8192 | 0.2787 | 0.2754 | 0.2789 | +1.20% | +0.07% | 13.286 | 13.041 | 13.181 | +1.88% | -0.79% |
| e10k/o1024 | 2.0028 | 1.9621 | 1.9949 | +2.08% | -0.40% | 14.392 | 14.118 | 14.191 | +1.94% | -1.39% |
| e10k/o8192 | 2.0146 | 1.9841 | 2.0160 | +1.53% | +0.07% | 12.223 | 11.994 | 11.994 | +1.91% | -1.87% |
| e100k/o1024 | 25.2076 | 24.6152 | 25.1735 | +2.41% | -0.14% | 19.587 | 19.214 | 16.530 | +1.94% | -15.61% |
| e100k/o8192 | 25.1637 | 24.6356 | 25.1864 | +2.14% | +0.09% | 18.198 | 17.884 | 15.317 | +1.76% | -15.83% |

- Suite: T38 461.67 s, T34 453.10 s (T38 +1.89%), T36 431.88 s.
- **TTFT T38 vs T34 is up > 1% in 6 of 6 cells**, on a byte-identical tree.
- Measured facts only, for the manager. TTFT(T36) ≤ 1.02 × TTFT(T38) holds in every cell (max +0.31%), and
  TPOT(T36) ≤ TPOT(T38) holds in every cell (max -0.51%). Applying the pre-registered rule and making any integration
  decision is the manager's job; this task does not do it.

## Gate and negative control (`runs/native-final-qualification-s2b/gate.txt`)

Run from the main checkout's `gate_native_judge.py` with `PYTHONSAFEPATH=1`, the shared venv, `--runtime-worktree .`, under
`/tmp/enginetailor-metal.lock` via `orchestrate/lock_run.py`:

```
native judge gate: commit af5b9d2a926e5c7f7e1589bce57fbc068b658f84; ledger rows 38; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 38 ADMITTED af5b9d2a926e5c7f7e1589bce57fbc068b658f84 at full tier: suite 461.67 s (-34.40% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
exit=0

control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```

(The first gate invocation never reached Python: a zsh word-splitting slip in my own wrapper left exit 127. It was
re-run correctly within a minute. Only the second run's output is in `gate.txt`.)

## Smoke (environment note)

`python -m enginetailor.smoke` on the **unchanged** tip exits 1 in this shared MLX venv (`runs/native-final-qualification-s2b/smoke.txt`):
- 237 imports OK and 108 import FAILs, every one `ModuleNotFoundError: torch`, `tomllib`, or `itertools.pairwise`.
  The venv is Python 3.9 without torch.
- It is an environment limit, not a task effect: no tracked file was edited.
- The venv is immutable inside workers, so nothing was installed.
- The registered acceptance authority for this task is `gate_native_judge` (PASS above).

## Ambiguities recorded

- The contract's `benchmark.argv` uses a relative `orchestrate/inkling2_judge_service.py`. TASK.md §1.3 gives the main
  checkout's absolute path, which was used. The client only writes to the shared queue `/tmp/enginetailor-inkling2-native-judge-501`.
- The contract says `repeats: 3`. This is satisfied inside the single full-tier trial (native_e2e `--repeats 3` per
  cell). TASK.md forbids a second judge request.
- `precision: mlx_affine_q4_mixed_bf16` is the closest registered name for the NVFP4/MXFP8 + BF16 checkpoint (intake
  risk note). Measurement only; no precision change.

## Knowledge sources used

- Skills read: `skills/enginetailor-measurement-design/SKILL.md` (same-host A/A resolution vs a ±2% line) and its
  `references/metal.md` (drift sources).
- No profiling or kernel skill was applied: the task does no optimization.
- Metal KernelWiki query (CPU-only) `uniform TTFT drift across cells same tree host thermal state run-to-run variance`.
  Pages used: `llamacpp-metal-tuning` (thermal drift handled with an anchor), `measurement` (record thermal/cache state,
  interleave baseline/candidate, report raw samples).
- Recipes: none applied (`recipe_outcomes: none`).
- Mechanism note (local measurement, not acceptance): `runs/native-final-qualification-s2b/recipes/same-tree-ttft-drift.md`.

## Artifacts (all untracked under `runs/native-final-qualification-s2b/`)

`host-precheck.txt`, `request-submit-time.txt`, `judge-request.out`, `judge-receipt-queue.json`, `judge-rows.json`
(ledger rows 38, 34, 36 + per-cell samples), `drift.txt`, `make_rows_drift.py` (read-only extractor), `gate.txt`,
`smoke.txt`, `recipes/same-tree-ttft-drift.md`.

Judge evidence (judge-owned):
- `/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-final-qualification-s2b-1/`
- ledger `/Users/infini-studio/Research/inkling2-native-judge-evidence/ledger/trials.jsonl` row 38.

## Next decision (manager)

- Apply the 04:10Z pre-registered rule with R = trial 38. The inputs are in the drift table.
- Record the Stage-2 tip `af5b9d2a` as qualified (trial 38 ADMITTED + GATE/CONTROL PASS) for `promote-target`.
- This task authorizes no further judge request.

TASK-DONE native-final-qualification-s2b

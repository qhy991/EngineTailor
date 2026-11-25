---
slug: native-verify-attention-exact-confirm
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 453.10
metric_after: 431.88
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 9207350d74f9137e953ec6af167d450171de0728
judge_trial: 36
recipe_outcomes: decode-attention-at-floor-plus-math=NOT_APPLICABLE;attention-effective-tflops-prices-the-kernel-route=NOT_APPLICABLE
direction_id: native-verify-attention-exact
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On Inkling-2-Mini / M5 Ultra, running the L exact-verify rows of one (KV head, block) in one threadgroup (commit 9207350d) is judge-ADMITTED at 431.88 s (trial 36, semantic PASS, 0 garbled, -38.63% vs oMLX MTP-off). Against the same-host reference trial 38 (af5b9d2a, ADMITTED 461.67 s), every cell has TTFT within -0.40..+0.31% and TPOT -15.83..-0.51%, for a suite 6.45% lower
direction_evidence: RESULT.md,runs/native-verify-attention-exact-confirm/judge-rows.json,runs/native-verify-attention-exact-confirm/regression-check.txt,runs/native-verify-attention-exact-confirm/gate.txt
direction_reopen_trigger:
summary: HEAD fast-forwarded to judge-admitted 9207350d. The pre-registered same-host rule (C = trial 36, R = trial 38) gives regressions none (T 6/6, P 6/6, TTFT vs oMLX all <= +2%), with a 6/6 cross-check. gate_native_judge prints GATE PASS and CONTROL PASS. Suite 453.10 (trial 34) -> 431.88 s (trial 36) misses the 430.45 s WIN bar, so the class is ENABLE
---

# native-verify-attention-exact-confirm: integrate judge-admitted commit 9207350d (no new trial)

This is a confirmation task. The worktree has no source edits and I committed nothing. No model was loaded and no judge
request was submitted. HEAD was fast-forwarded to the admitted commit, and the pre-registered rule was applied mechanically
to trusted evidence that already existed.

**ENABLE sentence:** this integrates the exact L-rows-per-threadgroup verify attention, with outputs text-equal to trial 34. It
is judged at 6.45% below the same-host reference.

## 1. Fast-forward (step 1)

- `git merge --ff-only 9207350d74f9137e953ec6af167d450171de0728` went from `af5b9d2a` to `9207350d`.
- `git rev-parse HEAD` printed `9207350d74f9137e953ec6af167d450171de0728`.
- The diff from the base touches `enginetailor/models/inkling2/vendor/kernels.py` (+31/-8) and `vendor/model_impl.py` (+8/-1).
  Both are inside `source_change_paths`.
- The commit carries its `VERDICT candidate (R1)` docstrings and a kill switch, `model_impl.RUNTIME_V_XATTN_ROWS = True`.
  Setting it to False restores the base grid with L threadgroups (`rows_in_tg=False`).

## 2. Judge rows (step 2)

`runs/native-verify-attention-exact-confirm/judge-rows.json` holds the verbatim ledger rows of trials 34, 36 and 38 from
`~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl`, selected by the `trial` field.

| trial | candidate_commit | tier | status | verdict | suite_request_latency_s | check |
|---|---|---|---|---|---|---|
| 34 | `9adf985badce5ec4e344bb04724f8f70c7b21f8a` | full | measured | ADMITTED | 453.10 | prefix `9adf985b` ✔; tree `73fdfef5…` = tree of `af5b9d2a` ✔ |
| 36 | `9207350d74f9137e953ec6af167d450171de0728` | full | measured | ADMITTED | 431.88 | exact commit ✔, ADMITTED ✔ |
| 38 | `af5b9d2a926e5c7f7e1589bce57fbc068b658f84` | full | measured | ADMITTED | 461.67 | `af5b9d2a…` ✔, ADMITTED ✔, measured ✔ |

## 3. Pre-registered rule (step 3)

The rule, its erratum and amendment 2 are in `PREREG-verify-attention-drift-20261125T0410Z.md`; how it is read is fixed in
`PREREG-verify-attention-drift-reading-20261125T0428Z.md`.

- C = `native-verify-attention-exact-a-full-1` (trial 36).
- R = `native-final-qualification-s2b-1` (trial 38).
- Inputs: each trial's `e2e.json` `summary[cell]`, using medians of `ttft_s_samples` and `tpot_ms_samples`.
- My own script is `runs/native-verify-attention-exact-confirm/regression-check.py`, and its output is `regression-check.txt`.

**R usability:** status `measured`, verdict ADMITTED, semantic PASS, 0 garbled. Its suite is 461.67 s, which is +1.89% vs
453.10 s and inside the 3% band. **R is usable.**

| cell | TTFT C (s) | TTFT R (s) | C vs R | T | TPOT C (ms) | TPOT R (ms) | C vs R | P | TTFT C vs oMLX | cross-check |
|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2615 | 0.2607 | +0.31% | ✔ | 13.601 | 13.671 | -0.51% | ✔ | -31.18% | agree |
| e10k/o1024 | 1.9949 | 2.0028 | -0.40% | ✔ | 14.191 | 14.392 | -1.39% | ✔ | -36.27% | agree |
| e100k/o1024 | 25.1735 | 25.2076 | -0.14% | ✔ | 16.530 | 19.587 | -15.61% | ✔ | -47.32% | agree |
| e1k/o8192 | 0.2789 | 0.2787 | +0.07% | ✔ | 13.181 | 13.286 | -0.79% | ✔ | -26.62% | agree |
| e10k/o8192 | 2.0160 | 2.0146 | +0.07% | ✔ | 11.994 | 12.223 | -1.87% | ✔ | -35.80% | agree |
| e100k/o8192 | 25.1864 | 25.1637 | +0.09% | ✔ | 15.317 | 18.198 | -15.83% | ✔ | -47.28% | agree |

- T holds in 6/6 cells and P holds in 6/6.
- Every TTFT change of C vs the oMLX MTP-off baseline (trial 36 `cell_changes`) is ≤ +2%; the largest is -26.62%.
- Suite: C is 431.88 s vs R's 461.67 s, i.e. **-6.45%**. That is -4.68% vs trial 34 and -38.63% vs the oMLX baseline
  (703.78 s).
- Cross-check against `campaigns/inkling2-native-m5ultra/evidence/prereg-verify-attention-result-trial38.json`: all four
  medians and both T/P flags agree within 0.01% in 6/6 cells. The reference decision is `INTEGRATE 9207350d`.
- **`regressions: none`.** Decision: INTEGRATE `9207350d`.

Recorded diagnostic, not rule input: the result file gives R vs trial 34 on the unchanged tree as TTFT +1.01..+2.41%, with 6/6
cells above 1%. That confirms host drift, as the prereg anticipated, and is why trial 36's archive reading against trial 34 was
a cross-time artifact.

## 4. Gate and control (step 4), `gate.txt`

```
$ PYTHONSAFEPATH=1 .../.venv/bin/python .../gate_native_judge.py --runtime-worktree .
native judge gate: commit 9207350d74f9137e953ec6af167d450171de0728; ledger rows 38; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 36 ADMITTED 9207350d74f9137e953ec6af167d450171de0728 at full tier: suite 431.88 s (-38.63% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
exit=0

$ PYTHONSAFEPATH=1 .../.venv/bin/python .../gate_native_judge.py --runtime-worktree . --negative-control
native judge gate: commit 9207350d74f9137e953ec6af167d450171de0728; ledger rows 38; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```

Both commands ran under the shared lock, `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`.

## 5. Verdict

| condition | result |
|---|---|
| gate PASS | ✔ |
| control PASS | ✔ |
| `regressions: none` | ✔ |
| trial 36 suite ≤ 430.45 s (0.95 × trial 34, the unit's own WIN bar, unchanged) | ✘ (431.88 s) |

The verdict is **ENABLE**, with `default_on: true`, `win_bar_met: false` and `strategic_merge: true`. The direction
outcome is `TESTED_WIN` / `MEASURED_WIN`.

## 6. Smoke (the standing worker rule, run on the merged tree)

**Shared-venv smoke:**
- `python -m enginetailor.smoke` exits 1 (`smoke.txt`).
- The shared `.venv` is a stdlib-only Python 3.9.6: no torch, mlx, `tomllib` or `itertools.pairwise`.
- The same command on the untouched base `af5b9d2a`, extracted with `git archive` into `$TMPDIR`, also exits 1
  (`smoke-base.txt`).
- The FAIL/SKIP set and the 20-line output tail are **identical** to the base, so the failure is a property of the
  environment, not of this change.
- This matches `native-decode-true-lookahead-confirm`.
- I did not repair the venv, because workers must not modify it.

**Other smoke checks, both passing:**
- Lane smoke `python -m enginetailor.models.inkling2.smoke`: `SMOKE PASS: inkling2 lane arms=3 prompts=3
  suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48` (`lane-smoke-venv.txt`).
- Under the bundled oMLX interpreter (`native.python_env()`, mlx 0.32.4), `native`, `vendor.model_impl` and `vendor.kernels`
  import cleanly with no weights loaded, and the `generate` signature is unchanged (`import-check-mlx.txt`).

## 7. Evidence paths

- `runs/native-verify-attention-exact-confirm/judge-rows.json`: ledger rows 34, 36 and 38.
- `runs/native-verify-attention-exact-confirm/regression-check.py` and `regression-check.txt`: the rule script and its output.
- `runs/native-verify-attention-exact-confirm/gate.txt`: gate and control output.
- `runs/native-verify-attention-exact-confirm/smoke.txt`, `smoke-base.txt`, `lane-smoke-venv.txt` and `import-check-mlx.txt`:
  the smoke checks.
- Judge evidence: `~/Research/inkling2-native-judge-evidence/trials/{native-verify-attention-exact-a-full-1,native-final-qualification-s2b-1}/e2e.json`.
- Prereg documents: `campaigns/inkling2-native-m5ultra/evidence/PREREG-verify-attention-drift-20261125T0410Z.md`,
  `PREREG-verify-attention-drift-reading-20261125T0428Z.md` and `prereg-verify-attention-result-trial38.json`.

## 8. Skills, wiki and scope

- **Skills used:** `skills/enginetailor-acceptance/SKILL.md`, to read the gate as the sole acceptance authority and to keep
  the judge's teacher-forced "recorded only" check separate from admission.
- **Not applicable:** the profiling, measurement-design and Metal-profile skills, the Metal KernelWiki query and the ANE
  skill. TASK §3 forbids levers, model loads and judge requests in a confirmation task, so nothing new was measured.
- **Recipes:** both ids in TASK `recipe_ids` are `NOT_APPLICABLE`, because no kernel route was chosen or priced here.
- **Wiki page ids:** none.
- **Variants:** none were created. The only variant is the commit's own `rows_in_tg` path, which carries its VERDICT
  docstring.
- **Package/commit:** in-repo vendored code only (`enginetailor/models/inkling2/vendor/`), at `9207350d`. Runtime is MLX 0.32.4
  from the bundled oMLX 0.8.2 interpreter. No third-party dependency was added.
- **Boundaries kept:** no oracle, gate, harness or protected-file edits, no installs, no `omlx-server`, and no pushes. RESULT.md
  and `runs/**` stay untracked.
- **Ambiguity:** none. `.task-contract.json` has no warnings, and the benchmark command was not run because TASK §1/§3 forbid
  judge requests.

TASK-DONE native-verify-attention-exact-confirm

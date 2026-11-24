---
slug: native-decode-true-lookahead-confirm
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 673.93
metric_after: 636.95
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 1c733d2a3769bdb344a0d1cb5577cbc2d7d77896
judge_trial: 15
recipe_outcomes: mlx-lazy-node-construction-is-not-submission=HELD;metal-profiler-enablement-needs-recorded-device-evidence=NOT_APPLICABLE;decode-attention-at-floor-plus-math=NOT_APPLICABLE
direction_id: native-decode-true-lookahead
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On Inkling-2-Mini / M5 Ultra, building decode step t+1 from the lazy on-device argmax and submitting it before reading token t (commit 1c733d2a) took the full native judge suite from 673.93 s (trial 13, integrated tip) to 636.95 s (trial 15, ADMITTED; -5.49% vs tip, -9.50% vs oMLX MTP-off), TPOT -5.37..-6.99% on all six cells, no cell TTFT above +1.56% vs tip
direction_evidence: RESULT.md,runs/native-decode-true-lookahead-confirm/judge-rows.json,runs/native-decode-true-lookahead-confirm/regression-check.txt
direction_reopen_trigger:
summary: HEAD fast-forwarded to judge-admitted 1c733d2a; the pre-registered rule applied to ledger trials 13 and 15 gives regressions none; gate_native_judge GATE PASS and CONTROL PASS; suite 673.93 -> 636.95 s (ratio 0.9451, at or below 0.95)
---

# native-decode-true-lookahead-confirm: integrate judge-admitted commit 1c733d2a (no new trial)

This is a confirmation task, so the tree has no source edits and nothing was committed. No model was loaded and no judge
request was submitted. The worktree HEAD was fast-forwarded to the admitted commit, and the trusted evidence that already
existed was classified mechanically.

## 1. Fast-forward (step 1)

- `git merge --ff-only 1c733d2a3769bdb344a0d1cb5577cbc2d7d77896` went from `be1dfb80` to `1c733d2a`.
- `git rev-parse HEAD` printed `1c733d2a3769bdb344a0d1cb5577cbc2d7d77896`.
- Git printed a harmless error, `Unable to create .../packed-refs.lock: Operation not permitted`, because the sandbox cannot
  write the shared repository's packed-refs. The branch ref `task/native-decode-true-lookahead-confirm` still moved to
  `1c733d2a`.
- The diff from the base is `enginetailor/models/inkling2/native.py` only (+50/-1), which is inside `source_change_paths`.
- The commit already carries its `VERDICT candidate T` docstring and a kill switch (`RUNTIME_T_TRUE_LOOKAHEAD`, or
  `runtime={"t_true_lookahead": False}`). Turning it off restores the P loop of `be1dfb80` byte-for-byte.

## 2. Judge rows (step 2)

`runs/native-decode-true-lookahead-confirm/judge-rows.json` holds the verbatim ledger rows of trials 13 and 15 from
`~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl`. They sit under `rows`, together with the ledger path and
its sha256 `a256e488…40bc0`.

| trial | candidate_commit | tier | verdict | suite_request_latency_s | vs oMLX | semantic | garbled |
|---|---|---|---|---|---|---|---|
| 13 | `814984e66c9b3895c7a5169f33284e6705141340` (expected ✔) | full | ADMITTED | 673.93 | -4.24% | PASS | 0 |
| 15 | `1c733d2a3769bdb344a0d1cb5577cbc2d7d77896` (expected ✔) | full | ADMITTED ✔ | 636.95 | -9.50% | PASS | 0 |

- Both rows record `gate=ABORTED` and `control=ABORTED` for the judge's teacher-forced `native_gate`, because the machine
  was swapping under memory pressure.
- The workload contract makes that check "recorded only". Admission rests on `native_semantic` (`SEMANTIC PASS: faithful
  7/7, no-needle leaks 0, local-only hits on deep probes 0/6`) and 0 garbled, and both rows pass.
- The registered acceptance gate is `gate_native_judge` (section 4), not that teacher-forced check.

## 3. Pre-registered regression rule (step 3)

The script is `runs/native-decode-true-lookahead-confirm/regression_check.py` and its output is `regression-check.txt`.
The rule says `none` iff, for every cell:

- TTFT vs oMLX (trial 15 `cell_changes`) is ≤ +2%;
- TTFT vs trial 13 is ≤ +2%;
- TPOT vs trial 13 is ≤ 0.

| cell | TTFT t13 (s) | TTFT t15 (s) | TTFT vs oMLX | TTFT vs t13 | TPOT t13 (ms) | TPOT t15 (ms) | TPOT vs t13 | status |
|---|---|---|---|---|---|---|---|---|
| e100k/o1024 | 31.5217 | 31.3952 | -34.31% | -0.40% | 24.554 | 23.026 | -6.23% | OK |
| e100k/o8192 | 31.5014 | 31.8281 | -33.37% | +1.04% | 24.740 | 23.411 | -5.37% | OK |
| e10k/o1024 | 2.6824 | 2.6880 | -14.12% | +0.21% | 20.591 | 19.153 | -6.99% | OK |
| e10k/o8192 | 2.7002 | 2.7070 | -13.79% | +0.25% | 20.584 | 19.272 | -6.37% | OK |
| e1k/o1024 | 0.3332 | 0.3384 | -10.94% | +1.56% | 20.148 | 19.012 | -5.64% | OK |
| e1k/o8192 | 0.3584 | 0.3588 | -5.57% | +0.12% | 20.331 | 18.964 | -6.72% | OK |

- Suite: trial 13 673.93 s → trial 15 636.95 s, ratio **0.9451** (-5.49%). That is ≤ 0.95 × trial 13, so the WIN row of
  TASK §2 applies.
- The suite is -9.50% vs oMLX MTP-off (703.78 s), which also clears the contract's WIN bar of ≥ 5% suite gain vs oMLX.
- **`regressions: none`**, with 0 integrity problems. The table matches the manager's adjudication in `T8-OUTCOME.md`
  exactly.

**Integrity cross-checks done by the script:**
- Both commits and trial 15's verdict match what TASK expects, and both trials are the full tier.
- For every cell of both trials, median(`ttft_s_samples`) equals the ledger `ttft_s`, and median(`tpot_ms_samples`)
  equals the ledger `tpot_ms`.
- The stored oMLX baseline sha256 equals trial 15's `baseline_sha256` (`582ee996…5a0`). The script only reads that
  protected file.
- TTFT vs oMLX recomputed from the baseline summary equals `cell_changes` to within 1e-6 on every cell.

**Ambiguity, resolved and recorded:**
- TASK says to compute from the `ttft_s_samples` medians, but the ledger rows carry only `tpot_ms_samples` and a median
  `ttft_s`.
- The raw `ttft_s_samples` are in each trial's judge-written `e2e.json`, which the row's `evidence` field points to:
  - `trials/native-prefill-full-attention-confirm-1/e2e.json`
  - `trials/native-decode-true-lookahead-a-full-1/e2e.json`
- The script takes the medians from those samples and asserts that they equal the ledger `ttft_s`. They do on all 12
  cell-trials, so the two readings agree.

## 4. Gate and negative control (step 4), saved in `gate.txt`

Both commands ran under `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`, at HEAD `1c733d2a`, at
2026-11-24T05:44:39Z.

```
$ PYTHONSAFEPATH=1 .venv/bin/python enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
native judge gate: commit 1c733d2a3769bdb344a0d1cb5577cbc2d7d77896; ledger rows 15; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 15 ADMITTED 1c733d2a3769bdb344a0d1cb5577cbc2d7d77896 at full tier: suite 636.95 s (-9.50% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
exit=0
$ ... --negative-control
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```

## 5. Copied evidence (step 5)

These are byte-identical copies, checked by sha256, from `campaigns/inkling2-native-m5ultra/evidence/t8-salvage/`:

- `runs/native-decode-true-lookahead-confirm/paired-ab.json` (sha256 `8304a4bf…97d4`), from `rung1/paired-ab.json`.
  - It holds the prior task's same-session paired AB BA AB BA AB samples: TPOT -6.45% at e1k and -5.89% at e100k, with
    every pair positive, and e1k TTFT median -0.18%.
- `runs/native-decode-true-lookahead-confirm/identity.json` (sha256 `d17303ca…f445`), from `rung1/identity.json`.
  - Tokens are identical to the tip on all identity prompts.
- `runs/native-decode-true-lookahead-confirm/loop-split.json` (sha256 `21233361…9e0`), from `loop-split.json`.
  - Per step of the P loop at e1k: `.item()` wait 1.72 ms, Python build 2.12 ms, `mx.async_eval` 16.17 ms (a synchronous
    encode), 20.06 ms in total.

## 6. Smoke (the worker's standing rule, run on the merged tree)

**Shared-venv smoke:**
- `python -m enginetailor.smoke` exits 1 (`smoke.txt`).
- The shared `.venv` is Xcode's stdlib-only Python 3.9, so it has no torch, mlx or tomllib.
- The same command on the untouched base `be1dfb80`, extracted with `git archive` into `$TMPDIR`, also exits 1
  (`smoke-base.txt`).
- The FAIL/SKIP set and the output tail are **identical** to the base. That makes the failure a property of the
  environment, not of this change, matching the prior task's report.
- The venv was not repaired, because workers must not modify it.

**Other smoke checks, both passing:**
- Lane smoke `python -m enginetailor.models.inkling2.smoke`: `SMOKE PASS: inkling2 lane arms=3 prompts=3
  suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48` (`lane-smoke-venv.txt`).
- Under the bundled oMLX interpreter (`native.python_env()`, mlx 0.32.4), the changed `enginetailor.models.inkling2.native`
  and `vendor.model_impl` import cleanly, with no weights loaded, and the `generate` signature is unchanged
  (`import-check-mlx.txt`).

## 7. Mechanism, hypothesis and recipes (from the prior task, not re-measured here)

- **Measured (prior task):** each decode step is bound by host encoding, and `mx.async_eval` is about 80% of the step.
- **Mechanism (prior task):** the P loop read `tok_arr.item()` before building step t+1, so the host sat idle through the
  GPU tail of step t. T builds step t+1 from the lazy argmax and submits it before `.item()`.
- **Inferred (T8-OUTCOME):** the next lever is fewer primitives per step, about 4280 primitives at about 3.8 µs each.
  Deeper lookahead cannot help.
- **`mlx-lazy-node-construction-is-not-submission` = HELD.** Building the lazy argmax node did not by itself move the
  submission boundary. The gain came only from explicitly submitting step t+1 with `mx.async_eval` before the host
  read token t.
  - The loop split shows that the submission is a synchronous encode on the critical path, which is the recipe's point
    that construction and submission are separate boundaries.
  - The judge measured the gain at the full tier.
- **`metal-profiler-enablement-needs-recorded-device-evidence` = NOT_APPLICABLE.** No profiler was enabled and no device
  profile was used for attribution.
- **`decode-attention-at-floor-plus-math` = NOT_APPLICABLE.** The decode attention kernel was not touched.

**Variants:** this task has none. The only candidate is the prior task's `VERDICT candidate T` docstring, already in
`native.py` at `1c733d2a`.

## 8. Skills, wiki and scope

- **Skills used:** `skills/enginetailor-acceptance/SKILL.md`, to read the gate as the sole authority and to keep the
  teacher-forced "recorded only" check separate from the admission check.
- **Not applicable:** the profiling, measurement-design and Metal-profile skills, the Metal KernelWiki query and the ANE
  skill. No lever was chosen and nothing was measured, as TASK §3 requires for a confirmation task.
- **Recipe ids consulted:** the three listed in TASK `recipe_ids`.
- **Wiki page ids:** none.
- **Vendor and package:** no vendor edits. The runtime is mlx 0.32.4 inside the oMLX 0.8.2 bundle, as pinned in the intake.
- **Boundaries kept:**
  - No source edits and no commits.
  - No model loads and no judge requests.
  - `omlx-server` was not started, and nothing was installed.
  - Protected files (the baselines and `judge.json`) were only read.
  - The oracle, gate and judge were not touched.
- **Artifacts:** RESULT.md and `runs/**` are left untracked.

TASK-DONE native-decode-true-lookahead-confirm

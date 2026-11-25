---
slug: native-verify-glue-fusion-exact-b-confirm
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 360.95
metric_after: 351.90
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: f5538fb08846688eb85ec3ed68a2a79c993d9507
judge_trial: 47
reference_trial: 48
recipe_outcomes: none
direction_id: native-verify-dispatch-overhead
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On Inkling-2-Mini / M5 Ultra, the exact XGATE (attention output gate in verify pass 2) and LTAIL (loop-message tail in two launches) rungs at commit f5538fb0 are judge-ADMITTED at 351.90 s (trial 47, semantic PASS, 0 garbled, -50.00% vs oMLX MTP-off). Against the pre-registered same-host reference R' (trial 48, a0d621d8, ADMITTED 358.39 s), every cell has TTFT 0.9923..1.0041 x R' and TPOT -1.26..-2.85%, so the rule decides INTEGRATE f5538fb0
direction_evidence: RESULT.md,runs/native-verify-glue-fusion-exact-b-confirm/judge-rows.json,runs/native-verify-glue-fusion-exact-b-confirm/regression-check.json,runs/native-verify-glue-fusion-exact-b-confirm/gate.txt
direction_reopen_trigger:
summary: HEAD fast-forwarded from a0d621d8 to judge-admitted f5538fb0. The committed prereg script (C = trial 47, R' = trial 48) prints decision INTEGRATE f5538fb0, matching the manager's prereg-glue-fusion-b-result.json in every field to within 0.01% (T 6/6, P 6/6). gate_native_judge prints GATE PASS and CONTROL PASS. Suite 360.95 s (trial 45) -> 351.90 s (trial 47), or -1.81% vs R', misses the unchanged 342.90 s WIN bar, so the class is ENABLE
---

# native-verify-glue-fusion-exact-b-confirm: integrate judge-admitted commit f5538fb0 (no new trial)

## Conclusion

**ENABLE `f5538fb0`.** This was a confirmation task. I made no source edits and no commits. I loaded no model and
submitted no judge request. HEAD was fast-forwarded to the admitted commit. The pre-registered rule was then applied
mechanically to trusted evidence that already existed.

| check | result |
|---|---|
| `git rev-parse HEAD` | `f5538fb08846688eb85ec3ed68a2a79c993d9507` ✔ |
| committed prereg script decision | `INTEGRATE f5538fb0` ✔, equal to the manager's result. All numbers agree to 0 (tolerance 0.01%) |
| R′ usable (trial 48) | measured, ADMITTED, 358.39 s, −0.71% vs 360.95 s (inside the 3% band) ✔ |
| T: TTFT(C) ≤ 1.02 × TTFT(R′) | 6/6 ✔ (0.9923–1.0041×) |
| P: TPOT(C) ≤ TPOT(R′) | 6/6 ✔ (−1.26 … −2.85%) |
| judge admission of trial 47 vs oMLX MTP-off | ADMITTED. Every cell's TTFT is −28.28 … −48.46%, far inside the +2% bar. Suite −50.00% |
| `gate_native_judge` | **GATE PASS** |
| `gate_native_judge --negative-control` | **CONTROL PASS** (5/5 perturbed copies convicted) |
| WIN bar: suite ≤ 342.90 s | ✘ (351.90 s), so the class is ENABLE, not WIN |

**ENABLE sentence:** this integrates the exact XGATE (pass-2 epilogue) and LTAIL (loop-message tail) rungs. They cut verify
primitives from 1883 to 1691, keep outputs token-identical to the base, and were judged −2.51% vs R (trial 45) and −1.81% vs
the same-host re-measure R′ (trial 48).

- **Suite:** trial 45 (R) 360.95 s → trial 47 (C) 351.90 s, which is **−2.51%**.
- **Same-host reference:** trial 48 (R′) is 358.39 s, so C is **−1.81%** vs R′.
- **vs oMLX MTP-off:** the baseline is 703.78 s, so C is **−50.00%**.

## 1. Fast-forward (step 1)

- `git merge --ff-only f5538fb08846688eb85ec3ed68a2a79c993d9507`: `Updating a0d621d8..f5538fb0`, `Fast-forward`.
  - Git also printed a non-fatal `Unable to create '.../.git/packed-refs.lock': Operation not permitted`, which comes from
    the sandboxed shared `.git`.
  - The branch ref and the worktree both moved. `git status` is clean apart from the dispatch dotfiles, and `git log` shows
    `f5538fb0` at HEAD.
- `git rev-parse HEAD` printed `f5538fb08846688eb85ec3ed68a2a79c993d9507`.
- The commits from the base, `a0d621d8..f5538fb0`:
  - `97cdec70` R1a `RUNTIME_G_XGATE`;
  - `efb33a73` R2 `RUNTIME_G_LTAIL`;
  - `f5538fb0` R3 `RUNTIME_G_XSTACK`, REJECTED and default OFF.
- The diff touches `enginetailor/models/inkling2/vendor/kernels.py` (+316) and `vendor/model_impl.py` (+139, −9).
  - Both files are inside `source_change_paths`.
  - Each rung carries its VERDICT docstring (`model_impl.py:1372`, `:1397`, `:1424`) and a module-level kill switch.
  - Setting `RUNTIME_G_XGATE` or `RUNTIME_G_LTAIL` to False restores the base path. `RUNTIME_G_XSTACK` is already False.
- Trial 45's commit `76b1accb` and the base `a0d621d8` have the same tree, `cfeab65f…`. So R (trial 45) and R′ (trial 48)
  measured the same code.

## 2. Judge rows (step 2)

`runs/native-verify-glue-fusion-exact-b-confirm/judge-rows.json` holds the verbatim ledger rows of trials 45, 47 and 48. They
come from `~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl` (48 rows), selected by the `trial` field.

| trial | round | candidate_commit | tier | status | verdict | suite (s) | semantic | garbled |
|---|---|---|---|---|---|---|---|---|
| 45 (R) | `native-verify-glue-fusion-exact-a-full-1` | `76b1accb6f5c…` (tree == `a0d621d8`) | full | measured | ADMITTED | 360.95 | PASS 7/7 | 0 |
| 47 (C) | `native-verify-glue-fusion-exact-b-full-1` | `f5538fb08846…` | full | measured | ADMITTED | 351.90 | PASS 7/7 | 0 |
| 48 (R′) | `manager-ref-a0d621d8-1` | `a0d621d8195a…` | full | measured | ADMITTED | 358.39 | PASS 7/7 | 0 |

## 3. Pre-registered rule (step 2, script)

- **Rule:** `campaigns/inkling2-native-m5ultra/evidence/PREREG-glue-fusion-b-reference-20261125T1550Z.md`, committed
  `833d90d1` before R′ existed.
- **Command:**
  `python3 -I …/evidence/prereg-glue-fusion-b-apply.py runs/native-verify-glue-fusion-exact-b-confirm/regression-check.json`.
  It exited 0.
- **Comparison with the manager's result:** I compared the output recursively with
  `evidence/prereg-glue-fusion-b-result.json`. The decision is equal (`INTEGRATE f5538fb0`) and I found **0 mismatches**: every
  number agrees within 0.01% relative, and in fact they are identical.

| cell | TTFT C (s) | TTFT R′ (s) | C / R′ | T | TPOT C (ms) | TPOT R′ (ms) | C vs R′ | P | TTFT C vs oMLX | R′ vs t45 TTFT / TPOT (recorded only) |
|---|---|---|---|---|---|---|---|---|---|---|
| e1k/o1024 | 0.2535 | 0.2555 | 0.9923 | ✔ | 10.446 | 10.753 | −2.85% | ✔ | −33.28% | +3.36% / −0.35% |
| e1k/o8192 | 0.2725 | 0.2727 | 0.9993 | ✔ | 10.115 | 10.399 | −2.74% | ✔ | −28.28% | −0.40% / −0.72% |
| e10k/o1024 | 1.9573 | 1.9521 | 1.0027 | ✔ | 10.965 | 11.278 | −2.78% | ✔ | −37.47% | −0.37% / −0.84% |
| e10k/o8192 | 1.9783 | 1.9702 | 1.0041 | ✔ | 9.374 | 9.645 | −2.80% | ✔ | −37.00% | −0.51% / −0.70% |
| e100k/o1024 | 24.6319 | 24.5554 | 1.0031 | ✔ | 13.504 | 13.720 | −1.57% | ✔ | −48.46% | −0.31% / −0.69% |
| e100k/o8192 | 24.6562 | 24.5606 | 1.0039 | ✔ | 12.551 | 12.711 | −1.26% | ✔ | −48.39% | −0.35% / −0.87% |

- T holds in 6/6 cells and P holds in 6/6. **`regressions: none`.**
- **The e1k/o1024 cell that blocked integration:** trial 47 measured 1.0256 × trial 45. Against R′ it is 0.9923×.
- **Recorded, not rule input:** R′ re-measured the same tree as trial 45.
  - Its e1k/o1024 TTFT is +3.36% vs trial 45, while the other five cells move −0.31 … −0.51%.
  - This confirms that trial 45's e1k/o1024 median (247.2 ms) was a low draw, as the prereg anticipated.

## 4. Gate and control (step 3), `gate.txt`

Both commands ran under the shared lock (`orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`), on HEAD
`f5538fb0`.

```
$ PYTHONSAFEPATH=1 .../.venv/bin/python .../gate_native_judge.py --runtime-worktree .
native judge gate: commit f5538fb08846688eb85ec3ed68a2a79c993d9507; ledger rows 48; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 47 ADMITTED f5538fb08846688eb85ec3ed68a2a79c993d9507 at full tier: suite 351.90 s (-50.00% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
rc=0

$ PYTHONSAFEPATH=1 .../.venv/bin/python .../gate_native_judge.py --runtime-worktree . --negative-control
native judge gate: commit f5538fb08846688eb85ec3ed68a2a79c993d9507; ledger rows 48; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
rc=0
```

## 5. Verdict (TASK §2 table)

| condition | result |
|---|---|
| gate PASS | ✔ |
| control PASS | ✔ |
| script decision `INTEGRATE f5538fb0`, agreeing with the manager's result | ✔ |

The verdict is **ENABLE**, with `default_on: true`, `win_bar_met: false`, `strategic_merge: true` and `regressions: none`. The
direction outcome is `TESTED_WIN` / `MEASURED_WIN`. The WIN bar (suite ≤ 342.90 s) is unchanged and is not met by 351.90 s.
Rollback is to set `model_impl.RUNTIME_G_XGATE = False` and/or `RUNTIME_G_LTAIL = False`.

## 6. Smoke (the standing worker rule, run on the merged tree)

**Shared-venv smoke:**
- `python -m enginetailor.smoke` exits 1 (`smoke.txt`).
- The shared `.venv` is a stdlib-only Python 3.9.6: no torch, mlx, numpy, `tomllib` or `itertools.pairwise`.
- The same command on the untouched base `a0d621d8`, extracted with `git archive` into `$TMPDIR`, also exits 1
  (`smoke-base.txt`).
- The sorted FAIL/SKIP set and the 20-line output tail are **identical** to the base, so the failure is a property of the
  environment, not of this change.
- This matches `native-verify-attention-exact-confirm` and `native-decode-true-lookahead-confirm`.
- I did not repair the venv, because workers must not modify it.

**Other smoke checks, both passing:**
- Lane smoke `python -m enginetailor.models.inkling2.smoke`: `SMOKE PASS: inkling2 lane arms=3 prompts=3
  suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48` (`lane-smoke-venv.txt`).
- Under the bundled oMLX interpreter (`native.python_env()`, mlx 0.32.4), `native`, `vendor.model_impl` and `vendor.kernels`
  import cleanly with no weights loaded (`import-check-mlx.txt`).
  - The `native.generate` signature is unchanged, because `native.py` is not in the diff.
  - The switches read `RUNTIME_G_XGATE=True`, `RUNTIME_G_LTAIL=True` and `RUNTIME_G_XSTACK=False`.

## 7. Evidence paths

- `runs/native-verify-glue-fusion-exact-b-confirm/judge-rows.json`: ledger rows 45, 47 and 48.
- `runs/native-verify-glue-fusion-exact-b-confirm/regression-check.json`: the committed prereg script's output.
- `runs/native-verify-glue-fusion-exact-b-confirm/gate.txt`: gate and control output.
- Smoke checks, in `runs/native-verify-glue-fusion-exact-b-confirm/`: `smoke.txt`, `smoke-base.txt`, `lane-smoke-venv.txt`
  and `import-check-mlx.txt`.
- Judge evidence:
  `~/Research/inkling2-native-judge-evidence/trials/{native-verify-glue-fusion-exact-a-full-1,native-verify-glue-fusion-exact-b-full-1,manager-ref-a0d621d8-1}/`.
- Prereg documents, in `campaigns/inkling2-native-m5ultra/evidence/`: `PREREG-glue-fusion-b-reference-20261125T1550Z.md`,
  `prereg-glue-fusion-b-apply.py` and `prereg-glue-fusion-b-result.json`.
- Candidate task evidence, the source of the 1883 → 1691 primitive count and the token-identity claim:
  `runs/native-verify-glue-fusion-exact-b/RESULT.md` and `evidence/` in the main checkout.

## 8. Skills, wiki and scope

- **Skills used:** `skills/enginetailor-acceptance/SKILL.md`.
  - It is the reason the gate is read as the sole acceptance authority.
  - It is also the reason the teacher-forced `native_gate` check, which is "recorded only", is kept separate from admission.
  - It frames the e1k/o1024 question as a miscalibrated-reference problem, a low reference draw, rather than a broken
    candidate.
- **Not applicable:** the profiling, measurement-design and Metal-profile skills, the Metal KernelWiki query and the ANE
  skill. TASK §3 forbids levers, model loads and judge requests in a confirmation task, so nothing new was measured.
- **Recipes:** none (`recipe_ids: none`, so `recipe_outcomes: none`). **Wiki page ids:** none.
- **Variants:** none were created. The commit's own rungs carry their VERDICT docstrings: XGATE and LTAIL are candidate
  default ON, and XSTACK is REJECTED default OFF.
- **Package/commit:** in-repo vendored code only (`enginetailor/models/inkling2/vendor/`), at `f5538fb0`. Runtime is MLX 0.32.4
  from the bundled oMLX 0.8.2 interpreter. No third-party dependency was added.
- **Boundaries kept:** no source edits and no commits. No oracle, gate, harness or protected-file edits. No installs, no
  `omlx-server` and no pushes. RESULT.md and `runs/**` stay untracked.
- **Ambiguity:** none. `.task-contract.json` has no warnings, and the benchmark command was not run because TASK §1/§3 forbid
  judge requests.

TASK-DONE native-verify-glue-fusion-exact-b-confirm

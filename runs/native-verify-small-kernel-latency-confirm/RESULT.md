---
slug: native-verify-small-kernel-latency-confirm
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 310.83
metric_after: 305.91
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: 50ddec91b9845aae143f5b2fa3e40d31bcb95009
judge_trials: "64 ADMITTED 310.83 s (R, 6af2659d, tree == 8b5661da); 66 ADMITTED 305.91 s (C, 50ddec91); 67 ADMITTED 312.22 s (R', 8b5661da, round manager-ref-8b5661da-1); no new trial submitted"
recipe_outcomes: none
direction_id: native-verify-small-kernel-latency
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Pre-registered same-host rule (PREREG-small-kernel-reference-20261126T0850Z.md, committed 3532f741 before R' existed) applied by the committed prereg-small-kernel-apply.py: per prompt length TTFT sum(66)/R' = e1k 1.0115, e10k 1.0137, e100k 1.0178 (all <= 1.02) and every cell TPOT(66) below R' (-1.72 .. -3.28 %); decision INTEGRATE 50ddec91, identical to the manager's result (44/44 numbers agree exactly). Gate PASS (trial 66 ADMITTED full tier, semantic PASS, 0 garbled), control PASS."
direction_evidence: RESULT.md,runs/native-verify-small-kernel-latency-confirm/judge-rows.json,runs/native-verify-small-kernel-latency-confirm/regression-check.json,runs/native-verify-small-kernel-latency-confirm/gate.txt
summary: "Confirmation only: HEAD fast-forwarded to 50ddec91 (nothing committed, no source edits, no model load, no judge request). The committed pre-registered script returns INTEGRATE 50ddec91, matching the manager's output exactly on every number; the native judge gate prints GATE PASS (trial 66, 305.91 s, -1.58 % vs R 310.83 s) and its negative control prints CONTROL PASS. ENABLE, default-on via RUNTIME_V_LM_PERM / RUNTIME_V_ATTNRES_REGS / RUNTIME_V_ROUTER_W16; original WIN bar (<= 295.29 s) not met."
---

# RESULT native-verify-small-kernel-latency-confirm — ENABLE (integrate 50ddec91)

**Integration value (ENABLE sentence).** This integrates three exact small-kernel rungs of the decode / exact verify
(permuted loop-mix down lanes `RUNTIME_V_LM_PERM`, attn_res register variant `RUNTIME_V_ATTNRES_REGS`, BF16-transport
router `RUNTIME_V_ROUTER_W16`; each passed its pre-registered paired rule 5/5), token-identical to the base, judged
-1.58% vs R with every cell TPOT below R.

## Conclusions first

| item | value |
|---|---|
| candidate | `50ddec91b9845aae143f5b2fa3e40d31bcb95009` (HEAD after `git merge --ff-only`; nothing committed) |
| base | `8b5661da7734727ee849b15e41ea3af41ca36002` (`.task-base`; 50ddec91 descends from it, 4 commits, 2 files) |
| script decision | **`INTEGRATE 50ddec91`** — equal to the manager's `prereg-small-kernel-result.json` |
| numeric agreement | 44/44 numeric fields identical (max relative difference 0.0, bar 0.01%) |
| gate | **GATE PASS** — trial 66 ADMITTED full tier, suite 305.91 s (-56.53% vs oMLX MTP-off 703.78 s), semantic PASS, 0 garbled |
| negative control | **CONTROL PASS** — 5/5 perturbed copies of the judge evidence convicted |
| suite (primary metric) | 310.83 s (trial 64, R) -> **305.91 s** (trial 66, C): **-1.58%**; vs R' (trial 67, 312.22 s): -2.02% |
| WIN bar of the original task | <= 295.29 s — **not met** (unchanged) |
| verdict | **ENABLE**, default_on true, win_bar_met false, strategic_merge true |

## Steps performed

1. `git merge --ff-only 50ddec91b9845aae143f5b2fa3e40d31bcb95009` -> fast-forward `8b5661da..50ddec91`
   (`kernels.py` +243/-, `model_impl.py` +98/-). `git rev-parse HEAD` = `50ddec91b9845aae143f5b2fa3e40d31bcb95009`;
   branch ref `refs/heads/task/native-verify-small-kernel-latency-confirm` points to it; tree clean. Git printed
   `error: Unable to create '.../EngineTailor-internal/.git/packed-refs.lock': Operation not permitted`. That was a
   sandbox refusal to touch the shared checkout's packed-refs. The branch ref and HEAD were updated (verified above).
   Nothing committed.
2. `python3 -I .../evidence/prereg-small-kernel-apply.py runs/native-verify-small-kernel-latency-confirm/regression-check.json`
   (script read first; committed in `3532f741`, read-only against the ledger). Output compared field-by-field to
   `evidence/prereg-small-kernel-result.json`: same keys, same booleans, same decision, every number identical.
   Ledger rows of trials 64, 66 and round `manager-ref-8b5661da-1` (= trial 67) copied to `judge-rows.json`.
3. Gate and control (`gate_native_judge.py --runtime-worktree .`, and `--negative-control`), each under
   `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`, output in `gate.txt`. A first attempt at 09:14:28Z
   did not execute (my zsh wrapper variable was not word-split, `env` exit 127). It was rerun correctly at 09:14:39Z and
   `gate.txt` overwritten. The file holds only the real runs.
4. RESULT.md, front-matter check, round handoff record, marker, `worker_handoff`.

## Pre-registered rule — per prompt length (TTFT sum o1024 + o8192, medians; C = trial 66, R' = trial 67)

| prompt | TTFT sum C (s) | TTFT sum R' (s) | C / R' | bar | T | R' vs trial 64 (recorded only) |
|---|---|---|---|---|---|---|
| e1k | 0.53177 | 0.52573 | 1.0115 | <= 1.02 | true | -0.91% |
| e10k | 4.00484 | 3.95070 | 1.0137 | <= 1.02 | true | +0.07% |
| e100k | 50.29677 | 49.41601 | 1.0178 | <= 1.02 | true | +0.35% |

## Pre-registered rule — per cell (TPOT median, C = trial 66, R' = trial 67)

| cell | TPOT C (ms) | TPOT R' (ms) | change | P | R' vs 64 TTFT | R' vs 64 TPOT |
|---|---|---|---|---|---|---|
| e100k/o1024 | 11.3670 | 11.5663 | -1.72% | true | +0.19% | -0.30% |
| e100k/o8192 | 10.5181 | 10.8157 | -2.75% | true | +0.52% | +1.04% |
| e10k/o1024 | 9.1012 | 9.4099 | -3.28% | true | -0.24% | +0.17% |
| e10k/o8192 | 7.9562 | 8.1867 | -2.82% | true | +0.37% | +0.40% |
| e1k/o1024 | 8.8041 | 9.0808 | -3.05% | true | -0.85% | +0.30% |
| e1k/o8192 | 8.5224 | 8.7712 | -2.84% | true | -0.98% | -0.09% |

R' usable: ledger row `measured`, `ADMITTED`, tier `full`, commit `8b5661da`, suite 312.22 s within 3% of 310.83 s.
T holds 3/3 and P holds 6/6, so the decision is `INTEGRATE 50ddec91`.

**Honest reading (measured fact vs inference).** R' did not reproduce the slow e100k level that the parent worker's
08:38–08:45Z A/B measured (about +2.07%). R' e100k is +0.35% vs trial 64, so C passes at e100k with a 0.22-point
margin, not because R' read slow. The attribution of C's e100k TTFT to host drift rests on two things. First, the parent
worker's interleaved same-session A/B measured e100k TTFT base 25.132 s vs HEAD 25.118 s (-0.05%). Second, the diff does
not reach the judged prefill: R1/R3 touch only decode / exact-verify branches, and R2's register variant is taken only
for <= 8 rows, while judged prefill chunks are 1023–2048 rows. Both are inherited evidence that I did not re-measure. The
exact-tip final qualification re-measures e100k TTFT on the integrated tip.

## Judge ledger rows (from `judge-rows.json`)

| trial | round | commit | tier | status | verdict | suite (s) | vs oMLX | semantic | garbled | utc |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | native-verify-attention-e100k-a-full-1 | 6af2659d | full | measured | ADMITTED | 310.83 | -55.83% | PASS | 0 | 2026-11-26T05:06:29Z |
| 66 | native-verify-small-kernel-latency-b-full-1 | 50ddec91 | full | measured | ADMITTED | 305.91 | -56.53% | PASS | 0 | 2026-11-26T08:17:12Z |
| 67 | manager-ref-8b5661da-1 | 8b5661da | full | measured | ADMITTED | 312.22 | -55.64% | PASS | 0 | 2026-11-26T08:50:44Z |

Trial 66 semantic line: `SEMANTIC PASS: faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6`.
Per-cell TTFT change vs the oMLX MTP-off baseline (ledger `cell_changes`, fractions): -27.4% (e1k/o8192) .. -47.4%
(e100k/o1024) in all six cells, so no cell sits above the 2% bar.
Peak footprint 43.4 GB during e2e, 75.01 GB during semantic (ceiling 84 GB).

The in-trial teacher-forced `native_gate` and its control read `ABORTED` (swap-growth `MemoryError`) in **all three**
rows (64, 66 and 67). Under the workload contract these are "recorded only", not admission inputs. Admission is semantic
PASS and 0 garbled. This is a property of the judge on this host, identical for R, C and R', and not a candidate effect.

## Gate and control output (`runs/native-verify-small-kernel-latency-confirm/gate.txt`)

### gate exit=0

```
native judge gate: commit 50ddec91b9845aae143f5b2fa3e40d31bcb95009; ledger rows 67; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 66 ADMITTED 50ddec91b9845aae143f5b2fa3e40d31bcb95009 at full tier: suite 305.91 s (-56.53% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
```

### control exit=0

```
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
```

## Smoke

- Global `python -m enginetailor.smoke`: exits 2 at the import step. All 31 FAIL lines are `No module named 'torch'` in the
  shared MLX venv, and no other failure class appears. This is the environment-only fact recorded in
  `campaigns/inkling2-native-m5ultra/PLAN.md:1173` and by `native-verify-lmhead-screen-confirm`. Nothing was installed.
- Lane smoke `python -m enginetailor.models.inkling2.smoke`: **SMOKE PASS**
  (`inkling2 lane arms=3 prompts=3 suite=inkling2-prompts.json ids=p1024,p4096,p16384 oracle=pinned apps=48`; CPU only,
  no weights).
- An in-memory `compile()` of the two changed files (`vendor/kernels.py`, `vendor/model_impl.py`) is OK. `py_compile`
  could not write its cache directory under the sandbox, and `pytest` is absent from the frozen venv (not installed).
  Neither is a candidate fault.
- All logs are in `runs/native-verify-small-kernel-latency-confirm/smoke.txt`.

## Variants

No new variant. The only code is the parent task's commits `5849643d..50ddec91` (R0 substrate with switches off; R1
`RUNTIME_V_LM_PERM`, R2 `RUNTIME_V_ATTNRES_REGS`, R3 `RUNTIME_V_ROUTER_W16`, each default on). Their VERDICT docstrings
were written by `native-verify-small-kernel-latency-a/-b` (`VERDICT PASS, default ON` for R1/R2/R3; one sibling
permutation variant stays `VERDICT NOT RUN (default off)`). This task changed no source.

## Evidence paths

- `runs/native-verify-small-kernel-latency-confirm/regression-check.json` — committed script output (this run)
- `runs/native-verify-small-kernel-latency-confirm/judge-rows.json` — ledger rows of trials 64, 66, 67
- `runs/native-verify-small-kernel-latency-confirm/gate.txt` — gate + negative control
- `runs/native-verify-small-kernel-latency-confirm/smoke.txt` — global smoke, lane smoke, compile check
- Inputs (read only): `/Users/infini-studio/Research/EngineTailor-internal/campaigns/inkling2-native-m5ultra/evidence/{PREREG-small-kernel-reference-20261126T0850Z.md,prereg-small-kernel-apply.py,prereg-small-kernel-result.json}`,
  `~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl`, trial evidence dirs under
  `~/Research/inkling2-native-judge-evidence/trials/`
- Parent evidence: `runs/native-verify-small-kernel-latency-b/` (archive in the main checkout)

## Skills, recipes, wiki

- Skills used: `skills/enginetailor-acceptance/SKILL.md`. It frames the acceptance decision as broken candidate vs
  miscalibrated bar. The parent's STOP was a reference-drift bar (e100k TTFT 1.0214 x trial 64), resolved here by the
  pre-registered same-host reference R'. That reference cleared but did not itself read slow; see Honest reading above.
- Recipe ids: none (TASK `recipe_ids` is empty; `recipe_outcomes: none`).
- Metal KernelWiki: not queried. This is a confirmation task with no kernel lever, no profiling and no hypothesis to test
  (TASK.md §3 forbids source edits, model loads and judge requests). The profiling and measurement-design skills were not
  needed for the same reason.

## Contract notes

- `.task-contract.json` `warnings: []`. No legacy-contract ambiguity. `precision: mlx_affine_q4_mixed_bf16` is the
  closest registered name for the NVFP4/MXFP8 + BF16 layout, as recorded in the intake risks; I copied it unchanged.
- The contract's benchmark command (a judge request) was **not** run. TASK.md §1/§3 make this a no-trial confirm: "no
  judge requests". The registered `repeats: 3` are trial 66's three samples per cell, already in the ledger.

## Boundaries honored

No source edits, no commits, no model loads, no judge requests, no `omlx-server`, no installs, no pushes, no sudo, no
protected file touched (baselines and `judge.json` only read indirectly by the gate). RESULT.md and `runs/**` left
untracked and ignored.

## Next decision (for the manager)

Integrate `50ddec91` into the campaign lane (automated integration policy). Per the pre-registration, the next unit uses
**R := trial 66**. The exact-tip final qualification should compare its e100k TTFT with trials 64 (49.242 s sum) and 67
(49.416 s sum). The original task's WIN bar (<= 295.29 s) remains unmet, so the next suite gain must come from another
direction.

TASK-DONE native-verify-small-kernel-latency-confirm

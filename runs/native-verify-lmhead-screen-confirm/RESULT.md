---
slug: native-verify-lmhead-screen-confirm
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 320.42
metric_after: 318.12
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
candidate_commit: fa92518e28b677f422f8a633ee0b0e730d8fd5af
judge_trials: "59 ADMITTED 320.42 s (R, 3b7c0bc2); 61 ADMITTED 318.12 s (C, fa92518e); 62 ADMITTED 321.93 s (R', 3b7c0bc2, round manager-ref-3b7c0bc2-1); no new trial submitted"
recipe_outcomes: none
direction_id: native-verify-lmhead-screen
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Pre-registered same-host rule (PREREG-lmhead-screen-reference-20261126T0400Z.md, committed a145962b before R' existed) applied by the committed prereg-lmhead-screen-apply.py: per prompt length TTFT sum(61)/R' = e1k 1.0036, e10k 1.0070, e100k 1.0050 (all <= 1.02) and every cell TPOT(61) below R' (-0.75 .. -2.14 %); decision INTEGRATE fa92518e, identical to the manager's result (all numbers agree < 0.01 %). Gate PASS (trial 61 ADMITTED full tier, semantic PASS, 0 garbled), control PASS."
direction_evidence: RESULT.md,runs/native-verify-lmhead-screen-confirm/judge-rows.json,runs/native-verify-lmhead-screen-confirm/regression-check.json,runs/native-verify-lmhead-screen-confirm/gate.txt
summary: "Confirmation only: HEAD fast-forwarded to fa92518e (nothing committed, no source edits, no model load, no judge request). The committed pre-registered script returns INTEGRATE fa92518e, matching the manager's output to < 0.01 % on every number; the native judge gate prints GATE PASS (trial 61, 318.12 s, -0.72 % vs R 320.42 s) and its negative control prints CONTROL PASS. ENABLE, default-on via RUNTIME_V_HEAD_SCREEN; original WIN bar (<= 304.40 s) not met."
---

# RESULT native-verify-lmhead-screen-confirm — ENABLE (integrate fa92518e)

**Integration value (ENABLE sentence).** This integrates the certified q8 screen of the exact verify's lm_head argmax
(`RUNTIME_V_HEAD_SCREEN`; head chain 1092.5 -> 510.5 us; token-identical to the base, 0 certificate failures on 48,708
checked rows), judged -0.72% vs R with every cell TPOT below R.

## Conclusions first

| item | value |
|---|---|
| candidate | `fa92518e28b677f422f8a633ee0b0e730d8fd5af` (HEAD after `git merge --ff-only`; nothing committed) |
| pre-registered decision (my run) | **`INTEGRATE fa92518e`** |
| manager's decision (`evidence/prereg-lmhead-screen-result.json`) | `INTEGRATE fa92518e` — every field agrees, max relative difference < 0.01 % (0 mismatches) |
| gate | **GATE PASS** — trial 61 ADMITTED, full tier, 318.12 s (-54.80 % vs oMLX MTP-off), semantic PASS, 0 garbled |
| negative control | **CONTROL PASS** — 5/5 perturbed copies convicted |
| suite_request_latency_s | 320.42 s (trial 59, R) -> 318.12 s (trial 61, C) = **-0.72 %**; R' (trial 62) 321.93 s |
| original WIN bar (<= 304.40 s) | not met (`win_bar_met: false`) |
| verdict | **ENABLE**, `default_on: true`, `strategic_merge: true`, `regressions: none` |

The condition table in TASK.md §2 is satisfied in its first row: gate PASS, control PASS, and the script's decision is
`INTEGRATE fa92518e`, agreeing with the manager's result.

## Steps performed

1. `git merge --ff-only fa92518e28b677f422f8a633ee0b0e730d8fd5af` from base `3b7c0bc2` (ancestry checked first).
   `git rev-parse HEAD` = `fa92518e28b677f422f8a633ee0b0e730d8fd5af`; branch `task/native-verify-lmhead-screen-confirm`
   points there. Git printed a non-fatal `packed-refs.lock: Operation not permitted` warning on the shared repository
   (sandbox); the fast-forward and branch ref update completed. Diff vs base: `native.py` (+20/-), `vendor/kernels.py`
   (+397), `vendor/model_impl.py` (+145/-), `vendor/mtp_draft.py` (+10/-) — all inside the contract's
   `source_change_paths`, and none on a prefill/TTFT path (per the parent task's audit).
2. `python3 -I .../evidence/prereg-lmhead-screen-apply.py runs/native-verify-lmhead-screen-confirm/regression-check.json`
   (rc 0). Compared field-by-field against `.../evidence/prereg-lmhead-screen-result.json`: identical decision, no
   missing keys, no numeric difference above 1e-4 relative.
3. Ledger rows of trials 59, 61 and 62 (R', round `manager-ref-3b7c0bc2-1`) copied verbatim from
   `~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl` (62 rows) to
   `runs/native-verify-lmhead-screen-confirm/judge-rows.json`.
4. Gate and negative control run in the foreground under `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`;
   output in `runs/native-verify-lmhead-screen-confirm/gate.txt`.

## Pre-registered rule — per prompt length (TTFT sum, C = trial 61, R' = trial 62)

Rule: TTFT sum(61) <= 1.02 x R' for every prompt length.

| prompt | TTFT sum C (s) | TTFT sum R' (s) | ratio C/R' | T (<= 1.02) | R' vs trial 59 |
|---|---:|---:|---:|:---:|---:|
| e1k | 0.53532 | 0.53338 | 1.0036 | true | +1.90 % |
| e10k | 3.97105 | 3.94345 | 1.0070 | true | +0.06 % |
| e100k | 49.49909 | 49.25511 | 1.0050 | true | -0.13 % |

The e1k miss in the parent task (1.0227 x trial 59) was host drift in the reference, not the candidate: R' re-measured
on the same host reads e1k TTFT +1.90 % above trial 59, and C sits at 1.0036 x R'.

## Pre-registered rule — per cell (TPOT, C = trial 61, R' = trial 62)

Rule: TPOT(61) <= TPOT(R') in every cell.

| cell | TPOT C (ms) | TPOT R' (ms) | change | P | R' TTFT vs t59 | R' TPOT vs t59 |
|---|---:|---:|---:|:---:|---:|---:|
| e1k/o1024 | 9.1984 | 9.3589 | -1.72 % | true | +2.11 % | +0.72 % |
| e1k/o8192 | 8.8520 | 9.0453 | -2.14 % | true | +1.70 % | +0.49 % |
| e10k/o1024 | 9.5104 | 9.6829 | -1.78 % | true | -0.04 % | +0.81 % |
| e10k/o8192 | 8.2649 | 8.4127 | -1.76 % | true | +0.16 % | +0.40 % |
| e100k/o1024 | 12.1867 | 12.2786 | -0.75 % | true | -0.05 % | +0.53 % |
| e100k/o8192 | 11.2722 | 11.3758 | -0.91 % | true | -0.20 % | +0.76 % |

R' usable: true (trial 62, suite 321.93 s). Decision: **`INTEGRATE fa92518e`**.

## Judge ledger rows (from `judge-rows.json`)

| trial | round | commit | verdict | tier | suite (s) | vs oMLX MTP-off | semantic | garbled | utc |
|---:|---|---|---|---|---:|---:|---|---:|---|
| 59 | native-s4-floor-reanchor-a-full-1 | 3b7c0bc2 | ADMITTED | full | 320.42 | -54.47 % | PASS | 0 | 2026-11-26T01:18:00Z |
| 61 | native-verify-lmhead-screen-a-full-1 | fa92518e | ADMITTED | full | 318.12 | -54.80 % | PASS | 0 | 2026-11-26T03:21:01Z |
| 62 | manager-ref-3b7c0bc2-1 | 3b7c0bc2 | ADMITTED | full | 321.93 | -54.26 % | PASS | 0 | 2026-11-26T03:54:25Z |

## Gate and control output (`runs/native-verify-lmhead-screen-confirm/gate.txt`)

```
native judge gate: commit fa92518e28b677f422f8a633ee0b0e730d8fd5af; ledger rows 62; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 61 ADMITTED fa92518e28b677f422f8a633ee0b0e730d8fd5af at full tier: suite 318.12 s (-54.80% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
### gate rc=0
native judge gate: commit fa92518e28b677f422f8a633ee0b0e730d8fd5af; ledger rows 62; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
### control rc=0
```

## Smoke

- Global `python -m enginetailor.smoke`: exits 2 at the import step (`No module named 'torch'`) in the shared MLX venv —
  same environment fact recorded by `native-verify-lmhead-screen-a` and `native-s4-floor-reanchor-a`; nothing installed
  (`runs/native-verify-lmhead-screen-confirm/logs/smoke.log`).
- Lane smoke `python -m enginetailor.models.inkling2.smoke`: **SMOKE PASS** (CPU only, no weights;
  `runs/native-verify-lmhead-screen-confirm/logs/smoke-lane.log`).

## Variants

No new variant. The only code is the parent task's commit `fa92518e` (`RUNTIME_V_HEAD_SCREEN`, rung c), whose VERDICT
docstrings were written by `native-verify-lmhead-screen-a`; this task changed no source.

## Evidence paths

- `runs/native-verify-lmhead-screen-confirm/regression-check.json` — committed script output (this run)
- `runs/native-verify-lmhead-screen-confirm/judge-rows.json` — ledger rows of trials 59, 61, 62
- `runs/native-verify-lmhead-screen-confirm/gate.txt` — gate + negative control
- `runs/native-verify-lmhead-screen-confirm/logs/{smoke,smoke-lane}.log`
- Inputs (read only): `/Users/infini-studio/Research/EngineTailor-internal/campaigns/inkling2-native-m5ultra/evidence/{PREREG-lmhead-screen-reference-20261126T0400Z.md,prereg-lmhead-screen-apply.py,prereg-lmhead-screen-result.json}`,
  `~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl`
- Parent evidence: `runs/native-verify-lmhead-screen-a/` (archive in the main checkout)

## Skills, recipes, wiki

- Skills used: `skills/enginetailor-acceptance/SKILL.md` (acceptance decision: candidate vs miscalibrated bar — the
  parent STOP was a reference-drift bar, resolved by the pre-registered same-host reference).
- Recipe ids: none (TASK `recipe_ids` is empty; `recipe_outcomes: none`).
- Metal KernelWiki: not queried — this is a confirmation task with no kernel lever, no profiling and no hypothesis to
  test (TASK.md §3 forbids source edits, model loads and judge requests).

## Boundaries honored

No source edits, no commits, no model loads, no judge requests, no `omlx-server`, no installs, no pushes, no protected
file touched. RESULT.md and `runs/**` left untracked/ignored.

## Next decision (for the manager)

Integrate `fa92518e` into the campaign lane (automated integration policy). The original task's WIN bar (<= 304.40 s)
remains unmet; the next suite gain must come from another direction.

TASK-DONE native-verify-lmhead-screen-confirm

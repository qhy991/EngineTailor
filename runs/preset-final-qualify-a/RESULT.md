---
slug: preset-final-qualify-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: m4_generate_s
metric_before: 543.492
metric_after: 292.806
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: preset-fast-qualify
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The trusted opt-in gate cannot reach GATE PASS on the integration tip 20c845ba for a reason that is NOT a candidate defect - the judge ledger binds opt-in trial 33 (ADMITTED_OPTIN) to the pre-squash measured candidate eebe9c79, and records its incumbent lane tip as c2beccf3, while the campaign lane has advanced to the integration commit 20c845ba; the gate therefore fails on its candidate-commit match (run at the tip) and on its lane-tip guard (run at eebe9c79). Every candidate-quality check is green and re-derives exactly, so the mechanism is not falsified - the qualification is blocked by the merge-before-qualify order plus this task's no-judge-submission budget.
direction_evidence: RESULT.md,runs/preset-final-qualify-a/evidence/gate-optin-tip.txt,runs/preset-final-qualify-a/evidence/gate-optin-measured.txt,runs/preset-final-qualify-a/evidence/control.txt,runs/preset-final-qualify-a/evidence/smoke.txt,runs/preset-final-qualify-a/evidence/alias.json,runs/preset-final-qualify-a/evidence/exactness.json
direction_reopen_trigger: Re-open once the trusted opt-in gate can be satisfied for the integration tip, by any of - (a) record a fresh optin-confirm judge trial bound to the integration tip (candidate_commit == 20c845ba, incumbent lane_tip == 20c845ba) and re-run this read-only qualification (this task's budget forbade judge submission); (b) run the qualification against trial 33 while the lane branch is at its recorded incumbent lane tip c2beccf3, i.e. before the preset is integrated; (c) relax the gate's lane-tip guard for a stock-incumbent opt-in trial, or map the integration tip's engine to the measured candidate. No candidate re-measurement is needed: the tip's vendored tree, main.c blob and evaluator digest are byte-identical to the measured candidate eebe9c79.
summary: Read-only qualification of integration tip 20c845ba BLOCKED - smoke PASS and negative control PASS 18/18, and trial 33 (ADMITTED_OPTIN) re-derives exactly (m4 -47.84%, p362 -45.90%, default path bit-exact on s1-s6+m4+p362), but the trusted opt-in gate prints GATE FAIL because the ledger binds trial 33 to the pre-squash candidate eebe9c79 with incumbent lane tip c2beccf3, while the lane tip is now 20c845ba; verdict STOP, gate FAIL, no promotion.
---

# preset-final-qualify-a — read-only qualification of integration tip `20c845bad3e15ac320f447e10fb5cd2ba9421609`

Read-only measurement (`change_class: measurement`, `integration_policy: archive_only`). No source was
written, no commit was made, no judge trial was submitted, no model was run. The dispatch HEAD was the
pinned integration tip and stayed there.

## Headline

The trusted opt-in gate **does not print GATE PASS** for this configuration, so per TASK §1 the verdict is
`STOP` / `gate: FAIL`. Everything the candidate itself owns is green and re-derives exactly; the single
blocker is a **protocol/state mismatch between the judge ledger and the post-merge lane**:

* run at the tip (`--runtime-worktree $(pwd)`, commit = `20c845ba`) → `GATE FAIL: no owner-approved opt-in
  verdict for 20c845ba` (`no measured opt-in judge trial for 20c845ba (rows: none)`);
* run at the measured candidate (`--commit eebe9c79…`, the commit trial 33 is bound to) → `GATE FAIL`
  with the **sole** reason `trial 33: judged against lane tip 'c2beccf3…', not '20c845ba…'`.

Both are the same root cause: the judge measured trial 33 against lane tip `c2beccf3`, and the campaign then
advanced the lane to the integration commit `20c845ba` (`cli merge` at 2026-12-04T01:20:54Z). The gate's
`lane_tip_now` guard requires the trial's recorded incumbent lane tip to equal the current lane tip, so no
post-integration re-use of trial 33 can qualify. This is not a falsified mechanism and not a candidate
regression.

## Provenance

| item | value |
|---|---|
| dispatch base / HEAD | `20c845bad3e15ac320f447e10fb5cd2ba9421609` (`git rev-parse HEAD`, unchanged) |
| diff vs parent `c2beccf3` | `enginetailor/models/minimax_h3/vendor/h3c/main.c \| 25 +++`, 1 file changed |
| `git status --porcelain -- enginetailor/` | empty |
| measured candidate (trial 33) | `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8` |

Alias proof (the integration tip is the measured candidate's engine) — `evidence/alias.json`:

| probe | tip `20c845ba` | candidate `eebe9c79` | equal |
|---|---|---|---|
| `vendor/h3c/main.c` blob | `2d32793395484c4d059d4b3d18e133bc552f967c` | same | yes |
| `vendor/h3c` tree | `4be87754643f0cb550483c8705381b76033c7390` | same | yes |
| evaluator digest (`evaluator_paths`) | `8888aaf8ab5d2de59e4825ff119f09891af98e0e857ab68da7a27fb796ed0020` | same (trial 33 `evaluators_sha256`) | yes |

So the tip's engine, shader inputs and evaluator files are byte-identical to what the judge measured.

## Checks (TASK §1.3), exact final lines

| check | command | final line | file |
|---|---|---|---|
| gate | `gate_judge.py --mode=optin --runtime-worktree $(pwd)` | `GATE FAIL: no owner-approved opt-in verdict for 20c845ba…` | `evidence/gate-optin-tip.txt` |
| gate (bound) | `… --mode=optin --commit eebe9c79… --runtime-worktree $(pwd)` | `GATE FAIL: no owner-approved opt-in verdict for eebe9c79…` | `evidence/gate-optin-measured.txt` |
| control | `… --mode=optin --negative-control --commit eebe9c79… --runtime-worktree $(pwd)` | `CONTROL PASS: every perturbed copy of the opt-in evidence was convicted` (18/18 convicted) | `evidence/control.txt` |
| smoke | `python -m enginetailor.models.minimax_h3.smoke` | `SMOKE PASS: minimax_h3 lane cells=s1-establish,… vendored=67 deviations=1 capture=frozen source_digest=a711115bdfa2` | `evidence/smoke.txt` |

The faithful gate is run through the **trusted** control checkout
`/Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py` (the exact
entry `orchestrate/verify.sh` uses), under the shared accelerator lock `/tmp/enginetailor-metal.lock`.

## Judge evidence (TASK §1.2)

* **trial 33** — `optin-confirm`, `opt_in_name preset-fast`, `opt_in_flags ["--preset","fast"]`,
  `candidate_commit eebe9c79…`, verdict **PENDING_HUMAN_REVIEW**, owner `ADMITTED_OPTIN`
  2026-12-04T00:11:08Z, review-pack sha `583452bd70b90745a07a8e180030f164cbe0fd907e924c7ec533f2802424197d`.
  Increments: m4 `-47.84%`, p362 `-45.90%`, `optin_vs_default_m4 -46.13%`; both m4 pairs faster
  (`gain_pairs [-47.87%, -47.82%]`); `default_exact_ok true`, `self_deterministic true`, `all_sanity true`.
  Incumbent `kind: stock`, `lane_tip: c2beccf39ec2c1429077690aad931f092d9b5d04`.
* **trial 34** — `anchor`, `candidate_commit eebe9c79…`, default-path p362 `4740.949 s` exact (both arms),
  plus an `s1-establish` warm run.

Re-derived headline metric on `m4-water-107` (from the row's own samples, not accepted):
default path `543.492 s` → opt-in median `292.806 s`.

## Default-path Layer E exactness on the full pinned coverage (TASK §1.4)

From the most recent judge default-path records (trial 33 `default_checks` for s1–s6 + m4-water-107; trial 34's
default p362 anchor run), compared to the frozen `testdata/h3-baseline-capture.json` (`evidence/exactness.json`):

| cell | source | exact | frames_digest == capture | PCM sha256 == capture |
|---|---|---|---|---|
| s1-establish | t33 default | yes | yes | yes |
| s2-conflict | t33 default | yes | yes | yes |
| s3-intervene | t33 default | yes | yes | yes |
| s4-water | t33 default | yes | yes | yes |
| s5-realize | t33 default | yes | yes | yes |
| s6-night | t33 default | yes | yes | yes |
| m4-water-107 | t33 default | yes | yes | yes |
| p4-water-362 (candidate) | t34 anchor | yes | yes | yes |
| p4-water-362 (baseline) | t34 anchor | yes | yes | yes |

All 10 recorded default-path runs are byte-identical to the frozen capture (`all_frames_digest_match true`,
`all_pcm_sha_match true`). No new model run was performed.

## Root cause and why the gate cannot pass here

The gate (`gate_judge.decide_optin`) requires, for the commit it is run on, (i) a ledger row with
`candidate_commit == commit` and (ii) `row.incumbent.lane_tip == <current lane tip>`. Both were satisfiable
only **before** `cli merge` advanced `campaign/minimax-h3-native-m5ultra-stage3` from `c2beccf3` to
`20c845ba` (merge at 01:20:54Z; the `preset-fast-optin-b2` independent verification's `GATE PASS` at
01:20:42Z ran 12 s earlier, while the lane was still `c2beccf3`). The later `preset-final-qualify-a` dispatch
(01:22:19Z) re-runs the same gate against the moved lane, so:

* the tip (`20c845ba`) has no ledger row (the merge created a new squash commit; the row is bound to
  `eebe9c79`), and
* the bound commit (`eebe9c79`) is rejected because its incumbent lane tip `c2beccf3` is no longer the lane tip.

`promotion.py` requires, in addition, `candidate_commit == integration_head == 20c845ba` and `result.gate: PASS`;
those two requirements and this task's budget (`read-only: … no judge submission`) are mutually unsatisfiable
with the current ledger, because a fresh opt-in trial bound to the tip would be needed.

## Decision

`STOP` with `gate: FAIL` (TASK §1.5: a failing check is not fixed by the worker). Preserve the candidate; the
qualification is blocked, not falsified. Re-open per `direction_reopen_trigger`. No source change is proposed.

## Skills / knowledge used

`skills/enginetailor-profiling/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` (+
`references/metal.md`) — used to keep the gate/control pair as the accept authority and to record the noise
budget and coverage honestly. No Metal KernelWiki page applies (no kernel was profiled or edited; this task
measured no GPU work). `recipe_ids` is empty (`recipe_outcomes: none`).

TASK-DONE preset-final-qualify-a

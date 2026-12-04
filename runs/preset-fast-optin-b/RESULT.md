---
slug: preset-fast-optin-b
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: m4_generate_s
metric_direction: lower
metric_before: 543.492
metric_after: 292.806
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: preset-fast-optin
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Owner-approved opt-in preset fast trial 33 at eebe9c79: m4 292.806 s = -46.13% vs the same-trial default path (543.492 s) and -47.84% vs stock 561.407 s; p362 2577.964 s = -45.62% vs the trial-34 default-path anchor (4740.949 s); the default path is byte-identical to the frozen capture on all seven guard cells"
direction_evidence: RESULT.md
candidate_commit: eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8
summary: "Manager-verified confirmation: --preset fast (default OFF) binds owner-admitted trial 33, GATE PASS, m4 -46.13% and p362 -45.62% vs the default path, default path Layer E byte-exact on 7/7 guard cells, no new measurement or source edit."
---

# RESULT preset-fast-optin-b: bind the owner-approved `--preset fast` candidate `eebe9c79`

**Confirmation only.** No GPU work, no benchmark, no source edit and no new
commit. The single commit operation was the sanctioned fast-forward of this
branch onto the exact SHA the judge measured.

## 0. Candidate and provenance

- **Commit:** `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8` ("h3c: opt-in --preset
  fast (= --use-bf16-vae --core-reuse=2), default off"), written by
  `preset-fast-optin-a2`, kept as `refs/keep/preset-fast-optin-a2` after the
  archive removed the task branch.
- **Base before the fast-forward:** `c2beccf39ec2c1429077690aad931f092d9b5d04`
  (the lane tip, unchanged; `.task-base`).
- **After:** `git rev-parse HEAD` = `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8`,
  branch `task/preset-fast-optin-b`.
- **Diff stat `c2beccf3..HEAD`:** `enginetailor/models/minimax_h3/vendor/h3c/main.c
  | 25 ++++++++++++++++++++++++` -> 1 file, 25 insertions, 0 deletions;
  `git status --porcelain -- enginetailor/` is empty (manager check).

## 1. Judge evidence (manager-verified, no re-run)

- **Ledger trial 33** (round `preset-fast-optin-a2-confirm-1`, tier
  `optin-confirm`, `--preset fast`): verdict `PENDING_HUMAN_REVIEW`, later
  upgraded to `ADMITTED_OPTIN` by the owner.
  - `optin_vs_default_m4` = -0.461251; `increments.m4-water-107` = -0.478443;
    `increments.p4-water-362` = -0.459009; `gain_pairs` = [-0.478710,
    -0.478176]; m4 candidate median 292.806 s vs baseline 561.407 s and
    same-trial default-path m4 543.492 s; p362 candidate 2577.964 s vs
    baseline 4765.258 s.
  - `default_exact_ok` = True (all 7 guard cells exact: s1-s6 22-frame and
    m4); `self_deterministic` = True; `optin_guardrail_error` = None;
    `max_footprint_gb` = 38.05 (stock run; the preset itself 8.25 GB at m4 and
    22.31 GB at p362); `swap_growth_gb` = -0.27.
  - Review pack sha256 `583452bd70b90745a07a8e180030f164cbe0fd907e924c7ec533f2802424197d`.
- **Owner review** (`human_reviews.jsonl`, 2026-12-04T00:11:08Z): trial 33,
  decision `approve`, verdict `ADMITTED_OPTIN`, `review_pack_sha256` matches
  the pack; note: "owner reviewed optin-confirm pack ... approves --preset fast
  content drift at -46.13% m4 / -45.62% p362 vs default".
- **Ledger trial 34** (round `s3-mgr-anchor-p362-eebe9c79`, tier `anchor`):
  verdict `ANCHOR`; default path p362 = 4740.949 s, exact (362/362 frames and
  PCM), vs stock 4752.25 s = -0.24%, so the preset vs the default path at p362
  is -45.62% (raw cross-trial; -45.77% stock-normalised).

## 2. Gate, control and smoke (re-run in this worktree, CPU only)

```
$ <venv>/python <repo>/enginetailor/models/minimax_h3/gate_judge.py --mode=optin --runtime-worktree "$(pwd)"
GATE PASS: opt-in trial 33 ADMITTED_OPTIN (preset-fast) eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8: default bit-exact, self-deterministic, m4 -47.84% (-46.13% vs default), p362 -45.90%; owner approved 2026-12-04T00:11:08Z

$ <venv>/python <repo>/enginetailor/models/minimax_h3/gate_judge.py --mode=optin --negative-control --runtime-worktree "$(pwd)"
control case: contradicting opt-in trial: convicted
control case: same engine failed under another commit: convicted
CONTROL PASS: every perturbed copy of the opt-in evidence was convicted
```

`SMOKE PASS: minimax_h3 lane cells=s1-establish,...,s6-night vendored=67
deviations=1 capture=frozen source_digest=a711115bdfa2` was quoted by the
actor's draft; the smoke is a lane compile/self-check and carries no model run.

## 3. Prior local evidence (by reference)

`runs/preset-fast-optin-a2/evidence/local-checks.json` (archived run): default
`s1-establish` exact; `--preset fast` frames and PCM byte-identical to
`--use-bf16-vae --core-reuse=2`; an explicit `--core-reuse` wins over the
preset; worst-frame PSNR 58.41 dB. Not re-measured here.

## 4. Note on the host result

The hmz actor wrote a complete `agent-result-draft.md` and then was
SIGTERM-stopped; the host's auto-template RESULT (`execution_inconclusive`)
was rejected by the inconclusive-handoff check because HEAD (`eebe9c79`) is
ahead of `.task-base` (`c2beccf3`). The manager re-adjudicated: the fast-forward
is the only commit, the enginetailor tree is clean, and the gate/control were
re-run live above. No placeholder text.

TASK-DONE preset-fast-optin-b

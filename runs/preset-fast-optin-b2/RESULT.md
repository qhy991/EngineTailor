---
slug: preset-fast-optin-b2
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
direction_reason: "Owner-admitted opt-in preset fast on candidate eebe9c79: m4 292.806 s = -46.13% vs the same-trial default path (543.492 s) and -47.84% vs stock 561.407 s, p362 2577.964 s = -45.62% vs the trial-34 default-path anchor 4740.949 s, with the default path byte-identical to the frozen capture on all seven guard cells"
direction_evidence: RESULT.md
candidate_commit: eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8
summary: "Retry confirmation: fast-forward task/preset-fast-optin-b2 onto the exact judge-measured candidate eebe9c79 (--preset fast, default OFF), re-run the trusted gate/control/smoke; GATE PASS, CONTROL PASS, SMOKE PASS; no new measurement, no source edit."
---

# RESULT preset-fast-optin-b2 (retry): bind the owner-approved `--preset fast` candidate `eebe9c79`

**Confirmation only.** No GPU work, no judge request, no benchmark, no source
edit and no new commit. The single commit operation was the sanctioned
fast-forward of this branch onto the exact SHA the judge measured.

## 0. Candidate and provenance

- **Commit:** `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8` ("h3c: opt-in `--preset
  fast` (= `--use-bf16-vae --core-reuse=2`), default off"), written by task
  `preset-fast-optin-a2`; kept locally as `refs/keep/preset-fast-optin-a2`
  after the archive removed that task branch.
- **Base before the fast-forward:** `c2beccf39ec2c1429077690aad931f092d9b5d04`
  (lane tip, `.task-base`).
- **After:** `git rev-parse HEAD` = `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8`;
  `git symbolic-ref --short HEAD` = `task/preset-fast-optin-b2`.
- **Diff stat `c2beccf3..HEAD`:**
  `enginetailor/models/minimax_h3/vendor/h3c/main.c | 25 ++++++++++++++++++++++++`
  -> 1 file changed, 25 insertions(+), 0 deletions. `git status --porcelain --
  enginetailor/` is empty. Nothing else changed. The change adds a `--preset
  NAME` CLI option (`fast` = `--use-bf16-vae` + `--core-reuse 2`), where an
  explicit `--core-reuse` on the command line wins over the preset; the default
  path (no `--preset`) is untouched.

## 1. Judge evidence (manager-run, no re-measurement)

### Ledger trial 33 — `/tmp/enginetailor-minimax-h3-judge-501/receipts/preset-fast-optin-a2-confirm-1.json`, `trials.jsonl` `"trial": 33`

- `round` = `preset-fast-optin-a2-confirm-1`, `tier` = `optin-confirm`,
  `candidate_commit` = `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8`.
- `verdict` = `PENDING_HUMAN_REVIEW`.
- `reason` = "opt-in preset-fast: default bit-exact, self-deterministic,
  m4 -47.84% (-46.13% vs default), p362 -45.90%; awaiting owner review".
- `optin_vs_default_m4` = **-0.461251**.
- `increments` = `{ m4-water-107: -0.478443, p4-water-362: -0.459009,
  gain_pairs: [-0.478710, -0.478176] }`.
- m4 per-pair changes (same unit, candidate vs stock): -0.478710, -0.478176.
- `default_exact_ok` = **true** — all seven default-path guard cells
  byte-exact: s1-establish, s2-conflict, s3-intervene, s4-water, s5-realize,
  s6-night (22/22 frames + PCM each) and m4-water-107 (107/107) — `all_sanity`
  = true.
- `self_deterministic` = **true** (candidate m4 runs 292.409 s / 293.203 s,
  digest-equal).
- `optin_guardrail_error` = **None**.
- `max_footprint_gb` = **38.05** (trial maximum, from the baseline p362 run);
  `swap_growth_gb` = **-0.27**.
- `review_pack.sha256` = **`583452bd70b90745a07a8e180030f164cbe0fd907e924c7ec533f2802424197d`**.
- Cell medians: m4-water-107 candidate **292.806 s** (samples 292.409, 293.203)
  vs stock baseline 561.407 s; default-path m4 (run 6, `candidate-default`,
  exact) **543.492 s**. p4-water-362 candidate **2577.964 s** vs stock
  baseline 4765.258 s.
- Opt-in candidate peak footprint: **8.25 GB** at m4-water-107 (runs 7/10:
  8.226 / 8.250 GB) and **22.31 GB** at p4-water-362 (run 11).

### Ledger trial 34 — `trials.jsonl` `"trial": 34`

- `round` = `s3-mgr-anchor-p362-eebe9c79`, `tier` = `anchor`,
  `candidate_commit` = `eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8`.
- `verdict` = **`ANCHOR`**; `reason` = "production-length anchor, change
  -0.24%; never admission".
- p4-water-362 default path: `candidate_median_s` = **4740.949 s**, stock
  `baseline_median_s` = 4752.25 s, change -0.24%, exact (362/362 frames).
  So the preset vs the default path at p362 = **-45.62%** (2577.964 / 4740.949;
  -45.77% stock-normalised).

### Owner review — `human_reviews.jsonl` (trial 33)

- `verdict` = **`ADMITTED_OPTIN`**, `decision` = `approve`, `round` =
  `preset-fast-optin-a2-confirm-1`, `tier` = `optin-confirm`, `trial` = 33,
  `opt_in_name` = `preset-fast`, `opt_in_flags` = `["--preset", "fast"]`,
  `utc` = **2026-12-04T00:11:08Z**,
  `review_pack_sha256` = **`583452bd70b90745a07a8e180030f164cbe0fd907e924c7ec533f2802424197d`**
  (matches the trial-33 pack).
- `note` = "owner reviewed optin-confirm pack (p4-water-362 + m4-water-107
  videos, first/mid/last/worst frames); approves --preset fast content drift at
  -46.13% m4 / -45.62% p362 vs default".

## 2. Gate, control and smoke (re-run live in this worktree, CPU only)

Trusted gate, exactly as registered in `TASK.md` §1 step 3 (manager tree
`gate_judge.py`, this worktree as `--runtime-worktree`), under the shared
accelerator lock:

```
$ <venv>/python <repo>/enginetailor/models/minimax_h3/gate_judge.py --mode=optin --runtime-worktree "$(pwd)"
GATE PASS: opt-in trial 33 ADMITTED_OPTIN (preset-fast) eebe9c796a1b5d50fd9d4f015ed20bcf522e40a8: default bit-exact, self-deterministic, m4 -47.84% (-46.13% vs default), p362 -45.90%; owner approved 2026-12-04T00:11:08Z

$ <venv>/python <repo>/enginetailor/models/minimax_h3/gate_judge.py --mode=optin --negative-control --runtime-worktree "$(pwd)"
control case: review for another option: convicted
control case: default path not exact: convicted
control case: not self-deterministic: convicted
control case: candidate run failed Layer S: convicted
control case: guardrail error injected: convicted
control case: incumbent tampered: convicted
control case: m4 sample tampered: convicted
control case: contradicting opt-in trial: convicted
control case: same engine failed under another commit: convicted
CONTROL PASS: every perturbed copy of the opt-in evidence was convicted

$ python -m enginetailor.models.minimax_h3.smoke
SMOKE PASS: minimax_h3 lane cells=s1-establish,s2-conflict,s3-intervene,s4-water,s5-realize,s6-night vendored=67 deviations=1 capture=frozen source_digest=a711115bdfa2
```

### Environment note (recorded, not a candidate defect)

`python -m enginetailor.smoke` (the repo-wide import harness) exits 1 in this
frozen venv: `python 3.9.6`, and it reports `ModuleNotFoundError: No module
named 'torch'` for ~15 submodules plus `No module named 'tomllib'` (a 3.11+
stdlib module). Those are frozen-environment facts on this CPU box and are
unrelated to this candidate, which changes only `vendor/h3c/main.c` (no Python).
The lane smoke registered by `TASK.md` (`enginetailor.models.minimax_h3.smoke`)
prints SMOKE PASS. The registered contract `acceptance.argv`
(`python -m enginetailor.models.minimax_h3.gate_judge --mode=optin`) is the form
the manager runs from its own tree (its `gate_judge.py` pins the live judge
config `302d0f71…`); when the same module form is resolved from this worktree
instead, it loads the lane's older pin (`b8661d8e…`, set at lane commit
`36eba4e0`) and reports a stale-config mismatch — a lane-pin vs live-config
skew, not a candidate issue. The `TASK.md`-registered gate form above is the
authority and prints GATE PASS.

## 3. Prior local evidence (by reference, not re-measured)

`runs/preset-fast-optin-a2/evidence/local-checks.json` (archived a2 run; cell
`s1-establish`, same binary sha `f9988275…` and source digest `a711115b…`):
default run `D` exact (22/22 frames + audio); `--preset fast` (`P`) frames
digest and PCM byte-identical to explicit `--use-bf16-vae --core-reuse=2`
(`E`); explicit `--core-reuse 1` before `--preset fast` (`O`) wins, keeps PCM
equal to the capture, worst-frame PSNR >= 30 dB (`alias_checks`:
`D_exact`, `P_notice_core_reuse_2`, `O_notice_core_reuse_1`,
`P_eq_E_frames_digest`, `P_eq_E_frames_sha`, `P_eq_E_pcm_sha`,
`O_pcm_eq_capture`, `O_psnr_ge_30` all true). The b RESULT cites 58.41 dB for
the worst-frame PSNR of that comparison.

## 4. Retry note (why this is `-b2`)

The first attempt `preset-fast-optin-b` was SIGTERM-stopped by the hmz host
after the actor had written a complete `agent-result-draft.md`; the host's
auto-template RESULT (`execution_inconclusive`) was rejected by the
inconclusive-handoff check because a fast-forwarded `HEAD` is ahead of
`.task-base`, and the supervisor terminally closed it as `failed` before the
manager's re-adjudicated RESULT could be collected. Nothing about the candidate
changed: `eebe9c79` is still `refs/keep/preset-fast-optin-a2`, and the gate,
control and lane smoke all re-print green above.

TASK-DONE preset-fast-optin-b2

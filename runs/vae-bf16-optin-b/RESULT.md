---
slug: vae-bf16-optin-b
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: m4_generate_s
metric_before: 549.078
metric_after: 516.869
metric_direction: lower
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
direction_id: vae-bf16-optin
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Default-OFF opt-in --use-bf16-vae on the video VAE decoder keeps the default path bit-exact and is self-deterministic, and cuts m4-water-107 wall time 516.869 s vs 549.078 s on the same trial's default path (optin_vs_default_m4 = -5.87%) while keeping PCM byte-identical and worst-frame PSNR 57.71 dB (median 58.20 dB), well above the 30 dB bar; judge trial 29 optin-screen PENDING_HUMAN_REVIEW then owner ADMITTED_OPTIN, so gate_judge --mode=optin prints GATE PASS."
direction_evidence: RESULT.md
summary: "Bind the owner-admitted default-OFF --use-bf16-vae candidate fc33cd7a (judge ledger trial 29, optin-screen, owner ADMITTED_OPTIN) onto task/vae-bf16-optin-b unchanged; gate_judge --mode=optin prints GATE PASS, negative control CONTROL PASS, smoke SMOKE PASS."
---

# vae-bf16-optin-b — ENABLE (optin-screen trial 29, owner ADMITTED_OPTIN, GATE PASS)

Confirmation-only task: carry the already-measured, owner-approved candidate commit
unchanged onto this branch and confirm it with the trusted gate. No GPU work, no source
edits, no new commits beyond the single fast-forward.

## Candidate commit and provenance

- Candidate: `fc33cd7aceba6bb0f5c418def7f8c1a0f81bc211` — "minimax-h3: opt-in
  `--use-bf16-vae` video VAE decoder (default FP32 exact)".
- Written by task `vae-bf16-optin-a` on branch `task/vae-bf16-optin-a`; that worker
  stopped before handing off (worker_timeout). The source commit was retained.
- Parent / lane tip / `.task-base`: `36eba4e0f50e11ad5215d6c3a22455bf6616d50e`.
- Branch now: `task/vae-bf16-optin-b` at `fc33cd7a` (fast-forward `36eba4e0..fc33cd7a`,
  the only commit operation; the candidate SHA the judge measured is unchanged).

### Diff stat (`36eba4e0..HEAD`)

```
 enginetailor/models/minimax_h3/vendor/h3c/h3.c             |   8 +-
 enginetailor/models/minimax_h3/vendor/h3c/h3.h             |   6 +-
 enginetailor/models/minimax_h3/vendor/h3c/h3_video_vae.c   | 218 ++++++++++++++++++---
 enginetailor/models/minimax_h3/vendor/h3c/h3_video_vae.h   |   2 +
 enginetailor/models/minimax_h3/vendor/h3c/main.c           |   6 +
 5 files changed, 215 insertions(+), 25 deletions(-)
```

Diff touches only `enginetailor/models/minimax_h3/vendor/h3c/{main.c,h3.h,h3.c,h3_video_vae.c,h3_video_vae.h}`,
exactly the declared `source_change_paths`.

## Judge receipt and ledger (step 2, read-only)

Receipt `/tmp/enginetailor-minimax-h3-judge-501/receipts/vae-bf16-optin-a-screen-1b.json`,
ledger row `"trial": 29` in `~/Research/minimax-h3-judge/ledger/trials.jsonl`,
owner review row in `~/Research/minimax-h3-judge/ledger/human_reviews.jsonl`:

| field | value |
|---|---|
| trial / tier / round | 29 / `optin-screen` / `vae-bf16-optin-a-screen-1b` |
| candidate_commit | `fc33cd7aceba6bb0f5c418def7f8c1a0f81bc211` |
| opt_in_name / flags | `vae-bf16` / `["--use-bf16-vae"]` |
| verdict (receipt) | `PENDING_HUMAN_REVIEW` |
| reason (receipt) | opt-in vae-bf16: default bit-exact, self-deterministic, m4 -8.54% (-5.87% vs default); awaiting owner review |
| incumbent | `kind=stock`, `lane_tip=36eba4e0...` |
| increments | `{"m4-water-107": -0.0854210593823499, "gain_pairs": [-0.0878314212562159, -0.08301069750848389]}` |
| per-pair m4 changes | `[-8.78%, -8.30%]` (both pairs faster than the incumbent) |
| cell m4 | baseline 565.134 s `[561.257, 569.011]` → candidate 516.869 s `[511.961, 521.777]`, change **-8.54%** |
| optin_vs_default_m4 | **-0.05866 (-5.87%)** — the discriminating number |
| default_exact_ok | `true` (s1-establish 22/22 exact, m4-water-107 107/107 exact, audio equal) |
| self_deterministic | `true` |
| optin_guardrail_error | `null` |
| all_exact / all_sanity | `false` / `true` (opt-in runs differ from the FP32 reference, as expected) |
| PSNR | worst-frame `57.713 dB` (frame 13), median `58.201 dB`; PCM byte-identical (`4363282e...`) |
| review_pack | `/Users/infini-studio/Research/minimax-h3-judge/trials/vae-bf16-optin-a-screen-1b/review-pack`, sha256 `c8476a747dba0722e560f4cd4b371e262d27582ad129e765bd6aec509cb6f803` |
| max footprint / swap growth | 24.2 GB / 0.0 GB |
| owner review | verdict `ADMITTED_OPTIN`, note "owner visual+audio review approved (--use-bf16-vae acceptable)", utc `2026-12-03T06:40:07Z` |

## Gate, control, smoke (step 3)

- `GATE PASS: opt-in trial 29 ADMITTED_OPTIN (vae-bf16) fc33cd7aceba6bb0f5c418def7f8c1a0f81bc211: default bit-exact, self-deterministic, m4 -8.54% (-5.87% vs default); owner approved 2026-12-03T06:40:07Z`
- `CONTROL PASS: every perturbed copy of the opt-in evidence was convicted` (18/18 injected
  faults convicted: unknown commit, verdicts flipped, evaluator digest changed, receipt
  missing/differs, owner review missing/rejected, review-pack sha256 mismatch, review for
  another commit/option, default path not exact, not self-deterministic, Layer S failure,
  guardrail error, incumbent tampered, m4 sample tampered, contradicting opt-in trial,
  same engine failed under another commit).
- `SMOKE PASS: minimax_h3 lane cells=s1-establish,s2-conflict,s3-intervene,s4-water,s5-realize,s6-night vendored=67 deviations=1 capture=frozen source_digest=85e95237128b`

## Pre-measurement local evidence (by reference, `vae-bf16-optin-a`)

`/Users/infini-studio/Research/enginetailor-vae-bf16-optin-a/runs/vae-bf16-optin-a/local/round1/local-check.json`:
default `s1-establish` exact (22/22 frames, PCM equal), opt-in `s1` self-deterministic,
PCM identical, worst-frame PSNR 58.41 dB. Binary sha256 `dd7a6423...` matches the receipt's
`candidate_binary_sha256`; source digest `85e95237128b...` matches the receipt and smoke.

## Skills, recipes, knowledge library

Confirmation-only binding of an already-measured candidate: no lever was chosen and no
benchmark was run in this task, so no profiling/measurement skill, recipe id, or wiki page
was used. Contract `policy.recipe_ids` is empty (no `recipe_outcomes` required).

## Integration value

An owner-admitted, default-OFF opt-in option: the default path stays byte-identical
(judge-checked on `s1-establish` and `m4-water-107`), while `--use-bf16-vae` gives an opt-in
m4 gain of -5.87% vs the same trial's default path (-8.54% vs the stock incumbent). The
stage-3 presets consume it.

TASK-DONE vae-bf16-optin-b

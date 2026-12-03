---
slug: vae-bf16-optin-c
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
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: vae-bf16-optin
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The opt-in `--use-bf16-vae` VAE decoder is a stable paired m4 gain of -5.87% versus the default path (optin_vs_default_m4 = -0.05866, above the 1% noise.m4 rule) at worst-frame PSNR 57.713 dB (>= 30 dB bar), PCM byte-identical and self-deterministic.
direction_evidence: RESULT.md
summary: Owner-admitted default-OFF `--use-bf16-vae` opt-in decoder carried into task/vae-bf16-optin-c unchanged; gate prints GATE PASS, control CONTROL PASS, minimax_h3 smoke SMOKE PASS.
---

# RESULT vae-bf16-optin-c — confirmation-only binding of the owner-approved `--use-bf16-vae` candidate `fc33cd7a`

## Verdict

`ENABLE` — durable, owner-admitted, **default-OFF** opt-in option. The default path
stays byte-identical (judge-checked on `s1-establish` and `m4-water-107`); the
opt-in `--use-bf16-vae` path is measurably faster and passes its correctness
guardrails. The stage-3 presets consume it. No source was touched by this task.

Confirmation scope only: this task did not run h3, `runner.run_cell`, the judge's
`request`, or any benchmark (per policy: no GPU runs). All numbers below are the
pinned judge trial's records plus the CPU-only gate/control/smoke re-run.

## Candidate

- Commit: `fc33cd7aceba6bb0f5c418def7f8c1a0f81bc211`
  ("minimax-h3: opt-in --use-bf16-vae video VAE decoder (default FP32 exact)").
- Parent / lane tip: `36eba4e0f50e11ad5215d6c3a22455bf6616d50e`.
- Provenance: written and committed by task `vae-bf16-optin-a`, whose worker
  stopped before handing off (`worker_timeout`). Manager ran the judge on the
  exact commit (ledger trial 29), then the owner recorded `ADMITTED_OPTIN`; this
  task is the second confirmation attempt (`vae-bf16-optin-b` reported GATE PASS
  but was archived only because its verifying supervisor process was stale and
  predated the gate-registry change — `infra/20261203d-stale-supervisor-verify-fail.md`).
- Branch: `task/vae-bf16-optin-c`; `git merge --ff-only fc33cd7a` was the **only**
  commit operation. No amend / rebase / cherry-pick / merge commit; HEAD and the
  branch ref both resolve to `fc33cd7a`, so the candidate is the exact SHA the
  judge measured.
- `candidate_binary_sha256: dd7a64238241a6655d671131a2088a2ab66a3f618e29207b1992969bd61420f1`
- `candidate_source_digest: 85e95237128b1d1aaccaa23a6b7cc9236a0797cd279a2156dcb285bf7a8830bb`
- `candidate_vendor_tree: 4ddbdad10e28d0835f87c82cf5f97118518398bb`

### Diff stat (`36eba4e0..HEAD`)

```
 enginetailor/models/minimax_h3/vendor/h3c/h3.c     |   8 +-
 enginetailor/models/minimax_h3/vendor/h3c/h3.h     |   6 +-
 .../models/minimax_h3/vendor/h3c/h3_video_vae.c    | 218 ++++++++++++++++++---
 enginetailor/models/minimax_h3/vendor/h3c/h3_video_vae.h |   2 +
 enginetailor/models/minimax_h3/vendor/h3c/main.c   |   6 +
 5 files changed, 215 insertions(+), 25 deletions(-)
```

Touches only `vendor/h3c/{main.c,h3.h,h3.c,h3_video_vae.c,h3_video_vae.h}` under
`enginetailor/models/minimax_h3/` — exactly the contract's `source_change_paths`.
The BF16 route lives behind the `--use-bf16-vae` flag; the default FP32 path is
unchanged.

## Judge evidence (step 2, read-only)

Source: `/tmp/enginetailor-minimax-h3-judge-501/receipts/vae-bf16-optin-a-screen-1b.json`,
ledger row `trial: 29` in `~/Research/minimax-h3-judge/ledger/trials.jsonl`, and
the owner review row in `~/Research/minimax-h3-judge/ledger/human_reviews.jsonl`.

Receipt / ledger (trial 29, `tier: optin-screen`, `round: vae-bf16-optin-a-screen-1b`, `utc 2026-12-03T04:47:56Z`):

- `verdict: PENDING_HUMAN_REVIEW`
- `candidate_commit: fc33cd7aceba6bb0f5c418def7f8c1a0f81bc211`
- `opt_in_name: vae-bf16`, `opt_in_flags: ["--use-bf16-vae"]`
- `optin_vs_default_m4: -0.05866`  ← the discriminating number (−5.87%, below `-noise.m4`)
- `increments.m4-water-107: -0.0854210593823499` (−8.54% vs the pinned stock incumbent)
- `increments.gain_pairs: [-0.0878314212562159, -0.08301069750848389]` ← both AB/BA pairs faster than the incumbent
- per-pair m4 (ledger `cells.m4-water-107`):
  - `baseline_samples_s: [561.257, 569.011]`, `baseline_median_s: 565.134`
  - `candidate_samples_s: [511.961, 521.777]`, `candidate_median_s: 516.869`
  - `change: -0.08540452352893291`, `runs: 2`, `exact_runs: 0`
- `default_exact_ok: true` (both default-path runs exact; `s1-establish` 22/22 frames, `m4-water-107` 107/107 frames, PCM equal)
- `self_deterministic: true`
- `optin_guardrail_error: null`
- `all_sanity: true`, `max_footprint_gb: 24.2`, `swap_growth_gb: 0.0`
- `noise: {cell: 0.015, m4: 0.01, p362: 0.01, suite: 0.03}`
- `reason: "opt-in vae-bf16: default bit-exact, self-deterministic, m4 -8.54% (-5.87% vs default); awaiting owner review"`

Review pack (`review_pack.sha256: c8476a747dba0722e560f4cd4b371e262d27582ad129e765bd6aec509cb6f803`,
`m4-water-107`):

- `psnr_min_db: 57.713`, `psnr_med_db: 58.201`, `worst_frame_index: 13`  ← worst-frame PSNR well above the 30 dB bar
- `e_worst_mse: 0.11009385850694445`, `e_med_mse: 0.09838899481233465`
- `audio_equal: true`, `frames_total: 107`, `frames_equal: 0` (frames differ by design on the opt-in path)
- `change_vs_stock: -0.08540452352893291`, `increment_vs_incumbent: -0.0854210593823499`

Owner review (`human_reviews.jsonl`, trial 29):

- `verdict: ADMITTED_OPTIN`, `decision: approve`
- `note: "owner visual+audio review approved (--use-bf16-vae acceptable)"`
- `utc: 2026-12-03T06:40:07Z`
- `review_pack_sha256: c8476a747dba0722e560f4cd4b371e262d27582ad129e765bd6aec509cb6f803` (matches the trial's pack)
- `config_sha256: 302d0f719212283ea483c79424f7fab5616c5352db3f50bf9777658691f3bc0e`, `candidate_vendor_tree: 4ddbdad10e28d0835f87c82cf5f97118518398bb` (both match the trial)

## Gate / control / smoke (step 3, CPU only, this worktree)

All three run from this worktree (`--runtime-worktree "$(pwd)"`), venv Python,
`ENGINETAILOR_MODEL_DIR=/Users/infini-studio/ApxInf-Model`.

```
GATE PASS: opt-in trial 29 ADMITTED_OPTIN (vae-bf16) fc33cd7aceba6bb0f5c418def7f8c1a0f81bc211: default bit-exact, self-deterministic, m4 -8.54% (-5.87% vs default); owner approved 2026-12-03T06:40:07Z
CONTROL PASS: every perturbed copy of the opt-in evidence was convicted
SMOKE PASS: minimax_h3 lane cells=s1-establish,s2-conflict,s3-intervene,s4-water,s5-realize,s6-night vendored=67 deviations=1 capture=frozen source_digest=85e95237128b
```

The negative control convicted all 18 perturbed copies (unknown commit, flipped
verdicts, changed evaluator digest, missing/differing receipt, missing/rejected
owner review, review-pack sha256 mismatch, review bound to another commit/option,
non-exact default path, non-self-deterministic, failed Layer S, injected guardrail
error, tampered incumbent, tampered m4 sample, contradicting opt-in trial, same
engine failed under another commit). The smoke's `source_digest=85e95237128b`
matches the judge's recorded `candidate_source_digest`, so the worktree source the
gate verified is the source the judge measured.

**Smoke-interpreter ambiguity (recorded):** the generic dispatch instruction names
`python -m enginetailor.smoke`, but that top-level harness imports `torch`, which
is absent by design on this torch-free Apple-Metal box, so it cannot pass here.
The task-registered smoke in TASK.md §1 step 3 is
`enginetailor.models.minimax_h3.smoke`, which passes. No edit was made; the
ambiguity is noted, not worked around.

## A1 local evidence (by reference)

`/Users/infini-studio/Research/enginetailor-vae-bf16-optin-a/runs/vae-bf16-optin-a/local/round1/local-check.json`:
default `s1-establish` exact (22/22 frames, PCM identical); opt-in `s1-optin-1`
self-deterministic; PCM byte-identical; worst-frame PSNR **58.41 dB**
(`psnr_min: 58.41260580783188`). Build `source_digest 85e95237128b…`, binary
`dd7a6423…`, Apple clang 21.0.0, 0 warnings.

## Integration value

An owner-admitted, **default-OFF** opt-in option (`--use-bf16-vae`) that speeds the
m4 video-VAE decode by ~5.9% e2e versus the same binary's default path, with the
default path byte-identical and the opt-in output within 57.7 dB worst-frame PSNR
(PCM identical). The stage-3 presets consume the flag. `strategic_merge: true`.

## Note on direction fields

`.task-contract.json` declares `direction_policy_version: 1`, so the direction
fields above bind this conclusion to the dispatch-time snapshot
(`direction_id: vae-bf16-optin`): outcome `TESTED_WIN`, reason code `MEASURED_WIN`.
No new direction is proposed; no self-dispatch.

TASK-DONE vae-bf16-optin-c

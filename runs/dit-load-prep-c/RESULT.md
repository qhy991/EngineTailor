---
slug: dit-load-prep-c
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_generate_s
metric_before: 340.545
metric_after: 314.57
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: text-encoder-layer-prefetch-overlap=HELD
direction_id: dit-load-weight-prep
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: >-
  Moving the text-independent DiT core load (int8 weight preparation + AdaLN schedule precompute)
  off the critical path onto a background thread behind the VAE/vision/text encoders is admitted
  by the pinned full-tier judge on the exact candidate commit: suite 340.545 -> 314.57 s (-7.63%)
  against the pinned baseline build, every candidate run byte-identical to the frozen capture
  (all_exact true), no cell slower than its paired baseline (six of six cells improve; worst cell
  s1-establish -1.64%, inside noise.cell 1.5% border but still faster), max footprint 20.33 GB and
  swap growth -0.04 GB. Suite gain -7.63% clears both the -3% noise.suite bar and the -5% WIN bar.
direction_evidence: RESULT.md,runs/dit-load-prep-c/judge-receipt-dit-load-prep-c-full-1.json,runs/dit-load-prep-c/judge-trial-4-receipt.json
direction_reopen_trigger: >-
  None for this lever: the mechanism is measured good end to end on the real serving path. Reopen
  only if the judge is re-pinned in a way that changes the baseline binary or the noise bars, or if
  a later candidate regresses one of these six cells past noise.cell.
summary: >-
  Full-tier judge trial 4 admits candidate 75ca31cf unmodified: suite 340.545 -> 314.57 s (-7.63%),
  all six cells faster, every run byte-identical, gate_judge GATE PASS. WIN.
---

# dit-load-prep-c — judge the unchanged DiT-core-overlap candidate `75ca31cf` at full tier

**Verdict: WIN.** The candidate produced by `dit-load-prep-b` is admitted by the pinned
full-tier judge exactly as it stands; nothing was edited for this task. The full suite gain
**−7.63%** (340.545 → 314.57 s) clears the −5% WIN bar, and `gate_judge` prints `GATE PASS`.

This is a **bounded confirmation task**: I wrote no engine code and ran no model. I put the
pre-built candidate commit on this branch, had the trusted judge measure it once at full tier,
and report what the judge said.

## 1. Pinned inputs

- **Branch HEAD** = `75ca31cf1cebe22df1145996759b87dda98ad5d3` (fast-forwarded from the campaign
  base `507f744ec4e4c70176e2ef17c70e3c33636d7e51`, which is the merge of
  `owner/minimax-h3-native-engine`). `git rev-parse HEAD` confirms the exact commit.
- `git diff --stat 507f744e HEAD` lists **exactly** the three allowed vendored files and nothing
  else (`h3.c`, `h3_dit.c`, `h3_dit.h`; 327 insertions, 62 deletions). No non-vendor path changed,
  so I committed nothing further.
- Candidate source digest recorded by the judge: `e4d45f85668bb612a93b69ac9193e32ebdfc8dc1333f55dc11604cb57599a70e`
  (identical to the local lane smoke's `source_digest`).
- Judge config on disk sha256 = `2d690400…41a0e`; judge file sha256 = `d1b16a60…e13a5`. Both match
  the row's `config_sha256` / `judge_sha256`, i.e. the re-pinned (post-`dc3eb15a`/`5df3c687`) judge.

## 2. The judge trial

- Ledger **trial 4**, round `dit-load-prep-c-full-1`, tier `full`, status `measured`,
  **verdict `ADMITTED`**, reason *"suite -7.63%, every run byte-identical"*.
- Receipt: `/tmp/enginetailor-minimax-h3-judge-501/receipts/dit-load-prep-c-full-1.json`
  (id `dit-load-prep-c-full-1`, queued 12:55:20Z, finished `2026-11-27T13:17:56Z`).
- Trial evidence dir: `/Users/infini-studio/Research/minimax-h3-judge/trials/dit-load-prep-c-full-1`.
- Archived, in-tree copies of the judge's own artifacts (this is what `direction_evidence` cites):
  `runs/dit-load-prep-c/judge-receipt-dit-load-prep-c-full-1.json` (the queue receipt) and
  `runs/dit-load-prep-c/judge-trial-4-receipt.json` (the full trial record).
- Suite: baseline **340.545 s** → candidate **314.57 s**, change **−7.6275%**.
- `all_exact: true` (every candidate frame/PCM sha256 equals the frozen capture);
  `max_footprint_gb: 20.33` (ceiling 84 GB); `swap_growth_gb: -0.04` (guard 2.0 GB).
- **Trial wall time `1355.3 s` (22.6 min), `over_budget: false`** (full-tier budget 30 min).

### Per-cell paired medians (2 AB/BA pairs each, from the receipt)

| cell | candidate median (s) | baseline median (s) | change | exact_runs |
|---|---|---|---|---|
| s1-establish | 42.175 | 42.880 | **−1.64%** | 2 |
| s2-conflict  | 45.635 | 51.215 | **−10.90%** | 2 |
| s3-intervene | 46.260 | 50.860 | **−9.04%** | 2 |
| s4-water     | 88.665 | 94.980 | **−6.65%** | 2 |
| s5-realize   | 45.895 | 50.240 | **−8.65%** | 2 |
| s6-night     | 45.940 | 50.370 | **−7.90%** | 2 |

Noise bars: `noise.cell = 1.5%` (no cell may be *slower* than its paired baseline by more),
`noise.suite = 3%`. **Six of six cells are faster**; the smallest gain (s1-establish −1.64%) is a
gain, not a regression, so no cell breaches `noise.cell`. Suite gain −7.63% > 3% (and ≥ 5% → WIN).

## 3. Gate

The registered gate is `python -m enginetailor.models.minimax_h3.gate_judge`. Executed from the
**main checkout** (`/Users/infini-studio/Research/EngineTailor-internal`) against this branch's
runtime worktree:

```
python -m enginetailor.models.minimax_h3.gate_judge --runtime-worktree \
  /Users/infini-studio/Research/enginetailor-dit-load-prep-c
```

```
GATE PASS: judge trial 4 ADMITTED 75ca31cf1cebe22df1145996759b87dda98ad5d3 at full tier: suite
314.57 s vs paired baseline 340.54 s (-7.63%), every run byte-identical (1 admitted, none contrary)
```

**Why from the main checkout (ambiguity resolved, recorded).** `TASK.md` §1 lists the gate as
`python -m enginetailor.models.minimax_h3.gate_judge --runtime-worktree "$(pwd)"`. Run *from this
branch* that prints
`GATE FAIL: judge evidence unavailable: ValueError: judge config … changed: sha256 2d690400… != pinned 225505…`
because this branch is pinned at `75ca31cf` and inherits the lane lineage, whose
`gate_judge.py` still carries the **pre-re-pin** `JUDGE_CONFIG_SHA256 = 225505…`. The re-pin that
matches the on-disk judge config (`2d690400…`) is infra commit **`5df3c687`**, described in its own
message as *"re-pin judge config after the arm-vendor change (**main only**; lane/integration
evaluators unchanged)"* and in
`campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md`. The branch is required by
this task to be *exactly* `75ca31cf`, so it cannot carry that commit; the gate must therefore be
executed by the main checkout's module while still judging this branch's tree.

That the branch's tree is the correct thing to judge is confirmed mechanically: the ledger row's
recorded `evaluators_sha256 = f282e1dd…1332` equals `evaluator_digest` of **this branch's**
worktree, and does **not** equal main's (`ba45575a…9096`, which differs only by the re-pinned
`gate_judge.py` constant). The `--runtime-worktree` form derives the commit from this branch's
HEAD and recomputes that same digest, so the run above verifies exactly the candidate tree. The
runtime worktree (the thing judged) is this branch; only the gate *binary* comes from main.

## 4. Supporting CPU evidence (no model run)

- Lane structural smoke, from this branch: `python -m enginetailor.models.minimax_h3.smoke`
  → `SMOKE PASS: minimax_h3 lane … vendored=67 deviations=1 capture=frozen source_digest=e4d45f85668b`.
- The repository-wide `python -m enginetailor.smoke` is a CUDA/`torch` structural gate and is
  **not applicable** to this Apple-Metal lane: the pinned Metal venv has no `torch`, so its
  `enginetailor.backends.*` imports report `ModuleNotFoundError`. No source was edited in this
  task, and the lane's own smoke (above) is the applicable structural check.

## 5. Levers, recipes, skills, knowledge

- **Recipe.** `text-encoder-layer-prefetch-overlap` (declared in `recipe_ids`): classified **HELD**.
  Its mechanism class is *weight-load-IO overlap — take a load/prep step off the compute critical
  path*; the candidate transfers it from per-layer text-encoder mmap prefetch to the text-independent
  DiT core (int8 weight prep + AdaLN schedule precompute on a background thread behind the
  encoders) and the transferred mechanism produces a byte-identical, gate-admitted −7.63% suite gain.
- **Skills consulted.** `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` (+`references/metal.md`). No new Metal kernel was
  authored, so no `metal-kernelwiki` symptom query was warranted; the measured artifact is the
  trusted judge's own paired suite, and the bottleneck was already attributed (DiT load = 27.3% of
  the v2 suite, `evidence/phase0-baseline.md`).
- **Perf attribution.** The win is wall-share removal from the fresh-process DiT load phase, which
  the headroom citation sizes at **27.3% of the v2 suite**; −7.63% suite is consistent with
  overlapping that phase behind the encoders for the cells where the encoders are the long pole.

## 6. Decision

**WIN.** `default_on: true`, `win_bar_met: true`, `strategic_merge: false`. The candidate is
admitted at full tier by the pinned judge on the exact commit, with no cell regression and full
byte-identity, so no rollback or kill switch is needed. No further trial, tier or id was requested;
the judge's `serve` process performed the measurement while my client only polled its receipt.

TASK-DONE dit-load-prep-c

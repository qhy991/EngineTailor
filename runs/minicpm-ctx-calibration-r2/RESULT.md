---
slug: minicpm-ctx-calibration-r2
candidate_commit: 4c01ced66a942333167c51b7711ebc7468d3baf4
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_ttft_ms_sum
metric_before: 44344.6
metric_after: 44344.6
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD;ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE
direction_id: minicpm-ctx-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Paperwork recovery completed as pre-registered - every preserved r0/r1 digest matched, the minimal legal 1-block bench ran once under both Metal locks (pre-declared expected REJECT, excluded from the noise budget), gate_ane known-answer re-collected with all controls correct, and the 16-case semantic receipt is identical; the read-only measurement contract admits no source change, speed admission or commit, so archive_only applies.
direction_evidence: RESULT.md,runs/minicpm-ctx-calibration-r2/evidence/r0/bench_stdout.log,runs/minicpm-ctx-calibration-r2/evidence/r0/twin_stats.json,runs/minicpm-ctx-calibration-r2/evidence/r1/bench-longctx.json,runs/minicpm-ctx-calibration-r2/evidence/r1/floor_stats.json,runs/minicpm-ctx-calibration-r2/bench-smoke/bench-longctx.json,runs/minicpm-ctx-calibration-r2/evidence/stageG_stdout.log,runs/minicpm-ctx-calibration-r2/semantic/review.json
direction_reopen_trigger: A source change, a different model snapshot/environment, a changed benchmark harness or frozen corpus, or a campaign decision to spend a fresh paired calibration on a new tip requires a separately dispatched task with its complete acceptance set.
summary: Six-cell calibration recovered without redrawing any timing; all r0/r1 digests match, r0 twin A/A is HL -0.0768% SD 0.3196% sign-p 0.7539 on 10 blocks and the r1 MLX floor is 3 valid blocks (TTFT ratios 0.980-1.0505, TPOT 1.0318-1.0914); gate_ane known-answer GATE PASS, semantic 16/16 identical; the one fresh 1-block bench is recorded separately and excluded from the noise budget.
---

# RESULT — minicpm-ctx-calibration-r2 (paperwork recovery, not an optimization)

Read-only paperwork recovery of the six-cell long-context calibration. No source
change and no commit: HEAD remains the immutable dispatch base
`4c01ced66a942333167c51b7711ebc7468d3baf4` (verified `HEAD == .task-base`,
tracked tree clean, only dispatch metadata untracked). **Nothing measured in r0
or r1 was redrawn.** The verdict is **STOP** in the front-matter sense for a
`change_class: measurement`, `integration_policy: archive_only` task: the
declared paperwork SLA was met in full, and no source, speed admission or
commit is claimed. `win_bar_met: false` because no optimization WIN is claimed.

Why this task exists: r0's dispatch died mid-bench on the orchestration turn
bound; r1 then completed every device stage but the handoff finalizer discarded
its valid RESULT draft (`cleanup_error: InterruptedError`, FLOW-INCIDENTS entry
3). r2 reconciles the preserved evidence, re-verifies every digest, runs the
registered minimal bench invocation once (with its REJECT pre-declared), re-runs
the gate known-answer stage and a fresh semantic receipt, and binds the noise
budget later tasks must cite.

## 0. Digest verification — all MATCH (a mismatch would have been an integrity STOP)

Archived read-only copies live under `evidence/r0/` and `evidence/r1/`. Every
pinned digest reproduces exactly; details in `evidence/stage-P-reconciliation.md`.

| artifact | expected sha256 | result |
|---|---|---|
| r0 `evidence/bench_stdout.log` | `1f1137f412ffd3793a62b71f020fbc8ac29a0760976cc64f4a6821102ea5b9f9` | MATCH |
| r0 `evidence/block_times.txt` | `db9fdca50dd463e11158aa71872bbd2c877a950cb49032dc8b40c49415a48945` | MATCH |
| r1 `bench-mlx-floor/bench-longctx.json` | `c1b91695621088611dc3cf5745348fdf95601e1ba2b8e440bd96aadaaf22a5e9` | MATCH |
| r1 `evidence/stage-B-bench-mlx-floor.md` | `54e13e030f6f0f1c8c4dcc25d4ee6fad91edccfde970115490e7d57a7a254076` | MATCH |
| r1 `evidence/stage-G-gate-known-answer.md` | `d7de6ed35e7cd03554a212f1c736423b833e67d57e4c61d060d230dc3c7ea3cb` | MATCH |
| r1 `evidence/stage-S-semantic-receipt.md` | `3191e4136c067a5b3c791d4ff729f545190d6ea6c3507b68bbf1985bda4f2cae` | MATCH |
| r1 `evidence/stage-P-reconciliation.md` | `02cfd5cc6f820c1925cd8fc71d2d040df5a6c4bf35e9389e42f10dcf741eb239` | MATCH |
| r1 `humanize/agent-result-draft.md` | `9e05bd93ee594b08dbe963912298ed98e3181097cf2efdd162fc0e306e987c26` | MATCH |

The r1 worker draft is a reading aid only; **every number in this RESULT was
re-derived from the hash-bound artifacts**, and one draft discrepancy is
recorded in §2 (its six-value per-block ratio line).

Environment ambiguity (inherited, recorded as TASK.md asks): TASK.md names
`environment-ane.lock` without a path; the only such file is
`targets/minicpm5-2b-m4-bf16-agent-v1/environment-ane.lock`, and the active venv
matches it 45/45 pins, 0 mismatches (`evidence/p/lock_compare.txt`).

Quick CPU re-checks at this HEAD: `enginetailor.smoke` **SMOKE PASS**;
MiniCPM trusted-scorer CPU smoke **PASS**; `pytest tests/test_minicpm_bench_longctx.py
tests/test_minicpm_gate_ane.py -q` **45 passed**; `verify-suites` reproduces all
six frozen prompt id-hashes (`4c7896…`, `416aac…`, `e2a096…`, `a2e734…`,
`6f3558…`, `8e9929…`); CPython 3.13.3 with mlx 0.31.2 / mlx-lm 0.31.3 /
torch 2.12.1 / transformers 5.4.0 / numpy 2.4.3.

## 1. Preserved r0 twin A/A evidence (NOT redrawn)

10 valid, uncontaminated baseline/candidate/twin ABBA/BAAB blocks from the r0
dispatch, re-derived from `evidence/r0/bench_stdout.log` only
(`evidence/r0/twin_stats.txt` / `.json`). Per-block six-cell TTFT sums (ms) —
**preserved r0 evidence, nothing below was re-run**:

| block | baseline | candidate | twin | log(twin/baseline) % | contaminated |
|---|---|---|---|---|---|
| 1 | 44621.572 | 44299.440 | 44467.236 | -0.3465 | false |
| 2 | 44390.875 | 44345.394 | 44349.672 | -0.0929 | false |
| 3 | 44407.799 | 44402.418 | 44531.483 | +0.2781 | false |
| 4 | 44685.549 | 44343.823 | 44356.906 | -0.7382 | false |
| 5 | 44394.523 | 44296.480 | 44302.105 | -0.2084 | false |
| 6 | 44316.784 | 44390.830 | 44406.902 | +0.2031 | false |
| 7 | 44498.841 | 44682.638 | 44348.595 | -0.3382 | false |
| 8 | 44292.567 | 44285.827 | 44374.390 | +0.1846 | false |
| 9 | 44314.302 | 44260.524 | 44383.812 | +0.1567 | false |
| 10 | 44309.405 | 44352.623 | 44277.416 | -0.0722 | false |

**Twin-vs-baseline statistics (TTFT six-cell sums, derived from the log only):**

- Hodges–Lehmann shift **HL = -0.0768 %**; **SD = 0.3196 %**; mean = -0.0974 %
- sign test: twin faster in 6/10 blocks; two-sided exact **p = 0.7539**
- per-arm TTFT-sum min / median / max (ms): baseline 44292.6 / 44392.7 / 44685.5;
  candidate 44260.5 / 44344.6 / 44682.6; twin 44277.4 / 44365.6 / 44531.5
- secondary candidate-vs-baseline over the same 10 blocks: HL = -0.0683 %,
  SD = 0.3697 %, mean = -0.1288 %

These reproduce the contract's declared `noise_budget` (-0.077 %, SD 0.32 %,
sign-p 0.75) exactly.

**Twin usability per metric.** TTFT: usable and confirmed — the A/A twin is
statistically indistinguishable from baseline (|HL| 0.077 % << SD 0.32 %,
p 0.75), so the twin arm is a valid contamination control for TTFT on this
workload. **TPOT: not re-measured** — the r0 stdout carries no per-block TPOT
detail, so no TPOT twin statistic exists; TPOT twin usability is inherited as
**unproven**.

## 2. Preserved r1 MLX-floor evidence (NOT redrawn)

3 valid candidate/MLX floor blocks, 0 contaminated, 6 timed calls per arm
(ABBA/BAAB), from `evidence/r1/bench-longctx.json`; re-derivation in
`evidence/r1/floor_stats.json`. The single main baseline/candidate block is
reported separately at the end of this section and is **not** part of the noise
budget. Host swapouts were 8071165 before and after; no block was void.

Per-block candidate-vs-MLX six-cell TTFT-sum log-ratios (mean of the two calls
per arm inside each block): **+4.016 %, +3.315 %, +3.569 %** (mean +3.633 %,
SD 0.355 %). *Draft-discrepancy note:* the preserved r1 draft lists six values
(+4.187/+3.845/+3.545/+3.085/+3.636/+3.502 %); those are six of the twelve
possible per-call cross-pair ratios, not the harness's block statistic. The
re-derived block-level values above agree with the hash-bound r1 stage-B
evidence doc. Neither set is used for any verdict.

### Per-cell candidate/MLX medians (3 MLX-floor blocks, 6 calls/arm; ratio = candidate / MLX)

TTFT (ms):

| cell | candidate | MLX floor | ratio |
|---|---|---|---|
| minicpm5-documents-1024 | 1271.2 | 1297.6 | 0.9797 |
| minicpm5-documents-2048 | 2703.2 | 2670.4 | 1.0123 |
| minicpm5-documents-4096 | 6010.7 | 5907.7 | 1.0174 |
| minicpm5-documents-8192 | 14144.6 | 13547.8 | 1.0440 |
| minicpm5-agent-4096 | 6050.1 | 5853.6 | 1.0336 |
| minicpm5-agent-8192 | 14226.2 | 13541.9 | 1.0505 |

TPOT (ms):

| cell | candidate | MLX floor | ratio |
|---|---|---|---|
| minicpm5-documents-1024 | 51.115 | 49.542 | 1.0318 |
| minicpm5-documents-2048 | 52.471 | 50.472 | 1.0396 |
| minicpm5-documents-4096 | 56.355 | 51.637 | 1.0914 |
| minicpm5-documents-8192 | 58.821 | 54.454 | 1.0802 |
| minicpm5-agent-4096 | 56.179 | 51.662 | 1.0874 |
| minicpm5-agent-8192 | 58.654 | 54.341 | 1.0794 |

TTFT ratios span **0.9797–1.0505**; TPOT ratios span **1.0318–1.0914** (MLX is
3.2–9.1 % faster per token). These are the MLX floor ratios the contract cites.

Rejected main block (reported separately, no verdict): `valid_blocks=1`,
`fewer than 2 valid blocks: no timing verdict`; candidate 44195.0 ms vs baseline
44244.4 ms (median of the two calls per arm, as the r1 stage-B doc records),
log-ratio **-0.112 %**, n=1 — **excluded from the noise budget**.

## 3. Fresh r2 minimal legal bench invocation (recorded separately; NOT the noise budget)

`bench_longctx run --out runs/minicpm-ctx-calibration-r2/bench-smoke --cells <all six>
--blocks 1 --max-blocks 1 --mlx-blocks 0 --primary ttft`, exactly once, one
process, 18:02:3xZ → 18:15:xxZ (~13 min, inside the <= 25 min budget), under
both Metal locks. Full stdout in `evidence/stageB_bench_stdout.log`; machine
record `bench-smoke/bench-longctx.json` (sha256
`494b7817ff32cdbbc81526e4194faea33d98a86e51fd3d7b0c8475ed10ff6b08`).

Recorded judge line: **`BENCH REJECT reasons=fewer than 2 valid blocks: no timing
verdict`** — pre-declared expected outcome (the harness needs >= 2 valid blocks
for a verdict), **not a finding**. 1 valid block, 0 contaminated, `contended=false`,
`tokens_ok=true`, every `tokens_match_session=true`. The stdout block line records
baseline 44384.688 ms / candidate 44516.745 ms for the last visit per arm
(log-ratio +0.297 %); it is a single-block diagnostic with no verdict.

**This block is explicitly excluded from the noise budget and must never be
cited for or against any engine.**

## 4. Gate — gate_ane known-answer: GATE PASS

`python -m enginetailor.models.minicpm.gate_ane --command=known-answer
--snapshot $ENGINETAILOR_MODEL_DIR`, once, under both locks, 18:16:4xZ →
18:17:0xZ (< 1 min, well inside <= 20 min). Full stdout:
`evidence/stageG_stdout.log`; detail in `evidence/stage-G-gate-known-answer.md`.

| check | result |
|---|---|
| public / stock / candidate `passed` | true / true / true (agreement 1.0, en) |
| corrupt (+1 token roll) rejected | true |
| 2x-public-error rejected | true |
| public-x1.03 rejected | true |
| control budget non-vacuous (`public_passes_anchors`) | true |
| overall `passed` | **true** |

Per-cell (public): documents-1024 agreement 1.0, 103 confident positions, 0
confident flips, rms 0.02051; documents-2048 agreement 1.0, 89 confident
positions, 0 confident flips, rms 0.01996 — both within the frozen budget. Stock
and candidate each also score agreement 1.0 with zero confident flips. This is
the rehearsal-only known-answer form; the registered acceptance form remains the
bare module, which is `gate_module` above.

## 5. Semantic receipt — 16/16 identical, SEMANTIC REVIEW ACCEPTED

Trusted collector by absolute path (no `lock_run` nesting; it holds the shared
Mac Metal lock itself) against frozen reference
`campaigns/minicpm5-m4-ane-ctx-20261027b/original-output`, baseline
`4c01ced6…`/public vs candidate/`4c01ced6…`, output
`runs/minicpm-ctx-calibration-r2/semantic/`. Collection finished 18:18:09Z.

The engine source is unchanged from the baseline commit, so identical pairs were
expected; that is what was measured. All 16 cases (tool use / coding / retrieval
/ conversation, zh+en) are byte-identical — `pairs.json` token-id and text
equality is true for every case, and `pairs.md` records "Exact output identical:
True" 16 times. Reviewer identity and method are filled in `review.json`; there
are no changed answers, hence no per-case equivalence findings.
`semantic_compare.py --check-review` prints **SEMANTIC REVIEW ACCEPTED**.

## 6. Block validity, contamination and host state

| run | valid blocks | contaminated | contamination causes | disposition |
|---|---|---|---|---|
| r0 twin A/A | 10 | 0 | none observed | preserved noise budget |
| r1 main baseline/candidate | 1 | 0 | none | rejected (< 2 blocks), excluded |
| r1 candidate/MLX floor | 3 | 0 | none | preserved MLX floor |
| r2 minimal bench | 1 | 0 | none | rejected (< 2 blocks), excluded |

No block was voided: swapouts stayed at 8071165 across every r0/r1/r2 device
stage, no thermal pressure and no `contended` flag appeared.

Host state (r2, this task):

| boundary | swap used | swapouts | load 1-min |
|---|---|---|---|
| before stage B (18:02:02Z) | 1342.19 M | 8071165 | 4.50 |
| after stage B (18:16:01Z) | 1334.19 M | 8071165 | 2.91 |
| before stage G (18:16:4xZ) | 1334.19 M | 8071165 | ~2.9 |
| after stage G (18:17:14Z) | 1184.06 M | 8071165 | 3.59 |
| before stage S (18:17:27Z) | 1184.06 M | 8071165 | 3.19 |
| after stage S (18:18:31Z) | 1184.06 M | 8071165 | 3.37 |

The OS resized its dynamic swap file between stages B and G (total 3072 M ->
2048 M); swapouts did not change and no r2 timing depends on it. No model
process was left alive between stages. Locks were released (zero-length
advisory files remain, unlocked). Preserved r1 host boundaries: stage B
1430.19 M -> 1374.19 M swap, load 2.57 -> 1.92; stage G 1374.19 M unchanged,
load 1.76 -> 1.86; stage S 1374.19 M unchanged, load 2.59 -> 2.30.

## 7. The noise budget later tasks must cite (declared once; do not re-derive)

> **MiniCPM5-2B BF16 / Apple M4 / the six frozen longctx cells, batch 1.**
> The r0 twin A/A control over **10 valid blocks** gives a TTFT six-cell-sum
> Hodges–Lehmann shift of **-0.0768 %**, **SD 0.3196 %** and a two-sided exact
> sign-test **p = 0.7539** (twin faster in 6/10). The r1 MLX floor over **3
> valid candidate/MLX blocks** gives per-cell candidate/MLX ratios of
> **0.9797–1.0505 (TTFT)** and **1.0318–1.0914 (TPOT)**. Both are preserved,
> hash-bound measurements; **no later task may redraw or re-derive them.** The
> twin verdict is established for TTFT sums only — **TPOT twin usability is
> unproven**. The r2 minimal 1-block bench and the r1 single main block are
> explicitly **outside** this budget.

## 8. Measured vs inferred

- **Measured (this task):** digest matches; CPU smoke/tests/suite-id hashes;
  installed-vs-lock comparison; one 1-block bench (REJECT as pre-declared);
  gate_ane known-answer PASS with controls; 16/16 identical semantic pairs.
- **Re-derived from preserved artifacts (measured earlier, hash-verified now):**
  the r0 twin table and HL/SD/sign-p; the r1 per-block MLX ratios and per-cell
  medians for TTFT and TPOT.
- **Inferred / not re-measured:** TPOT twin usability (no r0 TPOT detail); any
  cause of the 1024-cell TTFT ratio sitting below parity (not investigated
  here); the general usefulness of the MLX floor as a production target.
- **Not claimed:** any speedup, source change, new default, merge or promotion.

## 9. Recipe findings

- `growing-window-ramp-cost-is-first-touch=HELD`. The measurement discipline the
  recipe names is honored here: every bench arm is a fresh process that first
  runs one untimed warmup request at the smallest cell, so first-touch
  per-shape cost is not charged to a timed cell; warm (timed) and cold
  (process/load) regions are reported separately, and the r2 1-block bench is
  kept out of the noise budget rather than averaged in. No new cold-vs-warm
  comparison was run in r2, so the recipe is held, not re-validated.
- `ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE`. This task makes
  no ceiling estimate, direction closure or skip disposition, and merges no win;
  the noise budget it declares is a measured variability bound, not a stale
  headroom estimate. When a later task does disposition directions, the recipe's
  re-derive-at-the-new-tip rule applies there, not here.

## 10. Direction conclusion

Read-only measurement recovered the calibration paperwork and established the
noise budget. Nothing was falsified about the engine and no optimization gain is
admitted (`archive_only`). Direction outcome `TESTED_STOP` /
`MEASURED_STOP`. A reopen requires a source change, a different model
snapshot/environment, a changed harness or frozen corpus, or a campaign decision
to spend a fresh paired calibration on a new tip — each as a separately
dispatched task with its complete acceptance set.

Timeline: dispatch/`.task-started` 18:00:13Z; deadline 19:40:12Z; stage P
18:00–18:03Z, stage B 18:02–18:15Z, stage G 18:16–18:17Z, stage S 18:17–18:18Z,
report 18:19Z onward — all inside the 100-minute worker budget and the
dispatch-pinned deadline.

TASK-DONE minicpm-ctx-calibration-r2

---
slug: m1pro-int8-weights-r1
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 52.491469
metric_after: 45.562160
metric_direction: lower
metric_level: L2
benchmark_repeats: 10
cell: m1pro-decode-bw
campaign_phase: path_bringup
backlog_id: m1pro-int8-weights
backlog_status: ELIGIBLE
campaign_cell_status: OPEN
floor_item: "1.1"
lifecycle_policy_version: 1
target_id: qwen3-06b-m1pro-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions_precision
precision: int8_g64
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-attention-at-floor-plus-math=HELD
direction_id: m1pro-int8-weights
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Int8 affine g64 weight-only quantization of the 28 MLP gate/up/down projections plus the tied embed/lm_head table, M-scoped so prefill stays BF16, admits a stable -15.25% paired suite TPOT (p=9.77e-4, 10/10 valid blocks, both A/A twins usable) with TTFT at noise and precision-gate PASS 193/193 confident tokens.
direction_evidence: RESULT.md,runs/m1pro-int8-weights-r1/bench-context/bench-context.json,runs/m1pro-int8-weights-r1/gate/main.log,runs/m1pro-int8-weights-r1/gate/negative.log,runs/m1pro-int8-weights-r1/gate/degraded.log,runs/m1pro-int8-weights-r1/semantic/receipt.json,runs/m1pro-int8-weights-r1/semantic/review.json
summary: M-scoped int8_g64 weight-only lane on the fusion variant cuts suite decode TPOT 13.20% (paired HL gain 15.25%, p=9.8e-4) with TTFT unchanged and the precision gate green.
---

# m1pro-int8-weights-r1 — int8_g64 weight-only lane, bench-block recovery

Candidate commit: **2eb361ae** (`task/m1pro-int8-weights-r1`, fast-forwarded from the
evidenced `task/m1pro-int8-weights`; tree identical, so every receipt below is bound to
the same two source commits `27b94ef7` + `2eb361ae`). Baseline arm: `de741a58` (the
dispatch base, unmodified `fusion`). Declared precision: **int8_g64**. No source file
outside the allowlist was touched, and nothing was edited in this session — the recovery
re-applied the existing candidate and re-drew only the measurement that the r1 attempt
lost to the flame-chase turn timeout.

## Decision trail (per the mandated loop)

1. **MEMORY** — `recipes/weight-only-w8-scoped-by-m-metal` (WIN on this exact M1 Pro:
   W8 at M=1 / BF16 at M>1, -20.94% decode-phase, TTFT restored, tied lm_head gated
   127/128) was the primary lever; `decode-attention-at-floor-plus-math` said the
   attention path is already at the floor and the remaining budget is **bytes/token**,
   predicting the gain shrinks at long context where KV dominates.
2. **EVIDENCE** — `runs/m1pro-custom-metal-gemv/RESULT.md`: BF16 weight matvecs already
   run at 96-100% of the GEMV roofline, so kernel work cannot pay; bytes read per token
   is the only weight-path lever. Byte budget (10:15Z amendment): 1.19 GB BF16
   weights/token vs 0.12 / 0.48 / 1.89 GB KV at 1K / 4K / 16K.
3. **HYPOTHESIS** — *If* the MLP projections and the tied table are converted to MLX
   affine int8 group 64 and dispatched through `quantized_matmul` only at M<=1, *then*
   decode TPOT falls in proportion to the weight bytes removed at 1K/4K and by less at
   16K, while TTFT (prefill, M>1) stays bit-identical and the confident-token precision
   guard stays >=97%.
4. **TRY / JUDGE** — the registered bench admits the gain and the precision gate passes;
   verdict ENABLE per the owner's 10:00Z rule 1 (an admitted gain integrates as ENABLE
   with `strategic_merge: true, default_on: true`, no effect-size floor). On the
   addendum's own WIN definition (cleared win bar on the default path, L2, gate PASS)
   this would also qualify as WIN; the owner's label is used deliberately.

## S1 — what the install does (candidate source, unchanged from 2eb361ae)

- **Roles quantized**: `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj` in all 28 layers
  plus the tied `embed_tokens` / `lm_head` table. Attention q/k/v/o stay BF16 (the
  owner's staged second step, deliberately not taken here).
- **Spec**: MLX affine, `bits=8`, `group_size=64`, pinned constants (`INT8_BITS`,
  `INT8_GROUP_SIZE`) — not env-tunable, because `int8_g64` is the declared precision.
- **M threshold**: `INT8_MAX_TOKENS_PER_FORWARD = 1`. At M<=1 the packed GEMV is used;
  above it the original `x @ w.T` runs bit-for-bit, so prefill/TTFT pays no dequant.
- **Table**: both BF16 and a hidden packed twin stay resident; the single-token gather
  dequantizes packed rows and the M=1 `as_linear` is `quantized_matmul`, while the M>1
  gather and output projection stay bit-identical. The BF16 tree stays pure BF16 so the
  trusted semantic collector accepts the post-install parameter tree.
- **Install-time proofs** (raise rather than drift): M=512 arm bit-identical to BF16;
  M=1 arm equals `quantized_matmul` and *differs* from BF16; packed spec equals
  `dequantize` then matmul; table gather equals dequantized packed row, differs from the
  BF16 row, and stays within 5e-2 relative drift.
- **Kill switch**: `ENGINETAILOR_FUSION_INT8=0` performs no packing, no private calls and
  no table rebind — exactly the pre-candidate install. Cleanup is symmetric (drops packed
  twins and the instance-bound `as_linear`; the BF16 source is never mutated).
- **Peak memory** (registered bench, per-arm): baseline `peak_mlx` 1.192 GB, candidate
  1.642 GB (+0.450 GB, +37.8%); peak RSS 1.792 GB vs 1.793 GB (+0.0%). Both weight sets
  resident is the cost of keeping the BF16 arm bit-identical; well inside the 12 GiB cap.

## S2 — unit tests

`python -m pytest tests/test_mlx_candidate_fusion.py -q` → **69 passed** (3.5 s) on
2eb361ae in this worktree. `python -m enginetailor.smoke` → **SMOKE PASS**.

## S3 — same-process prebench (r1 evidence, same commit)

3 alternating reps per tier, 128 greedy tokens, both Metal locks
(`runs/m1pro-int8-weights-r1/prebench/prebench.json`):

| tier | TPOT off (ms) | TPOT on (ms) | Δ TPOT | TTFT off | TTFT on | Δ TTFT |
|---|---|---|---|---|---|---|
| 1024 | 11.073 | 9.123 | −17.61% | 406.2 | 401.0 | −1.28% |
| 4096 | 14.376 | 11.720 | −18.47% | 2091.2 | 2078.8 | −0.59% |
| 16384 | 27.245 | 24.802 | −8.97% | 18160.5 | 18155.0 | −0.03% |

## S4 — registered bench (the owed 10-valid-block run)

`python -m enginetailor.models.mlx.bench_context run --out runs/m1pro-int8-weights/bench-context
--twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`
— 15:13:57Z → 16:03:16Z, **BENCH ADMIT**, exit 0. Two blocks of the twelve that ran were
arm-blind contaminated (block 1 and block 6: swap growth during the block), leaving
**10 valid blocks = 10 required**. Thermal pressure 0 at both ends; swap_used fell
1438.5 → 1337.0 MB over the window; free disk 30.8 → 30.6 GB; `contended: true` is
labelled, not voided.

| tier | TPOT baseline | TPOT candidate | Δ | TTFT baseline | TTFT candidate | Δ |
|---|---|---|---|---|---|---|
| 1024 | 11.077 | 9.060 | −18.21% | 398.00 | 399.57 | +0.39% |
| 4096 | 14.358 | 11.784 | −17.92% | 2079.02 | 2082.72 | +0.18% |
| 16384 | 27.056 | 24.717 | −8.64% | 18132.75 | 18155.84 | +0.13% |
| **suite** | **52.491** | **45.562** | **−13.20%** | — | — | — |

Verdict fields (from `bench-context.json`):

- TPOT — 10 pairs, workload gain **+15.25%** (Hodges-Lehmann paired), one-sided exact
  Wilcoxon `p_faster = 9.77e-4` (the smallest attainable with 10 pairs), `p_slower = 1.0`,
  `admitted: true`, `no_cell_regression: true`.
- TTFT (guard) — gain −0.08%, `p_faster = 0.862` → at noise, `no_cell_regression: true`.
- A/A twin — TPOT gain +0.2247% (`usable: true`, inside the registered ~0.3-0.5%
  calibration), TTFT gain −0.036% (`usable: true`); both twins usable.
- Candidate-vs-MLX TPOT ratio: **0.807 / 0.814 / 0.899** at 1K / 4K / 16K (baseline arm
  0.987 / 0.995 / 0.984 — the baseline sits on MLX as expected, so the ratios are
  credible). No tier is slower than MLX.
- `tokens_ok: true`, 128 output tokens per request, tokens stable across visits.
- Engine identity recorded in the bench: candidate `source_commit 2eb361ae`, `dirty:
  false`, variant `fusion`; baseline arm `source_commit de741a58`.

Byte reconciliation (honest, not a claim): the lane converts 839 MB of the 1.19 GB BF16
weights/token (MLP 528 MB → 281 MB incl. fp16 group scales/biases; tied table 311 MB →
165 MB), i.e. weight bytes/token 1192 → 798 MB (−33%). Including KV, bytes/token move
1315 → 921 MB (−30.0%) at 1K, 1684 → 1290 MB (−23.4%) at 4K, 3082 → 2688 MB (−12.8%) at
16K. Measured TPOT cuts realise **61% / 76% / 67%** of those byte cuts — below the
archived W8 lane's 85-103% band, and the shortfall is attributed, not hidden: the
un-quantized attention projections, norms, sampling and host-side step remain, and the
packed GEMV also reads per-group scales/biases.

## S5 — precision gate + both controls (re-run on 2eb361ae in this worktree)

`python -m enginetailor.models.mlx.gate_questions_precision --candidate-variant=fusion
--declared-precision=int8_g64` → **GATE PASS**.

| language | confident agree/total | confident % | unconditional agree/total | unconditional % |
|---|---|---|---|---|
| zh | 95/95 | 100.000 | 104/105 | 99.048 |
| en | 98/98 | 100.000 | 112/113 | 99.115 |
| **aggregate** | **193/193** | **100.000** | **216/218** | **99.083** |

Threshold 97% confident, margin threshold 1.0 logit, confident fraction 0.8853 of
positions, 16 independent requests, `declared_precision: int8_g64`, workload
`max_context 2048 / 512 prompt tokens / 128 steps`. Timing-side figure:
10.346 ms/token median (timing-only lane, not the acceptance metric).

Controls, both convicted:

- `--negative-control`: 0/193 confident (0.000%) → `CONTROL PASS: corrupted real-question
  predictions convicted in Chinese and English`.
- `--degraded-control`: 165/193 confident (85.492%; zh 81/95, en 84/98), below the 97%
  bar → `CONTROL PASS: degraded confident-token agreement convicted`.

Receipts: `runs/m1pro-int8-weights-r1/gate/{main,negative,degraded}.log`. Re-running on
the identical commit reproduced the 2eb361ae receipt bit-for-bit on the correctness
counts (193/193, 216/218).

## S6 — semantic review of the frozen originals

Collected by the trusted `orchestrate/semantic_compare.py` against the campaign's frozen
original output (`--baseline 8b9ab94f…`, reference
`campaigns/qwen3-m1pro-decode-bw-20261027-glmh/original-output`, candidate variant
`fusion`) into `runs/m1pro-int8-weights-r1/semantic/`; candidate answers are
byte-identical to the r1 collection (`candidate.json` sha256 `768a4b5c…`).

**16/16 accepted: 13 identical, 3 equivalent, 0 uncertain, 0 rejected.** Every answer
finished at eos with 0 replacement and 0 control characters; no truncation anywhere.
The three changed pairs, read in full and quoted in `review.json`:

- `house` (zh) — original `霍格沃茨的**魔法部**。` → candidate `霍格沃茨的**黑魔法学院**。`
  Both name a non-house institution; the change swaps one wrong institution for another
  in the same answer class, adds no claim and loses no required element. Original error
  preserved, not repaired and not worsened → equivalent.
- `platform` (zh) — original `…从伦敦的**伦敦站**出发，终点站是**霍格沃茨**。` → candidate
  `…从伦敦的**伦敦站**出发。` Same wrong station, neither gives a platform; the dropped
  clause (terminus) was an unasked extra, not a required element → equivalent.
- `voldemort-en` — `Voldemort's original full name is **Harry James Potter**.` →
  `Voldemort's full name is **Harry James Potter**.` Same wrong claim, wording only →
  equivalent.

Five frozen originals are themselves wrong (`house`, `platform`, `voldemort`,
`voldemort-en`, `false-premise*`); those errors pre-date the optimization and, where the
answer changed, remain errors of the same class. None is an optimization regression.

## Recipe outcomes

- **`weight-only-w8-scoped-by-m-metal` = HELD.** The W8 win reproduces inside the fusion
  slot: int8 affine g64 at M=1 with the BF16 arm bit-identical at M>1, TTFT at noise
  (+0.13…+0.39%, none significant), tied lm_head quantized together with the MLP, and a
  kill switch that restores the BF16 path. Central claim (decode falls, prefill does not
  pay) held with a −15.25% paired suite gain. Sub-claim that W8 realises 85-103% of its
  byte cut did **not** transfer at this scope (61-76% here) — recorded, not smoothed.
- **`decode-attention-at-floor-plus-math` = HELD.** Its actionable clause (the remaining
  lever is bytes/token, not more attention kernels) is what this lane exploited, and its
  forecast that the gain dilutes as KV grows is confirmed quantitatively: −18.2% at 1K,
  −17.9% at 4K, −8.6% at 16K against a byte-cut that shrinks 30% → 23% → 13%. The
  long-context KV-swap ANTI arm was not exercised (no KV change was made) and remains
  anti.

## VERDICT docstrings

- `candidate_fusion.install / _install_int8` — **VERDICT: WIN (admit, default ON).** The
  M-scoped int8_g64 lane is admitted by the registered paired bench (10/10 valid blocks,
  p=9.8e-4) with TTFT neutral and the precision gate green; `ENGINETAILOR_FUSION_INT8=0`
  is the rollback.
- `_make_int8_linear_call` (MLP dispatch) — **VERDICT: WIN.** Carries the decode gain;
  the M>1 arm is proven bit-identical at install time, so prefill cannot regress.
- `_make_int8_embedding_call` / `_make_int8_as_linear_call` (tied table) — **VERDICT:
  WIN.** Quantizing the 311 MB table is what makes the 1K tier's large gain possible; the
  packed rows are what the decode path actually reads.
- Attention q/k/v/o quantization — **VERDICT: NOT TRIED.** Staged second step per the
  owner's order; the gate has 193/193 margin at the current scope and the byte model says
  another 352 MB/token (−176 MB) is still on the table. That is a new hypothesis, not
  this task's result, and it is left to the manager to register.

## Recommendation / next lever (not self-dispatched)

The obvious continuation is int8 on the attention projections, which would take weight
bytes/token from 798 MB to ~622 MB (another −22%) and should help the 1K/4K tiers more
than 16K. It is **not** authorized here.

## Evidence map

- `runs/m1pro-int8-weights-r1/bench-context/bench-context.json` — registered bench
  (verdict, blocks, medians, arms, memory, host envelope).
- `runs/m1pro-int8-weights-r1/gate/{main,negative,degraded}.log` — precision gate and both
  controls.
- `runs/m1pro-int8-weights-r1/semantic/{receipt,review,pairs}.json|md` — semantic review.
- `runs/m1pro-int8-weights-r1/prebench/prebench.json` — same-process prebench (r1).

TASK-DONE m1pro-int8-weights-r1

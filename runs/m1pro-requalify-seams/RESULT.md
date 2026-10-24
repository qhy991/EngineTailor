---
slug: m1pro-requalify-seams
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "1024-token TTFT slower than the dispatch base (-9.6 %, p_slower=0.00195); TPOT faster at every tier; gate and semantic review clean"
metric_name: suite_tpot_ms
metric_before: 64.3715
metric_after: 57.2034
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen3-m1pro-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: cross-backend-norm-rope-cast-parity=DID_NOT_HOLD;compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD;parity-seam-table-memoization=NOT_APPLICABLE;iterative-denoise-graph-replay=NOT_APPLICABLE
direction_id: m1pro-parity-seams-fastpath
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Re-qualifying the pinned blob 08e12ce4 (candidate_fusion.py sha256 6a2afd11…) reproduces its TPOT win against the dispatch base (suite 64.3715 -> 57.2034 ms, Hodges-Lehmann gain 0.1256, one-sided exact Wilcoxon p=0.000977, every tier p=0.000977, GATE PASS 218/218) but the registered bench is still REJECTED for a reason the amendment does not remove: the 1024-token TTFT cell is significantly slower than the base (492.6 -> 550.8 ms, median gain -9.62 %, p_slower=0.00195, Bonferroni-significant) while the A/A twin is usable, so the TTFT guard fails and the fused fast path is not admitted.
direction_evidence: RESULT.md,runs/bench-context/bench-context.json,runs/m1pro-requalify-seams/bench.log,runs/m1pro-requalify-seams/gate.txt,runs/m1pro-requalify-seams/gate-negative-control.txt,runs/m1pro-requalify-seams/semantic/review.json
direction_reopen_trigger: A fusion generator whose 1024-token TTFT is not slower than the dispatch base (remove the per-request first-token/lookahead overhead while keeping the mx.fast seam TPOT gain), then a fresh >=10-block registered bench plus the unchanged gate and semantic review; the prior campaign's single-tier probe attributes the residual TPOT gap to per-layer Python seam dispatch, which is a separate lever.
summary: The pinned fusion fast path re-qualifies its 11.1 % TPOT win and 218/218 gate on the current base, but a reproducible, statistically significant 1K TTFT regression (p_slower=0.00195) fails the unchanged TTFT guard, so the registered bench is not admitted under the amendment.
---

# RESULT — m1pro-requalify-seams (re-qualify the fusion fast path under the amended MLX floor)

## 1. What was landed

- Cherry-picked exactly `08e12ce4bd4532676ff730161c13cf8c7aff3b91`
  (`task/qwen3-m1pro-ctx`) onto the dispatch base `a2395d49`; the pick applied
  cleanly (no conflict) and the resulting commit is `46d9fb57`.
- Required end state verified: `enginetailor/models/mlx/candidate_fusion.py`
  sha256 = `6a2afd1131f8b7a53b188656dfaf1185d1ba1d014b46b2ad6953dbcb58ed665c`
  (exact match to TASK §2). `tests/test_mlx_candidate_fusion.py` also matches
  the pinned commit (`d188a6d7…`). No edit, no reconciliation, no other path
  touched; the diff between `.task-base` and HEAD is exactly the two declared
  source paths.
- Environment: Qwen3-0.6B BF16 revision `c1899de2…` from the local HF cache;
  mlx 0.31.2, mlx-lm 0.31.3, Python 3.14.6; no vendor/package edits, no
  install/upgrade (shared venv untouched).

## 2. Evidence: what the dispatch cost was (memory + profiling)

The lever is the two oracle-alignment seams inherited from the M4 parity work,
as measured in the archived campaign (same chip, same base, same pins):

| seam | instances/step | before | after (`mx.fast`) |
|---|---|---|---|
| FP32-weight RMSNorm | 113 | 1.733 ms | 0.870 ms |
| explicit BF16 rotate-half RoPE | 56 | 0.942 ms | 0.581 ms |

(1K decode probe, same process, per-token medians; archived `runs/qwen3-m1pro-ctx`.)
Everything else in the decode block was already near the MLX floor on this chip:
the compiled explicit-state block boundary measured 12.82 ms with blocks vs
12.66 ms without at 1K, and the `generate_step`-style lookahead moved the same
loop 12.67 -> 11.96 ms/token. The residual against stock `mlx_lm.generate_step`
after those changes is ~0.7-1.0 ms/token. This task did not re-profile; it is a
re-timing of the pinned source, and the archived probe is reused as the
mechanism evidence.

## 3. Hypothesis (falsifiable)

Under the Owner amendment ("the MLX floor is a target, not a veto"), the pinned
fusion fast path should meet the amended win bar on the current dispatch base:
TPOT verdict admitted, **no TTFT tier significantly slower by > 1 %**, A/A twin
usable, engine tokens equal and stable, and `GATE PASS` from
`gate_questions`. **Falsified on the TTFT clause** (see §4).

## 4. Registered bench (10 valid ABBA/BAAB blocks)

Registered argv (TASK §3.2, unchanged):

```
python -m enginetailor.models.mlx.bench_context run --out runs/bench-context \
  --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

The worker's Seatbelt fence denies `/bin/ps` (a copied binary is SIGKILLed), and
`bench_context.hold_locks` uses that one probe only to learn whether an ancestor
already holds the Metal locks. As in the archived campaign, the registered CLI
was therefore run through the same documented launcher
(`runs/m1pro-requalify-seams/bench_launcher.py`, untracked, sha256
`951a69eb…`) that replaces **exactly** that probe with "no ancestor holds the
lock". Every arm, block schedule, metric, twin and verdict path is the stock
module; `hold_locks` then takes both Metal locks with `flock` as usual.
Receipt: `runs/bench-context/bench-context.json`; stdout log:
`runs/m1pro-requalify-seams/bench.log`.

Host: start 2026-10-24T09:44:20Z, end 10:28:31Z (44 min), load 4.17/5.30/5.15 ->
5.91/6.41/5.67, thermal 0, swap used 1912.69 -> 1736.56 MiB (swapouts unchanged
6708906), free disk 64.5 -> 64.4 GB, `contended: true`; 10/10 blocks valid,
0 contaminated. Candidate arm: commit `46d9fb57`, `dirty: false`, blob
`6a2afd11…`. Baseline arm: exported `.task-base` `a2395d49`, blob `7dc07b6a…`.

TPOT (`suite_tpot_ms`, lower is better), 10 valid blocks:

| tier | base | candidate | MLX | cand/MLX | base/MLX | median gain |
|---|---|---|---|---|---|---|
| 1024 | 14.6415 | 12.2540 | — | 1.0972 | 1.3093 | 19.19 % |
| 4096 | 17.9892 | 15.5814 | — | 1.0778 | 1.2470 | 15.36 % |
| 16384 | 31.7407 | 29.3681 | — | 1.0700 | 1.1581 | 8.12 % |
| **sum** | **64.3715** | **57.2034** | | | | **12.56 %** (HL) |

- TPOT verdict: **admitted** — one-sided exact Wilcoxon p = 0.000977 (minimum
  attainable at n = 10), Hodges-Lehmann gain 0.125627, every tier p = 0.000977,
  `no_cell_regression: true`.
- TTFT verdict: **rejected** — `no_cell_regression: false`. 1024: base
  492.60 ms -> candidate 550.80 ms (median gain -9.62 %, p_slower = 0.001953,
  below the Bonferroni threshold 0.05/3); 4096: +5.56 % (p_faster = 0.000977);
  16384: +2.51 % (p_faster = 0.000977). The 1K regression is not one outlier:
  the candidate is slower in 9/10 blocks, and its 1K TTFT is bimodal
  (~455 ms / ~665 ms across its two visits in a block) while the base is stable
  at ~490 ms.
- A/A twin: **usable** — TPOT workload gain 0.00078, p_faster 0.0068;
  TTFT workload gain -0.00063, p_slower 0.348, per-tier 1024 p_slower 0.348.
  The harness is therefore calibrated, so the 1K TTFT delta is attributable to
  the candidate, not to host noise.
- Tokens: `tokens_ok: true` — every engine arm equals its trusted session loop
  at warmup and stays stable across visits; `tokens_agree_baseline_mlx: false`
  (the engine and stock MLX legitimately differ; the registered equality is
  against the trusted session loop).
- **Verdict: `BENCH REJECT reasons=TTFT tier regression; candidate TPOT slower
  than MLX at 1024,4096,16384`.** The amendment removes only the second reason.
  The TTFT reason is outside the amendment, so the candidate is **not admitted**.

Mandatory per-tier MLX ratios (reported, not an admission veto):

| arm | tpot_mlx_ratio 1K/4K/16K | ttft_mlx_ratio 1K/4K/16K |
|---|---|---|
| base | 1.3093 / 1.2470 / 1.1581 | 1.0332 / 1.1989 / 1.1333 |
| candidate | **1.0972 / 1.0778 / 1.0700** | **1.1485 / 1.1352 / 1.1055** |

## 5. Gate (accept authority) — PASS

`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
(`runs/m1pro-requalify-seams/gate.txt`):

```
stage=real_questions language=zh agree=105 total=105 percent=100.000 PASS
stage=real_questions language=en agree=113 total=113 percent=100.000 PASS
stage=real_questions aggregate=true agree=218 total=218 percent=100.000 PASS
GATE PASS top1=218/218 median_ms_per_token=12.286007
```

Negative control (`--negative-control`, `runs/m1pro-requalify-seams/gate-negative-control.txt`):
0/218 corrupted predictions agree, `CONTROL PASS: corrupted real-question
predictions convicted in Chinese and English`.

## 6. Semantic review — accepted

Collected with the trusted `orchestrate/semantic_compare.py` against the
campaign's frozen reference
`campaigns/qwen3-m1pro-ctx-20261024/original-output` at candidate commit
`46d9fb57`, baseline `a2395d49`, variants `public` vs `fusion`
(`runs/m1pro-requalify-seams/semantic/`). 14/16 answers are byte-identical. The
two changed pairs both preserve the original's factual error and were reviewed
pair by pair:

- `house` (zh) — original `霍格沃茨的**魔法部**。`; candidate
  `霍格沃茨的哈利·波特被分到**魔法部**。`. Same wrong entity (Ministry of
  Magic instead of Gryffindor); the candidate adds the question's subject. No
  new claim, no truncation (17 generated tokens, EOS). Recorded `equivalent`.
- `platform` (zh) — original `霍格沃茨特快列车从伦敦的**伦敦站**出发，终点站是
  **霍格沃茨**。`; candidate `霍格沃茨特快列车从伦敦的**伦敦站**出发。`. Same
  wrong "伦敦站" departure and the same missing King's Cross / 9¾; the
  candidate drops only the trailing, unasked terminus clause. No new error,
  no lost required answer. Recorded `equivalent`.

`--check-review` prints `SEMANTIC REVIEW ACCEPTED`. Reviewer: flame-chase
worker (agent), read complete paired answers.

## 7. What each recipe changed

- `cross-backend-norm-rope-cast-parity` — **DID_NOT_HOLD.** The recipe's
  prescription is to retain the oracle's explicit, cast-ordered seams. The
  pinned candidate deliberately replaces them with `mx.fast` fused primitives
  (bounded at one BF16 ulp versus the seam, asserted in the unit test) and the
  unchanged gate still passes 218/218 with clean semantics, i.e. the explicit
  seam is not required for acceptance on this target and is the measured cost.
- `compile-fusion-of-parity-mandated-seams` — **DID_NOT_HOLD.** The pinned
  source keeps the compiled explicit-state block boundary, but this bounded
  re-qualification has no blocks-off arm, and the archived single-tier probe on
  this chip measured it neutral (12.82 ms with blocks vs 12.66 ms without).
  The M4 (+2.1 %) transfer does not reproduce; no TPOT credit is attributed to
  this recipe here.
- `parity-seam-table-memoization` — **NOT_APPLICABLE.** The candidate removes
  the explicit RoPE/norm seams, so there are no position-only tables to
  memoize; the base already carried the memoization.
- `iterative-denoise-graph-replay` — **NOT_APPLICABLE.** CUDA-graph
  capture/replay has no MLX analogue; the MLX-equivalent mechanism
  (`mx.compile`) is covered by the previous recipe and measured neutral here.

## 8. VERDICT docstrings

- `candidate_fusion` module (pinned blob, unmodified):
  **ENABLE on TPOT, REJECT on the registered admission** — the mx.fast seam
  fast path plus the pipelined `generate_tokens` is a large, statistically
  solid TPOT win (12.56 % suite, every tier, gate 218/218, semantics clean),
  but it pays a reproducible ~58 ms first-token penalty at 1K
  (p_slower=0.00195) that fails the unchanged TTFT guard.
- `_fast_rmsnorm` / `_fast_rope` (pinned): **ENABLE** as the seam mechanism —
  the TPOT gain is attributed to these per the archived same-process probe;
  the gate accepts the one-ulp cast-order deviation.
- `generate_tokens` (pinned lookahead): **REJECT as submitted** — the lookahead
  is part of the tested source and its 1K first-token cost is what blocks
  admission; keep the diff as evidence, do not default it on.
- `_decoder_block_body` / `_decoder_block_call` (pinned): **ENABLE
  (inherited M4 boundary)** — measured neutral within noise on this chip and
  retained as scaffolding, not credited in this run.

## 9. Deviations and caveats

- `bench_context` probes `/bin/ps`, which the worker Seatbelt denies
  (`PermissionError`; a copied binary is SIGKILLed). The registered command was
  run through the same documented launcher used by the archived campaign
  (`runs/m1pro-requalify-seams/bench_launcher.py`, untracked, copied verbatim
  from `EngineTailor/runs/qwen3-m1pro-ctx/evidence/bench_launcher.py`) that
  replaces only that ancestor probe with `""`. The bench logic, arms, judge and
  thresholds are untouched.
- The first, crashed attempt created an empty `runs/bench-context/` before
  failing at `hold_locks`; it is preserved (not deleted) as
  `runs/m1pro-requalify-seams/attempt1-empty-out/` so the registered `--out`
  path could be created fresh by the real run.
- The host was contended (`contended: true`, load ~4-6) but the A/A twin is
  usable in every cell and no block was contaminated, so the comparison stands.
- The 1K TTFT point estimate was already negative in the archived campaign
  (-7.2 %, p_slower=0.116, not significant with a noisier base arm); this fresh
  timing makes the same regression significant. The candidate therefore has a
  reproducible 1K first-token penalty that a re-run would not remove; a new
  bench redraw is not warranted.
- No vendor/library source was edited; no package was installed or upgraded.

## 10. Outcome and handoff

Gate PASS, smoke PASS, semantic review clean, TPOT admitted, but the registered
bench is **not admitted** for a reason other than the removed MLX floor (the
TTFT guard), so the task verdict is **STOP**. The pinned diff (`46d9fb57`) is
committed on the task branch for archival; `RESULT.md` and `runs/**` stay
untracked. Reopening requires a generator without the 1K first-token penalty,
then a fresh 10-block registered bench and the unchanged gate.

TASK-DONE m1pro-requalify-seams

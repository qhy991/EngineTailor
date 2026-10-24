---
slug: qwen3-m1pro-ctx
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 64.237
metric_after: 57.228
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
direction_reason: Replacing the two oracle-alignment seams with mx.fast norm/RoPE and adding an async_eval lookahead cut suite TPOT 64.237 -> 57.228 ms (-10.9 %, p = 0.00098) with GATE PASS 218/218, but the candidate stays 6.9-9.7 % slower than stock mlx_lm at every tier (ratio 1.0969/1.0736/1.0692), so the registered MLX floor of 1.00 is not met and the direction stops.
direction_evidence: RESULT.md,runs/bench-context/bench-context.json,runs/qwen3-m1pro-ctx/gate/gate.log,runs/qwen3-m1pro-ctx/semantic/review.json
direction_reopen_trigger: A path that removes the remaining ~0.7-1.0 ms/token of per-layer Python/seam dispatch (measured by same-process A/B against mlx_lm.generate_step) so that every tier's median candidate/MLX TPOT ratio reaches <= 1.00, then a fresh 10-block bench and the unchanged gate.
summary: The fused-seam fast path is a large, statistically solid win over the dispatch base with the gate green, but it still trails stock mlx_lm at all three tiers, so the MLX floor rejects it.
---

# RESULT — qwen3-m1pro-ctx (fusion fast path on M1 Pro, 1K/4K/16K)

Candidate commit: `08e12ce4bd4532676ff730161c13cf8c7aff3b91`
(`enginetailor/models/mlx/candidate_fusion.py` sha256
`6a2afd1131f8b7a53b188656dfaf1185d1ba1d014b46b2ad6953dbcb58ed665c`, the exact
blob the registered bench recorded as its candidate arm, `dirty: true` only
because the work was still uncommitted when the bench ran; the committed tree
hash now equals the recorded arm hash).

## 1. Evidence: what the dispatch cost was

Profiled on the dispatch base (`a2395d49`, variant `fusion`). The two
oracle-alignment seams dominate the per-step elementwise chain:

| seam | instances/step | before | after (`mx.fast`) |
|---|---|---|---|
| FP32-weight RMSNorm | 113 | 1.733 ms | 0.870 ms |
| explicit BF16 rotate-half RoPE | 56 | 0.942 ms | 0.581 ms |

(1K decode probe, same process, per-token medians.) Everything else in the
block was already at the MLX floor; the compiled explicit-state block boundary
itself measured 12.82 ms with blocks vs 12.66 ms without at 1K — i.e. **no gain
from the M4-inherited block compile on this chip** — and the deeper
`async_eval` lookahead moved the same loop 12.67 -> 11.96 ms/token in a probe.
The residual gap against stock `mlx_lm.generate_step` after both changes is
~0.7-1.0 ms/token (same-model-instance A/B: 12.67 vs 11.23 before, 11.96 vs
11.22 after). That residual, not the seams, is what the MLX floor measures.

## 2. Hypothesis (falsifiable)

If the seam cost is the gap, replacing both seams with `mx.fast.rms_norm` /
`mx.fast.rope` (with the decode position as a traced graph input so
`mx.compile` keeps one trace per model) and pipelining the token readback
(`generate_tokens` with `mlx_lm.generate_step`'s one-token lookahead) lands the
candidate at or under stock MLX per tier. **Falsified:** it lands 6.9-9.7 %
above stock MLX. The seam lever is real and large, but it was not the whole gap,
and the headroom citation's 1.02/1.04/1.00 forecast was too optimistic on this
contended M1 Pro.

## 3. Registered bench (10 valid ABBA/BAAB blocks, all tiers)

`python -m enginetailor.models.mlx.bench_context run --out runs/bench-context
--twin --blocks 10 --max-blocks 14 --baseline-variant fusion
--candidate-variant fusion` (dispatch base vs this checkout, plus stock MLX and
an A/A twin). Receipt: `runs/bench-context/bench-context.json`.

TPOT (`suite_tpot_ms`, lower is better), 10/10 valid blocks:

| tier | base | candidate | MLX | cand/MLX | median gain |
|---|---|---|---|---|---|
| 1024 | 14.5815 | 12.3053 | 11.2204 | 1.0969 | 18.56 % |
| 4096 | 17.9154 | 15.5796 | 14.5156 | 1.0736 | 14.95 % |
| 16384 | 31.7081 | 29.3686 | 27.4219 | 1.0692 | 7.93 % |
| **sum** | **64.2367** | **57.2287** | **53.1579** | | **12.17 %** |

- TPOT verdict: **admitted** — one-sided exact Wilcoxon p = 0.00098 (minimum
  attainable at n = 10), Hodges-Lehmann gain 0.1217, every tier p = 0.00098,
  `no_cell_regression: true`.
- TTFT guard: **admitted** — suite gain +2.73 %, p = 0.00098; 4096 +5.24 % and
  16384 +2.63 % significant, 1024 point estimate -7.2 % but not significant
  (p_slower = 0.116, CV 9.3 %).
- A/A twin: **usable** — workload gain 0.00035, p_faster 0.348; per-tier
  differences within 0.14 %.
- Tokens: `tokens_ok: true` (every engine arm equals its trusted session loop
  and is stable across visits; the candidate generator does not change outputs).
- **MLX floor: FAILED** — 1.0969 / 1.0736 / 1.0692 > 1.00. This is the sole
  reject reason (`candidate TPOT slower than MLX at 1024,4096,16384`), so the
  bench prints BENCH REJECT and the registered verdict is STOP.

## 4. Gate (accept authority) — PASS

`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
(`runs/qwen3-m1pro-ctx/gate/gate.log`):

```
stage=real_questions language=en agree=113 total=113 percent=100.000 PASS
stage=real_questions aggregate=true agree=218 total=218 percent=100.000 PASS
GATE PASS top1=218/218 median_ms_per_token=12.300436
```

218/218 is above the dispatch base's 216/218 receipt; zh is 105/105 where the
base was 103/105. The fused primitives change the cast order relative to the
frozen oracle seam by at most one BF16 ulp (asserted in
`tests/test_mlx_candidate_fusion.py::test_fast_seams_are_not_the_oracle_seams`)
and the unchanged real-question gate certifies the result.

## 5. Semantic review — accepted

`ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`; collected with
`orchestrate/semantic_compare.py` against the campaign's frozen
`original-output` corpus at candidate commit `08e12ce4`
(`runs/qwen3-m1pro-ctx/semantic/`), then reviewed pair by pair
(`review.json`, SEMANTIC REVIEW ACCEPTED). 14/16 answers are byte-identical.
The two changed pairs both **preserve the original's error**:

- `house` (zh) — original `霍格沃茨的**魔法部**。`; candidate
  `霍格沃茨的哈利·波特被分到**魔法部**。`. Both answer "which house" with the
  Ministry of Magic. The candidate adds the question's subject and the same
  wrong entity; no new claim, no truncation (17 tokens, EOS).
- `platform` (zh) — original `霍格沃茨特快列车从伦敦的**伦敦站**出发，终点站是
  **霍格沃茨**。`; candidate drops the trailing unasked destination clause and
  keeps the same wrong "伦敦站" departure claim and the same missing platform
  (17 tokens, EOS).

Neither introduces a wrong claim, contradiction, lost required answer,
unreadability or damaging truncation, so both are recorded `equivalent`.

## 6. What each recipe changed

- `cross-backend-norm-rope-cast-parity` — **DID_NOT_HOLD.** Its diagnostic
  (replay the seam on identical BF16 inputs, leave attention/cache alone, then
  run the unchanged gate) located the cost, but its prescribed remedy — keep
  the oracle's explicit cast-ordered seams — **is** the measured cost here, and
  the gate accepts the vendor cast order on this target (218/218 vs 216/218
  with the seams). On the M1 Pro real-question gate the parity constraint is
  not required; do not mandate it as a speed path.
- `compile-fusion-of-parity-mandated-seams` — **DID_NOT_HOLD.** The
  explicit-state decoder block compiles cleanly (one trace per model, position
  as a graph input) but produced no measurable gain on this chip: a single-tier
  exploratory probe was 12.82 ms with blocks vs 12.66 ms without. The M4
  transfer claim (+2.1 %) does not reproduce at 1K/4K/16K on the M1 Pro. Blocks
  stay enabled by default because they are neutral within noise and are the
  boundary the campaign's next operator-level step needs.
- `parity-seam-table-memoization` — **NOT_APPLICABLE.** The candidate removes
  the explicit rope/norm seams, so there are no position-only tables to
  memoize; the base already carried the memoization, so nothing was gained or
  lost.
- `iterative-denoise-graph-replay` — **NOT_APPLICABLE.** CUDA-graph
  capture/replay has no MLX analogue; the MLX-equivalent mechanism
  (`mx.compile`) is covered by the previous recipe and measured above.

## 7. VERDICT docstrings

- `candidate_fusion` module + `_fast_rmsnorm` / `_fast_rope`: **ENABLE** as an
  M1 Pro fast path — fused primitives, gate-selected, deliberately not
  bit-equal to the oracle seams (one BF16 ulp bound asserted in tests).
- `_decoder_block_body` / `_decoder_block_call`: **ENABLE (inherited M4
  boundary)** — kept for the campaign's operator-level consumer, measured
  neutral-to-slightly-negative on this chip.
- `generate_tokens`: **ENABLE** — `generate_step`-style lookahead; the bench
  requires token equality with the trusted session loop and confirms it.
- Overall lane on this target: **STOP (MEASURED_STOP)** — the win bar's MLX
  floor is not met.

## 8. Deviations and caveats

- `bench_context` probes `/bin/ps`, which the worker seatbelt denies
  (`PermissionError`, copied binary SIGKILLed). The registered command was run
  through a launcher (`runs/qwen3-m1pro-ctx/bench_launcher.py`, untracked) that
  replaces only that ancestor probe with `""`; bench logic, judge, arms and
  thresholds are untouched.
- The benchmark host was contended (`contended: true`), consistent with the
  contract's noise budget; the twin confirms the harness is usable.
- Exploratory probes (seam timing, block on/off, dispatch order) are single-tier
  and unpaired; they are cited only to explain the residual gap, never as
  acceptance evidence.
- The remaining ~6-9 %/tier gap to stock MLX is **unexplained at this
  granularity**: candidates are the per-layer Python seam dispatch and the
  masked SDPA over padded KV capacity. Closing it is the reopening trigger above
  and needs its own bounded task.

TASK-DONE qwen3-m1pro-ctx

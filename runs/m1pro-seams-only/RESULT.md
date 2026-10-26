---
slug: m1pro-seams-only
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "1024-token TTFT slower than the dispatch base (493.26 -> 554.19 ms, median gain -11.26 %, p_slower=0.0098, Bonferroni-significant); TPOT faster at every tier; gate 218/218 and semantic review clean"
metric_name: suite_tpot_ms
metric_before: 64.3282
metric_after: 59.1223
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
direction_reason: Removing the generate_tokens lookahead from the verified fast path does NOT remove the 1024-token TTFT regression (493.26 -> 554.19 ms, median gain -11.26 %, p_slower=0.0098), so the "lookahead is the whole TTFT cost" hypothesis is falsified and the registered bench is still rejected on the unchanged TTFT guard; an env-gated diagnostic with the compiled decoder-block install disabled attributes the whole penalty to that boundary (1K TTFT 482.65 -> 460.04 ms, +5.04 %, p_faster=0.0156; 1K TPOT +10.50 %, admitted), not to the mx.fast seams, which a family-level op probe measures as 44.28 ms per 1K prefill FASTER than the base seam pair.
direction_evidence: RESULT.md,runs/bench-context/bench-context.json,runs/m1pro-seams-only/bench.log,runs/m1pro-seams-only/gate.txt,runs/m1pro-seams-only/gate-negative-control.txt,runs/m1pro-seams-only/semantic/review.json,runs/diag-1k-blocks-off/bench-context.json,runs/m1pro-seams-only/seam_probe.json
direction_reopen_trigger: Land the same mx.fast seams with the compiled explicit-state decoder-block install disabled by default (the already-present ENGINETAILOR_FUSION_BLOCKS=0 path) and run the SAME >=10-block registered bench plus gate and semantic review; the 6-block 1K diagnostic predicts TTFT-neutral-plus and +10.5 % TPOT there, but it is not an admission and must be re-registered as a separate candidate. Also reopen if a TTFT-neutral compiled block body is found (the 1K slow mode is stochastic, ~+200 ms on 12/20 candidate visits, and its trigger is unattributed).
summary: The seams-only split keeps the TPOT win (suite 64.3282 -> 59.1223 ms, +8.81 % HL, p=0.000977, gate 218/218, semantics clean) but does not clear the TTFT guard at 1K, so the registered bench stays unadmitted; the measured carrier is the inherited compiled decoder-block install, not the lookahead generator and not the mx.fast seams.
---

# RESULT — m1pro-seams-only (land the mx.fast seams WITHOUT the lookahead generator)

## 1. What was landed

Commit `878c73c1` on `task/m1pro-seams-only`, exactly the two declared source
paths (`enginetailor/models/mlx/candidate_fusion.py`,
`tests/test_mlx_candidate_fusion.py`; `fusion_kernels.py` was never created):

- **Kept**: `_fast_rmsnorm` (`mx.fast.rms_norm`), `_fast_rope` (`mx.fast.rope`),
  `install()`, and the compiled explicit-state decoder-block boundary
  (inherited scaffolding), all taken verbatim from the verified fast path
  `08e12ce4` / `46d9fb57`.
- **Removed**: the entire `generate_tokens(runner, prompt_ids, max_tokens)`
  export and its now-unused `Iterable`/`Sequence` imports. Required end state
  asserted in the test suite:
  `getattr(candidate_fusion, 'generate_tokens', None) is None`.
- Tests: the lookahead test and its fake model/session were replaced by that
  absence assertion; the seam-parity and install/cleanup tests are unchanged.
  7/7 pass.

`python -m enginetailor.smoke` → **SMOKE PASS** (before and after the edit).

## 2. Evidence (memory + profiling)

**Memory (what the campaign already knew).** The archived single-tier probe
named the two seams as the TPOT cost (FP32-weight RMSNorm 113 calls/step
1.733 → 0.870 ms; explicit BF16 RoPE 56 calls/step 0.942 → 0.581 ms) and the
`generate_step` lookahead as a further 12.67 → 11.96 ms/token. The full fast
path then failed the TTFT guard at 1K. TASK §2's hypothesis: the lookahead is
the whole TTFT cost.

**Op probe at prefill shape (`runs/m1pro-seams-only/seam_probe.py`, this box,
1K, family-level, one synchronize per family pass so the number is device time
and not host sync latency):**

| family (calls per model call) | base seam | candidate seam |
|---|---|---|
| rope, 56 calls (q,k × 28 layers) | 12.879 ms | 2.061 ms |
| norm, 113 calls | 38.732 ms | 5.274 ms |
| **per 1K prefill** | **51.611 ms** | **7.335 ms** (−44.28 ms) |

So the seam swap alone should make a 1K prefill ~44 ms *faster* (≈ −9 % TTFT).
It cannot explain a regression. This is the first piece of evidence that the
`mx.fast` seams are not the 1K TTFT carrier.

**Wall share of the registered run.** TTFT at 1K is ~490 ms of prefill
(2 chunked passes of 512/511 tokens plus one decode-shaped final call, each
chunk followed by `eval` + `sync` + `mx.clear_cache()` inside
`MlxSession.append_logits`); TPOT at 1K is ~14.6 ms/token. The candidate's 1K
TTFT is **bimodal**: 8 of its 20 visits sit at 453–465 ms (i.e. exactly the
op-probe prediction, ~30 ms *below* the base) and 12 of 20 sit at 503–680 ms.
The base is stable at 480–501 ms (3 outliers). The bimodality is the object
that has to be explained, and its trigger is **unattributed** in this task.

## 3. Hypothesis (falsifiable)

The split hypothesis: the `mx.fast` seams carry the TPOT win and are
TTFT-neutral; the `generate_tokens` lookahead carries the 1K first-token
penalty. Therefore seams-only should print `BENCH ADMIT` (TPOT admitted,
`ttft.no_cell_regression` true, twin usable, tokens stable) and `GATE PASS`.

**Falsified on the TTFT clause.** Removing the lookahead left the 1K TTFT
regression statistically intact, and the op probe shows the seams are not the
cause either; a third factor (the compiled block install, §7) carries it.

## 4. Registered bench — `BENCH REJECT` (TTFT guard)

Registered argv (TASK §3.2, unchanged), run 2026-10-24T10:45:13Z →
11:29:35Z (44 min 21 s) through the documented `bench_launcher.py` workaround
(Seatbelt denies `/bin/ps`; only that ancestor-lock probe is replaced, every
arm/schedule/metric/verdict path is the stock module;
`runs/m1pro-seams-only/bench_launcher.py`):

```
python -m enginetailor.models.mlx.bench_context run --out runs/bench-context \
  --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

Host: load 6.25/6.46/5.98 → 4.34/4.60/5.13, thermal 0, swap used 1720.56 →
1640.56 MiB (swapouts unchanged 6708906), free disk 64.35 → 63.78 GB,
`contended: true`; **10/10 blocks valid, 0 contaminated**. Candidate arm
commit `878c73c1`, `dirty: false`, source blob sha256 `e2f0859a…`, generator
`session_loop` (the whole point of this task). Baseline arm `.task-base`
`a2395d49`, blob `7dc07b6a…`, generator `session_loop`.

TPOT (`suite_tpot_ms` = sum of the three tier TPOTs, lower is better):

| tier | base | candidate | median gain |
|---|---|---|---|
| 1024 | 14.6179 | 12.8521 | 13.82 % |
| 4096 | 17.9717 | 16.3002 | 10.24 % |
| 16384 | 31.7658 | 30.0099 | 5.88 % |
| **sum (block medians)** | **64.3282** | **59.1223** | **8.81 % HL** |

- TPOT verdict: **admitted** — one-sided exact Wilcoxon p = 0.000977 (minimum
  attainable at n = 10), Hodges–Lehmann workload gain 0.088099, every tier
  p_faster = 0.000977, `no_cell_regression: true`.
- TTFT verdict: **rejected** — `no_cell_regression: false`.
  1024: base 493.2567 → candidate 554.1855 ms, **median gain −11.26 %,
  p_slower = 0.00977** (below the Bonferroni threshold 0.05/3);
  4096: +5.58 % (p_faster 0.000977); 16384: +2.57 % (p_faster 0.000977).
- A/A twin: **usable** — TPOT workload gain −0.00075; TTFT workload gain
  +0.00028, 1K p_slower 0.216. The harness is calibrated.
- Tokens: `tokens_ok: true`; `tokens_agree_baseline_mlx: false` at every tier
  (engine and stock MLX legitimately differ; the registered equality is against
  the trusted session loop).
- **`BENCH REJECT reasons=TTFT tier regression; candidate TPOT slower than MLX
  at 1024,4096,16384`.** The amendment removes only the second reason. The
  TTFT reason is outside it → **not admitted**.

Mandatory per-tier MLX ratios (reported, not an admission veto):

| arm | tpot_mlx_ratio 1K/4K/16K | ttft_mlx_ratio 1K/4K/16K |
|---|---|---|
| base | 1.2991 / 1.2378 / 1.1547 | 1.0405 / 1.2036 / 1.1347 |
| candidate | **1.1436 / 1.1229 / 1.0890** | **1.1491 / 1.1393 / 1.1081** |

## 5. Gate (accept authority) — PASS

`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
(`runs/m1pro-seams-only/gate.txt`):

```
stage=real_questions language=zh agree=105 total=105 percent=100.000 PASS
stage=real_questions language=en agree=113 total=113 percent=100.000 PASS
stage=real_questions aggregate=true agree=218 total=218 percent=100.000 PASS
GATE PASS top1=218/218 median_ms_per_token=12.326634
```

Negative control (`runs/m1pro-seams-only/gate-negative-control.txt`):
0/218 corrupted predictions agree → `CONTROL PASS`.

## 6. Semantic review — accepted

Collected with the trusted `orchestrate/semantic_compare.py` against the
campaign's frozen reference
`campaigns/qwen3-m1pro-ctx-20261024/original-output` at candidate commit
`878c73c1`, baseline `a2395d49`, variants `public` vs `fusion`
(`runs/m1pro-seams-only/semantic/`). `--check-review` prints
`SEMANTIC REVIEW ACCEPTED`. 14/16 answers byte-identical; the two changed pairs
are the same two the full fast path changed, and both preserve the original's
factual error:

- `house` (zh) — original `霍格沃茨的**魔法部**。`; candidate
  `霍格沃茨的哈利·波特被分到**魔法部**。`. Same wrong entity (魔法部 instead of
  Gryffindor); the candidate adds the question's subject. No new claim, ends on
  EOS, 0 replacement characters. Recorded `equivalent`.
- `platform` (zh) — original `霍格沃茨特快列车从伦敦的**伦敦站**出发，终点站是
  **霍格沃茨**。`; candidate `霍格沃茨特快列车从伦敦的**伦敦站**出发。`. Same
  wrong 伦敦站 departure, same missing 9¾; the dropped trailing terminus clause
  was neither asked for nor correct. Recorded `equivalent`.

Reviewer: flame-chase worker (agent), read every complete paired answer.

## 7. Attribution: the compiled decoder-block install carries the 1K TTFT cost

Evidence-driven, no source change (the candidate's `install()` already gates
the block boundary on `ENGINETAILOR_FUSION_BLOCKS`, default `1`). Diagnostic
(argv otherwise identical to the registered run but **1K only, 6 blocks** —
therefore NOT an admission), `runs/diag-1k-blocks-off/bench-context.json`,
`ENGINETAILOR_FUSION_BLOCKS=0`, 2026-10-24T11:32:43Z → 11:34:50Z:

| 1K | base | candidate (blocks off) | verdict |
|---|---|---|---|
| TTFT | 482.649 ms | 460.042 ms | +5.04 %, p_faster 0.0156, `no_cell_regression: true` |
| TPOT | 14.5293 | 13.1651 | +10.50 %, p_faster 0.0156, admitted |

6/6 valid blocks, twin usable (`ttft_twin` p_slower 0.109), `tokens_ok: true`,
and the only reject reason is the amendment-removed
`candidate TPOT slower than MLX at 1024`.

Three factors were in play; the measurement separates them:

| factor | evidence | verdict |
|---|---|---|
| `generate_tokens` lookahead | removed in this candidate; 1K TTFT still −11.26 % | **not the TTFT carrier** (and it was the TPOT gain that seams-only gave up: +12.56 % full path vs +8.81 % here) |
| `mx.fast` seams | op probe: 44.28 ms **faster** per 1K prefill | **not the TTFT carrier** |
| compiled decoder-block install | blocks-off 1K: TTFT +5.04 %, TPOT +10.50 % | **carries the penalty**; the 8/20 fast candidate visits (~458 ms) equal the blocks-off median exactly |

The residual unknown is *why* the compiled block adds a stochastic ~+200 ms to
12/20 candidate 1K visits. The block is not on the prefill path (the shape gate
falls back for `(1, L>1, H)`), but the last prefill chunk's final decode-shaped
call, `mx.clear_cache()` after each chunk, and the compiled graph's buffer
retention interact and were not isolated. That is the open question, and it is
the reason the diagnostic above is a prediction, not an admission.

## 8. What each recipe changed

- `cross-backend-norm-rope-cast-parity` — **DID_NOT_HOLD.** The recipe
  prescribes keeping the oracle's explicit cast-ordered seams. The candidate
  deliberately replaces them with the fused primitives and the unchanged gate
  still passes 218/218 with clean semantics: the explicit seam is not required
  for acceptance on this target, and it is the measured decode cost.
- `compile-fusion-of-parity-mandated-seams` — **DID_NOT_HOLD.** The recipe's
  boundary (compile the explicit-state block) is retained here, and this task
  measures that retaining it is what costs the 1K TTFT guard, on a target where
  the M4 +2.1 % block gain does not reproduce (the archived probe on this chip:
  12.82 ms with blocks vs 12.66 ms without).
- `parity-seam-table-memoization` — **NOT_APPLICABLE.** The candidate removes
  the explicit RoPE/norm seams, so there are no position-only tables to
  memoize; the base already carried the memoization.
- `iterative-denoise-graph-replay` — **NOT_APPLICABLE.** CUDA-graph
  capture/replay has no MLX analogue; the MLX-equivalent mechanism
  (`mx.compile`) is what the previous recipe and §7 cover.

## 9. VERDICT docstrings (per variant)

- `_fast_rmsnorm` — **ENABLE on TPOT, neutral on TTFT**: `mx.fast.rms_norm`,
  one fused kernel for 113 calls/model-call; op probe 38.73 → 5.27 ms per 1K
  prefill and part of the 12.56 %→8.81 % decode gain; gate 218/218.
- `_fast_rope` — **ENABLE on TPOT, neutral on TTFT**: `mx.fast.rope` with the
  decode position as a graph input; op probe 12.88 → 2.06 ms per 1K prefill.
- `_decoder_block_body` / `_decoder_block_call` / `install()` — **REJECT on
  the registered admission (inherited scaffolding)**: the compiled block
  boundary is TPOT-neutral-to-positive on M4 and on the M1 Pro decode tiers,
  but the 1K TTFT guard fails with it installed and passes without it (§7).
- `generate_tokens` — **absent by construction**; the test asserts the
  attribute does not exist, so the bench times the trusted session loop.

## 10. Recommendation

STOP this candidate; do not merge `878c73c1` as the default path. The source is
preserved on `task/m1pro-seams-only` with its full evidence. The next bounded
experiment is already specified by measurement: re-register the seams-only
candidate with the block boundary off by default
(`ENGINETAILOR_FUSION_BLOCKS=0` semantics) and run the same 10-block registered
bench, gate and semantic review — the 6-block 1K diagnostic predicts
TTFT-neutral-plus and +10.5 % TPOT, but a 1K-only 6-block run is not an
admission and must not be read as one.

TASK-DONE m1pro-seams-only

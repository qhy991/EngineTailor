---
slug: m1pro-seams-blocksoff
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: "registered three-tier bench: 1024-token TTFT slower than the dispatch base (539.44 -> 555.74 ms, median gain -10.11 %, p_slower=0.0098, Bonferroni-significant). TPOT admitted at every tier and TTFT faster at 4096/16384; an identical 10-block 1K-only run of the same commit shows 1K TTFT 5.90 % FASTER with zero slow-mode visits, so the 1K slow mode is schedule/host-stochastic, not a blocks-off cost"
metric_name: suite_tpot_ms
metric_before: 64.2358
metric_after: 59.5992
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
direction_reason: Defaulting the compiled decoder-block install OFF does NOT clear the unchanged 1024-token TTFT guard - the registered 10-block three-tier bench still rejects it (539.44 -> 555.74 ms, median gain -10.11 %, p_slower=0.0098) - so the "compiled block install is the 1K TTFT carrier" attribution derived from the prior 6-block 1K diagnostic is falsified at the registered level; the same committed source measured 10 blocks of 1K only yields 1K TTFT 461.87 vs 488.11 ms (+5.90 %, p_faster=0.000977, 0/20 slow-mode visits), so the +210 ms slow mode (11/20 candidate visits at 664-676 ms under the three-tier schedule) is triggered by the three-tier schedule/host state and not by this candidate's default path.
direction_evidence: RESULT.md,runs/bench-context/bench-context.json,runs/diag-1k-blocksoff-10/bench-context.json,runs/m1pro-seams-blocksoff/bench.log,runs/m1pro-seams-blocksoff/diag-1k-blocksoff-10.log,runs/m1pro-seams-blocksoff/gate.txt,runs/m1pro-seams-blocksoff/gate-negative-control.txt,runs/m1pro-seams-blocksoff/semantic/review.json
direction_reopen_trigger: Re-run the SAME registered three-tier bench once more in a quiet-host window (needs a new bounded budget - this task's budget authorized one registered run) and/or register a tier-schedule diagnostic (1K+16K, 10 blocks) to name the trigger. If 1K TTFT is neutral-or-faster under the registered three-tier schedule, this exact commit clears every remaining clause: TPOT admitted at all three tiers, TTFT faster at 4K/16K, A/A twin usable, tokens stable, gate 218/218, semantic review accepted.
summary: Blocks-off keeps the TPOT win (suite 64.2358 -> 59.5992 ms, +7.81 % HL, p=0.000977, every tier faster; gate 218/218, semantics clean) but the registered three-tier bench still rejects the unchanged 1K TTFT guard (-10.11 %, p_slower=0.0098) on a +210 ms slow mode that an identical 10-block 1K-only run does not reproduce (0/20 visits, 1K +5.90 %).
---

# RESULT — m1pro-seams-blocksoff (mx.fast seams, compiled decoder-block install OFF by default)

## 1. What was landed

Branch `task/m1pro-seams-blocksoff`, two commits after `.task-base` `a2395d49`:

- `bb4eba4b` — cherry-pick of the seams-only verified source `878c73c1`
  (blob `e2f0859a…`): `_fast_rmsnorm` (`mx.fast.rms_norm`), `_fast_rope`
  (`mx.fast.rope`), no `generate_tokens` export.
- `a94d02ff` — the one declared change: `install()` now defaults
  `ENGINETAILOR_FUSION_BLOCKS` to **off**

      blocks_enabled = os.environ.get("ENGINETAILOR_FUSION_BLOCKS", "0") != "0"

  so the compiled explicit-state decoder-block boundary is not installed on
  the default path; the env override (`=1`) remains for debugging. The module
  and `install()` docstrings carry the VERDICT; `tests/test_mlx_candidate_fusion.py`
  asserts the blocks-off default and the opt-in behaviour.

Diff scope: exactly the two declared source paths (`candidate_fusion.py`,
`tests/test_mlx_candidate_fusion.py`); `fusion_kernels.py` was never created.
No protected file touched, no oracle edit.

`python -m enginetailor.smoke` → **SMOKE PASS** before and after the edit.
`python -m pytest tests/test_mlx_candidate_fusion.py -q` → **8 passed**.

Note on the front-matter: `default_on: true` means the candidate lane's own
default path now *is* blocks-off, which is what this task measured. The lane
is **not** recommended for merge (STOP below): the registered win bar is not
met.

## 2. Evidence (memory + profiling)

**Memory (prior lane, `runs/m1pro-seams-only/RESULT.md`).** The 6-block 1K-only
diagnostic predicted that blocks-off would be TTFT-neutral-plus (482.65 →
460.04 ms, +5.04 %, p_faster=0.0156) with TPOT admitted (+10.50 %), and that
the inherited compiled decoder-block install carried the whole 1K TTFT
penalty. That prediction is the hypothesis this task registered.

**Op probe (same lane, `runs/m1pro-seams-only/seam_probe.json`).** Family-level
at 1K prefill: the two `mx.fast` seams are 44.28 ms *faster* per 1K prefill
than the oracle seam pair (51.61 → 7.34 ms), so the seams cannot be a TTFT
carrier by construction.

**This task's measurements** re-derive the wall share: 1K TTFT ≈ 0.49 s of
chunked prefill (2 × 512 + one decode-shaped final call, each followed by
`eval`+`sync`+`mx.clear_cache()` in the protected `MlxSession.append_logits`),
4K ≈ 2.5 s, 16K ≈ 21 s; TPOT 14.6 / 18.0 / 31.7 ms per token on the base arm.

## 3. Hypothesis (falsifiable)

**H:** with the compiled decoder-block install off by default, the 1K TTFT
cell becomes neutral-or-faster while the `mx.fast` seam TPOT win survives, so
the registered bench prints `BENCH ADMIT` (the only reject reason left is the
amendment-removed "candidate TPOT slower than MLX").

**Falsified at the registered level, and the attribution behind it is
falsified too:** the registered three-tier bench rejects on 1K TTFT exactly as
it did with blocks ON, while an independent 1K-only schedule of the same
commit shows 1K TTFT *faster* than base with no slow mode at all. The
compiled-block install is therefore **not** the 1K TTFT carrier.

## 4. Registered bench — `BENCH REJECT` (1K TTFT guard)

Registered argv (TASK §3.2, unchanged):

```
python -m enginetailor.models.mlx.bench_context run --out runs/bench-context \
  --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

Run 2026-10-24T13:28:56Z → 14:13:14Z (44 min 18 s) through the documented
`bench_launcher.py` workaround (Seatbelt denies `/bin/ps`; only that
ancestor-lock probe is replaced — every arm, schedule, metric and verdict path
is the stock module; `runs/m1pro-seams-blocksoff/bench_launcher.py`). Log:
`runs/m1pro-seams-blocksoff/bench.log`, JSON:
`runs/bench-context/bench-context.json`.

Host: load 5.87/6.15/5.18 → 4.57/4.65/4.65, thermal 0, swap used 1576.44 MiB
(swapouts unchanged 6708906), free disk 65.17 → 65.53 GB, `contended: true`.
**10/10 blocks valid, 0 contaminated.** Candidate arm commit `a94d02ff`,
`dirty: false`, source sha256 `caf35205…`, generator `session_loop`; baseline
arm `.task-base` `a2395d49`, blob `7dc07b6a…`, generator `session_loop`.

TPOT (`suite_tpot_ms` = sum of the three tier TPOTs, lower is better):

| tier | base | candidate | median gain |
|---|---|---|---|
| 1024 | 14.5714 | 13.2601 | 9.996 % |
| 4096 | 17.9559 | 16.7229 | 7.363 % |
| 16384 | 31.7085 | 29.6162 | 7.042 % |
| **sum** | **64.2358** | **59.5992** | **7.81 % HL** |

- TPOT verdict: **admitted** — one-sided exact Wilcoxon p = 0.000977 (the
  minimum attainable at n = 10), Hodges–Lehmann workload gain 0.078088, every
  tier p_faster = 0.000977, `no_cell_regression: true`.
- TTFT verdict: **rejected** — `no_cell_regression: false`.
  1024: base 539.4389 → candidate 555.7377 ms, **median gain −10.11 %,
  p_slower = 0.00977** (below the Bonferroni threshold 0.05/3 = 0.0167);
  4096: +5.59 % (p_faster 0.000977); 16384: +2.67 % (p_faster 0.000977).
- A/A twin: **usable** — TPOT workload gain +0.00052 (p_faster 0.246); TTFT
  workload gain +0.00074, 1K p_slower 0.884. The harness is calibrated.
- Tokens: `tokens_ok: true`; `tokens_agree_baseline_mlx: false` at every tier
  (engine and stock MLX legitimately differ; the registered equality is against
  the trusted session loop).
- **`BENCH REJECT reasons=TTFT tier regression; candidate TPOT slower than MLX
  at 1024,4096,16384`.** The amendment removes only the second reason. →
  **not admitted.**

Mandatory per-tier MLX ratios (reported, not an admission veto):

| arm | tpot_mlx_ratio 1K/4K/16K | ttft_mlx_ratio 1K/4K/16K |
|---|---|---|
| base | 1.3017 / 1.2383 / 1.1556 | 1.1193 / 1.1985 / 1.1319 |
| candidate | **1.1824 / 1.1523 / 1.0806** | **1.2309 / 1.1346 / 1.1032** |

### 1K TTFT distribution (required report) — blocks-off does NOT remove the slow mode

Per-visit 1K TTFT (20 visits per arm, sorted; from the raw JSON):

| arm | p50 | visits ≥ 600 ms | cluster |
|---|---|---|---|
| twin (A/A) | 493.2 | 1 | 481–503 (17), 576/597/635 (3) |
| baseline | 492.0 | 5 | 477–503 (15), 585/607/609/627/649/699 (5…6) |
| **candidate** | **641.4** | **11** | **444–462 (6), 548/548/588/619 (4), 664–676 (10)** |
| mlx | 520.5 | 0 | 404–427 (9), 507–556 (11) |

The candidate keeps the prior lane's bimodal shape: a *fast* mode at
444–462 ms (≈30–45 ms **below** the base — exactly the op-probe prediction) and
a tight *slow* mode at 664–676 ms (10–11 visits). So blocks-off removed
neither the mode nor its rate; the "compiled block install carries it"
attribution is wrong.

## 5. Replication — 1K-only, 10 blocks, same commit (`runs/diag-1k-blocksoff-10/`)

Local measurement, NOT an admission (different argv: `--tiers 1024`), run
2026-10-24T14:15:03Z → 14:18:20Z (3 min 17 s), same launcher, same commit
`a94d02ff`, load 4.40/4.55/4.61 → 4.84/4.67/4.64, 10/10 valid blocks, twin
usable (`ttft_twin` 1K p_slower 0.50), `tokens_ok: true`:

| 1K (blocks off) | base | candidate | verdict |
|---|---|---|---|
| TTFT | 488.1085 ms | 461.8701 ms | **+5.90 %, p_faster 0.000977, `no_cell_regression: true`** |
| TPOT | 14.5397 | 13.1894 | +10.26 %, p_faster 0.000977, admitted |

`BENCH REJECT reasons=candidate TPOT slower than MLX at 1024` — the only
reject reason is the amendment-removed one. Distribution: candidate 448–471 ms
in **all 20** visits (0 slow-mode events); base 479–500; twin 478–504; mlx
404–427.

The difference between §4 and §5 is the tier schedule: in the registered run
each arm's 1K call follows another arm's 16K prefill, and only there does the
+210 ms slow mode fire. Under 1K-only the candidate is 26 ms faster than base
with zero slow visits. The slow mode also fires on the base arm (5–6/20) and
the twin (3/20) in the registered run, so it is not exclusive to the
candidate, but the candidate is the arm that hits it most often there.

## 6. Gate (accept authority) — PASS

`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
(`runs/m1pro-seams-blocksoff/gate.txt`):

```
stage=real_questions language=zh agree=105 total=105 percent=100.000 PASS
stage=real_questions language=en agree=113 total=113 percent=100.000 PASS
stage=real_questions aggregate=true agree=218 total=218 percent=100.000 PASS
GATE PASS top1=218/218 median_ms_per_token=12.613065
```

Negative control (`runs/m1pro-seams-blocksoff/gate-negative-control.txt`):
0/218 corrupted predictions agree → `CONTROL PASS`.

## 7. Semantic review — accepted

Collected with the trusted `orchestrate/semantic_compare.py` against the
campaign's frozen reference
`campaigns/qwen3-m1pro-ctx-20261024/original-output` at candidate commit
`a94d02ff`, baseline `a2395d49`, variants `public` vs `fusion`
(`runs/m1pro-seams-blocksoff/semantic/`). `--check-review` prints
`SEMANTIC REVIEW ACCEPTED`. 14/16 answers byte-identical; the two changed
pairs are the same two the full/seams-only fast path changed, and both preserve
the original's factual error:

- `house` (zh) — original `霍格沃茨的**魔法部**。`; candidate
  `霍格沃茨的哈利·波特被分到**魔法部**。`. Same wrong entity (魔法部 instead of
  Gryffindor); the candidate only adds the question's subject. No new claim,
  ends on EOS, 0 replacement characters. Recorded `equivalent`.
- `platform` (zh) — original `霍格沃茨特快列车从伦敦的**伦敦站**出发，终点站是
  **霍格沃茨**。`; candidate `霍格沃茨特快列车从伦敦的**伦敦站**出发。`. Same
  wrong 伦敦站 departure, same missing 9¾; the dropped trailing terminus
  clause was neither asked for nor correct. Recorded `equivalent`.

The candidate text is identical to the seams-only candidate's text on all 16
questions — further evidence that the block install was not changing outputs
either.

## 8. Judgement — STOP

- Every other clause of the win bar is met: TPOT admitted at all three tiers,
  TTFT significantly faster at 4K (+5.59 %) and 16K (+2.67 %), A/A twin
  usable, `tokens_ok`, gate 218/218, semantic review accepted.
- The single failing clause is the 1K TTFT guard, and it failed on a
  measurement that does not reproduce under a 1K-only schedule of the same
  commit. The registered bench is nonetheless the admission authority and the
  budget authorized **one** registered run, so the lane is not admitted.
- Re-running the registered bench until it passes would be p-hacking, and it
  exceeds the declared budget. The manager decides whether to fund a second
  registered run in a quiet window.

## 9. What each recipe changed

- `cross-backend-norm-rope-cast-parity` — **DID_NOT_HOLD.** The recipe
  prescribes keeping the oracle's explicit cast-ordered seams; the fused
  primitives replace them and the unchanged gate still passes 218/218 with
  clean semantics. This task adds that the seams are also not the TTFT carrier
  (1K-only: candidate 26 ms faster).
- `compile-fusion-of-parity-mandated-seams` — **DID_NOT_HOLD.** The recipe's
  boundary (compile the explicit-state block) is no longer installed by
  default, and this task measures that removing it does *not* fix the 1K TTFT
  guard — the recipe's mechanism does not deliver its predicted benefit on this
  target, and it was not the cause of the prior stop either.
- `parity-seam-table-memoization` — **NOT_APPLICABLE.** No position-only tables
  remain once the explicit RoPE/norm seams are replaced; the base already
  carried the memoization.
- `iterative-denoise-graph-replay` — **NOT_APPLICABLE.** CUDA-graph capture/
  replay has no MLX analogue; the MLX-equivalent (`mx.compile`) is the
  compiled-block mechanism this task turned off.

## 10. VERDICT docstrings (per variant)

- `_fast_rmsnorm` — **ENABLE on TPOT, TTFT-neutral**: `mx.fast.rms_norm` for
  113 calls/model-call; op probe 38.73 → 5.27 ms per 1K prefill; part of the
  +7.81 % suite TPOT; gate 218/218.
- `_fast_rope` — **ENABLE on TPOT, TTFT-neutral**: `mx.fast.rope` with the
  decode position as a graph input; op probe 12.88 → 2.06 ms per 1K prefill.
- `_decoder_block_body` / `_decoder_block_call` — **REJECT on admission
  (retained as opt-in scaffolding, not installed by default)**: the compiled
  explicit-state boundary is not the 1K TTFT carrier (blocks-off reproduces the
  same slow-mode rate), and this task measures no TTFT or TPOT benefit from it
  on the M1 Pro default path.
- `install()` default — **blocks-off** with `ENGINETAILOR_FUSION_BLOCKS=1` as
  the debugging opt-in; asserted in `tests/test_mlx_candidate_fusion.py`.
- `generate_tokens` — **absent by construction** (asserted), so the bench times
  the trusted session loop.

## 11. Recommendation

Do not merge `a94d02ff` yet. Two measured facts are worth carrying forward:

1. The blocks-off lane's decode/TTFT profile at 4K/16K is a clean win
   (TPOT +7.36 %/+7.04 %, TTFT +5.59 %/+2.67 %) and 1K is +5.90 % faster under
   a 1K-only schedule.
2. The 1K TTFT slow mode (+210 ms, tight 664–676 ms cluster, 10–11/20 visits in
   the registered run, 0/20 in the 1K-only run, 3–6/20 on the base/twin arms)
   is a schedule/host-state effect, not a property of the blocks-off default.
   The next bounded experiment is a tier-schedule diagnostic (1K+16K, 10
   blocks) or a second registered run in a quiet window — either requires a new
   budget.

TASK-DONE m1pro-seams-blocksoff

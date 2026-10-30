---
slug: m1pro-exact-speculation
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: m1pro-decode-bw
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: speculative-attention-arithmetic-changes-cycle-count=HELD;mlx-shapeless-draft-geometry-partition=NOT_APPLICABLE
direction_id: m1pro-exact-speculation
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Exact prompt-lookup / n-gram draft acceptance on the frozen document suite is 1.085 / 1.103 / 1.280 effective tokens per forward at 1K / 4K / 16K under the registered grid (most-recent match, n in {2,3}, k in {2,3,4}, prompt and generated-so-far sources), i.e. below the 1.3 S1 bar on every tier; even the strongest out-of-grid drafter tested (n-gram backoff 4->2 plus majority continuation, k=4) reaches only 1.320 and only at 16K, while the composed int8 lane scopes quantization to M<=1 so a batched verify forward falls back to BF16 at 1.15-1.44x a decode step's weight+KV bytes, which that acceptance cannot amortize (projected equal-weight suite TPOT +4.6-6.9% with 1K and 4K tier regressions). No source change, benchmark, gate or semantic review was warranted; the falsification table is the deliverable."
direction_evidence: RESULT.md,runs/m1pro-exact-speculation/s1/acceptance.json,runs/m1pro-exact-speculation/s1/generations.json,runs/m1pro-exact-speculation/s1/probe_int8_m.json,runs/m1pro-exact-speculation/s1/generation_check.json
direction_reopen_trigger: "A verify-forward design that keeps the weight read at the dispatched int8 cost: mx.quantized_matmul at M=8 is bit-identical to M=1 per row for the Qwen3 MLP projections and the tied-table gather on real weights (probe_int8_m.json), and only the lm_head differed by one BF16 ulp with identical argmax, so extending the int8 scope to M<=k+1 needs its own gate-suite token-equality proof and registered bench. Weaker 16K-only reopen: at 1.28 acceptance the 16K cost ratio 1.15 gives ~0.90 cost/token and a ~5% suite projection with 1K/4K unchanged, but it is below the 1.3 S1 bar and its verify cost is unmeasured."
summary: "Measured the direction's own acceptance gate on the dispatch base and it falsifies the lever for this composition: prompt-lookup/n-gram drafting on document continuation yields 1.085/1.103/1.280 tokens per forward at 1K/4K/16K (M4 prior 1.02-1.13 reproduced), below the 1.3 bar on every tier, and the merged int8 lane's M<=1 scope makes any batched verify read BF16 weights (1.15-1.44x the decode-step bytes), so no exact speculative implementation can be admitted here; the acceptance table and the M>1 int8 identity probe are preserved as the result."
---

# RESULT — m1pro-exact-speculation (exact prompt-lookup speculation on the document suite)

## 0. Scope, source state, environment

`change_class: candidate`, `integration_policy: automated`, dispatch base
`10b7856fec7ec955da03e38eaac71002bfb3d621` (`.task-base`, the int8-weights tip
merged as `m1pro-int8-weights-r1 [ENABLE]`).

**No tracked file was edited and no commit was made.** HEAD is still
`10b7856f`, `git status --porcelain --untracked-files=no` is empty, and the
three allowlisted paths (`candidate_fusion.py`, `fusion_kernels.py`,
`tests/test_mlx_candidate_fusion.py`) are untouched. TASK §2 S1 makes the
acceptance table the deliverable when it falsifies the direction, and
`budget_limit` says: *"If acceptance gives effective tokens/forward < 1.3 at
the best (k, n) on every tier, STOP here with the table — the direction is
falsified for this workload and no implementation is warranted."* That
condition is met (below), so S2-S6 were not run: no speculative source, no
registered bench, no gate invocation, no semantic review.

`python -m enginetailor.smoke` → **SMOKE PASS** before any device run (the tree
never changed afterwards). Every device job ran under
`orchestrate.lock_run` holding both Metal locks
(`/tmp/enginetailor-metal.lock`, `~/.cache/enginetailor/metal-measure.lock`), no
resident model was kept between jobs, peak MLX memory stayed far below the
12 GiB cap, and `CUDA_VISIBLE_DEVICES='0'` matched `.gpu-lease`. Model:
Qwen3-0.6B `c1899de2…` (BF16) from `ENGINETAILOR_MODEL_DIR`, read-only.
Machine contract warnings: none (no legacy ambiguity to resolve).

Composed engine measured: the `fusion` variant with the merged weight-only int8
lane (MLP projections + tied `embed_tokens`/`lm_head`, affine group 64) whose
declared scope is `quantized_when tokens_per_forward <= 1`, BF16 q/k/v/o and
BF16 KV (8-bit KV measured STOP and not revisited).

## 1. S1 method and provenance

1. `s1/measure_acceptance.py generate` ran the **dispatch base unchanged** —
   `MlxRunner(variant="fusion")` + the candidate's own
   `candidate_fusion.generate_tokens` (the generator the registered bench
   times) — on the frozen suite (`testdata/context-tiers.json`, SHA-256 pinned
   by `bench_context.load_suite`), producing exactly 128 greedy tokens per
   tier. Total device time 32 s.
2. `s1/check_generation.py` re-ran the generator and the trusted session loop:
   the generator reproduces its saved output (`generator_equals_saved: true`),
   while the trusted session loop differs at token 35/82/58. That is the known
   tip property (owner amendment 2026-10-26: `tokens_match_session` equality is
   not required); the acceptance replay is scored on the generator trajectory
   the bench actually times for both baseline and candidate arms.
3. `s1/measure_acceptance.py analyse` replays the exact speculative loop over
   those tokens offline: at each step the last `n` context tokens are looked up
   in the draft source, the following `k` tokens are proposed, and each is
   accepted against the base greedy token until the first mismatch; the verify
   forward emits `accepted + 1` tokens (accepted prefix plus the target token at
   the mismatch position). Drafted, accepted, verifies and draft-bearing steps
   are counted per tier. `effective tokens/forward = (accepted + verifies) /
   verifies`.
4. An independent brute-force re-implementation of the loop reproduced the
   harness counters exactly at (prompt, n=2, k=4, most-recent):
   117/80/10 → 1.0855 (1K), 116/126/12 → 1.1034 (4K), 100/164/28 → 1.2800
   (16K).

Draft sources and rules: **prompt** (the prompt text only), **generated** (the
generated-so-far window only), **context** (prompt + generated, i.e. standard
prompt lookup); rules **recent** (last matching occurrence), **longest** (the
match with the longest available continuation), **majority** (the continuation
most matches agree on), plus a **backoff** that tries `n = 4, 3, 2` in turn.
The registered grid is most-recent with `n in {2,3}`, `k in {2,3,4}`.

## 2. S1 result — the registered grid

Best over `k in {2,3,4}` and `n in {2,3}`, most-recent match, per tier:

| tier | source | n | k | verifies | drafted | accepted | acc/verify | **tokens/forward** | acc/draft token | draft steps |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | prompt | 2 | 3 | 117 | 60 | 10 | 0.085 | **1.085** | 0.167 | 20 |
| 4096 | prompt | 2 | 2 | 116 | 64 | 12 | 0.103 | **1.103** | 0.188 | 32 |
| 16384 | prompt | 2 | 4 | 100 | 164 | 28 | 0.280 | **1.280** | 0.171 | 41 |

Per-source detail (same grid):

| tier | source | best (n,k) | accepted/verify | tokens/forward |
|---:|---|---|---:|---:|
| 1024 | prompt | 2,3 | 0.085 | 1.085 |
| 1024 | generated | 2,2 | 0.000 | 1.000 |
| 1024 | context | 2,3 | 0.085 | 1.085 |
| 4096 | prompt | 2,2 | 0.103 | 1.103 |
| 4096 | generated | 2,3 | 0.041 | 1.041 |
| 4096 | context | 2,3 | 0.133 | 1.133 |
| 16384 | prompt | 2,4 | 0.280 | 1.280 |
| 16384 | generated | 2,2 | 0.016 | 1.016 |
| 16384 | context | 2,4 | 0.280 | 1.280 |

**Every tier is below 1.3 under the registered grid** → the S1 gate STOP.
This reproduces the M4 prior (1.02-1.13) almost exactly on a different suite
and chip, which is the falsification the task was written to produce.

Robustness (out-of-grid stronger drafters): longest/majority continuation and
`n=4` change little; the best configuration found by the whole search is
prompt-source `n`-backoff 4→2 with majority continuation, `k=4`, at
**1.320** tokens/forward (16K) — 0.02 above the bar — while 1K and 4K stay at
1.085 and 1.133. The 16K headroom is visible in the output itself: the
continuation drifts into re-emitting the document (`bigram_copy_fraction` 0.24
/ 0.35 / 0.54 at 1K/4K/16K), so 16K is the only tier with copyable text.

The acceptance measurement therefore does **not** warrant implementation of the
composed speculative path; the next section shows why even the 16K number cannot
carry a suite win.

## 3. Why no implementation: the verify forward's cost under the int8 lane

The merged lane quantizes weight-only at `M <= 1`. A verify forward reads
`M = k+1` tokens, so its MLP projections and tied table take the **BF16** arm
(the lane's declared scope), while a decode step takes the int8 arm. Byte model
on this model (28 layers, 16 q / 8 kv heads, head_dim 128):

- int8 decode weights ≈ 0.79 GB (q/k/v/o BF16 0.35 + MLP int8 0.26 + tied table
  int8 0.16 + scales).
- BF16 weights ≈ 1.19 GB (q/k/v/o 0.35 + MLP 0.53 + table 0.31).
- KV = 114,688 B/token → 0.11 / 0.45 / 1.79 GB at 1K / 4K / 16K (read once per
  verify forward, shared across its `k+1` queries).

| tier | base bytes/token | BF16 verify bytes | cost ratio | tokens/forward | cost/token |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.91 GB | 1.31 GB | 1.44 | 1.085 | 1.33 |
| 4096 | 1.26 GB | 1.66 GB | 1.32 | 1.103 | 1.19 |
| 16384 | 2.67 GB | 3.07 GB | 1.15 | 1.280 | 0.90 |

Equal-weight suite projection on the last registered per-tier TPOT
(9.5976 / 12.4472 / 23.8331 ms, scaled by the int8 lane's reported −15.25 % →
8.13 / 10.55 / 20.20 ms): `8.13×1.33 + 10.55×1.19 + 20.20×0.90 ≈ 41.6 ms`
vs 38.9 ms → **~7 % slower, with 1K and 4K tier regressions**, i.e. a
`BENCH REJECT` by construction. Even granting the extended drafter's 1.320 at
16K, the suite is ~41.0 ms (+5.5 %) with the same regressions. This is an
arithmetic projection from measured acceptance and declared bytes, labelled as
such — not a benchmark result, and no benchmark was run.

## 4. The int8 `M>1` probe and the one path that could reopen this

`s1/probe_int8_m.py` (real weights, real prompt activations, `M = 8`):

| consumer | bit-identical to M=1 | argmax identical | max abs diff |
|---|---|---|---|
| MLP projection (`gate_proj`, 3072×1024) | **true** | true | 0.0 |
| tied `lm_head` `as_linear` (151936×1024) | false | true | 0.00390625 (1 BF16 ulp) |
| tied embedding gather | **true** | — | 0.0 |

So a verify forward that **kept the quantized arm at `M = k+1`** would read the
same int8 bytes as a decode step (cost ratio ≈ 1.0), and the measured 1.085 /
1.10 / 1.28 acceptance would then project a suite gain rather than a loss. That
is not this task's path: it changes the lane's declared precision scope
(`quantized_when: tokens_per_forward <= 1`), which contradicts TASK §1's
"weights/KV exactly as the dispatch base" and win bar's "the verify forward is
the same engine", and the lm_head 1-ulp difference makes token identity
empirical rather than constructive. It needs its own gate-suite token-equality
proof plus a registered bench — recorded as the reopen trigger.

## 5. Stages S2-S6 — not run

Per `budget_limit` and TASK §2, an S1 table below 1.3 on every tier stops the
direction before implementation. Therefore: no speculative source (S2), no unit
tests (S3), no registered bench (S4), no `gate_questions` / controls (S5), and
no semantic review (S6). The engine is byte-identical to the dispatch base, so
the base's registered gate evidence still stands; nothing here claims a new
gate, control or semantic result, and no performance number is claimed.

## 6. `recipe_outcomes`

- `speculative-attention-arithmetic-changes-cycle-count` — **HELD**. The
  recipe's transferable rule is that proposal/acceptance/verification cycles
  must be counted per case rather than inferred from isolated op timing, and
  that a numerically green path can still lose on cycles. Applied here: the
  per-tier counts (verifies 117/116/100, drafted 60/64/164, accepted 10/12/28,
  draft steps 20/32/41) are exactly what falsified the lever. The recipe's
  specific attention-substitution mechanism was not exercised.
- `mlx-shapeless-draft-geometry-partition` — **NOT_APPLICABLE**. No draft graph,
  compilation or geometry partition was implemented or measured; the S1 gate
  stopped the direction first. Its warning that "102 eager-identical calls do
  not establish gain" was respected: acceptance alone is not a gain claim.

## 7. Evidence (untracked, orchestrator-owned)

- `runs/m1pro-exact-speculation/s1/acceptance.json` — full grid (3 tiers × 3
  sources × n {2,3,4,backoff} × k {2,3,4} × 3 rules) with counters.
- `runs/m1pro-exact-speculation/s1/generations.json` — the base engine's 128
  tokens per tier.
- `runs/m1pro-exact-speculation/s1/generation_check.json` — generator vs
  trusted-session-loop provenance.
- `runs/m1pro-exact-speculation/s1/probe_int8_m.json` — the `M>1` int8 identity
  probe.
- `runs/m1pro-exact-speculation/s1/analyse.log` — the printed table.
- `runs/m1pro-exact-speculation/s1/*.py` — the three scripts.
- `runs/m1pro-exact-speculation/recipes/exact-prompt-lookup-cannot-amortize-m-scoped-int8-decode.md`
  — the transferable mechanism and both reopen paths (kept under `runs/` because
  a `recipes/` commit would fall outside this candidate task's declared
  `source_change_paths` and block the handoff).

## 8. Verdict

**STOP / `TESTED_STOP` / `MEASURED_STOP`.** The direction's own acceptance gate
falsifies exact prompt-lookup / n-gram speculation for this composed engine:
1.085 / 1.103 / 1.280 effective tokens per forward at 1K / 4K / 16K (registered
grid), below 1.3 on every tier, and the int8 lane's `M<=1` scope makes the
verify forward 1.15-1.44× a decode step, so the acceptance cannot amortize it.
No source, benchmark, gate or semantic claim is made. Reopen only through the
two recorded paths.

TASK-DONE m1pro-exact-speculation

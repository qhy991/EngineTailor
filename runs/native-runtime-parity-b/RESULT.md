---
slug: native-runtime-parity-b
verdict: STOP
gate: n/a
default_on: true
win_bar_met: false
strategic_merge: false
regressions: "shipped K'+P regresses e100k TPOT +4.3% vs K in-task paired (a tip-vs-K'-only paired in this task's own harness measured +8.2% TPOT, which contradicts T1's ledger/ paired TPOT gains for K/K+P — see Inconsistencies); no cell moved beyond its guardrail in the ledger (no new trial run)"
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: mlx-token-lookahead-presized-kv=DID_NOT_HOLD;qwen3-token-lookahead-kv-presizing=HELD;growing-window-ramp-cost-is-first-touch=DID_NOT_HOLD;semantic-review-catches-what-numeric-gate-passes=NOT_APPLICABLE
direction_id: native-runtime-parity
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "K′ (defer the decode KV reservation onto the decode clock) fixes K's e1k TTFT (+0.7% o1024 / +6.6% o8192, all-positive) but its swap cost lands in the first sampled decode step (~320-410 ms once), which a 128-token TPOT window prices as a > 0.5% e100k TPOT regression — the pre-registered falsifier fires; warm-eval repair measured no-op."
direction_evidence: RESULT.md,runs/native-runtime-parity-b/paired/paired-kp.json,runs/native-runtime-parity-b/paired/paired-kponly.json,runs/native-runtime-parity-b/paired/paired-warm.json,runs/native-runtime-parity-b/paired/paired-diag2.json
direction_reopen_trigger: "a K' variant whose swap is invisible to a 128-token TPOT window (e.g. reserve decode capacity chunk-free inside the first FORCED token's forward, or pre-grow to prompt+reserve at the last prefill chunk so no decode step pays), re-run under this task's paired rule; PLUS an independent session-level reproduction of which in-harness TPOT arm (tip or K) is anomalous at e100k (25.9 vs 28.2 ms, see Inconsistencies) before trusting any TPOT pair"
summary: "K′ tested: e1k TTFT hypothesis CONFIRMED, e100k TPOT falsifier FIRED (once-per-request swap spike in the first sampled decode step); no judge trial on the task commits; terminal STOP."
---

# RESULT — native-runtime-parity-b

## Final commit and parent chain

`e9f833ec` (tip) → `ae0be356` (T1: K presized KV + P pipelined decode) → `6d939b18` (K′:
defers the decode KV reservation to the decode clock) → **`ed213c0d`** (final; adds the
`kp_warm_decode_kv` repair switch, default OFF, measured no-op — kept as a documented
variant). Only `enginetailor/models/inkling2/native.py` changed. Shipped defaults remain
K′+P (as `6d939b18` set them); the deadline fell before a fallback flip to K+P could be
paired-confirmed, and flipping an unconfirmed default would itself violate the
measurement discipline.

## Hypothesis (TASK §1) and what happened

**Hypothesis.** K's e1k TTFT regression (+5.7% on ledger trial 2) is the decode half of
the whole-request reservation zero-filled inside TTFT. K′ reserves only the prompt before
prefill and reserves decode capacity once after the first output token is appended
(inside the decode clock). Expected: e1k TTFT back to ≈ 0.30 s, e100k TTFT unchanged,
TPOT within noise.

**Falsifier (pre-registered).** Paired e1k TTFT (K′ vs K) not all-positive, **or e100k
TPOT of K′ worse than K by > 0.5%.**

**Outcome.** The TTFT half is CONFIRMED; the TPOT half FIRED the falsifier.

## §6.1 paired evidence, K′ vs K (5 pairs AB BA AB BA AB each; raw JSON in runs/)

Reservation sized exactly as `native_e2e` would (reserve 1024/8192/64/1024), 65-token
stop hook for TTFT arms, `mx.clear_cache()` between requests, one process, model loaded
once. A = K (`ae0be356` behavior, K only). B as registered = final defaults (K′+P);
because the first B run showed a sign reversal vs the hypothesis at e1k/o1024, a
mechanism-isolated B = K′-only run was added (same 5-pair rule):

| experiment | A=K median | B median | median gain | all-pos | pass |
|---|---|---|---|---|---|
| K′+P: e1k TTFT (o1024) | 0.3003 s | 0.3145 s | **−4.77%** | no | FAIL |
| K′+P: e1k TTFT (o8192) | 0.3190 s | 0.3155 s | +1.33% | yes | PASS |
| K′+P: e100k TTFT | 46.943 s | 47.070 s | −0.12% | no | FAIL (noise) |
| K′+P: e100k TPOT (128 tok) | 25.950 ms | 27.076 ms | **−4.32%** | no | FAIL |
| K′-only: e1k TTFT (o1024) | 0.2980 s | 0.2957 s | +0.71% | yes | PASS |
| K′-only: e1k TTFT (o8192) | 0.3167 s | 0.2959 s | +6.56% | yes | PASS |
| K′-only: e100k TPOT (128 tok) | 25.957 ms | 28.082 ms | **−8.19%** | no | FAIL |

Both reads of "K′ vs K" regress e100k TPOT far beyond the 0.5% falsifier bound.
The e1k/o1024 wobble in the K′+P arm is P's pipelined `.item()` offset interacting with
the swap placement; K′-only shows the clean TTFT win the hypothesis predicted (+0.7% at
o1024 ≈ back to the 0.296-0.30 band of trial 1's 0.300 s; +6.6% at o8192).

## Failure mechanism (measured, step-level; paired-diag.json / paired-warm.json)

Per-step times (`step_ms_first12`, e100k, 128 tokens):

- A = K: first decode step 145-157 ms (leftover prefill-side reservation work), steps 2+ ≈ 24.8 ms.
- B = K′ (any flavor): first **sampled** decode step **318-410 ms**, steps 2+ ≈ 24.6-25.0 ms (same as K).

The deferred `_swap_kv_capacity` (lazy `mx.concatenate` per visit ×48) materializes
inside the FIRST SAMPLED decode step — the forced 3-token prefix absorbs none of it in
the P path and only part in the non-P path. That ~250 ms once-per-request spike is
amortized over ≥ 1023 tokens in the real o1024/o8192 workload (< 0.3 ms/token), but the
§6.1 TPOT window is 128 tokens, so it prices as −4.3% / −8.2%. The hypothesis's
"amortized over ≥ 1023 tokens" reasoning is right for the workload and wrong for the
falsifier's window; the falsifier as written fires.

Repair attempt (`kp_warm_decode_kv`, `mx.eval` the new buffers at the swap): **no-op** —
WARM vs K′+P −0.23% (noise), WARM vs K −4.64%. The copy is served by the GPU in the
first decode step either way; the spike is the copy itself (~19 GB over ≈ 8 KB scattered
writes of step 1's dependency chain), not lazy-graph re-issue. Variant kept, default
OFF, VERDICT DID_NOT_HOLD.

## Diagnosis side-results (paired-diag2.json, 5 pairs each; step-level)

- P-only vs K, e100k TPOT: **−5.31%** (B first-step 348 ms; P's async lookahead absorbs
  a first-step residency/queue spike into token 1).
- tip vs K, e100k TPOT: **+8.32% all-positive** (tip 28.24 ms median → K 25.92 ms).

## Inconsistencies (must be resolved before trusting any e100k TPOT pair)

This task's own harness contradicts T1's ledger/paired evidence on which arm is normal
at e100k decode:

- T1 ledger: tip trial 1 e100k TPOT 26.50 ms; K+P trial 2 24.99 ms; trial 3 (full) 24.90 ms.
- T1 in-harness paired: P arm median 27.66 ms; COMBO arm 25.10 ms.
- This task, in-harness: tip 28.24 ms; K 25.90-26.0 ms; K′-only 27.9-28.3; K′+P 27.0-27.2.

So "tip ≈ 28.2, K ≈ 25.9" (this task) vs "tip 26.5, K+P 25.0" (ledger). Either the
in-harness tip arm is anomalously slow (cache clear between requests? first-touch of
grow-copy inside the timed window — note tip's first step is 443 ms) or the ledger's
context differs. This does not change the verdict (the falsifier compares K′ to K on
the same harness, and K′ loses to K under every arm pairing), but it means
TPOT-pair signs in this harness are session-state-sensitive; a reopening needs the
independent session-level reproduction named in `direction_reopen_trigger`.

## §6.2 shipped-vs-tip confirmation

NOT RUN — the §6.1 falsifier fired first, the diagnosis consumed the remaining lock
windows (7 experiments × 10 timed requests × e100k prefill ≈ 47 s each ≈ 85 min of GPU
time), and the fallback flip (K+P default) could not be paired-confirmed before the
2026-11-23T17:33:21Z dispatch deadline. T1's own confirmation (t1-salvage
paired-combo*.json, COMBO vs tip: e100k TTFT +13.7%, e1k TPOT +1.2%, e100k TPOT +5.9%,
all positive) stands as the prior for the K+P path.

## Token identity

`runs/native-runtime-parity-b/identity/identity.json` (turn 1): K′ vs `ae0be356`, three
gate prompts × 128 tokens — ALL IDENTICAL. The warm switch does not change math
(VERDICT docstring on `_swap_kv_capacity`; default off).

## Judge ledger (cited; no new trial on task commits)

- Trial 1 (fast, tip `e9f833ec`): quick suite 130.12 s. SCREENED.
- Trial 2 (fast, `ae0be356` K+P): quick suite 118.24 s; e1k/o1024 TTFT 0.318 s (+5.7% vs trial 1).
- Trial 3 (full, `ae0be356`, 2026-11-23T12:53:07Z): **NOT_SIGNIFICANT** — suite 714.013 s
  vs oMLX baseline 703.78 s (+1.45%, within noise); semantic PASS (7/7), garbled 0;
  footprint 74.7 GB; gate/control ABORTED on the swap-growth memory guard (recorded
  only). K+P as-is does NOT clear admission (needs suite gain > 3%).

No fast/full trial was requested on `6d939b18`/`ed213c0d`: with the falsifier fired and
the fallback unconfirmed, no candidate commit qualified for the screen; a fast trial on
K′+P would have screened a path already known to carry the P-interaction wobble at
e1k/o1024, and a full trial costs 75-80 min against a +1.45%-vs-baseline parent.

## Win-bar / clause assessment

- Admission (WIN/ENABLE clause): not attempted; trial 3 shows the parent K+P itself at +1.45%.
- Clause (1) full-tier trial on the exact commit: not run (above).
- Clause (2) paired rule per mechanism: K′ FAILS (TPOT pairs negative, > 0.5%).
- Clause (3) fast-tier TTFT ≤ trial 1 × 1.02: K′-only paired evidence says the mechanism
  restores e1k TTFT to the 0.296 s band (≤ 0.3064), but this was never confirmed at the
  judge tier on a commit whose defaults ship it.

## Skills, recipes, wiki

- Skills read: `enginetailor-measurement-design`, `enginetailor-profiling` (turn 1);
  no Metal profiling was needed — the failure was visible in per-step host timing.
- Metal KernelWiki: not queried this turn (no kernel-level symptom; the mechanism is
  allocation scheduling, and the census/first-touch pages were already cited in T1).
- Recipes: `mlx-token-lookahead-presized-kv` DID_NOT_HOLD (K′ variant of presizing
  falsified on TPOT); `qwen3-token-lookahead-kv-presizing` HELD (K's prefill presizing
  itself reproduced: e100k TTFT 47 s band and tip-vs-K TPOT +8.3%);
  `growing-window-ramp-cost-is-first-touch` DID_NOT_HOLD (the deferred first-touch cost
  is NOT absorbed by later steps — it lands whole in the first sampled decode step);
  `semantic-review-catches-what-numeric-gate-passes` NOT_APPLICABLE (no gate run).

## What would reopen

1. A K′ variant whose swap never touches a timed decode step: e.g. grow to
   prompt+reserve during the LAST prefill chunk's `mx.eval` (still out of TTFT's
   zero-fill? no — that IS TTFT; the honest variant is: reserve decode capacity inside
   the FORCED prefix's forwards, before the first sampled token, so the spike lands on
   tokens whose latency the workload never prices), or reserve at session start outside
   any request if the timing contract allowed it (it does not — no cross-request caching).
2. The session-level TPOT reproduction (see Inconsistencies) so the next paired rule can
   trust its arms.
3. If K+P is the fallback ship: rerun §6.2 (tip vs K+P) and a fast trial; note trial 3
   already bounds the full-tier upside at +1.45% (within noise) — the suite bar needs a
   decode-side lever (the 4087-primitive census), not reservation scheduling.

TASK-DONE native-runtime-parity-b

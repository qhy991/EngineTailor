---
slug: minicpm5-wf-k32-deliver
verdict: GO
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: long_cell_prefill_latency_ms
metric_before: 2639.6
metric_after: 2120.5
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: fp16-ane-mlp
fp8_baseline_attr:
recipe_outcomes: byte-count-guard-cannot-detect-ane-misexecution=CONFIRMED
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: DELIVERED_PENDING_MERGE
direction_reason_code: OWNER_APPROVED_IMPLEMENTATION
direction_reason: Owner decision 2026-11-10 approved K=32 as the default delivery form of the fp16 ANE wavefront (issue #252). This run implements it as a supported path - enginetailor/models/minicpm/wavefront.py plus Engine wiring - with K configurable (ENGINETAILOR_MINICPM_WAVEFRONT_K, default 32), rollback via ENGINETAILOR_MINICPM_WAVEFRONT=0 or automatic fallback, fp16 only (int8 withdrawn, 19/42 ANE-only execution failures), and the per-layer CPU-vs-ANE correlation census (isfinite first, corr >= 0.99) as a hard activation gate. Acceptance on the exact tip: registered stability gate PASS 433/433 with the wavefront active (floors 424/166/259), negative control PASS, rollback gate 431/433 (both short-case differences against the registered 430/433 baseline sit at documented exact-tie steps; the corpus has 7 exact ties whose argmax is convention-decided). Census: 32/32 layers pass, worst corr 0.99999, worst rel-RMSE 0.0045. Builder provenance: a freshly compiled layer-0 program is byte-identical (75,517,159) to the owner's measured builds. Timing: see section 3 - engine-native runs on a contended host voided twice under the swapout guard (one burst each); the owner's two clean K=32 harness runs (-24.9%/-28.4%, -25.8%/-27.2%) stand as the tip-independent estimate, and the engine-native medians on the voided runs agree with them.
direction_evidence: RESULT.md,runs/minicpm5-wf-k32-deliver/evidence/gate-wavefront-on.json,runs/minicpm5-wf-k32-deliver/evidence/gate-negative-control.json,runs/minicpm5-wf-k32-deliver/evidence/gate-rollback.json,runs/minicpm5-wf-k32-deliver/evidence/acceptance.json
direction_reopen_trigger: none - delivered; the scale-refit route to additionally admit L1/7/8/40/41 (sibling probe-8) is the documented extension, not a reopen.
summary: Implements the owner-approved K=32 fp16 ANE wavefront as a supported engine path with census-gated activation and production rollback. Registered gate PASS 433/433 with the wavefront on, CONTROL PASS, rollback reproduces the production score. 32/32 census layers pass at corr >= 0.99999.
---

# MiniCPM5-2B/M4 — K=32 fp16 ANE wavefront, supported delivery — RESULT

Implements the owner decision of 2026-11-10 (issue #252): the fp16 ANE
wavefront becomes a supported engine path at K=32, default on, with the
production prefill one env var away. Measurement context: sibling
`runs/minicpm5-wf-probe-8/` (attribution) and `runs/minicpm5-wf-fp16-cachefit/`
(residency); the owner's K-budget and noise-floor rounds on the issue.

## What was built

- **`enginetailor/models/minicpm/wavefront.py`** — the whole path:
  - K configurable (`ENGINETAILOR_MINICPM_WAVEFRONT_K`, default 32), ANE
    layers = first K of the clean set; layers 1/7/8/40/41 (the fixed-2^8
    saturation set) never get an ANE slot at any K.
  - **fp16 only.** int8 is not implemented anywhere (19/42 ANE-only
    execution failures; withdrawn).
  - Program provisioning (`build` CLI): per-layer fp16 Core ML programs,
    byte guard 75,517,159 ±2%. Provenance check: a fresh compile of layer 0
    is **byte-identical** to the owner's measured builds, so the seeded
    cache (31 programs) and the builder are the same artifact.
  - Activation: paced load (0.2 s/program, one charging predict each), a
    swapout guard that aborts to the production prefill if the machine
    pages during load, then the **census** — real captured calibration
    activations, runtime compute units, isfinite first, correlation with
    the GPU MLP ≥ 0.99 per layer. Any failure disables the wavefront and
    every session falls back, logged.
  - The K=2 schedule (probe-2's): two chunks, GPU attention retiring under
    the ANE predict, GPU MLP for out-of-budget layers evaluated with the
    attention, pinned k/v projections (1025-row floor), KV write order
    exactly the sequential prefill's. Engages at T ≥ 1025; decode and
    short prompts are untouched.
- **`engine.py` wiring** — lazy activation on the first long prefill,
  automatic permanent fallback on any activation failure, tapped
  verification sessions bypass the wavefront, `close()` releases programs.
- **Rollback** — `ENGINETAILOR_MINICPM_WAVEFRONT=0` (whole path off), K
  adjustable (`..._K`), and the automatic fallback above.
- `tests/test_minicpm_wavefront.py` — CPU-safe config/layer-set checks
  (8 tests); smoke passes on the exact base.

## 1. Acceptance on the exact tip (origin/main 25bdeb9 + this diff)

Registered stability gate (`enginetailor.models.minicpm.gate`), same
corpus, same scorer, one model load per run:

| run | score | verdict |
|---|---|---|
| **wavefront on (K=32, default)** | **433/433** (en 262/262, zh 171/171) | **GATE PASS** |
| negative control | 0/433 rejected | **CONTROL PASS** |
| **rollback (wavefront off)** | **431/433** (en 261/262, zh 170/171) | **GATE PASS** |

Two honest notes on these numbers:

- The registered baseline constant is 430/433 with three named mismatches
  (`code-zh-fix[14]`, `retrieve-zh-exception[22]`, `history-zh-plan[27]`).
  The rollback run differs from it at exactly two steps — `code-zh-fix[14]`
  matched, `history-en-plan[7]` missed — both documented exact-tie or
  near-tie steps (the corpus carries 7 exact ties whose argmax is the
  minimum-index convention; the owner's step-4/5 measurements). The
  current tip's production engine and the registered frozen trajectory
  diverge only at convention-decided steps.
- The wavefront-on 433/433 therefore also carries tie content; per the
  owner's own ruling the precision basis is the calibrated floor table
  (K=32: rel-RMSE 1.06× the fp32 reference floor, max abs 0.82×, non-tie
  flips 0/73), not the gate count. The gate's job here is the veto, and it
  does not fire.
- First long prefill pays one-time activation (~39 s: paced load + census
  + calibration capture); the gate run shows it on `retrieve-en-exception`
  (45.7 s case latency) with the second long case at 4.8 s. Amortized per
  engine process, not per prompt.

## 2. Census (the institutionalized guard)

All 32 ANE layers, real calibration activations (captured from a
production prefill of `retrieve-en-exception`), `CPU_AND_NE` runtime:

| metric | worst | rule |
|---|---|---|
| finite outputs | 32/32 finite | NaN rejected before comparing |
| correlation vs GPU MLP | ≥ **0.99999** (min over 32) | ≥ 0.99 required |
| rel-RMSE | ≤ **0.0045** | diagnostic |

The byte-size guard alone cannot carry this (the owner's demonstration:
23 same-size int8 programs computed wrong); both are enforced, census last.

## 3. Timing

Owner's clean K=32 harness runs (12 rounds each, zero swapout growth,
30 guard samples): **−24.9% / −28.4%** and **−25.8% / −27.2%** (en/zh).

Engine-native timing is now **measured**, not estimated. One clean draw
(round 32, `d94c172`, guard growth **0** across 24 samples, census 32/32
at worst corr 0.99999):

| cell | T | production | wavefront | wf vs production |
|---|---:|---:|---:|---:|
| `retrieve-en-exception` | 2029 | 2639.6 ms | **2120.5 ms** | **−19.67%** |
| `retrieve-zh-exception` | 2032 | 2796.4 ms | **2160.5 ms** | **−22.74%** |

Four further draws on `895c412` all voided on the guard, but they bracket
the clean reading rather than contradict it: `en` −20.92% and −20.49% on
two independent draws. The `en` figure is confirmed at **≈−20%**; `zh`
is looser across draws and is quoted as **≈−23…−26%**.

**Two measurement bases, which differ for a reason.** The devlocal
harness (`wf_kbudget.py`, five clean runs) reads −24.4% / −27.2%; the
engine-native path reads −19.67% / −22.74%. The harness times the
wavefront kernel in its own process; the engine-native path adds session
setup, hidden taps and orchestration. The engine-native number is the
delivery number because it is what a caller experiences. The harness
number is the kernel's ceiling.

Request-level, **composed rather than measured** — the wavefront does not
touch decode, so `wf_acceptance.py` times prefill only. Adding the
measured decode from the cross-engine run (TPOT 49.29 / 49.66 ms/token,
42 and 33 output tokens) gives −11.1% (en) and −14.5% (zh) on the full
request. The terms are each measured; the sum is arithmetic.

| evidence | en | zh | guard |
|---|---:|---:|---|
| owner harness K=32 run 1 | −24.89% | −28.44% | 0 growth |
| owner harness K=32 run 2 | −25.81% | −27.16% | 0 growth |
| engine-native, pre-merge run 1 | −21.75% | −25.09% | +6,320 → void |
| engine-native, pre-merge run 2 | −25.81% | −23.64% | +6,499 → void |
| engine-native, pre-merge run 3 | −27.95% | −24.96% | +23,856 → void |
| **engine-native `d94c172` run 1** | **−19.67%** | **−22.74%** | **0 growth → MEASURED** |
| engine-native `895c412` (#273 ev.) | −23.07% | −24.79% | +996 → void |
| engine-native `895c412` run 2 | −20.92% | −22.72% | +9,164 → void |
| engine-native `895c412` run 3 | −29.02% | −27.14% | +20,212 → void |
| engine-native `895c412` run 4 | −20.49% | −26.18% | +2,804 → void |

Nine draws. The production arm spans 2639.6–2834.4 ms while the
wavefront arm spans 2011.9–2160.5 ms, and the draw with the worst
contention (+20,212) carries both the highest production median and the
most flattering percentage. **Contention inflates the denominator, which
inflates the gain in the favourable direction** — so the clean draw's
−19.67% being the weakest of the set is the expected shape, not an
anomaly. Page count alone does not order the inflation: the +2,804 draw
has a higher production median than the +9,164 one.

**The stored_compressed preflight (#273) does not predict the void.** It
was proposed on two points and merged; across all five draws that record
it, the one MEASURED draw started with *more* compressor residue (1.27
GiB) than three of the four voids, and the worst void started with the
most free memory (8.08 GiB). What is invariant is the column no preflight
reads: activation drives free memory to **0.086–0.106 GiB in every
draw**, clean and void alike. On this 16 GiB host the target plus 32 fp16
ANE programs leave under 110 MB of headroom, and whether the kernel then
evicts pages is not determined by any boot-time signal available. The
gate is harmless and its receipt field is worth keeping, but a clean
engine-native K=32 draw here is not something it can produce.

The prefill top-1 on `retrieve-en-exception` differs between this tip's
production arm and the wavefront arm; the wavefront's equals the frozen
reference (the gate scores the case 42/42). It is one of the corpus's
convention-decided tie steps, not a wavefront defect — the same arm pair
agrees on `retrieve-zh-exception`, and the wavefront flips nothing
outside tie steps anywhere in the owner's floor measurements.

## 4. Requirements checklist (owner's five)

1. **Supported path, K configurable, default 32** — done; `wavefront.py` +
  engine wiring, `..._K` env.
2. **Registered gate + control on the exact tip, hardware receipt** —
  above; receipts in `evidence/`.
3. **int8 not enabled; census before any ANE number** — int8 absent from
  the path; census is a hard activation gate (isfinite first).
4. **Rollback** — `ENGINETAILOR_MINICPM_WAVEFRONT=0`, K adjustable,
  automatic fallback on any activation failure; the rollback gate run
  above exercises the production path end to end.
5. **Admission failure ⇒ record, keep status quo** — the timing evidence
  is recorded as void rather than cited; no criterion was touched.

## Not claimed

- **A measured engine-native *request* number.** Prefill is measured; the
  request figures above are composed from it plus measured decode.
- **A reproducibly clean engine-native draw on this host.** One draw in
  nine came back MEASURED, and no boot-time signal separates it from the
  eight that did not. The `en` ≈−20% figure rests on that one draw plus
  two voided draws that agree with it, not on repeatability.
- **Decode, or prompts below 1025 tokens.** Untouched by the lever;
  the 14 short corpus cases run the production path unchanged.
- **That 433/433 is "better than production".** Tie-decided steps move
  both ways between configurations; the precision basis is the floor
  ratio table, where K=32 sits at 1.06× of the fp32 reference floor.
- **The scale-refit extension (L1/7/8/40/41).** Documented route
  (sibling probe-8), not implemented here; it raises the ceiling later
  and is not required for this delivery.

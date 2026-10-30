---
slug: minicpm-ane-ctx-per-neuron-split
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: split_prefill_ms_per_layer_at_workload_T
metric_before: 173.4
metric_after: 126.2
metric_direction: lower
sla_target: diagnostic SLA delivered (tier table, census, placement, expected-vs-measured error, recommended split)
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ane-ctx-per-neuron-split
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The error-ranked per-neuron ANE split is falsified at the 0.92 GB own-byte budget — every int8-bearing tier size fails the 1.05x layer-local numerics budget and the FP16-only extreme fails the same budget composed through all 42 layers (2.10x the larger anchor).
direction_evidence: RESULT.md,runs/minicpm-ane-ctx-per-neuron-split/ladder-l20-summary.json,runs/minicpm-ane-ctx-per-neuron-split/unit-l0-20-41-fp16only.json,runs/minicpm-ane-ctx-per-neuron-split/census-fp16only-42l.json,runs/minicpm-ane-ctx-per-neuron-split/spotcheck-fp16only-documents-1024.json
direction_reopen_trigger: A per-layer error allocation derived from the composed (not layer-local) budget — e.g. a tier whose composed rel-RMSE is measured, not extrapolated, under 1.05x the anchor while the per-layer wall stays under the GPU handoff cost — or a mixed tier with per-layer int8 shares chosen by measured (not formula-scaled) composed error.
summary: Diagnostic complete: FP16-only tier is 0.73x per-layer wall with all-ANE placement and a clean 0-swap census, but composed 42-layer numerics are 2.10x the larger anchor (budget 1.05x); the mechanism is falsified at this memory budget.
---

# RESULT — GPU+ANE per-neuron split (clef m4a012 port), MiniCPM5 long prompts

Turn 1 (first chaser) ported the reference split ranking, the two-tier Core ML program and
the handoff/merge Metal kernels, and measured the four int8-bearing ladder sizes at layer 20.
Turn 2 (this report) completed the pre-registered remaining stages: the ni=0 FP16-only tier
arm (layers 0/20/41), the clean 42-layer program-load census, the teacher-forced composed
spot check, Stage E semantic collection, the registered gate + negative control, and the
bare registered benchmark command. Engine source is unchanged (HEAD = dispatch base =
`4c01ced66a942333167c51b7711ebc7468d3baf4`); every device stage ran under both Metal locks.

## Evidence: what was measured

### 1. Tier ladder, int8-bearing sizes (turn 1, layer 20, real documents-1024 rows)

| size | int8 | fp16 | split/gpu T8192 | split ms T8192 | total error / GPU anchor |
|---|---|---|---|---|---|
| A | 3072 | 256 | 0.60x | 104.7, 115.2 | 2.28x |
| B | 2816 | 384 | 0.50x | 87.3, 103.7, 88.1 (87.2 rerun) | 2.22x |
| C | 2048 | 768 | 0.56x | 97.7 | 1.97x |
| D | 1024 | 1280 | 0.65x | 111.7 | 1.71x |

All sizes: every non-const op (38/38) on `MLNeuralEngineComputeDevice`; ranking predicts
measured per-neuron int8 error with Spearman 0.578 (absolute scale overestimates ~65x).
**Every size fails the 1.05x tolerated-precision spot-check; the int8 tier is the error
source.** (ladder-l20-summary.json, unit-l20-*.json)

### 2. FP16-only tier, ni=0 nf=1792 (turn 2, layers 0/20/41, same own bytes 22.0 MB/layer)

| layer | MLP-in RMS | split/gpu T8192 | rel-RMSE split/f64 | rel-RMSE gpu/f64 | anchor-relative | verdict |
|---|---|---|---|---|---|---|
| 0 | 0.170 | 0.730x (126.98 vs 174.04 ms) | 0.00322 | 0.00311 | 1.035x | pass |
| 20 | 0.576 | 0.727x (126.15 vs 173.44 ms) | 0.00435 | 0.00428 | 1.016x | pass |
| 41 | 0.849 | 0.729x (126.36 vs 173.34 ms) | 0.00322 | 0.00283 | 1.138x | marginal fail |

- Timing flat **0.73x** vs GPU-only across T∈{1024, 2048, 4096, 8192} on all three layers —
  handoff + ANE + merge included; per-layer saving grows with T's GPU cost while the handoff
  stays constant.
- Placement 20/20 non-const ops on the Neural Engine (the int8 convs are structurally absent).
- The clef expected-error formula does not model the FP16 tier's compute error (it models
  int8 quantization); L41's measured/expected 0.90 is not a validation of the formula —
  L0/L20 measure 7e-4/9e-3 of it. Reported as a formula-scope gap, not agreement.
  (unit-l0-20-41-fp16only.json)

### 3. Clean 42-layer program-load-only census (turn 2, ni=0 nf=1792)

- Public engine resident: +4.91 GiB process footprint (baseline).
- All 42 split programs loaded after it: net system-wide **wired +239.5 MiB, compressor
  +379.5 MiB, active −351.8 MiB**; process footprint 5.22→5.25 GiB; per-package marginal
  median 0.29 MiB.
- **Swap growth during load 0.0 bytes; paged_out false.** Peak footprint 5.25 GiB.
- Package weights 22.02 MB/layer + compiled bundle 22.03 MB (0.92 GB projected own bytes are
  lazily mapped, not resident). The paging wall is not binding at this tier size.
  (census-fp16only-42l.json)

### 4. Teacher-forced composed spot check (turn 2, documents-1024, all 42 layers split)

- Composed rel-RMSE RMS vs stock public logits: **0.0431 = 2.10x the larger frozen anchor**
  (public 0.02051 / candidate 0.02053; budget 1.05x). Worst position 0.99 relative error;
  top-1 agreement vs stock public 97.66% (the gate floor is 97% *at confident positions vs
  the FP32 oracle* — a different, weaker-looking number that the budget makes strict).
- **Falsified composed**: the layer-local passes at L0/L20 (1.035x/1.016x) do not survive
  42-layer composition; 42 independent ~1.02x layer errors plus propagated perturbed hidden
  states compose to 2.10x.
- Caveat recorded: this probe process held probe-owned weight copies (13.1 GB footprint; the
  host had 6.8 GB swap in use at the end), so its memory state is not a census arm — the
  numerics comparison itself is same-process, same-inputs and unaffected.
  (spotcheck-fp16only-documents-1024.json)

### 5. Registered acceptance set (turn 2, unchanged HEAD)

- `python -m enginetailor.models.minicpm.gate_ane --variant=public` → **GATE PASS**
  (public passes its anchors, corrupt + realistic negatives rejected; agreement 1.0).
- `... --negative-control` → **CONTROL PASS**.
- Registered benchmark (bare command, defaults = size B, layer 20): headline
  **split_prefill_ms_per_layer_at_workload_T = 87.197 ms** at T=8192 (GPU-only 173.091 ms,
  ratio 0.5038; anchor-relative total error 2.22x — the timing is real, the precision is not
  admissible).
- `python -m enginetailor.smoke` → PASS at turn start and after every edit.

### 6. Stage E semantic review (mandatory)

`runs/minicpm-ane-ctx-per-neuron-split/semantic/` collected via the trusted collector
(baseline `4c01ced66a942333167c51b7711ebc7468d3baf4`, variants public→candidate, frozen
reference): **all 16 pairs identical** — expected, the engine is unchanged from the baseline
commit; no non-identical pair, no finding. Reviewer identity filled; verifier:
**SEMANTIC REVIEW ACCEPTED** (receipt.json present).

## Hypothesis and falsifier (TASK §1c) — outcome

Hypothesis: an error-ranked split fits gate_ane's tolerated-precision budget at a lower
system-wide memory cost than the whole-layer K subset. **Falsified at this budget by two
independent arms**: (a) every int8-bearing tier size fails the 1.05x layer-local spot-check
(turn 1); (b) the FP16-only extreme passes layer-local at 2 of 3 layers but fails the budget
composed through the real 42-layer stack (turn 2, 2.10x). The memory-cost half of the
hypothesis was *confirmed* (0-swap census, ~267 MiB resident for all 42 programs) — the
binding constraint is precision, not memory.

## Recipes consulted

- `resident-dense-layer-gain-needs-model-lifetime-bound` = **HELD**: the census measured the
  full 42-program resident lifetime with cold per-layer weight extraction, 0 swap growth, no
  paging; the per-layer warm gain (0.73x) was never multiplied into an unmeasured 42-layer
  claim — the composed arm measured it and it died on precision, exactly the failure mode the
  recipe warns to bound before transferring.
- New transferable mechanism recorded under
  `runs/minicpm-ane-ctx-per-neuron-split/recipes/ane-fp16-tier-composition-fails-local-budget.md`:
  per-layer error budgets compose adversarially; judge splits composed, never layer-local;
  the ANE handoff/merge is cheap and flat-in-T (0.73x), so a composed-budget-derived tier
  size is the concrete reopen.

## Noise budget statement

The calibration task (minicpm-ctx-calibration) ended inconclusive; no A/A twin budget exists
to cite. Fresh-process split-arm repeats at T=8192 spread 15-19% (r1: 87.3/103.7/88.1 ms);
GPU-only spreads 0.3%. No paired split-vs-GPU claim is made here beyond the per-layer
diagnostic ratios; any paired claim belongs to the candidate-admission task, per the
contract's noise_budget note.

## Recommendation for the candidate-admission task (measured facts, then inference)

Measured: FP16-only nf=1792 is all-ANE, 0-swap at 42 layers, 0.73x per-layer wall at every
T. Measured: composed error 2.10x anchor. Inference (not measured): the admission task
should solve for the tier size whose *composed* rel-RMSE clears 1.05x — by the quadrature
scaling observed, that needs roughly the per-layer error cut ~2x, i.e. a substantially
smaller ANE share (nf well under 1792) or per-layer error allocation — and then re-measure
whether the smaller tier still beats the GPU handoff cost. Do not admit any int8-bearing
size from this ladder; the int8 tier is the dominant error source at every size measured.

## Verdict

**STOP** (falsified mechanism, not an implementation block): the error-ranked per-neuron
split does not fit the tolerated-precision budget at the 0.92 GB own-byte memory budget.
Archive-only per the contract (`integration_policy: archive_only`, `change_class:
measurement`); no source admission, no runtime variant. What would reopen it: a
composed-budget-derived tier allocation measured (not extrapolated) under 1.05x with the
per-layer wall still under GPU-only, or a measured-error-driven int8 share selection
replacing the formula-scaled ranking.

TASK-DONE minicpm-ane-ctx-per-neuron-split

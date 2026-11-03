---
slug: minicpm5-wf-probe-5
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: long_cell_prefill_latency_ms
metric_before: 2620.2
metric_after: 1767.9
metric_direction: lower
metric_level: L2
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: int8-ane-mlp
fp8_baseline_attr:
recipe_outcomes: fused-gpu-ane-handoff-and-merge=HELD;ane-resident-mlp-gain-needs-unified-memory-headroom=REVISED;resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: First end-to-end int8 ANE wavefront on the M4. All 42 per-layer int8 programs load alongside the MLX engine in one process with zero swapouts, and the wavefront runs, so the residency falsifier that closed probe-2 and probe-3 is cleared. The gain is real and smaller than the arithmetic said: 1767.9 ms against 2620.2 ms production prefill, -32.53% on the one usable cell, where carrying probe-4's single-layer int8 predict into probe-2's schedule had projected 1592.8 ms (-40.15%). The projection failed on two counts, both now measured with a one-program int8 control that holds probe-2's methodology fixed. The precision does help the ANE lane, -10.67% per predict against probe-2's fp16. Rotating 42 programs instead of reusing one costs +6.82%, slightly more than precision buys, so a real int8 engine is marginally slower than probe-2's fp16 single-program stand-in rather than 6 points faster. The 42-program run is also the only one of the two that drives stored_in_compressor up by 2.130 GiB where the one-program control moves it by zero, which is the mechanism candidate for the rotation cost and is correlation with a plausible mechanism, not established causation. Separately, probe-2 attributed the wavefront arm's KV and logits divergence to using layer 20's weights for all 42 layers; with each layer running its own weights the divergence is the same magnitude (logits max abs 24.10 vs probe-2's 29.3), so that attribution was wrong and the divergence belongs to the ANE MLP path. STOP stands on the registered gate, which int8_all fails 427/433, and that decision is the owner's.
direction_evidence: RESULT.md,runs/minicpm5-wf-probe-5/evidence/staged-42prog.json,runs/minicpm5-wf-probe-5/evidence/control-1prog.json,runs/minicpm5-wf-probe-5/evidence/staged-floor-misdesign.json,runs/minicpm5-wf-probe-4/RESULT.md,runs/minicpm5-wf-probe-4/INT8-DECISION.md
direction_reopen_trigger: SUPERSEDED 2026-11-03 by runs/minicpm5-wf-probe-7/ — see the two amendments in Result 4. This trigger named an owner gate decision; the owner made it (option D, two layers with independent vetoes, implemented), and the amended gate's stability layer admits int8_all at exactly its Chinese floor of 166/171, so the gate was never the blocker. probe-7 measured the real path's free-running output as non-language on both long cells (required facts preserved 0 of 2) while gpu_k2 stays token-identical to baseline on all 16 cases. The blocker is the int8 ANE MLP program. Reopening requires a program whose free-running output is readable, with semantics re-measured before any timing; the +6.82% rotation cost is separately bounded at ~1.2 points end to end by probe-6 and is not worth a dedicated task. ORIGINAL: An owner decision on the MiniCPM5 gate (runs/minicpm5-wf-probe-4/INT8-DECISION.md). If the gate stands as written, int8_all cannot be admitted and this direction has no admissible candidate, because int8_down is the only gate-passing arm and it does not fit. If the gate is amended, the remaining engineering question is the +6.82% rotation cost: whether lowering the MLX cache limit to leave uncompressed room for 42 programs recovers it, which would take the one usable cell from -32.53% toward the control's -36.04%.
summary: First end-to-end int8 ANE wavefront. 42 per-layer int8 programs plus the MLX engine hold in one process with zero swapouts, clearing the residency falsifier, and prefill is 1767.9 ms vs 2620.2 ms production (-32.53%). A one-program int8 control decomposes the gap against probe-4's -40.15% projection: precision gains -10.67% on the ANE lane, 42-program rotation costs +6.82%, and only the 42-program run compresses 2.130 GiB. Retracts two earlier claims of mine - a free-page abort floor that was breached before the measurement began, and probe-2's attribution of the wavefront KV divergence to stand-in weights.
---

# MiniCPM5-2B/M4 int8 ANE wavefront, end to end — RESULT

Archive-only measurement in the `minicpm5-wf-prefill-transfer` direction. No
runtime source changed. Scripts and receipts under
`runs/minicpm5-wf-probe-5/evidence/`.

## What this task was for

Every int8 number before this one was arithmetic. probe-4 measured a single
layer's int8 predict at 8.174 ms against fp16's 9.637 ms and carried that
15.2% into probe-2's measured schedule, projecting 1592.8 ms on the English
long cell. Nothing had run 42 int8 programs and an engine in one process, so
two things were unverified at once: whether the configuration holds resident
at all, and whether the single-layer advantage survives in context.

Those are not two tasks. The residency check **is** the wavefront's entry
ticket, and it holds the identical configuration, so measuring them separately
would build the same thing twice. One staged run, with an abort between
stages.

## Environment

- Apple M4, 16 GiB. Interpreter
  `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`, mlx 0.32.3,
  mlx-lm 0.32.0, coremltools 9.0.
- Snapshot `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, BF16, 42 layers,
  hidden 2048, intermediate 6144, no sliding-window layers (asserted).
- Both Metal locks via `orchestrate.lock_run`, queued behind the foreign study
  campaign rather than competing with it.
- Swap 799 MB unchanged across the 42-program run; 791 → 783 MB across the
  control. Free disk 31.98 → 30.53 GiB. `device_stop_reason: null` on both.

## The programs

42 int8 programs, one subprocess per layer so the MIL compiler's working set
is not charged to residency (probe-3 measured 329.2 MB against a compiling
layer versus 2.55 MB against a cached one). coremltools
`linear_symmetric` / `per_channel`, selected by **weight shape** rather than
op name, because MIL fuses `conv_gate` with the following `mul` and renames it
`mul_0`, so a name-based selector silently misses the gate projection
(probe-4 §2).

Every program is **37,802,092 bytes**, all 42 identical, 1.479 GiB total,
exactly half of fp16's 75,517,159. A per-layer size assertion against the
single-layer figure ran inside the compile loop, so a quantizer that silently
failed to apply could not pass as a result.

## Result 1 — the configuration holds, and the residency falsifier is cleared

42 programs loaded one at a time into the process already holding the MLX
engine, each charged one predict so a mapped-but-never-run program could not
read as free. Machine-wide `vm_stat` pages, one ledger:

| page class | engine only | + 42 programs | delta |
|---|---|---|---|
| wired_down | 3.695 GiB | 4.023 GiB | +0.328 |
| free | 0.558 | 0.085 | −0.473 |
| inactive | 5.258 | 4.354 | −0.904 |
| active | 5.475 | 4.397 | −1.078 |
| **stored_in_compressor** | **1.386** | **3.516** | **+2.130** |
| swapouts | 1 824 848 | 1 824 848 | **0** |

**Zero swapouts.** Nothing was written to disk. That is what clears probe-2's
and probe-3's closure: a 16 GiB M4 holds the MLX engine and 42 int8 ANE
programs without paging.

It holds by compressing 2.130 GiB. That is not free — decompression costs
time, and §3 shows where it lands.

### What cannot be read off this table

**Per-program wired cost is not recoverable from this run.** Three ways of
computing it from the same rows disagree by 6–9×:

```
median increment × 42   2.967 GiB
sum of increments       0.512 GiB
wired_down net delta    0.328 GiB
```

The increments include `min −636.2 MB` on one layer: the engine's lazy pages
move during the sweep, so each increment charges program *i* for whatever else
the kernel did in that interval. probe-4's 80.5 MB per program came from a
dedicated sweep with no engine resident and stands; this run does not confirm
or refute it, and **the 72.3 MB median increment I quoted mid-run should not
be used.** What this run establishes is the end state, which is what fit
means: the configuration holds with zero swapouts.

### Retraction: the first attempt's abort floor

The first attempt aborted after **one** program on
`free + speculative < 0.75 GiB`. Stage A alone — engine loaded, zero programs
— had already put that value at 0.076 GiB, so the floor was breached before
the measurement began. macOS holds free pages near zero in steady state and
keeps slack in `inactive` and the compressor; free pages are not headroom.
This is the same two-ledger error probe-4 had to retract in its §1 fit
criterion, committed again in an abort condition, by me, in the same session.
The abort now triggers on paging and unreclaimable growth —
`swapouts`, `swap_used`, `wired_down` against machine size — which are
signals that the machine has started to suffer rather than estimates of
headroom. The bad run is kept at `evidence/staged-floor-misdesign.json`
because the misdesign is part of what this probe found.

That first attempt also charged program 0 a **−287.1 MB** "cost", which was
the MLX buffer cache being released at that moment. `mx.clear_cache()` now
runs before the stage-B baseline.

## Result 2 — one cell of two is usable, and the other is drifted

Six interleaved rounds per arm, order rotated each round. Raw rounds:

```
en   42prog full      2616 2624 2636 2607 2633 2614     flat
en   1prog  full      2623 2617 2654 2604 2645 2635     flat, agrees
zh   42prog full      2624 2617 2620 2651 2645 2661     flat
zh   1prog  full      2666 2705 2701 2778 2773 2772     climbs ~4%
zh   1prog  gpu_k2    2786 2759 2849 2870 2848 2860     climbs with it
```

In the Chinese control both GPU arms climb together through the second half
while the wavefront arm falls. Two arms moving the same direction by the same
amount is host state, not a property of int8, and it inflates that cell's
wavefront-vs-full to −40.13%. **The Chinese control cell is discarded.** Every
comparison below uses `retrieve-en-exception`, where both runs' `full` arms
agree within noise (2607–2636 vs 2604–2654).

This is why the control exists at all. Had it only run the Chinese cell, the
−40.13% would have looked like confirmation of the −40.15% projection by
coincidence.

## Result 3 — the projection failed, and the control says why

`retrieve-en-exception`, T=2029, medians of 6 rounds:

| configuration | ANE per predict | wavefront | full | vs full |
|---|---|---|---|---|
| probe-2, fp16, 1 program | 12.45 ms | 1749.7 | 2661.2 | −34.25% |
| control, int8, 1 program | **11.12 ms** | 1681.5 | 2628.7 | **−36.04%** |
| **live, int8, 42 programs** | **11.88 ms** | **1767.9** | 2620.2 | **−32.53%** |
| probe-4's projection | (8.174 assumed) | 1592.8 | 2661.2 | −40.15% |

The control holds probe-2's methodology fixed — one program, reused for all 42
layers, 83 predicts — and changes only the precision, so its ANE total is
directly comparable to probe-2's 1033.3 ms. Decomposition:

```
precision, int8 vs fp16 at one program      -10.67%   (1033.3 -> 923.0 ms)
rotation, 42 programs vs one at int8        + 6.82%   ( 923.0 -> 986.0 ms)
net vs probe-2's fp16 single-program lane   + 1.04%
```

So the real engine's ANE lane is **marginally slower** than probe-2's fp16
stand-in, not 15% faster. Two separate things went wrong in the projection:

1. **The single-layer advantage shrinks in context.** Standalone A/B measured
   int8 at 8.174 ms and fp16 at 9.637 ms, 15.2% apart with disjoint
   distributions. In the wavefront the same programs run 11.12 and 12.45 ms, a
   10.67% gap. Both precisions cost more in context than alone; int8 more so.
2. **Rotation was never priced.** probe-4 carried a single-layer predict into a
   schedule measured with a single program, so the cost of 42 distinct
   programs appears in neither term. It is +6.82%, larger than the 3.9% the
   precision buys end to end.

### The mechanism candidate for the rotation cost

Same machine, same engine, same wavefront, only the program count differs:

| | stored_in_compressor | swapouts |
|---|---|---|
| 1 program | 1.585 → 1.585 GiB (**0**) | +0 |
| 42 programs | 1.386 → 3.516 GiB (**+2.130**) | +0 |

Rotating 42 programs repeatedly touches pages the compressor took, and
decompression is CPU time inside the predict. This is a clean measured
correlation with a plausible mechanism. **It is not established causation.**
The direct test is to lower the MLX cache limit so 42 programs have
uncompressed room and re-run; if the rotation cost is decompression, −32.53%
should move toward the control's −36.04%.

## Result 4 — probe-2's divergence attribution was wrong

| check | gpu_k2 | wavefront |
|---|---|---|
| KV layers differing (of 42) | **0** | 41, first at layer 1 |
| logits bit-exact | **yes** | no |
| logits max abs | 0.0 | 24.10 (en) / 56.03 (zh) |
| top-1 match | **yes** | no |

`gpu_k2` reproduces probe-2 exactly: bitwise equal to the production prefill
in all 42 KV layers and in the logits, on both cells. The K=2 wavefront
*order* is exact, confirmed a second time with pinned k/v projections.

probe-2 explained the wavefront arm's divergence as an artifact of using layer
20's weights for all 42 layers, and said so in its receipt as "expected and
not a defect of the schedule". **Here every layer runs its own weights and the
divergence is the same magnitude** (24.10 / 56.03 against probe-2's
29.3 / 28.2). The stand-in weights were not the cause. The divergence belongs
to the ANE MLP path, consistent with probe-4 §2 measuring int8 ANE MLP
rel-RMSE at 2.03× and 3.86× over the oracle budget, and it lands precisely on
what probe-4's "Not claimed" section flagged: the MLX-simulated semantic
result does not transfer to the ANE for free.

### Amendment 2026-11-03 — the consequence of this divergence is now measured

This section said the divergence belongs to the ANE MLP path and left its
*consequence* open; probe-6 then reconfirmed it reproduces bit-identically.
probe-7 measured what it does to answers, free-running to text, and the
answer is worse than "does not transfer for free": **both long cells return
non-language.** The English cell produces 14 tokens of fragments where
baseline produces the correct JSON, the Chinese cell 88 tokens of mixed-script
garbage; required facts preserved 0 of 2. `gpu_k2` is token-identical to
baseline on all 16 cases in free-running text, so the attribution in the table
above extends from KV and logits all the way to the answer.

So probe-4 §4's MLX-simulated "zero factual errors" does not describe this
path at all, and the gap is not a tolerance question.

### Amendment 2026-11-03 — this receipt's STOP reason is superseded

The section below, and this receipt's `direction_reopen_trigger`, both name an
owner gate decision as the thing blocking this direction. That is no longer
accurate on either side.

The owner made the decision — amend per option D, two layers with independent
vetoes — and it is implemented. The amended gate's stability layer in fact
*admits* `int8_all` at exactly its Chinese floor, 166/171, so the gate was
never going to be what stopped this candidate. The semantic layer rejects it
on its first case, which is the layer working correctly.

The STOP therefore stands and its reason has moved from the measure to the
candidate: the int8 ANE MLP program does not produce language. Reopening needs
a program whose free-running output is readable, with semantics re-measured
before any timing. See `runs/minicpm5-wf-probe-7/`.

## Why this is still a STOP

`int8_all` fails the registered gate, 427/433, two Chinese tokens
(`enginetailor.models.minicpm.gate`, probe-4 §4). Nothing in this probe
touches that. I will not relax the gate, route around it, or write a receipt
treating FAIL as PASS. The compliant path is an owner amendment, and the
material for that decision is `runs/minicpm5-wf-probe-4/INT8-DECISION.md`.

`int8_down` is the arm that passes the gate (431/433) and it does **not** fit
(4.280 GiB). The fitting arm and the gate-passing arm are different arms.

## Not claimed

- **That −32.53% is the admissible gain.** It is the measured prefill latency
  of a configuration that fails the registered gate. Until the gate question
  is decided it is evidence, not a win.
- **That the 2.130 GiB of compression causes the +6.82%.** Measured
  correlation, plausible mechanism, untested. The MLX-cache-limit re-run is
  the test.
- **That −32.53% transfers to the Chinese cell.** The Chinese control is
  drifted and discarded; the 42-program Chinese cell reads −31.94%, which is
  consistent, but the decomposition rests on the English cell alone.
- **Per-program wired cost.** Not recoverable here; three estimates from the
  same rows differ by 6–9×. probe-4's 80.5 MB from a dedicated sweep stands.
- **Decode, or cells below the K=2 split.** Not measured. The other 14 cases
  are 76–342 tokens and never reach T=1024.
- **One run per configuration.** Six rounds per arm within each run, but the
  42-program and control runs each happened once, and the Chinese cell shows
  how much host drift one run can carry.

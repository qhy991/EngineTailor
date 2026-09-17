---
slug: pi05-omoe-orin-adarms-mod-table
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 367.3
metric_after: 351.9
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;rmsnorm-fused-kernel-substitution=NOT_APPLICABLE
summary: bit-identical AdaRMS modulation-table precompute recovers +16.0 ms A-stage / +15.4 ms e2e (367.3->351.9), gate relerr 5.859e-3 UNCHANGED, env-gated default-OFF
---

# RESULT — Pi05 omoe Orin: AdaRMS modulation-table precompute (beat-PhyAI #2)

**Slug:** `pi05-omoe-orin-adarms-mod-table` · **Verdict: ENABLE** (env-gated
default-OFF kill switch; bit-identical clean gain, recommend default-ON — owner call).
**Hardware:** 1× Jetson Orin (sm_87), lease `CUDA_VISIBLE_DEVICES=0`.
**Contract:** benchmark `python -m omoe.bench_pi05 10` (metric `e2e_candidate_ms`,
lower), gate `python -m omoe.gate_pi05` @ 8e-3, bf16, M=968 fair.

## Decision protocol trace

**(1) MEMORY.** `phyai-stage-gemm-attr` (ev78) H-A CONFIRMED: the +33.5 ms omoe−PhyAI
gap is 100 % A-stage; omoe already WINS L (−57) and V (−4). Prior Pi05 STOPs
(FI single-kernel swap, whole-step/LA graph, GeGLU, hd256 hand-flash, naïve INT8,
prefix-reuse/fewer-steps/unpad-M, vision-static-graph, lean-lprefix-runner) all
default-skipped — none reopened. Recipes consulted:
`iterative-denoise-graph-replay` (the A-graph substrate this hoists into — **HELD**)
and `rmsnorm-fused-kernel-substitution` (**NOT_APPLICABLE**: that recipe substitutes
a *fused RMS-reduction kernel* on a launch-bound path; the target here is the AdaRMS
*conditioning projection* `dense(cond)` — a memory-bound GEMM — and the norm math
lives in the frozen reuse-boundary transformers, so a kernel swap is neither the
lever nor legal here).

**(2) EVIDENCE.** The recompute site is the patched-transformers `GemmaRMSNorm.forward`
(`modeling_gemma.py`): with an AdaRMS `cond` it runs `modulation = self.dense(cond)`
(`cond_dim 1024 → 3*dim 3072` linear) then `chunk → scale/shift/gate`, at **37 sites
× 10 steps = 370 tiny GEMMs** (18 expert layers × {input, post-attn} + final norm;
only the Gemma-300M expert is AdaRMS, `use_adarms=[False, True]`). Under the tip's
manual A CUDA-graph (`STAGES=LA CUSTOM_OPS=down` → A-fusion dropped → bit-identical
`Pi05DenoiseGraph`), those GEMMs replay every step — memory-bound weight reloads,
~16 ms of the captured A-stage. kineto GPU-busy is blocked on Orin
(CUPTI_ERROR_INSUFFICIENT_PRIVILEGES), so GPU-time is read as **sync'd-wall under the
graph** (launch overhead already collapsed by the graph ⇒ wall ≈ exec time).

**(3) HYPOTHESIS (falsifiable).** The AdaRMS `cond[i]` is a deterministic function of
the frozen 10-step Euler schedule (`Pi0Network._all_conds`: sinusoidal(1−i/N) →
time-MLP → silu — *no* dependence on the running `x_t`), so `modulation[site][i]` is
loop-invariant. **Claim:** projecting the whole `(num_steps, cond)` table ONCE at
graph-build and indexing per step (PhyAI `build_modulation_tables`) is
**bit-identical** (same linear, same cond, hoisted) and recovers ~14.8 ms of A-stage
GPU-time. Falsifier: gate relerr drifts off 5.859e-3, or the A/B shows no gain.

**(4) TRY.** New `omoe/backends/pi05_adarms_table.py`: build per-site tables at **M=1**
(`dense(all_conds[i:i+1])` — exactly the oracle's per-step call ⇒ bit-identical), a
`_CachedModulationDense` that returns `table.index_select(0, step_idx)`, and a
candidate-only `.dense` swap context manager (mirrors `pi05_bf16_ops.swap_l_down_proj`).
Wired into `Pi05DenoiseGraph`: install the swap for the **duration of graph CAPTURE**
so the captured step reads `M[step_idx]` (a gather) instead of the dense GEMM; tables
+ `step_idx` persist on the graph object (captured `index_select` reads valid fixed
addresses across all replays); `step_idx` advanced per replay; swap restored in
`finally`. Both A-graph entry points (`compile_pi05.Pi05Compiled.run`,
`model_pi05._denoise_graph_forward` — non-frozen candidate helper) pass `all_conds`.
Env-gated `ANE_PI05_ADARMS_TABLE` (default **OFF** = recompute). `omoe.smoke` PASS
after every edit.

**(5) JUDGE.** ENABLE — see below.

## Measurements (leased sm_87, one model load each; M=968 fair)

### (0) Faithfulness unit check (`scratch/ab_pi05_adarms_table.py`, part 0)
```
sites=37  steps=10  ->  max|Δ| = 0.000e+00   BIT-IDENTICAL
```
Also `tests/test_pi05_adarms_table.py` (CPU): cached row == fresh recompute via
`torch.equal` for every (site, step); swap installs & restores; env gate default-OFF.

### (1) A-stage isolation — manual denoise graph, 10-step replay (sync'd-wall = GPU-time)
```
BASE  (dense(cond))   144.5 ms  (min 144.1/max 144.7)  | vs-eager max|Δ| 0.0
TABLE (index_select)  128.5 ms  (min 128.3/max 128.9)  | vs-eager max|Δ| 0.0
A-stage:  144.5 -> 128.5 ms   saved +16.0 ms  (+11.1%)
```
(Isolated capture uses the net's default eager-A attention; the ~16 ms projection
reclaim is attention-independent — it is the dense GEMMs leaving the captured step.)

### (2) Full `forward_candidate` A/B — TIP (COMPILE=1 STAGES=LA CUSTOM_OPS=down GRAPH=1), interleaved median
```
BASE  full   367.3 ms  (min 353.3/max 373.6)  | relerr 5.859e-03 (bar 8e-03) PASS
TABLE full   351.9 ms  (min 329.3/max 356.3)  | relerr 5.859e-03 (bar 8e-03) PASS
full e2e: 367.3 -> 351.9 ms   Δ +15.4 ms (+4.2%)
relerr: 5.859e-03 -> 5.859e-03  (IDENTICAL ⇒ bit-identical / faithful)
```

### (3) Live PhyAI fair anchor — same CUDA-event protocol (warmup 3 / timed 5), M=968
```
omoe tip BASE  (table OFF)  364.62 ms  (min 348.44 / max 369.06)   [align --side omoe]
omoe tip TABLE (table ON)   347.95 ms  (min 328.48 / max 355.02)   Δ +16.67 ms
PhyAI fair (flashinfer)     330.93 ms  (min 330.74 / max 332.39)   [--phyai-lang-lens 200]
```
The lever closes the omoe−PhyAI gap from **+33.7 → +17.0 ms** (~half), consistent
with the attribution's +33.5 ms all-A-stage. Still above PhyAI 330.9 ⇒ does **not**
beat-PhyAI on its own (expected — this is the first stacking lever).

### Contract benchmark (oracle e2e, invariant to this candidate-path lever)
```
python -m omoe.bench_pi05 10  ->  e2e infer 882.5 ms  median of 5 (min 880.5/max 887.4)
```
(The frozen oracle `forward` never uses the table; this is the contract denominator.)

## Gate (acceptance authority — `python -m omoe.gate_pi05`, bar 8e-3)
```
BASELINE (ANE_PI05_ADARMS_TABLE=0):  [1] self-consist 0.0  [2] relerr 5.859e-03  GATE PASS
ARM B    (ANE_PI05_ADARMS_TABLE=1):  [1] self-consist 0.0  [2] relerr 5.859e-03  GATE PASS
NEG-CONTROL (ARM B, skip_L):         [2] relerr 1.169e+00  -> REJECTED  CONTROL PASS
```
Arm-B relerr is **identical** to baseline (bit-identical); the gate still convicts a
broken path. `omoe.smoke` PASS. Guard PASS (`--warnings-as-errors`) — oracle/judges
untouched; the only `model_pi05.py` edit is one line in the non-frozen candidate
helper `_denoise_graph_forward`.

## Verdict — ENABLE

Bit-identical (gate relerr unchanged 5.859e-3), gate PASS, neg-control convicts,
oracle + default path (`ANE_PI05_ADARMS_TABLE=0`) byte-identical. Same-session e2e
gain **+15.4 ms** (interleaved A/B) / **+16.67 ms** (same-protocol align) — below the
20 ms WIN bar and above PhyAI 330.9, so **ENABLE**, not WIN. It is the expected
single-shot ~14.8 ms A-stage recovery, free and gate-safe. Shipped env-gated
default-OFF with a kill switch; **recommend default-ON** as a strict, bit-identical
stacking improvement (owner/merge call) — tip → ~350 ms.

## recommended_next (pre-registered beat-PhyAI chain after #2)

To strictly beat PhyAI (<330.9 remeasured), #2 stacks with, in order:
1. **orchestration-trim** — cache layout/masks across calls + drop compile-path
   `clone()`s (attr measured +18.4 ms omoe-only orchestration; realistic ~5–12 ms).
2. **fused-A-expert-runner** — `act_mul` + gated-residual FMA + flashinfer paged
   expert attention over the ~50 ms diffuse-A glue, **or** an A-stage quant cell
   (owner reopen).
Do NOT propose vision-static-graph or lean-lprefix-runner (refuted — omoe wins V & L).

## Variants kept (all with VERDICT docstrings)

- `omoe/backends/pi05_adarms_table.py` — VERDICT ENABLE (module docstring): the
  precompute + cached indexer + candidate-only swap; kill switch `ANE_PI05_ADARMS_TABLE`.
- `omoe/graph_pi05.py` — table build/install around capture + per-step `step_idx`
  (default-OFF, no-op when the knob is off; the base graph path is unchanged).
- `recipes/adarms-modulation-table-precompute.md` — the transferable lesson (WIN
  mechanism, ENABLE-class merge); `iterative-denoise-graph-replay` HELD as substrate.

## Cost

wall ~ (one worker, gpu0); candidates 1 (single-shot as predicted); gate runs 3
(baseline / arm-B / neg-control) + smoke ×4 + guard 1; A/B harness 1 + live PhyAI
anchor 1. Model load ~91 s each. No vendor/env changes (pure torch `index_select`;
no FlashInfer/DeepGEMM/sgl-kernel added). Repo-hygiene: repaired a pre-existing
smoke-break (unrelated Qwen fp8 recipe missing frontmatter, present on main) so
`smoke` is green for verify.sh.

recipe_outcomes: iterative-denoise-graph-replay=HELD (the manual A CUDA-graph is the
substrate the table hoists into; bit-identical replay held); rmsnorm-fused-kernel-
substitution=NOT_APPLICABLE (target is the AdaRMS conditioning GEMM, memory-bound
under a graph, in a frozen reuse-boundary norm — not a fusable RMS-reduction kernel).

TASK-DONE pi05-omoe-orin-adarms-mod-table

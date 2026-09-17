---
slug: pi05-omoe-orin-fullstep-graph
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_candidate_ms
metric_before: 365.68
metric_after: 365.68
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: >-
  §0 profiled-ceiling STOP. The direct discriminator (CUPTI/nsys blocked on this
  Orin) shows the tip's per-step A-graph ALREADY captures the launch/host-idle gap
  the whole-step-graph hypothesis targeted: capturing the entire 10-step Euler loop
  as ONE graph (PhyAI's mechanism) recovers +0.27 ms (0.2% of A); clean coverage
  isolation (compiled-L fixed) is +0.34 ms. The max-coverage LA graph (whole L+A in
  one replay, FlashInfer captured inside, verified firing) reaches 360.5 ms vs tip
  364.1 ms = −3.6 ms / −1.0% — noise-level (tip min 344.5) and far below the ≥20 ms
  /≥5% WIN bar. Decisive: arm C reproduces PhyAI's full mechanism yet stays ~27 ms
  above PhyAI's 332.8 ms, so the residual is NOT graph-coverage/attn-kernel. GPU
  ≈ wall at the sm_87 cold-bf16 floor. Tip byte-identical, gate PASS.
---

# RESULT — Pi05 omoe Orin: full-step CUDA-graph coverage (consume FlashInfer ENABLE)

**Slug:** `pi05-omoe-orin-fullstep-graph` · **Hardware:** 1× Jetson Orin (sm_87),
`--gpu 0`, `CUDA_VISIBLE_DEVICES=0` · **Model:** π₀.₅ (`pi05_libero_base`), bf16 ·
**Workload:** B=1 cold action-chunk, 10 flow steps, 3 cameras, dense L-prefill
M=968 · **Acceptance authority:** `omoe.gate_pi05` @ 8e-3.

**Verdict: STOP (science, pre-registered profiled-ceiling).** The §0 decision gate
fired: the recoverable inter-stage launch / eager-glue gap is **< 1 ms**, not the
≥20 ms a whole-step graph would need to pay. This confirms the sm_87 cold-bf16
floor and makes `consecutive_stops → 3` — the outcome the TASK `budget_limit`
named as acceptable/correct. No default path changed; the tip is byte-identical
and the gate PASSES.

## Contract ambiguity (resolved per directive)

- **Metric.** `.task-contract.json` names `primary_metric: e2e_candidate_ms` with
  `benchmark: python -m omoe.bench_pi05 10`, but `bench_pi05`/`gate_pi05` time the
  frozen **oracle** `net.forward` (~890 ms ≈ mizar), not the candidate. Per the
  merged flashinfer/fair-anchor RESULTs I measured `e2e_candidate_ms` =
  `forward_candidate` directly (tip anchor ~340.9 / session ~365 ms), and ran the
  contract's `gate_pi05` verbatim as the accept authority.
- **Env.** `/goal` said "conda env sglang"; TASK §4 + `.worker-prompt.txt` say the
  worker python is mizar's `.venv-gr00t`. TASK §4 is authoritative — used
  `.venv-gr00t` (py 3.12.3, torch 2.11.0+cu130, CUDA 13.2, sm_87). Lease honored.

## Decision protocol

1. **MEMORY.** `pi05-omoe-orin-flashinfer-attn` (the +31.9 ms residual is
   whole-step graph-coverage, NOT a swappable kernel — the WIN lever is a full-step
   graph so FI's 1.5× lands without forfeiting fusion); `graph-lprefix` STOP (an
   L-prefix SDPA graph = 1.03×, −7 ms, COMPUTE-bound); the A-graph bringup (the
   direct discriminator is the only launch-bound test that works on this
   CUPTI-blocked box); `torch-compile` WIN (compiled-L fuses norm/act/residual,
   the lever a graph cannot reach). ANTI to respect: folding L into a hand graph
   REPLACES compile for that region (it does not layer on it).
2. **EVIDENCE.** §0 below — the direct discriminator, since CUPTI (and nsys `-t
   cuda`, same CUPTI backend) is blocked on Orin (`CUPTI_ERROR_INSUFFICIENT_
   PRIVILEGES`). GPU-busy vs wall is settled by building the candidate
   graph-coverage variants and reading the recovered glue directly.
3. **HYPOTHESIS.** *Extending persistent CUDA-graph replay across the pi05 forward
   (V+L+A, capturing FlashInfer inside) removes ≥20 ms of inter-stage launch/eager
   glue the tip loses to.* Falsifiable on the §0 gap breakdown.
4. **TRY.** Built `omoe/graph_pi05_fullstep.py::Pi05FullStepGraph` (whole 10-step
   Euler loop as ONE graph, PhyAI's mechanism; region A = denoise-only keeps
   compiled-L, region LA = eager L+A in one graph with a capture-safe FlashInfer
   `run()` path). Smoke PASS after every edit.
5. **JUDGE.** Hypothesis FALSIFIED: the recoverable gap is < 1 ms (the merged
   per-step A-graph already captures it). ⇒ STOP; name the reopen evidence.

## §0 GAP BREAKDOWN — the measured headroom (the decision gate)

**Method.** CUPTI/kineto GPU-busy is unavailable on this Orin
(`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`; nsys `-t cuda` uses the same CUPTI backend
and is likewise blocked). The repo-proven method here (A-graph bringup,
graph-lprefix) is the **direct discriminator**: build the candidate
graph-coverage variant and measure the recovered launch/idle glue directly by
wall — the (narrow-graph → wide-graph) delta IS the gap a wider graph removes; a
delta ≈ 0 proves GPU-busy ≈ wall (compute-bound). `scratch/ab_fullstep_graph.py`,
same session, one model load, median-of-20, warm.

### Stage wall split (tip forward_candidate, `ANE_PI05_COMPILE=1 STAGES=LA CUSTOM_OPS=down`)

| stage | wall (ms) | share |
|---|---|---|
| V `embed_prefix` (SigLIP, eager) | 47.0 | ~13% |
| L compiled-eager prefix (Gemma-2B, M=968, inductor-fused) | 165.6 | ~45% |
| A denoise ×10 (per-step manual graph) | 126.3 | ~35% |
| full `forward_candidate` (wall / gpu-span) | 365.7 / 365.0 | 100% |

CUDA-event **gpu-span ≈ wall** at every altitude (host gap ≈ 0), which is *why* a
span cannot separate busy from idle — hence the discriminator.

### A-loop discriminator — the inter-step launch/eager gap (bit-identical, relerr 0)

| A-stage variant | wall (ms) | vs eager |
|---|---|---|
| eager 10-step Python loop | 572.2 | — |
| **per-step graph ×10 (the merged tip)** | **126.3** | **−445.9 (4.5×)** |
| **whole 10-step loop as ONE graph (PhyAI mechanism)** | **126.1** | −446.1 |

**Recoverable A-loop glue (per-step → whole-loop) = +0.27 ms (0.2 % of the A
stage).** Graphing the eager loop recovered 445.9 ms (the launch-bound win the
A-graph bringup already banked); the *remaining* per-step→whole-step coverage —
the 9 extra replay launches + 10 eager Euler updates + 20 `copy_` launches the
whole-step-graph hypothesis targeted — is worth **0.27 ms**. The GPU is already
saturated back-to-back across the per-step replays; there is no idle to remove.

### Composed e2e A/B (V + compiled-L + A-variant, both arms, gpu CUDA-event median-15)

| arm | wall (ms) | gpu (ms) | relerr(A,B) |
|---|---|---|---|
| A tip: compiled-L + per-step A-graph | 368.9 | 368.6 | — |
| B fullstep: compiled-L + whole-loop A-graph | 369.3 | 368.9 | 0.00e+00 |
| **Δ (B−A)** | **+0.34** | **+0.32** | — |

**Decision gate (TASK §0): recoverable gap ≪ 20 ms ⇒ profiled-ceiling STOP.** The
whole-step graph cannot clear the WIN bar. GPU-busy ≈ wall; the A-stage is already
at its graph-coverage floor and no inter-stage idle survives for a wider graph to
capture.

<!-- S2_ABC_TABLE -->
## §2 A/B/C — graph-coverage vs FlashInfer kernel (max-coverage LA graph)

I built the maximal coverable graph and measured it, rather than assume the
fusion-forfeit loss. Region **LA** captures the EAGER L-prefill **and** the whole
10-step A-loop as ONE persistent graph (V eager outside — SigLIP has Python
list-building, not cleanly capturable, ~13 %); FlashInfer `plan()` is amortized in
warmup (mask static) and only `run()` is captured (`set_capture_mode`).
`scratch/abc_fullstep_la.py`, same session, gpu CUDA-event median-15.

| arm | what | wall (ms) | gpu (ms) | Δgpu vs A | relerr vs tip |
|---|---|---|---|---|---|
| **A** | tip: compiled-L + per-step A-graph | 364.5 | **364.1** (min 344.5) | — | — |
| **B** | whole **L+A** graph, **SDPA** inside | 367.8 | 367.4 | **+3.4** | 1.17e-2 |
| **C** | whole **L+A** graph, **FlashInfer** inside | 360.9 | **360.5** | **−3.6** | 7.81e-3 |

FlashInfer verified **firing inside the graph**: 72× (18 layers × 4 warmup/capture
passes) during capture, **0× during replay** — the FI kernel is baked into the
captured graph, no silent fallback. **FI-kernel gain inside the graph (B−C
graph-only) = +6.95 ms**, matching the merged microbench (1.5× on the ~15–20 ms L
attn).

**The result inverts the naive "folding L loses ~55 ms" prediction — and that
makes the STOP stronger, not weaker.** Capturing L+A as ONE whole-step graph claws
back the L→A boundary + the per-call orchestration the real `forward_candidate`
pays, so the eager-L fusion forfeit nets out:

- Arm **B** (SDPA) is only **+3.4 ms** (not +55) — but its relerr vs the tip is
  **1.17e-2 > the 8e-3 bar**, so it is not even gate-viable.
- Arm **C** (FlashInfer, i.e. **PhyAI's exact mechanism**: eager-FI-L + whole-step
  graph) is **−3.6 ms / −1.0 %** — a *noise-level* delta: the tip's own min was
  344.5 ms, a ~20 ms session spread that dwarfs 3.6 ms. It is **far below the
  ≥20 ms / ≥5 % WIN bar**, and it trades the robust compiled-L (relerr 5.86e-3) for
  an eager-L graph at a tighter 7.81e-3 margin.

**Decisive cross-check on the +31.9 ms residual.** Arm C reproduces PhyAI's whole
mechanism (FlashInfer paged L + whole-step CUDA graph) on omoe, yet lands at
**360.5 ms — still ~27 ms above PhyAI's 332.8 ms**. So the residual is **NOT
graph-coverage and NOT the attention kernel** (omoe now has both, inside the
graph, and the gap persists). It is a lower-level engine difference (PhyAI's
scheduler / model-runner / GEMM path), outside this bf16-cold-graph TASK's scope.

## §2b Clean low-noise coverage isolation (median-20, both arms compiled-L)

To remove the session-noise ambiguity, the §0 discriminator isolated coverage with
compiled-L held fixed on both arms (only the A-stage swapped per-step→whole-loop):
**Δ = +0.34 ms** (whole-loop graph is 369.3 vs per-step 368.9, relerr 0). That is
the clean, low-noise measurement of what graph-coverage-beyond-the-tip buys: **~0
ms**. Arms B/C's ±3.6 ms live entirely inside the noise band around it.

## Gate

`python -m omoe.gate_pi05` on the tip (whole-step graph env-gated OFF; default
path byte-identical): **GATE PASS** — oracle self-consistency `max|Δ| = 0.000e+00`,
candidate-vs-oracle relerr **5.859e-3 @ 8e-3** (bar unchanged, identical to the
merged tip), shape/finite OK. Negative control (`skip_L`) **CONVICTS** (relerr
1.169 ≫ bar). Smoke PASS (46 recipes + op harness). The new module is env-gated
OFF and imported cleanly; the FlashInfer `set_capture_mode` defaults OFF; no
oracle / gate / harness edit; no tip regression.

## Verdict & recommended_next

**STOP (science, legitimate).** The whole-step-graph hypothesis is falsified by
direct measurement. The merged **per-step A-graph already captures the launch/idle
gap** (per-step→whole-loop = +0.27 ms; clean coverage isolation +0.34 ms). Building
the **maximal** coverage — the whole L+A graph with FlashInfer captured inside
(**PhyAI's exact mechanism**) — reaches 360.5 ms, only **−3.6 ms / −1.0 %** vs the
364.1 ms tip: **noise-level** (tip min 344.5), **far below the ≥20 ms / ≥5 % WIN
bar**, and on a less-robust eager-L path (relerr 7.81e-3 vs the tip's 5.86e-3; the
SDPA arm B is +3.4 ms AND breaches the gate at 1.17e-2). `consecutive_stops → 3`;
**cell 10 parks at the sm_87 cold-bf16 floor ~344–369 ms.**

The **+31.9 ms omoe-vs-PhyAI residual is not graph-coverage and not the attention
kernel** — omoe now has both (FlashInfer paged L + whole-step CUDA graph, arm C),
inside one graph, and still sits **~27 ms above PhyAI's 332.8 ms**. The residual is
a lower-level engine difference (PhyAI's scheduler / model-runner / GEMM path),
outside this bf16-cold-graph TASK's scope.

`recommended_next` (Manager): do **not** reopen a bf16-cold-graph lever on cell 10.
Any residual attack needs a lever OUTSIDE this scope: (a) quantized L GEMMs
(int8/fp8 — mizar `unified-fp8-l`/`separated-int8-l`, out of scope here), (b)
prefix-reuse for identical-obs (→~102 ms, a different workload than the cold
contract), or (c) fewer flow-steps/cameras (violates the 10-step/3-cam contract).
If PhyAI parity is pursued, profile PhyAI's L-prefill GEMM/scheduler path (not its
graph) — the graph+FI mechanism is now proven to be worth ~0 on omoe. The
whole-step CUDA graph is retired for this `(model, hardware, workload)`.

## Files (worker-owned, committed)

- `omoe/graph_pi05_fullstep.py` (new) — `Pi05FullStepGraph`, whole-loop / LA
  coverage; VERDICT docstring, env-gated OFF (`ANE_PI05_FULLSTEP_GRAPH`).
- `omoe/backends/pi05_flashinfer_attn.py` — capture-safe `set_capture_mode`
  (skip the `.item()` host-sync during graph capture; default OFF, byte-identical).
- `scratch/{profile_fullstep_gap,ab_fullstep_graph,abc_fullstep_la}.py` — §0/§2
  measurement harnesses.

RESULT.md + `runs/pi05-omoe-orin-fullstep-graph/**` are orchestrator-owned,
untracked.

TASK-DONE pi05-omoe-orin-fullstep-graph

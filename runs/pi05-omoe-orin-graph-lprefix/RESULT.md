---
slug: pi05-omoe-orin-graph-lprefix
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: l_prefix_ms
metric_before: 275.76
metric_after: 268.71
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: L-prefix discriminator says COMPUTE-BOUND — capture+replay of the M=968 Gemma-2B prefix is 1.03x (275.76→268.71 ms, −7.05 ms = 1.6% of the 448.3 ms candidate), far below the ≥5%/≥20 ms bar. Pre-registered STOP; tip unchanged, gate PASS.
---

# RESULT — Pi05 omoe Orin: persistent-graph capture of the L-prefix

**Slug:** `pi05-omoe-orin-graph-lprefix` · **Hardware:** 1× Jetson Orin (sm_87),
`--gpu 0` · **Model:** π₀.₅ (`pi05_libero_base`), bf16 · **Workload:** B=1 libero
obs, 10 flow-matching steps · **Acceptance authority:** `omoe.gate_pi05`.

**Headline:** the §3.1 discriminator — capture the L-prefix
(`run_language_model_prefix`, M=968) and replay the *identical kernels* — returns
**1.03× (eager-L 275.76 ms → graph-L 268.71 ms, −7.05 ms)**, bit-identical KV
(relerr 0). A ratio ≈ 1 is the *direct* proof the L-prefix is **compute/GEMM-bound,
not launch-bound**: the launch/host-idle overhead a graph would recover is already
hidden behind the large-M GEMMs. 7 ms on the 448.3 ms compile-graph candidate is
**1.6%** — below the ≥5% / ≥20 ms win bar. This is the **pre-registered STOP**
outcome the headroom citation and `budget_limit` flagged as most likely. No default
path was changed; the tip is byte-identical and the gate still PASSES.

---

## 1. MEMORY (recipes / experience consulted)

- **`prefill-bucket-graph-capture` (WIN, sm_100)** — "capture the whole fixed-length
  prefill bucket as a CUDA graph … applies *after* fused norm/add-norm/RoPE have
  already reduced GPU-busy time; it attacks the remaining *submission overhead*
  around many still-small kernels." **PRE-CONDITION CHECK, not blind transfer**: the
  recipe's own scope says the win exists only when a large wall-vs-GPU-busy gap
  remains. The L-prefix is a *single* M=968 forward of already-large GEMMs — the
  opposite regime from B200's tiny 64/128/256 prefill buckets. So the recipe demands
  I *measure the gap first*, which is exactly the discriminator below.
- **`iterative-denoise-graph-replay` (WIN, this campaign, 2026-07-23)** — my parent.
  Its `failure-modes` line: "capturing >1 graph in one process can alias pinned
  buffers (capture ONE, reuse)." A 2nd (L) graph would re-introduce that hazard for
  whatever it buys — so the buy has to clear the bar to be worth the shared-pool
  machinery. It does not (see §4).
- **EXPERIENCE 2026-07-23 pi05 A-graph** — the decisive-test template: "kineto
  GPU-busy unavailable on Orin (CUPTI_ERROR_INSUFFICIENT_PRIVILEGES) … settled by
  the DIRECT discriminator — capture the step and replay the SAME kernels." I reuse
  that exact method here (the only launch-bound test that works on this box), and it
  reproduced the A-stage's 5.02× then; here it returns 1.03×.
- **EXPERIENCE qwen35 graph-decode** — "capturing >1 CUDA graph in one process
  aliases the first's pinned buffers → garbage tokens; FIX = capture ONE graph."
  Confirms the 2nd-graph cost side of the ledger.

## 2. EVIDENCE (profile before code) — `scratch/profile_pi05_lprefix.py`

CUPTI/kineto GPU-busy is blocked on Orin (`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`,
EXPERIENCE 2026-07-23), so — as the A-stage did — I settle launch-bound-vs-compute-
bound with the **direct** discriminator: capture the L-prefix, replay the identical
kernels, compare isolated eager-L vs graph-L wall. The L-stage is run under the
default-ON SDPA backend (`_attn_implementation='sdpa'`) inside `torch.inference_mode`
so it matches the real candidate path exactly.

Stage context (from the compile-graph profile + the A/B in §4):

| quantity | value |
|---|---|
| compile-graph candidate e2e (this session A/B) | **448.3 ms** |
| **L-prefix (eager, persistent-KV, median-10)** | **275.76 ms = 61.5% of the candidate** |
| A-denoise (graph) + V + overhead | ~172 ms |

The L-prefix share (61.5%) reproduces the headroom citation ("~296 ms = ~61% of the
~485 ms candidate"; the 275.76 vs 295.9 difference is the persistent-KV overwrite
vs the fresh-KV-alloc-per-call the earlier profile measured — the persistent number
is the honest one for a graph, which also overwrites in place).

## 3. HYPOTHESIS (falsifiable)

*Claim:* the L-prefix is launch/host-idle-bound like the A-stage, so replaying its
identical kernels from a persistent CUDA graph (sharing the denoise graph's pool)
is bit-identical AND cuts ≥5% / ≥20 ms e2e.
*Falsifier (pre-registered, TASK §3.1):* graph-L ≈ eager-L (ratio ≈ 1) ⟹ the stage
is compute/GEMM-bound, its launch overhead already hidden ⟹ a graph cannot clear
the bar ⟹ **STOP**, do not force a 2nd graph.

## 4. TRY / RESULTS — the discriminator convicts the hypothesis

`PYTHONPATH=. python scratch/profile_pi05_lprefix.py` (median-of-10, warm; full log
`runs/pi05-omoe-orin-graph-lprefix/discriminator2.log`):

| quantity | value |
|---|---|
| capture on sm_87 | **SUCCESS** (torch 2.11+cu130, SDPA mem-eff captured) |
| graph-written KV vs eager-written KV | **relerr 0.000e+00** (bit-identical handoff) |
| eager-L (median-10) | **275.76 ms** (min 274.25 / max 276.77) |
| graph-L (median-10) | **268.71 ms** (min 267.48 / max 269.98) |
| **L-prefix speedup** | **1.03× (saved 7.05 ms)** |

**Interpretation.** Capture works and the KV handoff the A-graph consumes is
bit-identical — so *capturability is not the blocker*. The **1.03×** is the verdict:
re-issuing the identical kernels from a graph recovers only **7 ms**, which *is* the
entire launch/host-idle budget of the L-prefix. Contrast the A-stage, where the same
test returned **5.02×** (726→145 ms) because it was 10×18 tiny-M launches. The
L-prefix is a single M=968 forward whose 18 layers of large GEMMs (q/k/v/o + gate/up/
down at width 2048 / mlp 16384) already saturate the Orin — the launch gap is small
and already hidden. **7.05 ms is 1.6% of the 448.3 ms candidate** (and 2.6% of the
275.76 ms stage) — below the ≥5% / ≥20 ms bar on both the absolute and relative test.

## 5. JUDGE — STOP (pre-registered; compute-bound)

The falsifier fired: **ratio 1.03× ≈ 1 → the L-prefix is compute/GEMM-bound.** Per
TASK §3.1 and `budget_limit` ("if L is compute-bound (graph replay ≈ eager) → STOP/
park with numbers, do not force a 2nd graph"), I do **not** wire an L-graph:

- It would clear neither the ≥5% nor the ≥20 ms bar (best case −7 ms / 1.6%).
- It would re-introduce the **>1-graph pinned-buffer aliasing hazard** (EXPERIENCE
  qwen35), buying a shared-pool complexity cost for a sub-bar, sub-noise gain
  (the candidate's own run-to-run spread is ~2 ms; 7 ms is barely 3× noise).
- No oracle / gate / default-path change is warranted.

**What reopens it (pre-registered reopen note):** the L-prefix is GEMM-bound, so the
lever that unblocks a graph is *making those GEMMs cheaper*, which shifts the
launch:compute ratio. Concretely, reopen the discriminator if **(a)** the L-prefix
runs in **fp8 / a faster bf16 GEMM** (DeepGEMM/CUTLASS/cuBLASLt tuned for sm_87 M=968)
that cuts the ~276 ms compute enough that the fixed ~7 ms launch tail becomes ≥5%; or
**(b)** the workload changes to **many short prefixes** (batched / bucketed small-M
L-prefills, the `prefill-bucket-graph-capture` regime) where per-call launch share
rises; or **(c)** a future sm_87 torch build exposes CUPTI GPU-busy and a wall-vs-busy
gap ≥5% is measured directly. Absent one of those, graph-L is parked.

## 6. Variants kept (VERDICT docstrings)

- `scratch/profile_pi05_lprefix.py` — **STOP discriminator, KEPT**. Header docstring
  records the VERDICT (compute-bound, 1.03×) and the reopen conditions. It is a
  measurement harness only (no acceptance authority, no default-path touch).
- **No `omoe/` source variant was created** — the honest STOP is "measured, did not
  build." `omoe/graph_pi05.py` (the A-graph) and `omoe/model_pi05.py` are byte-
  identical to the compile-graph tip (`forward_candidate` still default-ON A-graph +
  SDPA; `ANE_PI05_GRAPH` kill switch intact). No `ANE_PI05_GRAPH_L` switch was added
  because there is no L-graph to gate.

## 7. Guardrails — tip unchanged, still green

No default path changed, so the three gate runs verify the inherited compile-graph
tip is intact on this branch:

| run | result | detail | artifact |
|---|---|---|---|
| default (A-graph ON, SDPA) | **GATE PASS** | stage-2 relerr **4.395e-3** ≤ 5e-3; oracle e2e 879.4 ms | `gate_default.txt` |
| `--negative-control` (skip_L) | **CONTROL PASS** | relerr **1.169** → correctly REJECTED | `gate_negctl.txt` |
| candidate A/B (graph ON) | — | oracle 882.6 → candidate **448.3 ms** (1.97×); relerr 4.395e-3; 0.55× mizar | `ab_candidate.txt` |

`ANE_PI05_GRAPH=0` kill-switch path is unchanged from the compile-graph merge (that
RESULT verified it PASS); this task added nothing to gate. Smoke: PASS (only the
pre-existing `serve_openai`/uvicorn env-limit import fails, unchanged from baseline).

## 8. Cost

- wall: within budget (`.task-started` 2026-07-23T10:29:35Z); 1 worker, ≤6h.
- candidates: **0 built** (1 discriminator measured → STOP, as `budget_limit` directs).
- gate runs: 2 (default + negative-control) + 1 discriminator + 1 candidate A/B.
- vendor env: torch-native CUDA graphs only; no flashinfer/deep_gemm/sgl_kernel
  needed; no `pip install`, no `site-packages` edit. Probe inherited from
  compile-graph (`runs/pi05-omoe-orin-compile-graph/vendor-env.md`, --require PASS).

TASK-DONE pi05-omoe-orin-graph-lprefix


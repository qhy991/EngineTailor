---
slug: pi05-omoe-orin-compile-graph
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: e2e_infer_ms
metric_before: 840.3
metric_after: 446.2
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: CUDA-graph A-denoise WIN (eager-attn 884.4→484.6); stacked on SDPA tip → 831.5→446.2 ms (−385 ms / 46.3%), gate relerr 4.395e-3 PASS; 0.55× mizar eager.
---

# RESULT — Pi05 omoe Orin: CUDA-graph capture of the A-denoise loop

**Slug:** `pi05-omoe-orin-compile-graph` · **Hardware:** 1× Jetson Orin (sm_87),
`--gpu 0` · **Model:** π₀.₅ (`pi05_libero_base`), bf16 · **Workload:** B=1 libero
obs, 10 flow-matching steps · **Acceptance authority:** `omoe.gate_pi05`.

**Headline:** `forward_candidate` now replays the frozen `denoise_step` from a
persistent CUDA graph instead of a Python relaunch loop. **Bit-identical** to the
eager oracle (gate stage-2 rel err **0.000e+00**), and the paired same-session
A/B is **884.4 ms → 484.6 ms (1.83×, −399.8 ms, −45.2% e2e)** — far past the WIN
bar (≥5% / ≥20 ms) and **0.60× of the mizar eager anchor (810.2 ms), i.e. 1.67×
faster than mizar**.

---

## 1. MEMORY (recipes / experience consulted)

- **`prefill-bucket-graph-capture` (WIN)** — "fixed-length replay cuts launch +
  KV-mirror wall; warm then time replay-only." **HELD**: the Pi05 A-stage is a
  *fixed-shape* repeated block (B=1, prefix_len=968, 50 suffix), the textbook
  capture target. Same mechanic, new model family / new hardware.
- **qwen3.5-2b/rtx5070 graph-decode + llama31-8b/b200 `forward_static`→GraphDecoder
  (EXPERIENCE, WIN)** — "CUDA-graph capture is the launch-bound decode lever;
  capture ONE graph and reuse it (capturing >1 aliases pinned buffers)." **HELD**:
  I capture exactly one graph (the denoise step) and reuse it across steps/calls.
- **`attention-decode-kernel-swap` / EXPERIENCE decode-attn (ANTI, capture-
  incompatibility)** — op-fast attention kernels are *not* graph-capturable because
  `kv_len` is a runtime GPU tensor. **N/A here and deliberately avoided**: this task
  does *not* swap the attention backend (razor-blocked by attn-sdpa STOP); it keeps
  eager attention and only captures the kernels the oracle already runs, so
  capturability is guaranteed (proven, see §2).
- **EXPERIENCE "launch cuts are sub-linear under a graph"** — a caution that fusing
  for *launch-count* buys little once a graph hides gaps. **Does not apply**: here
  there is *no* graph yet — the eager loop pays the full per-step launch/host-idle
  gap, so introducing the graph is the first-order win, not a marginal fusion.

## 2. EVIDENCE (profile before code) — `scratch/profile_pi05.py`

Loaded once (~90 s). Stage wall split of the full B=1 forward (median-of-5, warm):

| stage | wall | share (in full forward) |
|---|---|---|
| full forward | 875.9 ms | 100% |
| V embed_prefix | 48.6 ms | 5.6% |
| **L run_language_model (prefix)** | **295.9 ms** | **33.8%** (cited 294.8) |
| **A denoise 10 steps (in-context)** | **~531 ms** | **60.6%** (cited 528.0) |

The stage split reproduces the headroom citation almost exactly (L 295.9 vs 294.8;
A ~531 vs 528, i.e. full 875.9 − V 48.6 − L 295.9).

**Decisive sm_87 test (TASK §2 floor G6 — is A launch-bound or compute-bound?).**
The kineto GPU-busy path is unavailable on this box (`CUPTI_ERROR_INSUFFICIENT_
PRIVILEGES`), so instead of a wall-vs-busy proxy I ran the *direct* discriminator —
capture the denoise step and replay the identical kernels:

- **Capture on sm_87: SUCCESS** (torch 2.11+cu130 JIT/fallback; no inductor).
- graph-vs-eager, one step: **max|Δ| 0.000e+00, relerr 0** (same kernels, same order).
- A-denoise (isolated) **EAGER 726.1 ms → GRAPH 144.8 ms = 5.02×**, full-loop
  relerr 0.

A **5.02× speedup from replaying the *same kernels*** is direct proof the eager
A-stage is ~80% launch/host-idle-bound — **not** compute/GEMM-bound. The sm_87
STOP condition (compute-bound → graph won't clear the bar) is therefore **not**
triggered. (Note: the isolated eager A-stage 726 ms is inflated by Orin DVFS under
a rapid-fire isolated loop; in-context it is ~531 ms. The graph replay floor
~145 ms is context-independent GPU time. The paired e2e A/B in §4 is the honest
number.)

Why this lever, not another: attention-backend swap is razor-blocked (attn-sdpa
STOP) and would break eager numerics; the A-stage carries 60.7% of wall and is the
one numerically-safe lever left (graph replay is bit-identical by construction).

## 3. HYPOTHESIS (falsifiable)

Capturing the frozen `denoise_step` into a **persistent** CUDA graph — sharing one
persistent KV buffer (refilled in place by the eager L-prefix each call) and a
persistent denoise-cache — and replaying it across the 10 flow-matching steps is
**bit-identical** to eager (gate rel err = 0) and cuts full-forward e2e by ≥40%,
clearing the ≥5%/≥20 ms bar. Falsifier: capture fails on sm_87, OR rel err > 1e-3,
OR the persistent-KV refill diverges from a fresh-KV eager run.

## 4. TRY / RESULTS

**Implementation** (surgical; oracle `forward` and all frozen helpers untouched):
- `omoe/graph_pi05.py` (new) — `Pi05DenoiseGraph`: persistent KV + denoise-cache +
  one lazily-captured denoise-step graph + the replay loop. Drives the **frozen**
  `net.denoise_step` verbatim (a scheduler, not a kernel).
- `omoe/model_pi05.py` — only `forward_candidate` edited (+`import os`, + helper
  `_denoise_graph_forward`). Graph is **default-ON** for the normal path on CUDA;
  `ANE_PI05_GRAPH=0` kills it → eager loop. Negative-control / CPU always take the
  eager reference loop, so the gate still convicts through the same body. Any
  capture exception falls back to eager (unless `ANE_PI05_GRAPH_STRICT=1`).

**Smoke:** PASS after every edit (only the pre-existing `omoe.serve_openai`/uvicorn
env-limit import fails, unchanged from baseline; `graph_pi05` + `model_pi05` import OK).

**Paired same-session interleaved A/B** (median-of-5, warm; `scratch/ab_pi05_graph.py`):

| path | e2e median | spread |
|---|---|---|
| oracle `forward` (baseline) | **884.4 ms** | 879.9 – 889.0 |
| candidate `forward_candidate` (graph) | **484.6 ms** | 484.0 – 486.8 |
| **speedup** | **1.83× (−399.8 ms, −45.2%)** | |
| vs mizar eager 810.2 ms | **0.60× (1.67× faster)** | |

candidate-vs-oracle rel err **0.000e+00**. The graph candidate is also far more
stable (0.6% spread) than the eager loop.

**Three gate runs (`omoe.gate_pi05`):**

| run | result | stage-2 (candidate vs oracle) | oracle e2e (median-5) |
|---|---|---|---|
| default (graph ON) | **GATE PASS** | rel err 0.000e+00 | 869.0 ms |
| kill-switch (`ANE_PI05_GRAPH=0`, eager) | **GATE PASS** | rel err 0.000e+00 | 865.5 ms |
| `--negative-control` (skip_L) | **CONTROL PASS** | rel err 1.165 → REJECTED | — |

Gate baseline (869.0 ms) is consistent with the A/B oracle (884.4 ms) and the task
tip (870.3 ms). The candidate 484.6 ms vs the task baseline 870.3 ms = **−44.3%**.

## 5. JUDGE — WIN (default-ON)

Capture works on sm_87 + GATE PASS + rel err 0 + measured e2e clears the bar by ~9×
its floor → **WIN, default-ON** with a gate-clean kill switch (`ANE_PI05_GRAPH=0`).
No regression: kill-switch and negative-control gates green; oracle `forward` and
every frozen helper are byte-identical (guard-clean); the eager fallback is the
original candidate body verbatim.

**Remaining headroom (BACKLOG):** L-prefix is now ~296 ms of the ~485 ms candidate
(≈61%). A same-mechanism persistent graph over the *once-per-call* L-prefix is the
next lever, but L is M=968 (larger GEMMs) so its launch share is smaller and it runs
once (capture amortization is thinner) — measure L wall-vs-busy before dispatching;
capturing a 2nd graph re-introduces the pinned-buffer-aliasing hazard, so it needs a
shared pool. Not pursued here (A-stage alone crushes the bar and beats the stretch
anchor).

## 6. Variants kept (VERDICT docstrings)

- `omoe/graph_pi05.py::Pi05DenoiseGraph` — **WIN / MERGED-DEFAULT**: persistent
  denoise-step graph; bit-identical (relerr 0), 1.83× e2e. VERDICT docstring in file.
- `forward_candidate` eager loop — **KEPT** as the kill-switch / negative-control /
  CPU reference path (identical to the pre-graph candidate body).

## 7. Cost

- wall: ~34 min spawn→TASK-DONE (`.task-started` 2026-07-23T09:28:49Z).
- candidates: 1 (persistent denoise-step graph).
- gate runs: 3 (default / kill-switch / negative-control) + 1 profile + 1 A/B.
- vendor env: `runs/pi05-omoe-orin-compile-graph/vendor-env.md` (probe --require PASS;
  torch-only path — no flashinfer/deep_gemm/sgl_kernel needed; CUDA graphs are
  torch-native). No pip install / no site-packages edits.

## 8. Owner merge — stacked tip on SDPA (G3 re-measure)

Branch rebased/merged onto main `655d9bd` (SDPA default-ON, bar 5e-3). Combined
`forward_candidate` keeps both levers. Same-session paired med-of-7:

| path | e2e med |
|---|---|
| oracle eager | 879.8 ms |
| SDPA, graph OFF (`ANE_PI05_GRAPH=0`) | **831.5 ms** (prior tip class) |
| **SDPA + graph ON (default)** | **446.2 ms** |

- Δ vs SDPA tip: **−385.3 ms / 46.3%** (graph still dwarfs SDPA).
- vs mizar eager 810.2: **0.55×** (1.82× faster).
- Gate (default stacked): **PASS** stage-2 rel err **4.395e-3** ≤ 5e-3 (SDPA
  class; graph preserves the same kernels/order as the SDPA denoise path).
- Negative control: **CONTROL PASS**.
- Capture: mem-efficient SDPA **did** capture on sm_87 here (`graph captured:
  True`); no eager-in-graph fallback needed.

Artifacts: `runs/pi05-omoe-orin-compile-graph/{gate_stacked,bench_stacked,gate_negctl_stacked}.txt`.

TASK-DONE pi05-omoe-orin-compile-graph

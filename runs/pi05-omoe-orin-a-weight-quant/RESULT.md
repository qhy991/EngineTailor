---
slug: pi05-omoe-orin-a-weight-quant
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 315.30
metric_after: 303.91
metric_direction: lower
sla_target:
metric_level: L2
cell: 13
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-m1-gemv-vs-e2e-hbm=HELD;selective-lm-head-fp8-decode=HELD
summary: int8 weight-only W8A16 (dequant fused in the GEMM) on the HBM-reload-bound pi05 A-stage expert GEMMs cuts candidate e2e 315.3→303.9 ms (−11.4 ms/−3.6%) with the gate relerr UNCHANGED at the tip's own 3.906e-3 (roles gate/up/q); env-gated ANE_PI05_QUANT default OFF, below the 5%/20 ms WIN bar.
---

# RESULT — Pi05 omoe Orin: A-stage weight-only int8 quant (cold-200 #7, clean-room)

**Verdict: ENABLE** — a faithful, net-positive, env-gated-OFF quant substrate.
`ANE_PI05_QUANT=int8` (default role set `gate,up,q`) cuts the candidate tip
**315.3 → 303.9 ms (−11.4 ms / −3.6 %)** with the e2e gate relerr **unchanged at the
bf16 tip's own 3.906e-3** (zero added error), and the default (quant-OFF) path is
byte-identical. It is **below** the 5 %/20 ms WIN bar because the whole A-stage GEMM
reload is only ~42 ms — a roofline ceiling, not a tuning gap (see §Why not WIN).
Recommend the orchestrator flip `ANE_PI05_QUANT=int8` into the tip env like
`FUSED_A`/`FUSED_A2`, stacking toward the ~200 ms goal.

Clean-room (owner): mechanism inspiration only, self-implemented in omoe style; no
external engine source, paths, or line-numbers used or cited.

## Contract note (ambiguity resolved from TASK.md)

`.task-contract.json` lists `primary_metric=e2e_candidate_ms` but
`benchmark_command="python -m omoe.bench_pi05 10"`. `omoe.bench_pi05` times the
**frozen oracle** `Pi0Network.forward` (~914 ms on this box, unchanged — my lever
only touches the candidate path), **not** the candidate. Per the directive I resolved
this from TASK.md §2: the win-bar and all anchors target the **candidate**
`forward_candidate` (tip ~313 ms), so `e2e_candidate_ms` is reported via the
candidate wall/GPU bench (`scratch/bench_pi05_candidate.py`, fresh process per config)
and a same-session role scan (`scratch/ab_pi05_quant.py`). `bench_pi05 10` (oracle)
is unaffected.

## Env (ambiguity recorded)

The dispatch goal named conda env `sglang`, but this Orin box has **no conda**;
TASK.md §5 and the box directive both use `.venv-gr00t`. Ran under
`/home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t` (python 3.12,
torch 2.11.0+cu130, triton 3.6.0, transformers 4.53.2),
`ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base`, lease
`CUDA_VISIBLE_DEVICES=0`. No functional impact. Tip stack (all default-ON):
`COMPILE=1 STAGES=LA CUSTOM_OPS=down GRAPH=1 ATTN_L=eager ATTN_A=sdpa
ADARMS_TABLE=1 ORCH_CACHE=1 FUSED_A=1 FUSED_A2=1`. Under `CUSTOM_OPS=down` the
compile path drops "A", so the A-stage runs the bit-identical manual A-graph
(`Pi05DenoiseGraph`) where the quant swap installs (same seam as `FUSED_A`).

---

## §0 SCOPE / EVIDENCE (profile-first)

The headroom cite (nsys STOP #6): the 313 ms tip is fully GPU-bound; the A-stage
Gemma-300M expert GEMMs are **HBM weight-reload bound** (~45 ms) — at B=1 / suffix
M=50 the ~623 MB of expert weights are re-read from HBM on every one of the 10
denoise steps (18 layers × ~35 MB ≫ Orin's 4 MB L2). A weight **byte-cut** should
track a speedup on the reload-bound term. sm_87 has INT8 tensor cores but **no FP8
TC**, and at M=50 the GEMM is bandwidth- not compute-bound, so the lever is a
**W8A16** kernel (int8 weight → the byte-cut), not W8A8-INT8-TC.

**Microbench-first (the fast filter, not the accept authority).** Two microbenches,
CUPTI-free in-graph replay, real projection weights:

1. **Isolated single-weight** (`scratch/microbench_pi05_quant_gemm.py`): int8 W8A16
   on the A shapes summed **1.03× (+0.19 ms/pass)** despite a 2.0× byte-cut — and
   **fp8 = 0.10–0.42×** (dead). This reading is an **L2-hot artifact**: replaying one
   weight 200× keeps it resident in the 4 MB L2, so both bf16 and int8 read from L2,
   not HBM, and the byte-cut cannot show. fp8 is genuinely dead: sm_87 has no FP8 TC,
   so the e4m3→bf16 cast is software-emulated (~600 µs/GEMM). **fp8 dropped.**
2. **Distinct-weight sweep** (`scratch/microbench_pi05_quant_reload.py`): drive all 18
   layers' weights in one graph (18 × ~8 MB ≫ L2 ⇒ real HBM reload). The **same int8
   kernel** now shows the byte-cut, and the 7-role bf16 sum **4.26 ms/step × 10 =
   42.6 ms recovers nsys's ~45 ms exactly** (calibrated). Per-shape config sweep
   (`scratch/microbench_pi05_quant_cfgsweep.py`) then fixed the losing shapes:

| role | N | K | bf16→int8 speedup | byte-cut | net |
|---|---|---|---|---|---|
| gate | 4096 | 1024 | **1.68×** | 2.0× | + |
| up | 4096 | 1024 | **1.69×** | 2.0× | + |
| q | 2048 | 1024 | **1.54×** | 2.0× | + |
| down | 1024 | 4096 | 1.14× | 2.0× | + (small) |
| o | 1024 | 2048 | 1.09× | 2.0× | ~0 |
| k / v | 256 | 1024 | **0.56×** | 2.0× | − (overhead > cut) |

**Byte-cut vs speedup:** 2.0× fewer weight bytes realises as ~1.6× on the wide-N
GEMMs (~80 % realisation; the shortfall is the int8→bf16 cast + M=50 tensor-core
under-fill + non-weight traffic). Confirms the reload-bound thesis directionally.

## §1 MECHANISM (self-implemented, omoe style) — `omoe/backends/pi05_quant_a.py`

Fused **W8A16** Triton GEMM: int8 weight loaded 1 byte/elem from HBM (the byte-cut),
up-converted to bf16 **in registers** (integer codes are exact in bf16), bf16×bf16
tensor-core MMA with **fp32 accumulate**, and a symmetric **per-output-channel** fp32
dequant `scale[N]` folded into the **epilogue** — the whole dequant is register-
resident, **no bf16 weight is ever re-materialised in HBM** (that would defeat the
byte-cut and is the naive-`_int_mm`/separate-pass trap the directive forbids). Weights
are pre-quantised **once** and cached on the module as buffers, so the captured
A-graph re-reads them at fixed addresses across replays. Per-shape fixed launch
configs (no runtime autotune → capture/replay-safe), cuBLAS fallback on any failure.
Swapped only for the expert `self_attn.{q,o}` / `mlp.{gate,up,down}` modules, scoped
to A-graph **capture** and restored in `finally` (`graph_pi05.py::ensure_captured`,
nested with `FUSED_A`). Env-gated `ANE_PI05_QUANT` (default **off**); quant-OFF is a
literal no-op (`nullcontext`) → tip byte-identical.

## §2 FAITHFULNESS + role selection (accept authority = e2e `gate_pi05`)

Same-session e2e candidate-vs-oracle relerr over role sets
(`scratch/ab_pi05_quant.py`, stock 8e-3 gate):

| quant roles | e2e relerr | gate | Δwall (rough, in-proc) |
|---|---|---|---|
| off (tip) | 3.906e-3 | PASS | — |
| q | 4.883e-3 | PASS | +1.5 |
| **gate,up,q** | **3.906e-3 (== tip)** | **PASS** | **+10.0** |
| gate,up,q,o | 5.859e-3 | PASS | +10.0 (o adds ~0 speed) |
| mlp (gate,up,down) | 4.883e-3 | PASS | +9.4 |
| gate,up,down,q,o | **1.953e-2** | **OVER** | +11.8 |
| all 7 | 2.734e-2 | OVER | +8.8 |

The quant razor is **non-monotonic**: `down` alone with gate/up is 4.9e-3, but
`down` **composed** with q,o blows the e2e to 1.95e-2 — so gate the exact composed
set. The default ships **`gate,up,q`**: maximal faithful speed at **relerr identical
to the tip (3.906e-3) — zero added e2e error**. (`o` adds error with ~0 e2e speed;
`down` breaks the composition; `k/v` are speed-negative — all excluded from the
default, still selectable.) The owner quant-ON bar is
`ANE_PI05_QUANT_RELERR_BAR=2e-2`, but the shipped path clears the **stock 8e-3** gate
outright, so no bar relaxation is needed.

**Official gates (fresh process):**
- quant OFF (default): `[1] 0.0 · [2] 3.906e-3 (bar 8e-3) · [3] shape/finite` → **GATE PASS**, byte-identical tip.
- quant ON `int8` (gate,up,q): `[1] 0.0 · [2] 3.906e-3 · [3] shape/finite` → **GATE PASS**.
- negative control (skip_L, quant ON): rel err 1.169 → **CONTROL PASS** (gate still convicts).

## §2b SAME-SESSION A/B (candidate `forward_candidate`, vs 313 tip)

Fresh-process paired bench (`scratch/bench_pi05_candidate.py`, one config/process,
warm 10 / timed 30 — avoids the Jetson in-process median caveat), doubled for noise:

| config | wall ms | gpu ms |
|---|---|---|
| quant OFF (tip) | 315.01 / 315.50 | 314.73 / 315.24 |
| quant ON int8 (gate,up,q) | 303.59 / 304.23 | 303.34 / 303.97 |

**HEADLINE: 315.30 → 303.91 ms wall (−11.39 ms / −3.6 %); 314.98 → 303.66 ms GPU
(−11.32 ms).** Both OFF runs exceed both ON runs by ~11 ms (mins 303.7/304.9 OFF vs
295.2/297.9 ON) — the delta is robust. The in-process role scan agreed (+10.0 ms).
**Byte-cut vs measured-speedup:** the faithful roles (gate,up,q ≈ 58 % of the 42.6 ms
A-GEMM reload) at the realised ~1.6× predict ~11–12 ms — matches the +11.4 ms e2e,
confirming the reload-bound thesis end-to-end.

## Why not WIN (roofline ceiling, not a tuning gap)

The whole A-GEMM reload is ~42.6 ms. The faithful subset (gate,up,q) at ~1.6×
saves ~11–12 ms; the excluded roles add ≤1.2 ms faithfully (down, via a finer
per-group quant) and k/v are speed-negative. So weight-only quant on this A-stage
caps ~13 ms < the 15.65 ms (5 %) WIN bar. Reaching WIN needs a different byte source
(the L-stage — but it is compute-bound at M=968: int8 W8A16 there is 1.01× **and**
unfaithful 2–4e-2, so L weight-quant is a STOP) or INT8-TC W8A8 with a razor-safe
activation quant.

## Recipe outcomes

- `decode-m1-gemv-vs-e2e-hbm` = **HELD** — its core warning ("isolated GEMV/backend
  speedup ≠ e2e; need bytes/token in the real HBM regime, not a bf16-backend
  microbench") held precisely: my isolated single-weight microbench showed 1.03×
  (L2-hot, misleading); only the distinct-weight **reload** sweep — bytes/pass in the
  real HBM regime — predicted the +11.4 ms e2e. I built the reload microbench
  specifically because this recipe says the isolated one lies.
- `selective-lm-head-fp8-decode` = **HELD** — its transferable methodology (quantise
  the byte-dominant projection **selectively by role**, and **price every role against
  the gate you already have** rather than reasoning about which "should" be sensitive)
  held: I role-selected gate/up/q against the e2e gate and dropped down/o/k/v on
  measured faithfulness/speed. (The recipe's fp8/lm-head/repair-dot *mechanics* are
  N/A here — no lm_head in the A-stage, and fp8 is dead on sm_87 — so int8 W8A16
  substituted; the selective-role principle is what transferred.)

## recommended_next

1. **Flip `ANE_PI05_QUANT=int8` into the tip env** — faithful (relerr == tip),
   net-positive (−11.4 ms / −3.6 %), gate-clean, stacks toward ~200.
2. **Per-group (block-K) weight quant to reopen `down`** — down is net-positive
   (1.14×) but per-channel int8 breaks the composed razor; a group-128 scale would cut
   its error, banking ~+1.2 ms more. Small, so lower priority.
3. **L-stage weight-quant is a STOP** — compute-bound at M=968 (int8 W8A16 1.01×) and
   unfaithful (2–4e-2). Reaching WIN needs INT8-TC W8A8 + a razor-safe activation
   quant on L, a distinct (larger) lever.

## Variants kept (with VERDICT docstrings, env-gated OFF)

- `omoe/backends/pi05_quant_a.py` — `_QuantLinear` + `w8a16_linear` + `install_quant_a`
  (ENABLE, default role set gate,up,q); fp8 mode kept for the microbench record
  (STOP on sm_87). `ANE_PI05_QUANT` default OFF.
- `omoe/graph_pi05.py` — `install_quant_a` nested in `ensure_captured` (no-op when off).
- `scratch/{microbench_pi05_quant_gemm,microbench_pi05_quant_reload,
  microbench_pi05_quant_cfgsweep,ab_pi05_quant}.py` — profiling / A-B tooling.

TASK-DONE pi05-omoe-orin-a-weight-quant

---
slug: pi05-omoe-orin-fused-a-expert-runner
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 347.55
metric_after: 316.00
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: residual-add-norm-fusion=HELD;gemm-swiglu-epilogue-fusion=DID_NOT_HOLD;iterative-denoise-graph-replay=HELD
summary: fused-A expert-runner glue (single-kernel AdaRMSNorm affine + RoPE, captured in the manual A-graph) reclaims -31.55 ms (347.55->316.00, -9.1%) vs the #3 stack; cumulative tip 316.00 < remeasured PhyAI fair 332.54 (BEAT PhyAI by 16.5 ms) at gate relerr 3.906e-3 (BELOW the 5.859e-3 tip); tip default-ON, kill switch ANE_PI05_FUSED_A=0
---

# RESULT — Pi05 omoe Orin: fused A-stage expert runner (beat-PhyAI #4, clean-room)

**Verdict: WIN (the beat-PhyAI win) — tip default-ON, kill switch `ANE_PI05_FUSED_A=0`.**
A faithful, self-implemented hand-fused expert-runner glue for the
A-stage denoise loop: two single-Triton-kernel fusions (AdaRMSNorm affine + RoPE)
collapse the per-kernel fixed cost the manual A-graph replays 180–370× per call.
Reclaims **−31.55 ms** on the #3 stack (347.55 → **316.00**, −9.1%); the cumulative
adarms+orch+fused-A tip **316.00 ms strictly beats the remeasured PhyAI fair anchor
332.54 ms** (by 16.5 ms median / 22.9 ms min). Gate `omoe.gate_pi05` **PASS @ 8e-3**,
relerr **3.906e-3** (the fused fp32-accum norm is *more* faithful than the eager
path — the tip was 5.859e-3). Tip default path carries `ANE_PI05_FUSED_A=1`
(mirroring `ANE_PI05_ADARMS_TABLE=1` / `ANE_PI05_ORCH_CACHE=1`); kill switch OFF
restores the pre-lever tip.

**Clean-room note:** the external Pi05 engine reclaims this same glue with a
hand-fused expert runner; only the *mechanism idea* (fuse the pointwise chain) was
extracted — every kernel here is self-implemented in omoe style. No external source
copied; no external paths in this report.

**Environment.** All omoe/gate/bench runs used `.venv-gr00t` (torch 2.11.0+cu130,
Orin sm_87, triton available); `python -m omoe.smoke` PASSes. The PhyAI reference
benchmark ran read-only under `phyai/.venv` (live anchor). GPU lease
`CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`) honored throughout. CUPTI is blocked on this
box (`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`), so all attribution is CUPTI-free
(in-graph replay microbench), consistent with the campaign memory.

---

## (1) MEMORY — recipes + experience consulted

- **`iterative-denoise-graph-replay` (WIN) — HELD.** The manual A CUDA-graph
  (`Pi05DenoiseGraph`) is the substrate the fused kernels are captured INTO; the
  precondition "the repeated fixed-shape denoise step is captured once, replayed N×"
  is exactly what makes launch overhead already-collapsed, so the remaining glue cost
  is EXEC (per-kernel fixed floor) — the target of this lever.
- **`residual-add-norm-fusion` (CONDITIONAL: "−launches but SUB-linear under a graph;
  check gap exposure first") — HELD.** I checked the exposure first (§0 microbench):
  under the graph the norm-affine chain is ~9 tiny kernels at a ~3.5 µs sm_87 in-graph
  floor each, so collapsing to ONE kernel reclaims real exec (net-positive, wired).
  The "sub-linear" caveat is why the win is measured (per-kernel floor), not a naive
  launch count.
- **`gemm-swiglu-epilogue-fusion` (WIN) — DID_NOT_HOLD (at this scale).** Its WIN is
  large-M prefill (fuse silu(gate)*up into the GEMM epilogue). At the A-stage M=50 the
  §0 microbench put `act(gate)*up` at only **2.0 ms** and QKV/gate_up merge at ~0 (the
  #1 attribution measured merge = +2.7 ms at the sm_87 bf16 GEMM floor) → NOT wired.
- **`adarms-modulation-table-precompute`** (the #2 stack this builds on): its
  candidate-only capture-scoped `.dense` swap is the exact seam pattern reused here;
  the fused norm reads the table gather (composes, adds no modulation change).
- Memory `pi05-omoe-orin-phyai-stage-gemm-attr` (#1) framed the ~50 ms diffuse glue as
  the remaining A-stage residual; `geglu-frontend-compute-floor` / `bf16-attn-v-floor`
  (ANTI, respected — GEMM & attn at the sm_87 floor, not attacked).

## (2) EVIDENCE — §0 profile of the ~50 ms A-glue into sub-buckets

CUPTI blocked → CUPTI-free in-graph microbench: capture each op ONCE in a tiny CUDA
graph, replay, CUDA-event median (launch-free per-invocation EXEC), × the count the
full 10-step A-stage issues it. (`scratch/microbench_pi05_astage_ops.py`,
`runs/.../microbench_astage_ops.log`.)

Real shape: W=1024, mlp=4096, 8 q-heads / 1 kv-head, hd=256, suffix M=50, prefix 968.

| glue sub-bucket | µs/inv | count | A-stage ms | verdict |
|---|---|---|---|---|
| **RMSNorm affine (post-table)** | 34.8 | 370 | **12.9** | fuse #1 |
| **RoPE apply q,k** | 44.3 | 180 | **8.0** | fuse #2 |
| gated_residual x+y·g | 9.9 | 360 | 3.6 | defer (in-layer, not swappable) |
| KV cat prefix+suffix | 9.6 | 360 | 3.5 | defer (in-attn) |
| act·mul gelu(gate)·up | 11.0 | 180 | 2.0 | skip (too small at M=50) |
| Euler x−v/N | 8.7 | 10 | 0.1 | skip |
| — GEMM total (qkv/o/gate_up/down) | — | — | 57.1 | skip (sm_87 bf16 floor; #1: merge +2.7) |
| — attention (sdpa, 50×1018, hd256) | 90.8 | 180 | 16.3 | skip (sm_87 hd256 floor) |

**Diagnosis:** each 50×1024 norm moves ~100 KB (~1 µs at HBM peak) yet costs ~35 µs →
it is **kernel-count-bound, not bandwidth-bound** (~9 eager kernels × ~3.5 µs sm_87
in-graph floor). The lever is collapsing each chain to ONE kernel. Fuse order:
norm (12.9) → rope (8.0).

## (3) HYPOTHESIS

Collapsing the AdaRMSNorm affine chain and the RoPE chain each to a single faithful
Triton kernel, captured in the manual A-graph, removes ~(9−1) and ~(12−2) per-kernel
fixed floors × their replay counts, reclaiming ≥15 ms e2e in bf16 while keeping the
gate ≤ 8e-3. Falsifiable: if the glue were bandwidth-bound (not count-bound), fusing
tiny 100 KB ops would reclaim ~0.

## (4) TRY — per-fusion microbench (fused vs eager, real shape, in-graph)

`scratch/microbench_pi05_fused_a.py` (`runs/.../microbench_fused_a.log`). Only
net-positive fusions wired:

| fusion | eager µs | fused µs | speedup | A-stage reclaim |
|---|---|---|---|---|
| AdaRMSNorm (fp32-accum) | 88.9 | 52.3 | 1.70× | +13.6 ms (×370) |
| RoPE (bf16-emulated) | 38.0 | 15.3 | 2.49× | +4.1 ms (×180) |
| **combined isolated** | | | | **+17.6 ms** |

Both net-positive → wired. `act·mul` / QKV-merge NOT wired (microbench ~0 at M=50).

### Faithfulness (unit + e2e), `scratch/relerr_pi05_fused_a.py`

Per-op max|Δ| on random inputs is 1-bf16-ULP at the element magnitude (norm 1.56e-2,
rope 6.25e-2) — an inflated upper bound; the accept authority is the e2e gate:

| FUSED_A mode | e2e candidate-vs-oracle relerr | note |
|---|---|---|
| off (tip #3) | 5.8594e-3 | down+sdpa class |
| **norm** | **3.9062e-3** | fused fp32-accum norm is MORE faithful than eager |
| rope | 9.7656e-3 | fp32 rope drifts vs the bf16 oracle (OVER *in isolation*) |
| **1 (norm+rope)** | **3.9062e-3** | shipped: norm's improvement dominates → below tip |

The shipped stack is always `norm+rope` (`FUSED_A=1`) → **3.906e-3**, well under the
8e-3 bar and *below* the 5.859e-3 tip. (rope alone breaches, but is never the shipped
path; documented honestly.)

## (5) Same-session A/B (one model load per config, clean separate processes)

`scratch/bench1_pi05_fused_a.py`, full #3 stack (COMPILE=1 STAGES=LA CUSTOM_OPS=down
GRAPH=1 ATTN_L=eager ATTN_A=sdpa ADARMS_TABLE=1 ORCH_CACHE=1). Wall = sync'd
perf_counter (the contract metric); GPU = CUDA-event. warmup 8, timed 25 median.
(In-process toggling corrupts medians via dynamo/graph state churn on Jetson →
measured each config in a fresh process.)

| config | wall median (ms) | wall min | GPU median | relerr |
|---|---|---|---|---|
| FUSED_A=off (#3 tip) | 347.55 | 324.77 | 347.03 | 5.859e-3 |
| FUSED_A=norm | 323.23 | 313.26 | 321.91 | 3.906e-3 |
| FUSED_A=1 (norm+rope) | **316.00** | 308.80 | 315.64 | 3.906e-3 |

**Incremental (fused-A `1` vs #3 stack):** **−31.55 ms wall (−9.1%)**, −31.39 ms GPU
(norm −24.32, +rope −7.23). Clears the WIN clause "e2e ≥ 20 ms vs the #3 stack".
**Cumulative (adarms + orch + fused-A vs everything-OFF):** everything-OFF (ADARMS=0
ORCH=0 FUSED_A=0) **365.95 ms** → FULL **316.00 ms** = **−49.95 ms (−13.7%)**
same-session (adarms+orch −18.40, fused-A −31.55).

### PhyAI live anchor (remeasured same-box, `phyai/.venv`, fair dense M=968)

`scratch/align_pi05_omoe_vs_phyai.py --side phyai --phyai-lang-lens 200` (read-only
anchor; `runs/.../phyai_anchor.log`). prefix M=968 (768 img + 200 lang), flow=10,
CUDA-Event warmup 3 / timed 5. **PhyAI e2e median = 332.54 ms** (mean 332.45,
std 0.46, min 331.69, max 332.94).

**omoe cumulative tip 316.00 ms < PhyAI 332.54 ms → omoe WINS by 16.5 ms (median),
22.9 ms (min 308.80 vs 331.69).** The beat-PhyAI chase (#1 attribution → #2 adarms →
#3 orch → #4 fused-A) closes: the +33.5 ms A-stage gap #1 isolated is now a −16.5 ms
omoe lead.

## (6) Gate + guard

`python -m omoe.gate_pi05`, full #3 stack + `FUSED_A=1`: **GATE PASS** — [1] oracle
self-consistency 0.0, [2] candidate-vs-oracle relerr **3.906e-3 @ 8e-3**, [3] actions
(1,50,32) finite. Default-path gate (`FUSED_A` off): unchanged (5.859e-3). Guard:
frozen oracle `Pi0Network.forward` untouched; only `graph_pi05.py` (candidate capture)
+ new `backends/pi05_fused_a.py`; default path (`FUSED_A` off → `nullcontext`)
byte-identical. `python -m omoe.smoke` PASS.

## (7) Verdict per §3

**WIN (the goal).** Both WIN clauses are met: (a) cumulative stack tip median
**316.00 ms strictly < remeasured PhyAI fair 332.54 ms**, AND (b) incremental
**−31.55 ms ≥ 20 ms vs the #3 stack**; gate PASS @ 8e-3 (relerr 3.906e-3). Faithful
bf16, fp32-accumulate where the oracle reduces in fp32 — the fused norm is *more*
faithful than the eager path. The A-glue was NOT a hard bf16 ceiling: ~29.9 ms of the
diffuse glue was kernel-count-bound and reclaimable (norm 12.9 + rope 8.0 dominated;
gated-residual/KV-cat/act-mul deferred as smaller/in-layer). Tip default-ON
(`ANE_PI05_FUSED_A` defaults to ``1``); kill switch ``ANE_PI05_FUSED_A=0`` restores
the pre-lever tip byte-identical.

## Files

- `omoe/backends/pi05_fused_a.py` — **NEW**, the fused-A glue (kernels + capture-scoped
  install), env-gated `ANE_PI05_FUSED_A` default OFF.
- `omoe/graph_pi05.py` — nest `install_fused_a` inside the A-graph capture (candidate).
- Harnesses (scratch/): `profile_pi05_astage_glue.py`, `microbench_pi05_astage_ops.py`,
  `microbench_pi05_fused_a.py`, `relerr_pi05_fused_a.py`, `ab_pi05_fused_a.py`,
  `bench1_pi05_fused_a.py`.
- `recipes/fused-expert-glue-kernel-count-floor-sm87.md` (+ INDEX entry).

recommended_next: (a) close cell 10 — beat-PhyAI achieved (omoe 316.0 < PhyAI 332.5);
tip carries FUSED_A default-ON. (b) Optional follow-on for more headroom: fuse the
remaining in-layer glue (gated-residual FMA 3.6 ms + KV-cat 3.5 ms) via a
whole-`GemmaDecoderLayer.forward` swap (bigger surface, ~7 ms ceiling); A-stage
quant / leaner L or V reuse paths for any <250 ms target (owner reopen).

TASK-DONE pi05-omoe-orin-fused-a-expert-runner

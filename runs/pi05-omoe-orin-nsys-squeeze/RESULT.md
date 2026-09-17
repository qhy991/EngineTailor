---
slug: pi05-omoe-orin-nsys-squeeze
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_candidate_ms
metric_before: 313.5
metric_after: 313.5
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fused-expert-glue-kernel-count-floor-sm87=HELD;iterative-denoise-graph-replay=HELD;attn-backend-gputime-under-graph=HELD
summary: first real nsys timeline proves the pi05 Orin tip (313.5 ms) is fully GPU-bound (host-gap 0.1%) with GPU-busy dominated by bf16 GEMM/attn at the sm_87 ceiling; no bf16/fp16 lever is net-positive — STOP, escalate the A-quant cell.
---

# RESULT — pi05-omoe-orin-nsys-squeeze (cold-200 #6, nsys-evidence, clean-room)

**Verdict: STOP** — the top net-positive bucket named by the timeline (the L-stage
bf16 GEMMs, 54% of GPU-busy) is an **irreducible bf16 arithmetic-intensity /
roofline wall**. A real nsys timeline + a single-call wall-vs-GPU-event + a
4-backend L-GEMM ceiling microbench all agree: the tip is fully GPU-bound and its
GEMM/attn kernels are at the sm_87 achievable bf16 ceiling. No self-implemented
bf16/fp16 lever (new GEMM, wider/whole-step graph, closed host-gap) is
net-positive. Per the TASK win_bar STOP clause → **escalate the A-quant cell**
(the only remaining ~200 ms lever). Tip unchanged; gate PASS.

## Environment / contract notes (ambiguities recorded, per directive)

- **Env resolved from TASK.md §5, not the generic dispatch line.** The dispatch
  directive named `conda activate sglang` + `$HOME/miniconda3`, which do **not
  exist on this box**. The pi05 runtime here is the profile-activated
  `.venv-gr00t` (torch 2.11+cu130, sm_87 JIT/fallback) that TASK.md §5 specifies;
  I used it. Recorded here as the resolved ambiguity. Model
  `ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base`,
  `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`), full default-ON tip stack per §5.
- **Legacy-contract metric mismatch (recorded).** `benchmark_command
  = python -m omoe.bench_pi05 10` times the **oracle** `forward` (906.5 ms), and
  `omoe.gate_pi05`'s printed timing is also the oracle (885.5 ms) — **neither
  reports `e2e_candidate_ms`** (the `forward_candidate` tip). The candidate metric
  is measured the way every prior EXPERIENCE entry and TASK §2 require: a
  same-session, one-model-load, CUDA-event paired measurement of
  `forward_candidate` (`scratch/bench_pi05_candidate.py`). Headline metric_before
  = metric_after = **313.5 ms** (tip, unchanged — this is a STOP).

## Verify triad (acceptance authority)

| check | result |
|---|---|
| `python -m omoe.smoke` | **PASS** (before + after edits) |
| `python -m omoe.gate_pi05 10` | **GATE PASS** — [1] self-consist 0.0, [2] candidate-vs-oracle relerr **3.906e-3** (bar 8e-3), [3] shape/finite OK |
| `python -m omoe.gate_pi05 10 --negative-control` | **CONTROL PASS** — gate convicts the broken skip_L path |
| default path | unchanged (only scratch tooling + a recipe added; no `omoe/` semantics touched) |

---

## §0 — nsys timeline (MANDATORY gate) → named bucket

**Capture:** `scratch/prof_pi05_nsys_squeeze.py` under
`nsys profile --capture-range=cudaProfilerApi --trace=cuda,nvtx
--cuda-graph-trace=node`, 20 steady `cand_step` windows on the FULL default-ON
tip (B=1, M=968, 10 steps). Per-stage NVTX (V/L/A) on the host call sites,
installed post-warm. Reports (raw): `runs/pi05-omoe-orin-nsys-squeeze/nsys-tip/`
(`rep.nsys-rep`, `nvtx_gpu_proj.txt`, `kern_sum.txt`, `nvtx_kern_sum.txt`).

### Wall vs GPU-busy → host-gap

- **Single synced call** (`scratch/bench_pi05_candidate.py`, warm 10, timed 30):
  **wall 313.5 ms ≈ GPU-event 313.2 ms → host-gap ≈ 0.3 ms (0.1%)**.
- nsys 20-window steady state: wall/step 306 ms, summed kernel GPU-busy ≈ 298 ms.

**The tip is fully GPU-bound.** There is no reducible host gap; a wider/whole-step
graph cannot pay (also independently: the whole-step-graph STOP measured +0.27 ms).

### Per-stage GPU-busy (`nvtx_gpu_proj_sum` Proj-Time / 20)

| stage | GPU-busy ms/step | share |
|---|---|---|
| **L** (Gemma-2B prefix, M=968, compiled + eager-attn + Triton down) | **163.8** | **54%** |
| **A** (Gemma-300M expert ×10 flow steps, manual A-graph) | 88.5 | 30% |
| **V** (SigLIP, 3 cameras, eager) | 45.8 | 16% |

> NVTX host "Range Time" is contaminated by cross-iteration queueing (steps not
> synced) — e.g. V showed 120 ms host vs 48 ms GPU. The **Proj-Time is the real
> GPU-busy**; the projection cleanly attributes async-issued kernels to the stage
> that launched them.

### Top kernels (ms/step = total/20), attributed to stage

| ms/step | count/step | kernel | stage |
|---|---|---|---|
| **88.0** | 72 | `ampere_bf16_s16816gemm_128x128_..._tn` (gate/up/q/o proj) | L |
| **45.4** | 18 | `_linear_nt_kernel` (custom Triton down_proj) | L |
| 27.3 | 163 | `ampere_bf16_..._128x128_relu_tn` (SigLIP proj) | V |
| 20.1 | 360 | `ampere_bf16_..._128x64_tn` (expert proj, M=50) | A |
| 18.5 | 180 | `fmha_cutlassF_bf16_..._sm80` (sdpa, hd256) | A |
| 18.1 | 720 | `elementwise_kernel<128,4,...nocast>` (expert glue tail) | A |
| 16.1 | 360 | `ampere_bf16_..._64x64_sliced1x2_..._64x5_tn` | A |
| 9.0 | 18 | `triton_poi_fused_down_linear_gelu_mul` (SwiGLU) | L |
| 8.4/3.7 | 163/56 | `elementwise_kernel` | V |
| 3.7 | 18 | `triton_per_fused_softmax_...` (eager L attn) | L |
| ~4.3 | — | `_fma`/`_rope`/`_adarms`/`indexSelect` (fused-a glue) | A |

### NAMED top net-positive bucket

**The L-stage bf16 projection GEMMs (163.8 ms/step, 54% of GPU-busy)** — the
128×128 gate/up/q/o GEMM (88 ms) + the custom down_proj (45 ms). This is the
single largest, most concentrated bf16 target. The §1 decision below tests
whether it is reducible in bf16 or a roofline wall.

---

## §1 — attack the named bucket → microbench falsifies the lever

**Hypothesis (falsifiable):** the L GEMMs (esp. the 45 ms custom down and the
88 ms gate/up) have bf16 headroom; a better-tiled / split-K Triton or a
pre-transposed-weight cuBLAS NN GEMM beats the tip net-positive (≥20 ms / ≥5 %),
closing toward the ~200 ms goal.

**Microbench** (`scratch/microbench_pi05_lgemm_ceiling.py`, CUDA-event median-60,
warm-30, real shapes; F.linear semantics `y = x @ W.T`, W = (N,K)):

| shape (M,K,N) | cublas_nt | cublas_nn | triton_nt (tip) | split-K | ceiling |
|---|---|---|---|---|---|
| **L down** 968,16384,2048 | 6.55 ms (9.9 T) | 3.44 ms (18.9 T) | **2.74 ms (23.7 T)** | 252 ms ✗ | tip custom **already best** |
| **L gate/up** 968,2048,16384 | 2.47 ms (26.3 T) | 2.39 ms (27.1 T) | 2.52 ms (25.8 T) | 265 ms ✗ | cuBLAS at ceiling |
| **L q/o** 968,2048,2048 | 0.41 ms (19.8 T) | 0.375 ms (21.7 T) | 0.53 ms (15.2 T) | 33 ms ✗ | cuBLAS best |

**Result: HYPOTHESIS FALSIFIED.** No backend is net-positive on the dominant
shapes:
- **down** — the existing Triton `_linear_nt_kernel` (2.74 ms) is the fastest;
  the recipe-untested cuBLAS-NN (pre-transpose weight to (K,N)) is *slower*
  (3.44 ms). Already at the ceiling (23.7 TFLOP/s ≈ the peer gate/up rate).
- **gate/up** — cuBLAS (tip) 2.47 ms; cuBLAS-NN 2.39 ms is a **0.08 ms (3%)**
  difference within noise, and would cost a full duplicate weight copy in VRAM.
- **q/o** — cuBLAS already best; the custom NT loses on small K (known).
- **split-K** — Orin `tl.atomic_add` on the fp32 accumulator is ~100× slower
  (250 ms); global atomics are not a large-K parallelism tool on sm_87.

The big L GEMMs sit at **~24–27 TFLOP/s = the sm_87 achievable bf16 ceiling**
(≈40% of the ~42 TFLOP/s theoretical; Ampere embedded tensor cores do not reach
it — corroborated by the geglu-frontend STOP's independent "~95% peak" reading).
**No new bf16/fp16 kernel is worth wiring** — nothing was wired (correct per the
"microbench net-positive before wiring" non-negotiable).

### Why the other buckets are also walls (bf16, no quant)

- **A GEMMs (45 ms/step).** M=50 → arithmetic intensity ≈ 50 FLOP/byte, below the
  roofline ridge (27 TFLOP/s ÷ 204 GB/s = **132 FLOP/byte**) → **HBM-bandwidth-
  bound weight reload**: the 623 MB Gemma-300M expert is re-read every flow step
  = 6.2 GB / 204 GB/s ≈ 30 ms of the 45 ms. bf16 cannot cut the bytes.
- **A attention (18.5 ms).** hd256 mem-eff fmha at the shared-mem floor
  (triton-flash-headdim256 STOP; FI single-kernel swap already dead).
- **A elementwise glue (18 ms) + fused-a tail (4.3 ms).** Already collapsed to the
  in-graph kernel-count floor by fused-expert-glue #4/#5; further fusion is
  sub-linear under the graph (measured).
- **V GEMMs (27 ms).** SigLIP 128×128 relu GEMM near peak; V-compile is a known
  sub-bar ENABLE (+8.5 ms/2.2%), residual SigLIP GEMM compute-bound.

---

## §2 — measurement (paired, same-session; GPU-time; re-nsys)

Because the verdict is STOP (no winning arm), the decisive A/B is
**tip-candidate wall vs GPU-event** (proves the bound class) and the **GEMM
ceiling microbench** (proves the wall), both above:

- tip `forward_candidate`: **wall 313.5 ms = GPU-event 313.2 ms** (host-gap 0.1%)
  — one model load, CUDA-event, warm 10 / timed 30, fair M=968.
- **launch counts** (from nsys, /step): L ≈ 310 GPU ops; A ≈ 86 ops (10 graph
  replays × the captured step + host glue); V ≈ 531 ops. Whole step ≈ 940 GPU
  ops issued in ≈172 ms of host time that fully overlaps the 306 ms GPU work →
  GPU-bound.
- **re-nsys on the winning arm:** N/A — no net-positive arm exists to re-capture;
  the tip timeline above IS the evidence, and the microbench confirms no arm
  would shrink the named bucket.

Gate on the (unchanged) default path: **relerr 3.906e-3 @ 8e-3 → PASS**.

---

## §3 — verdict + recipe outcomes

**STOP.** The named top bucket (L bf16 GEMMs) is an irreducible bf16
arithmetic-intensity wall (GPU-busy ≈ wall; the dominant GEMMs at the sm_87
achievable ceiling; no backend net-positive). This is the **first real nsys
confirmation** of the wall the owner's headroom note anticipated — replacing all
prior CUPTI-free "build-the-variant" attribution with a direct timeline. No
default-path change; no new kernel wired (none was net-positive). Variants kept
env-independent as scratch tooling with VERDICT docstrings; the transferable
lesson is recorded as recipe
`nsys-timeline-confirms-bf16-roofline-wall-pi05-orin-sm87` (ANTI).

**recipe_outcomes** (every TASK `recipe_ids` classified once):
- `fused-expert-glue-kernel-count-floor-sm87` = **HELD** — nsys confirms the
  A-glue (norm/rope/resid/kvcat) is collapsed to the in-graph kernel-count floor
  (fused-a tail now ≈4.3 ms); the remaining A cost is GEMM/attn, not glue. The
  recipe's floor is reached.
- `iterative-denoise-graph-replay` = **HELD** — the A-stage is 10 graph replays
  with host-gap 0.1% (wall = GPU-event); the launch-bound→graph mechanism is in
  place and saturated (no launch time left to recover).
- `attn-backend-gputime-under-graph` = **HELD** — measuring GPU-time (not eager
  wall) under the graph shows the A-attn (sdpa hd256, 18.5 ms) at the floor; no
  attn-backend swap is net-positive (FI dead, hd256 hand-flash dead).

### What reopens this / recommended_next

The ~200 ms goal requires **quant** (out of this bf16 task's scope). Ranked:

1. **A-quant cell (open first).** The A-stage GEMMs (45 ms) are **HBM-bandwidth-
   bound weight reload** (623 MB expert re-read ×10 steps). int8/fp8 weights cut
   the reload bytes *directly* → the highest-ROI quant target on the whole step,
   and BW-bound means the speedup tracks the byte reduction (≈2× for int8). This
   is bf16-fusible? **No — quant-only.**
2. **L-GEMM quant.** The 54% L bucket is compute-bound at the bf16 ceiling
   (~27 TFLOP/s); the lever is a faster low-precision (int8/fp8) sm_87 tensor-core
   GEMM for the Gemma-2B gate/up/down. **Quant-only** (the geglu + this task both
   confirm no bf16 headroom). Gate the razor: prior fp8 stage-1 razor caveats
   apply (fp8-b1-stage1-razor recipe) — this VLA gate is e2e action relerr @8e-3,
   not top-k, so re-verify with `gate_pi05`.
3. Floor buckets (A attn hd256, A elementwise, V SigLIP GEMM) — **not levers**,
   do not re-dispatch in bf16.

**Do NOT re-run** the settled-dead bf16 levers this timeline re-confirms: FI
single-kernel swap, whole-step/LA graph, GeGLU front-half, hd256 hand-flash,
prefix-reuse/fewer-steps/unpad-M, vision-static-graph, lean-lprefix-runner,
split-K down (Orin atomics), cuBLAS-NN weight pre-transpose (loses to Triton NT).

TASK-DONE pi05-omoe-orin-nsys-squeeze

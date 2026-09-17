---
slug: pi05-omoe-orin-bf16-swiglu
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pi05_e2e_ms
metric_before: 342.7
metric_after: 342.7
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: fused gate+up GeGLU epilogue tops out at 1.02x inductor (ceiling 1.111x < the 1.2x fuse filter) — the L-prefix front-half is at the sm_87 bf16 compute floor; tip unchanged at 342.7 ms.
---

# RESULT — pi05-omoe-orin-bf16-swiglu (custom bf16 SwiGLU/GeGLU front-half)

**VERDICT: STOP.** The Gemma-2B L-stage MLP front-half (`gate_proj`+`up_proj`+
gated activation) is at the **sm_87 bf16 compute floor**: the two projection
GEMMs already run at ~95% of the achievable bf16 peak, and the only work a fused
epilogue can remove (the pointwise round-trip) is 11.6% of the front-half — an
epilogue-fusion **ceiling of 1.111×**, below the ≥1.2× microbench filter the
`down_proj` WIN demanded before wiring. Two serious fused-kernel designs
measured ≤1.02×; wired under the STAGES=LA compile the path regresses e2e to
0.264×. **Tip unchanged at 342.7 ms** (`ANE_PI05_CUSTOM_OPS=down`, gate PASS
5.859e-3). The kernel is kept, correct (gate PASS 7.812e-3), and env-gated OFF.

Contract note: `.task-contract.json` is a legacy prose contract
(`task_contract_version: 0`) with `benchmark.argv/repeats/primary_metric` unknown
and warnings that the benchmark command could not be inferred. Resolved from
TASK.md as instructed: acceptance = `python -m omoe.gate_pi05` (bar 8e-3),
metric = B=1 e2e latency (lower better), anchor = omoe tip 340.9 ms, win bar =
≥5% (~17 ms) or ≥20 ms. Env resolved from TASK.md §2 non-negotiables
(`.venv-gr00t`, `ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base`),
which is the source of truth over the generic `/goal` "conda env sglang" string.
Box: Jetson Orin sm_87, torch 2.11.0+cu130, Triton 3.6.0, CUDA_VISIBLE_DEVICES=0
(the leased GPU from `.gpu-lease`).

## 1. MEMORY (recipes/INDEX.md + EXPERIENCE.md, bf16 GEMM / gated-MLP op-class)

- **[bf16-gemm-nt-largek-sm87-cublas-fallback]** (the `down_proj` WIN this task
  consumes): its `preconditions` block already states **gate/up are ~95% peak
  (K=2048) and LOSE to cuBLAS** — Triton gate=1.00×, up=0.99× in that WIN's own
  microbench. This is the default-skip signal for a *plain* custom GEMM on
  gate/up; the only remaining lever is fusion (concat + epilogue).
- **[gemm-swiglu-epilogue-fusion]** (B200, WIN −9.6%): fuse `act(gate)*up` into
  the GEMM epilogue, store only `[M, I]`. Its `preconditions`: "GEMM shape large
  enough" AND "the GEMM library must be competitive with vendor BLAS"; the win =
  `silu_removed − GEMM_deficit`. The payoff scales with the GEMM-to-pointwise
  time ratio.
- **[epilogue-transcendental-lowering]** (B200, WIN): a fused value-epilogue is
  instruction-bound; `tanh.approx` lowers silu/gelu to ~3 SASS. Only matters when
  the epilogue is on the GEMM's critical path.
- EXPERIENCE 2026-07-11 (qwen3/b200): "torch.compile keeps fp32 intermediates so
  even pointwise rope/swiglu lose the reference's per-op bf16 rounding" → a fused
  epilogue must round gate/up to bf16 before the activation to stay gate-faithful.

## 2. EVIDENCE (measured on the leased sm_87 box, median-25 warm, CUDA events)

Re-profile of the 342.7 ms tip (`CUSTOM_OPS=down` ON). CUPTI is blocked on this
box (`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`), so per-role wall is built from
direct CUDA-event microbenches × invocation counts (the accepted method here;
the L-prefix runs once, ×18 layers). Per-layer L-stage GEMM roles:

| role | ms/layer | ×18 | share of 342.7 | note |
|---|---|---|---|---|
| **gate+up + gelu\*mul (GeGLU front-half)** | **5.30** | **95.4 ms** | **27.8%** | **top remaining bucket** |
| down_proj (Triton WIN, fused) | 2.57 | 46.3 ms | 13.5% | already optimized |
| attn q+k+v+o proj | 0.84 | 15.2 ms | 4.4% | small-K, cuBLAS wins |
| L SDPA (mem-efficient) | 0.58 | 10.4 ms | 3.0% | already good |

**Confirmed: the SwiGLU/GeGLU front-half is the #1 remaining GEMM bucket**
(~95 ms) after the `down_proj` WIN — matches the headroom citation.

Front-half decomposition (real shape M=968, K=2048, N=16384, gelu_tanh — this is
Gemma-2B, so the activation is **GELU-tanh gated (GeGLU)**, not SiLU):

```
cuBLAS gate GEMM   2.34 ms   27.8 TFLOP/s  (~95% sm_87 bf16 peak)
cuBLAS up   GEMM   2.38 ms   27.3 TFLOP/s
pointwise gelu*mul 0.90 ms eager | 0.62 ms inductor-fused
inductor full expr 5.22 ms   <-- REAL TIP BASELINE (two aten.mm + fused pointwise)
```

Epilogue-fusion **ceiling = (t_gemm + t_pointwise)/t_gemm = 5.30/4.70 = 1.111×**
vs inductor. The GEMMs are at the compute peak (unbeatable in bf16); the only
removable work is the 0.62 ms pointwise = 11.6% of the front-half. **A *free*
epilogue cannot clear the 1.2× fuse filter.**

## 3. HYPOTHESIS

*Fusing gate+up into one concat-N GEMM with a `gelu_tanh(gate)*up` value-epilogue
(writing only I, never materialising the two halves) beats the inductor
two-GEMM+fused-pointwise path by ≥1.2× on the real shape.* Falsifiable by the
microbench filter. **Falsified** — see §2 ceiling (1.111×) and §4 kernels (≤1.02×).

## 4. TRY (3 serious attempts, kept with VERDICT docstrings, env-gated OFF)

All kernels use fp32 accumulation and round gate/up to bf16 before the fp32
`gelu_tanh*mul` epilogue (matches the oracle's per-op bf16 rounding). Isolated
relerr vs eager cuBLAS = **5.21e-3 < 8e-3**.

| attempt | design | ms | vs inductor (5.26 ms) | relerr |
|---|---|---|---|---|
| 1 | two-accumulator fused (gate & up separate accums) | 5.36 | **0.980×** | 5.21e-3 |
| 2 | interleaved single-accumulator (`[gate|up]` pairs, `tl.split`) | 5.20 | **1.018×** | 5.21e-3 |
| 3 | tanh.approx epilogue lowering | — | N/A (see below) | — |

- Attempt 1: two `BM×BN` fp32 accumulators double register pressure → the GEMM
  drops below cuBLAS. Best config across a 6-point tile sweep = 0.980×.
- Attempt 2: interleaving `[gate|up]` weights at pair granularity keeps ONE
  accumulator (register pressure = a plain GEMM, so the GEMM ~matches cuBLAS),
  but the strided split-store eats the epilogue saving → 1.018× (parity). Best of
  an 8-point sweep; this is the kernel kept in-tree (`fused_geglu`).
- Attempt 3 (transcendental lowering) is **futile here**: the limiter is the
  GEMM/store, not the epilogue instruction count. The ceiling (1.111×) already
  assumes a *free* epilogue; making gelu cheaper cannot cross it. (On B200 it
  mattered only because the GEMM was far faster, putting the epilogue on the
  critical path.)

**Ranked fallbacks (TASK §1.2) — also dead:**
- `q/o_proj` custom GEMM: Triton **0.830×** cuBLAS; `k/v_proj`: **0.636×**
  (small-K/N; cuBLAS wins — reconfirmed on-box). `down` reconfirmed **2.498×**
  (the existing WIN reproduces).
- Triton block-mask flash attention (head_dim 256): L SDPA mem-efficient is only
  **10.4 ms total (3.0%)**; a hand-written kernel beating an already-good mem-eff
  SDPA by even 30% yields <1% e2e — far below the 17 ms win bar. Not viable.

**Wired e2e A/B (same session, interleaved, `forward_candidate`, median-of-7):**

| `ANE_PI05_CUSTOM_OPS` | e2e ms | vs tip | gate relerr | gate |
|---|---|---|---|---|
| `down` (tip) | **342.7** | 1.000× | 5.859e-3 | PASS |
| `down,swiglu` (new) | **1300.5** | **0.264×** | 7.812e-3 | PASS |
| `off` (kill-switch) | 385.6 | 0.888× | 7.812e-3 | PASS |

`down,swiglu` PASSES the gate (numerically faithful, 7.812e-3 < 8e-3) but is a
**catastrophic latency regression** wired: swapping the whole `nn.mlp` module
(vs `down`'s leaf-`down_proj` swap) breaks the STAGES=LA inductor L-prefix
compile (graph-break/recompile pathology), and the microbench ceiling was already
below the fuse filter — so this is not chased further (STOP the shape; tip
unchanged, per budget).

## 5. Gate runs (`python -m omoe.gate_pi05`, bar 8e-3)

```
DEFAULT (down):          [1] PASS 0.000e+00  [2] PASS 5.859e-3  [3] PASS (1,50,32)  -> GATE PASS
swiglu-ON (down,swiglu): [1] PASS 0.000e+00  [2] PASS 7.812e-3  [3] PASS (1,50,32)  -> GATE PASS
kill-switch (off):       [1] PASS 0.000e+00  [2] PASS 7.812e-3  [3] PASS (1,50,32)  -> GATE PASS
negative-control:        [2] broken(skip_L) rel err 1.169e0 > 8e-3 -> REJECTED     -> CONTROL PASS
```

## 6. JUDGE

**STOP.** The fused GeGLU front-half cannot beat inductor on sm_87 bf16:
- The two projection GEMMs are at ~95% of the achievable bf16 peak (no GEMM
  headroom — reconfirms the `down_proj` recipe precondition).
- The epilogue-fusion ceiling is 1.111× (pointwise = 11.6% of the front-half),
  below the 1.2× fuse filter; measured kernels reach ≤1.02×.
- Both ranked fallbacks (qkv/o GEMM, flash attention) are dead by direct
  measurement.

This is the compute:bandwidth-ratio *inverse* of the B200 SwiGLU-epilogue WIN
(recipe `geglu-frontend-fusion-sm87-compute-floor`, added). It does **not**
contradict the ~200 ms mizar partner: that gap is not closable by faster bf16
GEMMs (they are at peak) and must come from out-of-scope levers (quant / a
different attention / fewer flow steps). **Within the bf16-custom-op lever this
task owns, the biggest remaining GEMM bucket is at the sm_87 compute floor.**

**Reopens if:** a bf16 GEMM beats cuBLAS on the `(968,2048,16384)` shape (this
small-K shape, unlike the large-K `down_proj`, has no cuBLAS NT deficit to
exploit), or the accept precision moves to fp8/int8 (both out of scope here). A
compile-safe leaf-level wiring (swap `gate_proj`/`up_proj` rather than the whole
`mlp`) would be needed before the kernel could even be re-evaluated, but the
1.111× ceiling caps any payoff below the win bar regardless.

Kept artifacts (worker-owned, committed): `omoe/backends/pi05_bf16_ops.py`
(`fused_geglu` op + `_SwiGLUMLP` + `swap_l_swiglu`, env-gated OFF, VERDICT
docstrings, kill switch retained), `scripts/mb_pi05_geglu.py` (reproducible
microbench + ceiling), `recipes/geglu-frontend-fusion-sm87-compute-floor.md`
(+ INDEX). Tip default path (`down`) is bit-for-bit unchanged.

TASK-DONE pi05-omoe-orin-bf16-swiglu

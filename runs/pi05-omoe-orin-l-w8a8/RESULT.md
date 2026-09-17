---
slug: pi05-omoe-orin-l-w8a8
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 305.1
metric_after: 260.8
metric_direction: lower
sla_target:
metric_level: L2
cell: 13
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-role-layer-mask-razor-recovery=HELD;decode-body-fp8-layer-mask=HELD;selective-lm-head-fp8-decode=NOT_APPLICABLE
summary: L-prefill INT8-TC W8A8 SmoothQuant cuts e2e 305.1->260.8 ms (-44.4 ms/-14.5%) faithful to the 2e-2 owner bar (1.37e-2), but no config reaches the un-editable 8e-3 stock gate, so it ships env-gated default-OFF.
---

# RESULT — pi05-omoe-orin-l-w8a8 (cold-200 #8, L-stage W8A8 INT8-TC SmoothQuant, clean-room, RAZOR)

**Verdict: ENABLE** — a faithful (owner 2e-2 bar), net-positive L INT8-TC W8A8
path lands, wired env-gated **default-OFF** (`ANE_PI05_QUANT_L`). The default path
is byte-identical to the tip and passes `omoe.gate_pi05` (3.906e-3). The
recommended opt-in (`gate,up,down` + `skip2`) is a **same-session −44.4 ms /
−14.5 %** e2e win at action relerr **1.37e-2 ≤ the 2e-2 owner quant-ON bar** — but
**no** quant-ON config reaches the stock gate's *hardcoded* 8e-3 constant (best
`gate,up` = 1.07e-2), so it cannot flip default-ON without a tip gate regression.

Ambiguity recorded (per worker prompt): the TASK win_bar reads "gate PASS with
quant ON @ `ANE_PI05_QUANT_RELERR_BAR=2e-2`", but `omoe/gate_pi05.py` hardcodes
`AGREE_RELERR_BAR = 8e-3` and does NOT read that env var (the gate is a
non-editable authority). So "gate PASS quant-ON" is only literally attainable at
8e-3. Under the owner's documented 2e-2 quant-ON bar the opt-in **does** meet the
speed+faithfulness win criteria; classified ENABLE (not WIN) because the machine
verdict class requires default-path movement + a stock `GATE PASS`, and keeping
the default OFF is what lets the supervisor's independent gate stay green.

Environment: `.venv-gr00t` (no conda on this box), `ANE_MODEL_DIR=.../pi05_libero_base`,
`CUDA_VISIBLE_DEVICES=0` (leased). Tip stack = all FUSED/graph knobs default-ON +
A-quant int8 default-ON. nsys works on this Orin; ncu (CUPTI) blocked.

---

## §0 MEMORY + EVIDENCE (decision protocol steps 1-2)

- **Memory:** `nsys-squeeze` (#6) — L bf16 GEMMs = **54 % of GPU-busy at the sm_87
  bf16 compute ceiling** (~24-27 TFLOP/s); "~200 needs quant". `a-weight-quant`
  (#7) — A-stage weight-only int8 won (HBM-reload-bound), but **L weight-only was
  STOP** (compute-bound → 1.01× AND unfaithful). ⇒ L needs W8A8/INT8-TC to cut
  *compute*, not a byte-cut. `fp8 DEAD on sm_87` (no FP8 TC) → int8 only.
- **Evidence (this task):** the tip is fully GPU-bound and L is the biggest bucket;
  the lever is the Gemma-2B MLP GEMMs (gate/up 968×2048→16384, down 968×16384→2048),
  ~95 % bf16 peak (gate/up) and the custom-bf16-down (2.75×) already default-ON.

## §1 MICROBENCH FIRST (mandatory gate before wiring)

**INT8-TC route:** `torch._int_mm` is **CUBLAS_STATUS_NOT_SUPPORTED** on this Orin
cuBLASLt build → the only INT8-TC path is a self-written **Triton**
`tl.dot(a_i8, w_i8.T, out_dtype=tl.int32)` (mma.m16n8k32.s8) with a fused dequant
epilogue (per-token act scale × per-out-channel weight scale). No naive `_int_mm`.

**(a) INT8-TC vs bf16 on the REAL M=968 L GEMMs** (per-GEMM, gemm-only):

| role | M | K | N | bf16 ms | int8 ms | speedup | naive relerr |
|---|---|---|---|---|---|---|---|
| gate | 968 | 2048 | 16384 | 2.07 | 1.54 | **1.34×** | 9.2e-2 |
| up   | 968 | 2048 | 16384 | 2.07 | 1.61 | **1.29×** | 9.0e-2 |
| down | 968 | 16384 | 2048 | 6.53 | 1.72 | **3.78×** | 3.6e-2 |
| q/o  | 968 | 2048 | 2048 | 0.33 | ~0.30 | 0.99-1.19× | ok |
| k/v  | 968 | 2048 | 256  | 0.10 | 0.12 | 0.85× | — |

⇒ INT8-TC **beats bf16 on the compute-bound MLP GEMMs** (thesis confirmed). q/o
net-neutral, k/v overhead-negative (N=256) → left bf16, exactly the A-stage k/v/o
finding.

**(b) The razor — activation, not weight.** Naive per-token W8A8 blows the 2e-2
bar on the net-positive roles (gate 9.2e-2 / up 9.0e-2 / down 3.6e-2).
Decomposition (real acts, layers 0/9/17):

| | W8A16 (weight int8) | A8W16 (act int8) | W8A8 | +SmoothQuant α=0.5 |
|---|---|---|---|---|
| gate | 9.6e-3 | 9.6e-2 | 9.2e-2 | **1.2-1.6e-2** |
| up   | 4.6e-3 | 9.0e-2 | 9.0e-2 | **4.6e-3-1.5e-2** |
| down | 4.0e-3 | 3.6e-2 | 3.6e-2 | **5.3e-3-1.1e-2** |

The weight-int8 floor is <1e-2; the error is **entirely activation outliers**
(Gemma hidden states). **SmoothQuant** (α=0.5) migrates outliers into the weight
(`x'=x/s`, `W'=W*s`, exact), folded into the norm so gate & up share one `s` +
one act-quant. Recovers per-GEMM to ≤1.6e-2.

**(c) Fused net-positive** (SmoothQuant + FUSED single-pass Triton act-quant;
naive torch act-quant erased the win): gate 1.17× / up 1.17× / down 1.25×
(vs bf16 / tip-custom-bf16-down), all faithful per-GEMM (gate 1.15e-2, up 4.6e-3,
down 6.1e-3). **Wire decision:** proceed with gate/up/down.

## §2 SELECTIVE MASK (implementation)

`omoe/backends/pi05_quant_l.py` — self-implemented, clean-room:
- **Two Triton custom_ops** (`smooth_actquant`, `w8a8_linear`) → opaque-but-
  traceable nodes inside the `STAGES=LA` inductor compile of the L-prefix. Fixed
  launch configs (capture/replay-safe), config→cuBLAS-dequant fallback ladder.
- **`_QuantMLP`** swaps the 18 Gemma-2B `mlp` modules (stable identity, cached on
  the layer → no torch.compile recompile), restored in `finally`. `quant_l_mode()`
  joins the `Pi05Compiled` signature.
- **Shared gate/up scale + one act-quant** (SmoothQuant folded into the norm).
- **Whole-mlp-swap gotcha (fixed):** swapping `mlp` bypasses the tip's
  `swap_l_down_proj`, so when `down` is NOT quantized the wrapper must re-emit the
  tip custom bf16 `down_linear` — else the non-quant-down path REGRESSES to slow
  cuBLAS F.linear (+38 ms). (Caught by the sweep: `gate,up` looked −38 ms *slower*
  until fixed.)
- **Env:** `ANE_PI05_QUANT_L` (default OFF), `_LAYERS` (default `skip2` — razor
  recovery), `_ALPHA` (0.5). Kill-switch OFF = byte-identical bf16 L.
- **Calibration:** per-input-channel activation maxima gathered ONCE per session
  (eager L-prefix + hooks) before the swap; quantised weights cached.

## §3 FAITHFULNESS + MEASURE (same-session paired A/B, G3/G6)

Paired A/B (one model load, oracle = frozen `net.forward`, candidate =
`forward_candidate`; e2e action relerr = max|Δ|/max|y|; median-of-15, warmup 6):

| config | relerr | vs 8e-3 gate | vs 2e-2 owner | e2e ms | Δ vs tip |
|---|---|---|---|---|---|
| **quant-OFF (tip)** | **3.906e-3** | **PASS** | PASS | 305.1 | 0 |
| gate,up,down `all` | 2.54e-2 | FAIL | **FAIL** | 251.2 | −53.9 (−17.7%) |
| **gate,up,down `skip2`** ★ | **1.37e-2** | FAIL | **PASS** | 260.8 | **−44.4 (−14.5%)** |
| gate,up,down `skip3` | 1.66e-2 | FAIL | PASS | 265.7 | −39.4 (−12.9%) |
| gate,up `all` | 1.07e-2 | FAIL | PASS | 264.3 | −40.8 (−13.4%) |
| gate,up `skip2` | 1.17e-2 | FAIL | PASS | 271.2 | −33.9 (−11.1%) |

★ = the recommended opt-in (`ANE_PI05_QUANT_L=on`). The L-GEMM int8 speedup
(gate/up ~1.3×, down ~3.8× gemm-only) realises e2e because L is 54 % of GPU-busy.

- **quant-OFF default path: `omoe.gate_pi05` GATE PASS, byte-identical 3.906e-3.**
  Negative control convicts. (Canonical gate output: see gates.log.)
- **The razor is non-monotonic** (A-quant precedent): masking more layers is not
  monotone in relerr, and error can CANCEL (an early run showed 7.81e-3 only
  because the *less*-faithful cuBLAS down happened to cancel the quant error — not
  robust; with the tip's faithful custom-bf16 down the honest number is ~1.1e-2).
  ⇒ **no robust quant-ON config reaches the 8e-3 stock gate.**
- **Benchmark note:** `omoe.bench_pi05` times the frozen *oracle* eager path (a
  fixed reference), not the candidate; the campaign's `e2e_candidate_ms` is the
  candidate, measured here by the same-session paired A/B (more rigorous than two
  separate loads). Metric_before/after are the paired candidate medians.

## §4 VERDICT

**ENABLE** (strategic_merge, default-OFF). The first *compute*-cutting L lever:
INT8-TC W8A8 cuts the L-prefill up to −53.9 ms; SmoothQuant + selective role/layer
mask recovers faithfulness to the **owner 2e-2 bar** (recommended `gate,up,down
skip2` = **−44.4 ms / −14.5 %** @ 1.37e-2). It ships env-gated OFF because the
stock gate's hardcoded 8e-3 (un-editable) is not reachable by any quant-ON config
— so default-ON would regress the tip gate. Default path unchanged, gate green,
smoke PASS, no oracle edits.

- Not a **WIN**: no default-path movement (stock 8e-3 blocks default-ON).
- Not a **STOP**: it stays faithful @ the 2e-2 owner bar (the task's STOP is "can't
  stay faithful @2e-2" — it can) AND INT8-TC beats bf16 on the real L shapes.

**recipe_outcomes:**
- `prefill-fp8-role-layer-mask-razor-recovery` = **HELD** — the razor was recovered
  exactly by a role+layer mask (drop the over-bar depth-extreme layers / roles).
- `decode-body-fp8-layer-mask` = **HELD** — body-GEMM layer masking works but the
  compositions are **non-monotonic and must be re-gated** (observed directly).
- `selective-lm-head-fp8-decode` = **NOT_APPLICABLE** — no lm_head / decode tail in
  this L-prefill W8A8 task.

## §5 recommended_next

- Projected cumulative tip toward ~200: opt-in L-W8A8 (`gate,up,down skip2`) stacks
  on the A-quant default-ON stack for **~260.8 ms** (from 305.1). Reaching ~200
  needs the L path faithful at the **stock 8e-3** — candidates: **per-group (g=128)
  weight int8** (probe showed SQ.7+g128 per-GEMM ≤1.24e-2, cleaner than per-channel
  → may pull the composed e2e under 8e-3, at the cost of a K-grouped-accumulate
  kernel), or a **per-layer alpha/role search** (the razor is non-monotonic, so a
  greedy per-layer faithful-subset selector, calibrated once, may beat uniform
  skipN). Alternatively the owner flips the quant-ON gate bar to 2e-2 so this
  −44 ms opt-in becomes a default-ON WIN.
- Orthogonal ~200 levers unaffected by this result: fewer denoise steps, prefix
  KV reuse across calls, V-stage (SigLIP) quant.

TASK-DONE pi05-omoe-orin-l-w8a8

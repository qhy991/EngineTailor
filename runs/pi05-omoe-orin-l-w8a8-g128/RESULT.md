---
slug: pi05-omoe-orin-l-w8a8-g128
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_candidate_ms
metric_before: 304.0
metric_after: 304.0
metric_direction: lower
sla_target:
metric_level: L2
cell: "13"
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-role-layer-mask-razor-recovery=HELD;decode-body-fp8-layer-mask=NOT_APPLICABLE;norm-quant-fold-blockscale-fp8=DID_NOT_HOLD
summary: per-group g128 weight-int8 cannot rescue the L W8A8 lever to a default-ON WIN — on the shippable fast set it WORSENS the composed relerr (1.37e-2→2.05e-2) and erases the speed, and the only config that reaches the stock 8e-3 (gate,up g128 a0.7 = 7.81e-3) is +6.7ms slower than bf16.
---

# RESULT — Pi05 omoe Orin L W8A8 g=128 group-quant RESCUE (cold-200 #9, clean-room)

**Verdict: STOP** (rescue hypothesis falsified). The per-group g=128 weight-int8
knob is implemented, wired, gate-green on the default path, and kept **env-gated
OFF** (`ANE_PI05_QUANT_L_GROUP`, default `0` = per-channel #8 behaviour, byte-
identical). It does **not** convert the merged #8 −44 ms L W8A8 ENABLE into a
default-ON WIN. Both TASK STOP conditions hold: the fast (shippable) role set
can't stay ≤2e-2 at g128, and the only role set that reaches the stock 8e-3 gate
can't beat bf16.

Baseline = **post-#8-merge tip** (A-quant int8 default-ON, L W8A8 available default-
OFF), candidate e2e **304.0 ms**, `omoe.gate_pi05` **PASS @ 3.906e-3**.

---

## Decision protocol trace

**(1) MEMORY.** `pi05-omoe-orin-l-w8a8` (#8, the seam I build on): L-prefill INT8-TC
W8A8 SmoothQuant = −44.4 ms (305.1→260.8) faithful to 2e-2 (composed 1.37e-2) but
NO config reaches the hardcoded 8e-3 stock gate → ENABLE default-OFF. Its
`recommended_next` is *exactly this task*: "per-group (g=128) weight int8 (probe
SQ.7+g128 per-GEMM ≤1.24e-2)". Load-bearing priors respected (not re-fought):
`torch._int_mm` CUBLAS_NOT_SUPPORTED (Triton-only); INT8-TC beats bf16 on M=968 L
GEMMs; the razor is **activation outliers** (weight-only floor <1e-2), SmoothQuant
recovers; the razor is **NON-monotonic / error CANCELS**; whole-mlp swap must
re-emit the tip bf16 down. All held; the last two are what killed the rescue.

**(2) EVIDENCE.** `skills/omoe-profiling` + the #6 nsys prior: the L-prefill GEMMs
are compute-bound at the sm_87 bf16 ceiling; the compute-cutting lever is the
INT8 TC (W8A8), and the residual #8 error was hypothesised (headroom citation) to
be L weight-quant granularity — per-CHANNEL int8 on the M=968 K-dims. That is the
falsifiable claim g128 tests.

**(3) HYPOTHESIS.** Per-group g=128 weight scales (a separate int8 scale per 128-
wide K block) cut the per-weight rounding error → pull the composed action relerr
from #8's 1.37e-2 to ≤8e-3 while keeping the INT8-TC activation-int8 speed → flip
the −44 ms lever default-ON.

**(4) TRY / (5) JUDGE.** Implemented the g128 kernel + quantiser on the #8 seam
(env-gated OFF); microbench (speed) and compile-ON gate relerr (faithfulness)
BEFORE any wiring, per the MICROBENCH+GATE-FIRST non-negotiable. Both gates
falsify the hypothesis (below). JUDGE = STOP + the one-shot fallback subset report.

---

## §1 — g128 mechanism (self-implemented, clean-room)

Extended the merged L W8A8 path with a **per-`(output-channel, K-group)`** weight
scale: `_quant_w_group(W', g)` reshapes the SmoothQuant-scaled weight `W'` (N,K) to
`(N, K/g, g)`, takes a symmetric int8 amax scale per block → `w_q` (N,K) int8 +
`s_w` **(N, K/g)** fp32. A new Triton `_w8a8_g_kernel` runs the same INT8 tensor-
core `tl.dot(out_dtype=int32)` but steps ONE group (GK=g cols) per iteration and
rescales that group's int32 partial by `s_w[N,g]` into an fp32 accumulator; the
per-token act scale folds in the final epilogue. Activations stay per-token int8
(the TC needs W8A8) — only the **weight** granularity gets finer. The `w8a8_linear`
custom op dispatches on `s_w.dim()` (1-D → per-channel #8 kernel; 2-D → g-kernel),
so the default (`GROUP=0`) path is byte-identical. `ANE_PI05_QUANT_L_GROUP` joins
both the calibration signature and the `Pi05Compiled` signature (toggling rebuilds
the L-prefix graph). Group must divide K (2048/16384 both div. by 64/128/256);
non-dividing/`0` falls back to per-channel (never wrong).

A flat "one dot per group" loop is required: a nested block-inside-group loop
(decoupling the MMA BK from the group) destroyed pipelining on sm_87 (measured
gate/up 0.35×, a g256-down 182 ms pathology) — kept for the record in the kernel
VERDICT docstring.

## §2 — Microbench + gate FIRST (both, before wiring)

**GEMM net-positive (M=968 real L shapes, speedup vs bf16 F.linear; Triton
g-kernel vs torch group-dequant ref = 2.6–4.1e-3, bug-free):**

| role (N,K) | i8 chan | i8 g64 | i8 g128 | i8 g256 |
|---|---|---|---|---|
| gate/up (16384, 2048) | **1.66×** | 0.57× | **0.89×** | 1.15× |
| down  (2048, 16384)   | **4.09×** | 2.15× | **3.72×** | 3.80× |

→ g128 is net-positive on **down** (3.72×) but **net-NEGATIVE on the wide-N
gate/up** (0.89× < 1.0): with K=2048 there are only 16 groups, and the per-group
fp32 rescale + int32→fp32 conversion overhead on the 128×128 tile isn't hidden, so
finer scales cost more than the byte-cut buys. Per-channel avoids this (one dequant
at the end). This is the first half of the STOP.

**Composed action relerr — compile-ON `omoe.gate_pi05` stage-2 quantity (the
authority; relerr is deterministic so in-proc == the gate). `off`=3.906e-3 and the
#8 anchor reproduce exactly:**

| roles | layers | group | α | relerr | ≤8e-3 | ≤2e-2 |
|---|---|---|---|---|---|---|
| off | skip2 | – | – | 3.906e-3 | ✓ | ✓ |
| gate,up,down | skip2 | chan (#8) | 0.5 | **1.367e-2** | no | ✓ |
| gate,up,down | skip2 | 64  | 0.5 | 2.734e-2 | no | **no** |
| gate,up,down | skip2 | 128 | 0.5 | **2.051e-2** | no | **no** |
| gate,up,down | skip2 | 256 | 0.5 | 2.246e-2 | no | **no** |
| gate,up | skip2 | chan | 0.5 | 1.172e-2 | no | ✓ |
| gate,up | skip2 | 128 | 0.5 | 1.172e-2 | no | ✓ |
| **gate,up** | **skip2** | **128** | **0.7** | **7.812e-3** | **✓** | ✓ |

**Wire decision:** g128 REDUCES the isolated weight-quant error, but on the
shippable **fast set (gate,up,down)** the *composed* relerr goes the WRONG way —
1.367e-2 (per-channel) → **2.051e-2 (g128)**, over even the 2e-2 owner bar. Finer
weight scales break the error-**cancellation** the per-channel path exploits under
the STAGES=LA fusion (the #8 "razor is non-monotonic, error cancels" prior, now
load-bearing). g128 reaches the stock 8e-3 **only by dropping `down`**: `gate,up +
g128 + α0.7` = 7.812e-3 — the FIRST L-quant config under 8e-3 (#8's best was
1.07e-2). So only the down-less subset is wireable ≤8e-3; the fast set is not
wireable even ≤2e-2 at g128.

## §3 — Same-session paired A/B (candidate e2e, tip = 304.0 ms)

Paired same-session, one model load, CUDA-event + wall, warmup 8 / timed 20 median,
M=968; baseline bracketed pre+post (drift 1.6 ms). `omoe.bench_pi05` times the
eager ORACLE (~880 ms), so the primary `e2e_candidate_ms` is this forward_candidate
A/B (wall == GPU-time to 0.3 ms — fully GPU-bound, confirming #6).

| candidate | wall ms | gpu ms | Δ vs tip | % | composed relerr | gate |
|---|---|---|---|---|---|---|
| tip (L off) | 304.0 | 303.7 | — | — | 3.906e-3 | PASS |
| gate,up,down skip2 **chan** (#8) | 262.6 | 262.4 | **−41.3** | −13.6% | 1.367e-2 | FAIL 8e-3 / PASS 2e-2 |
| gate,up,down skip2 **g128** | 303.9 | 303.6 | **−0.1** | −0.0% | 2.051e-2 | FAIL 8e-3 / **FAIL 2e-2** |
| **gate,up skip2 g128 α0.7** | 310.7 | 310.4 | **+6.7** | +2.2% | **7.812e-3** | **PASS 8e-3** |

- **L-GEMM bf16→int8-g128 vs the e2e delta:** g128 keeps down's ~3.7× but drops
  gate/up to 0.89×; net the fast-set g128 e2e is **−0.1 ms** — g128 *erases* the
  #8 per-channel −41 ms because the slower wide-N gate/up cancels down's win.
- **The only ≤8e-3 config (gate,up g128 α0.7) is +6.7 ms SLOWER than bf16** — a
  faithful subset that cannot beat bf16 (fresh-process `omoe.gate_pi05` **PASS @
  7.812e-3**, so the gate genuinely accepts it; it is just not net-positive).

**Fresh-process gates (authority):** default (L off) **GATE PASS @ 3.906e-3**
(default path byte-identical, no tip regression); gate,up g128 α0.7 **GATE PASS @
7.812e-3**. Smoke PASS after all edits.

## §4 — Verdict: STOP

- **Not WIN:** no config is BOTH ≤8e-3 AND ≥5%/≥20 ms faster. The ≤8e-3 config
  (gate,up g128 α0.7) is +6.7 ms slower.
- **Not ENABLE:** ENABLE needs a g128 config that *improves faithfulness AND is
  net-positive* (≤2e-2). The fast set g128 is net-neutral (−0.1 ms) but *worsens*
  faithfulness (2.051e-2 > #8's 1.367e-2, and > 2e-2); the faithfulness-improving
  g128 config (gate,up α0.7) is net-negative. No config satisfies both.
- **STOP (both TASK conditions):** (a) g128 cannot hold the fast set ≤2e-2
  (2.051e-2); (b) the only ≤8e-3 subset cannot beat bf16 (+6.7 ms). The rescue
  mechanism is falsified: the residual #8 error is **not** dominated by weight-quant
  granularity — it is activation outliers in `down` (weight grouping can't touch)
  plus a fusion-time error-cancellation that finer scales *disrupt*.

**Fallback (one-shot per TASK §4) — best faithful subset at g128:** the per-role/
layer search shows the faithful frontier at g128 is **`gate,up` (drop `down`) +
α0.7 + skip2 = 7.812e-3 ≤ 8e-3, gate PASS**, but **+6.7 ms slower than bf16** (its
GEMMs are the wide-N gate/up that g128 runs at 0.89×). Every faithful-at-g128
subset excludes `down`, and every subset that includes `down` (the speed) is ≥
1.367e-2. So there is no faithful-AND-fast g128 subset. STOP.

## Kept variants (env-gated OFF, VERDICT docstrings)

- `ANE_PI05_QUANT_L_GROUP=<g>` on `pi05_quant_l.py` — per-group g128/g64/g256
  weight int8 (`_quant_w_group`, `_w8a8_g_kernel`, `_launch_w8a8_g`). Default `0` =
  per-channel #8, byte-identical. VERDICT STOP recorded in the module docstring.

## recommended_next

- **Do NOT reopen g128 for a default-ON WIN under the current 8e-3 gate** — the
  faithful-AND-fast g128 subset does not exist on this path.
- The −44 ms lever remains #8 per-channel `gate,up,down skip2` @ 1.37e-2 (ENABLE,
  default-OFF). The only clean route to shipping it default-ON is an **owner
  decision to accept the 2e-2 quant-ON bar** for the gate (then #8 per-channel is
  the WIN, not g128) — not a worker lever.
- Reopens for g128 specifically only if: a wide-N g128 GEMM that holds ≥1.2× on
  K=2048 appears (would make the gate,up subset net-positive), or a lever that
  de-outliers the `down` (SwiGLU-product) input lands (then g128-faithful `down`
  could rejoin the fast set, restoring the speed).

TASK-DONE pi05-omoe-orin-l-w8a8-g128

---
slug: pi05-omoe-orin-bf16-custom-ops
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_infer_ms
metric_before: 384.4
metric_after: 340.9
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: "omoe-owned Triton bf16 down_proj beats cuBLAS's slow large-K NT fallback on sm_87 (2.49x microbench); wired candidate-only + gate-safe, e2e 384.4->340.9 ms (+43.5 ms / +11.3%), gate PASS relerr 5.859e-3, kill switch restores the 384.4 ms tip."
---

# RESULT — Pi05 omoe Orin: omoe-owned custom bf16 fused ops (383.9 → 340.9)

**Task:** `pi05-omoe-orin-bf16-custom-ops` (backlog `P1-BF16-CUSTOM-OPS`, cell 10,
`path_bringup`). Worker `claude-opus-4-8[1m]`, 2026-07-24, 1× Jetson Orin
(**sm_87**, Ampere), venv-gr00t, torch 2.11.0+cu130 (cuda 13.0), Triton 3.6.0,
leased `CUDA_VISIBLE_DEVICES=0`. **Verdict: WIN (default-ON, kill switch).**

## TL;DR

The Gemma-2B L-stage **`down_proj`** GEMM runs at only **~35 % of the sm_87 bf16
peak** under both eager cuBLAS *and* inductor (the `STAGES=LA` tip) — cuBLAS has
no good bf16 **large-K transposed-weight (NT)** kernel on sm_87 and falls back to
a slow, lossy path (6.44 ms, ~10 TFLOP/s). A hand-written **omoe Triton** kernel
that reads the `(N,K)` weight directly (contraction over the *contiguous* K axis,
tensor-core MMA) with **fp32 accumulation** hits **2.59 ms = 2.49× / up to 2.75×**
and is *more* faithful than cuBLAS. Wired candidate-only behind
`ANE_PI05_CUSTOM_OPS` (default `down`), it yields a paired-A/B **384.4 → 340.9 ms
(+43.5 ms / +11.3 %)**, **GATE PASS** at relerr **5.859e-3** (bar 8e-3), with the
kill switch (`=off`) restoring the 384.4 ms tip bit-for-bit.

- **Win bar** (≥5 % / ≥20 ms vs 383.9 ms): **MET** (+11.3 % / +43.5 ms).
- **Microbench gate** (≥1.2× vs inductor/torch bf16 on a real L/V shape,
  median-25, warm, *before* any model wiring): **CLEARED** — 2.49–2.75× on the
  real down_proj shape.

## 1. Memory (recipes + EXPERIENCE consulted)

- `EXPERIENCE.md` L190 **`graph-lprefix` STOP** pre-registers the exact reopen
  condition met here: *"the lever that unblocks a graph is making those GEMMs
  cheaper … a faster bf16 GEMM (CUTLASS/cuBLASLt tuned for sm_87 M=968)."* This
  task is that lever (cheaper bf16 math, a different mechanism than replay).
- L221 **`compile-v-fullgraph` ENABLE** (headroom source): the residual is
  "SigLIP + Gemma **GEMM compute**", fed the Phase-1 STOP proposal — reopened by
  the owner for exactly this custom-kernel lever.
- Transferable ANTI (B200): L116/L118 — *beating the vendor bf16 GEMM body is the
  historical loser* (DeepGEMM 0.961× cuBLAS; projection GEMMs ~99 % MFU). Budgeted
  for this; the win here is **not** a generically-faster GEMM — it is a specific
  cuBLAS **sm_87 NT-layout pathology** that a direct-layout Triton kernel avoids
  (gate/up are already ~95 % peak and were *not* beaten).
- L22/L11 ANTI (bit-exact bar) reopened only under a tolerance bar — pi05's gate
  is relerr 8e-3, and a faithful fp32-accumulate bf16 GEMM adds ~0 *intrinsic*
  drift (2.5e-3 vs fp32), so the class is admissible.
- `recipes/`: `torch-compile-fusion-reopens-graph-replay-stop` (mechanism split),
  `gemm-swiglu-epilogue-fusion` (epilogue-fusion template — not needed; the win
  was a layout/kernel-selection fix, not epilogue fusion). Vendor env: **Triton
  3.6 present; flashinfer/deep_gemm/sgl_kernel/sglang absent** → Triton is the
  only in-tree kernel-authoring surface (see `runs/.../vendor-env.md`).

## 2. Evidence / bottleneck (`runs/.../mb_*.py`, median-25 warm)

cuBLAS bf16 achieved TFLOP/s vs sm_87 peak (~29.7 TFLOP/s, square-GEMM probe),
**real `F.linear` layout** (the layout the model actually runs — `x @ w.t()`,
weight stored `(N_out, K_in)`):

```
op          M      K      N     cuBLAS ms   TFLOP/s   %peak
q/o_proj  968   2048   2048        0.331     24.6      86%
kv_proj   968   2048    256        0.123      8.3      29%
gate      968   2048  16384        2.38      27.3      95%
up        968   2048  16384        2.35      27.6      97%
down      968  16384   2048        6.50      10.0      35%   ← outlier
```

`down_proj` (large K=16384, transposed weight) is the lone GEMM cuBLAS
mishandles on sm_87: **6.5 ms/layer × 18 layers ≈ 117 ms** of the L-stage wall.
**Inductor does not fix it** — `torch.compile(F.linear)` emits the same slow
`aten.mm` (6.52 ms, 0.99×). Stage split (prior + reproduced): V embed ~46 ms,
L-prefix ~237 ms compiled (of which down ≈117 ms), A ~105 ms compiled.

## 3. Hypothesis (falsifiable)

*cuBLAS bf16 on sm_87 selects a slow, lossy kernel for the K-heavy NT down_proj
shape (35 % peak). A Triton bf16 GEMM (fp32 accumulate) reading the `(N,K)` weight
along contiguous K will beat cuBLAS by ≥1.2× on that shape and be faithful
(relerr < 8e-3), and only that shape — gate/up (K=2048) are already ~95 % peak.*
Both clauses **CONFIRMED**; the "only that shape" clause is why the op set is a
single op.

## 4. Try — microbench gate (BEFORE model wiring), `runs/.../mb_*.log`

Decisive down_proj microbench (968,16384,2048, bf16, median-25 warm):

| variant | ms | TFLOP/s | vs cuBLAS | relerr vs fp32 |
|---|---|---|---|---|
| (a) F.linear cuBLAS NT (eager) | 6.45 | 10.1 | 1.00 | 9.47e-3 |
| (b) x@w.t().contig (layout fix) | 3.35 | 19.4 | 1.93× | 9.47e-3 |
| (c) inductor `torch.compile` | 6.52 | 10.0 | 0.99× | 9.47e-3 |
| **(d) Triton fp32-accum (autotuned)** | **3.02** | 21.5 | **2.14×** | **3.15e-3** |
| **(d') Triton fixed cfg BM128/BN256/BK64** | **2.59** | 25 | **2.49×** | 3.1e-3 |

All-shapes screen (Triton vs cuBLAS): gate 1.00×, up 0.99×, q/o 0.80×, kv 0.73×,
**down 2.75×**, A-stage (M=50) 0.68–0.71×. → **only `down_proj` is swapped.**
Faithfulness: the kernel is fp32-accumulate (relerr 2.5–3.1e-3 vs fp32, *more*
accurate than cuBLAS's 9.5e-3). cuBLAS's NT fallback is itself lossy, so the
`|triton − cuBLAS|` isolated diff is ~9.8e-3 — that is the oracle's own error, not
the kernel's; the accept authority is the e2e action relerr (§6).

## 5. Wire — env-gated, oracle frozen, kill switch (`omoe/backends/pi05_bf16_ops.py`)

- New `omoe/backends/pi05_bf16_ops.py`: the Triton kernel + a `torch.library`
  custom_op `omoe_pi05::down_linear` (register_fake) so it **composes with the
  inductor L-prefix compile**; a fixed compile-safe launch config with a cuBLAS
  safety fallback; and a **candidate-only** L-stage `down_proj` module swap
  (stable wrapper identity → no compile-guard recompile), restored in `finally`.
- `omoe/model_pi05.py`: `forward_candidate` wraps the L region in the swap; the
  `Pi05Compiled` signature includes the custom-op mode so toggling recompiles.
  **Oracle `forward` and every frozen reference helper are byte-identical**
  (`orchestrate.guard`: PASS).
- `omoe/compile_pi05.py`: **razor coupling** — when custom ops are on,
  `compile_stages()` drops A-fusion (keeps the bit-identical manual A-graph),
  because the faithful down drift (3.9e-3 e2e) *stacks* with the A-fusion drift
  (7.81e-3) past the 8e-3 bar. Dropping A-fusion (STAGES=L) keeps the combined
  path at 5.86e-3 — gate-safe — trading ~28 ms of A-fusion for the ~72 ms down
  win (net +43.5 ms). This is not raising the bar; it is not stacking two fusions.
- `omoe/backends/sgl_jit_runtime.py`: raise `ModuleNotFoundError` (not
  `RuntimeError`) when the optional sglang JIT assets are absent, so the smoke/
  gate **import sweep** classifies it as a skippable env-limit instead of a
  structural break. These modules landed via the origin/main merge *after* the
  compile-v task and were aborting the pi05 gate on this env; the fix is the
  standard optional-dependency idiom (exception class only — the module still
  fails to import without sglang). Unblocks the whole pi05 gate/verify pipeline.

Every variant carries a VERDICT docstring; negative-control / CPU keep the eager
reference body (`maybe_custom_ops` requires CUDA and skip_L never runs the L GEMM).

## 6. Paired same-session A/B (win metric) — `runs/.../ab_final.log`

Block measurement (fixed env per block, warm to absorb the one-slot recompile,
median-24 across 2 alternating rounds; per-call env toggling was rejected as it
forces a recompile each call). Candidate-vs-oracle relerr = gate stage-2 quantity.

| path | env | e2e (median-24) | relerr | win bar |
|---|---|---|---|---|
| **tip** | `ANE_PI05_CUSTOM_OPS=off` (STAGES=LA) | **384.4 ms** (383.5/385.2) | 7.812e-3 | anchor |
| **WIN** | default `custom=down` (auto STAGES=L) | **340.9 ms** (339.8/343.3) | 5.859e-3 | **+43.5 ms / +11.3 % — MET** |

Per-round medians stable (tip 384.1/384.4, win 340.9/340.8 → no drift).

## 7. Guardrails — gate battery (acceptance authority) — `runs/.../gate_*.log`

Three fresh loads. The gate times the **oracle** (~880 ms — a known harness
caveat; the candidate tip/WIN come only from the §6 A/B), and convicts on
candidate-vs-oracle relerr at bar 8e-3.

| gate run | env | stage-2 relerr | result |
|---|---|---|---|
| **default** (WIN) | `ANE_PI05_CUSTOM_OPS=down` (default) | 5.859e-3 ≤ 8e-3 | **GATE PASS** |
| **kill switch** | `ANE_PI05_CUSTOM_OPS=off` (STAGES=LA tip) | 7.812e-3 ≤ 8e-3 | **GATE PASS** |
| **negative control** | `--negative-control` (skip_L) | 1.169e+00 ≫ 8e-3 | **CONTROL PASS** (convicts) |

All non-negative gates: self-consistency `max|Δ| = 0.000e+00`, shape `(1,50,32)`,
finite=True. The kill switch reproduces the tip relerr **exactly** (7.812e-3),
proving `=off` restores the STAGES=LA path bit-for-bit — **no regression**.
`orchestrate.guard`: **PASS** (oracle/judges untouched). `omoe.smoke`: **PASS**
(exit 0) after the import-hygiene fix below.

### ⚠ Escalation — owner-side acceptance-runner registry gap (not a worker-fixable item)

`orchestrate/verify.sh` steps 0–2 pass (contract, **guard PASS**, **smoke PASS**),
but step 3 (`orchestrate/acceptance_runner.py`) aborts with:

```
acceptance runner: FAIL — unregistered acceptance gate 'omoe.gate_pi05'; owner review is required
```

`orchestrate/gate_registry.py::GATES` registers only `omoe.gate`, `omoe.gate_llama`,
`omoe.gate_qwen35` — **not `omoe.gate_pi05`**, the gate this TASK (and every prior
pi05 cell) declares as its authority (`.task-contract.json` `gate_module`,
TASK.md). The registry was pinned in `a38d1dd` ("require real acceptance
verdicts"), landed via the origin/main merge in the base `b7ec48d`, and omitted
the pi05 entry. `orchestrate/**` is **guard-protected** ("owner-reviewed
infrastructure landing"), so a worker cannot register it without failing the
guard, and there is no env / data-file override. **Owner action:** add

```python
"omoe.gate_pi05": GateCapability(precisions=frozenset({"bf16"}),
                                 allowed_flags=frozenset({"--negative-control"})),
```

to `orchestrate/gate_registry.py`, after which `acceptance_runner.py` re-runs the
already-passing `omoe.gate_pi05` battery above. The declared gate itself is
**GREEN** (run directly, 3×, as shown); only the owner-registry wrapper blocks the
auto-merge. This affects **all** pi05 tasks on this base, not just this branch.

## 8. Judge

- **WIN (chosen).** +43.5 ms / +11.3 % clears the ≥5 % / ≥20 ms bar; GATE PASS at
  5.859e-3; kill switch restores 384.4 ms; negative control convicts; microbench
  2.49–2.75× on a real L GEMM shape. Default-ON with a `=off` kill switch, per the
  pre-registered WIN contract.
- **Not the full 71.6 ms (config B, STAGES=LA + down = 312 ms):** that path FAILS
  the gate (relerr 1.172e-2) — the down drift stacks with A-fusion past 8e-3. The
  gate is the accept authority, so the shipped WIN keeps the bit-identical manual
  A-graph. Stretch toward ~200 ms is **not** reached: gate/up (the other ~66 % of
  the L GEMM wall) are already ~95 % of the sm_87 bf16 peak, so no further
  cuBLAS-beating bf16 lever exists on those shapes without touching bitwidth.
- **Reopen conditions for more:** (a) a faithful compiled-A variant (or lower A
  drift) that frees relerr budget to also run STAGES=LA + down (would recover the
  extra ~28 ms toward 312 ms); (b) an fp8/lower-bitwidth SigLIP+gate/up path
  (owner-gated, out of scope) for the ~66 % that is already at bf16 peak; (c) a
  head_dim-256 block-mask Triton flash for the attention (screened but not the
  dominant wall at B=1). Escalation note: the partner "~200 ms bf16" target is
  **not** reachable by this single-op lever alone — the remaining GEMM wall is at
  the sm_87 bf16 compute floor; reaching ~200 ms needs either the compiled-A
  faithfulness fix above *or* a bitwidth reopen. This is a WIN, not the stretch.

## 9. Environment / vendor

venv-gr00t, torch 2.11.0+cu130, Triton 3.6.0, Orin sm_87, `CUDA_VISIBLE_DEVICES=0`.
No `pip install`; the kernel is in-tree Triton (`omoe/backends/pi05_bf16_ops.py`).
flashinfer / deep_gemm / sgl_kernel / sglang / fastapi / uvicorn absent
(`runs/.../vendor-env.md`) — Triton was the only in-tree kernel surface, and no
vendor deepen was needed.

**Import hygiene (pipeline unblock).** The origin/main merge in the base added
optional modules that hard-failed at import where their extras are absent
(`sgl_jit_runtime`/`sgl_jit_ops` → sglang; `serve_openai` → uvicorn+fastapi),
aborting the pi05 gate's import sweep and the `omoe.smoke` step. Aligned them with
the codebase's established optional-dep pattern (cf. `backends/attention.py`
flashinfer: *import clean, fail on use*): guard the module-level resolution /
lazy-import the extras so the module imports inert and re-raises only if the
absent functionality is actually invoked (never on the pi05 path). Exception
class / import timing only — deps-present behavior unchanged. Result: **smoke now
PASSES** and the gate import sweep is clean. These modules are unrelated to pi05
and are **not** guard-protected.

Committed worker-owned source only (5 files); `RESULT.md` + `runs/**` left
untracked per the delivery boundary. `worker_handoff`: **HANDOFF READY**.

TASK-DONE pi05-omoe-orin-bf16-custom-ops

---
slug: mlx-compile-parity-seams
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: "peak MLX memory 2.1070 -> 2.2659 GiB (+162.72 MiB, +7.5%) on the paired untimed capacity probe; 19% of the 11.84 GiB recommended working set, no gate or latency guardrail moved"
metric_name: post_first_ms_per_token
metric_before: 15.709176
metric_after: 13.746079
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: "mx.compile of the oracle-ordered RMSNorm/RoPE seams cuts 677 of 1748 non-view decode primitives per token (-38.7%) and moves the product median block B/A to 0.874252 (-12.575%, five blocks all negative, CV 0.5025%) with the gate anchor unmoved at 126/128, B4 63/64, split-prefill 2/2, Paris."
---

# `compile-seams`: order-preserving `mx.compile` of the parity-mandated seams

**WIN.** Median block B/A **0.874252** (bar ≤ 0.950), all five block ratios
same-sign negative, block CV **0.5025%** (bar ≤ 3.0%), gate **PASS holding the
anchor exactly** (main 126/128, sequential B4 **63/64**, split-prefill 2/2,
Paris) with the negative control convicted **0/128 + 0/64**.

## 1. Mechanism: the kernel count actually dropped

`scripts/mlx_decode_roofline_probe.py::count_decode_dispatches` (merged probe on
`main`, imported unmodified) over one real decode-step graph —
`evidence/kernel-count.json`:

| | arm A `cached-norm-rope-gate-up` | arm B `compile-seams` | Δ |
|---|---:|---:|---:|
| graph nodes total | 3466 | 2225 | −1241 |
| **non-view primitives** | **1748** | **1071** | **−677 (−38.7%)** |
| `Compiled` fused | 28 | 197 | +169 |
| tiny elementwise | 1353 | 507 | −846 |

Arm A reproduces the merged roofline attribution's **1748** exactly, so the two
measurements are on the same footing. Delta by op type against the headroom
citation's table:

| op | accepted | candidate | Δ | |
|---|---:|---:|---:|---|
| `Multiply` | 451 | 0 | −451 | fully absorbed |
| `Add` | 225 | 56 | −169 | eps-add + RoPE add absorbed; 56 KV-path adds remain |
| `AsType` | 226 | 113 | −113 | output cast absorbed; input cast to FP32 remains |
| `Rsqrt` | 113 | 0 | −113 | fully absorbed |
| `Broadcast` | 620 | 56 | −564 | (view primitive, not counted above) |
| `Square` | 113 | 113 | 0 | **not** absorbed — feeds the reduction |
| `Sum` | 113 | 113 | 0 | **not** absorbed — the reduction itself |
| `Negative` | 56 | 56 | 0 | **not** absorbed — feeds `Concatenate` |
| `Full` / `Concatenate` | 56 / 112 | 56 / 112 | 0 | `rotate_half` concat blocks the fuse |
| `CompiledBroadcastMultiplyBroadcastAddRsqrtBroadcastMultiplyBroadcastMultiplyAsType` | 0 | 113 | +113 | one per RMSNorm |
| `CompiledBroadcastMultiplyBroadcastMultiplyAdd` | 0 | 56 | +56 | one per RoPE |

So the fuse is **partial by construction**: MLX collapses the elementwise tail
of each seam but not across the `Sum` reduction or the `Concatenate`. Per call
RMSNorm goes 9 → 4 non-view primitives and RoPE 5 → 3; ×113 norms and ×56 ropes
that is the 677. The hypothesis is **confirmed** — had the count not moved, the
ms result would have been irrelevant.

## 2. Product A/B — the authority

`flock … python -m omoe.bench_mlx_product_ab --candidate-variant compile-seams
--prompt-tokens 512 --steps 128 --max-context 2048` — **one invocation**,
direct under the box lock, no sidecar. `evidence/product-ab.json`,
`evidence/product-ab.log`. Arm A is the accepted native default
`cached-norm-rope-gate-up`; arm B is this candidate.

| block | order | A ms/tok | B ms/tok | B/A | |
|---:|---|---:|---:|---:|---:|
| 0 | ABBA | 15.792913 | 13.712443 | **0.868266** | −13.173% |
| 1 | BAAB | 15.665210 | 13.695348 | **0.874252** | −12.575% |
| 2 | ABBA | 15.694018 | 13.753188 | **0.876333** | −12.367% |
| 3 | BAAB | 15.699566 | 13.759607 | **0.876432** | −12.357% |
| 4 | ABBA | 15.837625 | 13.737972 | **0.867426** | −13.257% |

* **median block B/A = 0.874252 (−12.575%)** — bar ≤ 0.950 ✅
* all five ratios same-sign negative (0.867426 … 0.876432) ✅
* **block CV = 0.5025%** — bar ≤ 3.0% ✅
* overall median-of-medians B/A = 0.875035, −1.963097 ms/token (−12.496%)

| | arm A accepted | arm B candidate | Δ |
|---|---:|---:|---:|
| post-first ms/token | 15.709176 | **13.746079** | −1.963097 |
| post-first tok/s | 63.657 | 72.748 | +14.3% |
| TTFT ms | 308.101 | 287.134 | −20.967 |
| e2e ms | 2304.192 | 2030.902 | −273.290 |
| e2e tok/s | 55.551 | 63.026 | +13.5% |

**No confirmation run was spent.** The noise budget mandates one only inside the
4.5–6.5% band; −12.575% is ~2× outside it and ~14× the measured solo block CV
(0.3976%) and ~14× the ~0.9% between-run median spread.

## 3. Gate + negative control

`evidence/gate-positive.log`, `evidence/gate-negative-control.log` — one each.

| stage | result | anchor | |
|---|---|---|---|
| teacher_forced | 126/128 = 98.438% | 126/128 | ✅ |
| batch_sequential B4 | **63/64 = 98.438%** | 63/64 | ✅ |
| split_prefill_equivalence | 2/2, oracle_matches 2 | 2/2 | ✅ |
| paris | `"The capital of France is **Paris**."` | Paris | ✅ |
| **negative control** | 0/128 and 0/64, **CONTROL PASS** | convicted | ✅ |

**B4 held at 63/64.** That count is the parity fix this seam exists to protect,
and it is the reason `mx.compile` — not `mx.fast.rms_norm` — was the only
admissible lever. Gate-internal synchronized timing: 16.698805 ms/token median,
peak 2491764596 B.

Order preservation is not only gate-observed, it is **asserted at install**:
`_assert_order_preserving` compares the compiled seams **bit for bit** (via
`mx.view(..., uint16)`) against the runner's own `_cached_weight_rmsnorm` /
`_cached_table_rope` on the real 1024-wide and 128-wide norm weights and a real
RoPE instance, at a decode (L=1) and a prefill (L=512) shape, and raises rather
than quietly costing the gate. A standalone pre-implementation probe found the
same bit-identity at all five shapes before any repo source was written.

## 4. Sanity vs the floor

Arm B lands at **13.746 ms/token, 2.08× above** the measured BF16 bytes floor of
**6.619 ms/token**. Dispatch-cutting has not pierced the floor; nothing about
this measurement needs to be walked back on that ground. Remaining headroom
between 13.746 and 6.619 is consistent with 1071 primitives still in flight.

**Launch-count cuts were ~linear here, not sub-linear.** The roofline's fitted
2.963 µs/dependent-dispatch predicted 677 × 2.963 µs = **−2.006 ms**; the
product path measured **−1.963 ms/token — 97.9% of the linear prediction**. This
is the opposite of G7's usual sub-linearity, and the reason is in the merged
attribution: this step is host-dispatch-bound (10.407 of 15.427 ms is host build
+ submit), so removing a dispatch removes host work that `generate_step`'s
`mx.async_eval` one-token lookahead cannot hide. Recorded as a mechanism, not a
general law.

## 5. Prefill/decode shape split

The compiled bodies use MLX's default per-signature tracing, not `shapeless`.
Decode runs **one fixed signature per seam** — `[1,1,1024]`, `[1,1,16,128]`,
`[1,1,8,128]` for the norms and `[1,16,1,128]` / `[1,8,1,128]` for RoPE — and
prefill adds one more per prompt-chunk length (`prefill_step_size=2048`, so a
512-token prompt is a single chunk). Traces are built during warmup and reused
for every subsequent token; **no decode step forces a retrace.** The key design
point: the offset-dependent cos/sin table slice is taken **outside** the
compiled body, so a moving decode offset can never key a new trace. Both compiled
bodies are module-level and shared across all 113 norms / 56 ropes (Qwen3 has one
`rms_norm_eps` and one RoPE `dims`), so the whole model costs two traced
functions rather than 169.

## 6. What was built

Two source paths, exactly as declared:

* **`omoe/mlx_candidate_compile_seams.py`** (new) — self-contained: re-installs
  the accepted base's behaviour (`_cached_table_rope`, `_cached_weight_rmsnorm`,
  `_fused_gate_up_mlp`) because `_variant_external_public_base` starts an
  external candidate from bare `public`, and wraps the two seams in
  `mx.compile`. Without this arm B would silently lose the banked seam+MLP win
  and the A/B would understate the candidate. The memoized table build and
  weight cast are **delegated to the runner's own verified functions** on a cache
  miss (result discarded, populated memo is the point) — no host-side seam logic
  is re-implemented. Per-instance patches via `runner.install_private_call`; no
  global class patch.
* **`omoe/mlx_runner.py`** — one additive line:
  `"compile-seams": "omoe.mlx_candidate_compile_seams"` in
  `EXTERNAL_MLX_CANDIDATE_MODULES`. `DEFAULT_MLX_VARIANT`,
  `_variant_external_public_base`, every existing variant spec, and the other
  candidate modules are untouched.

`git diff --stat` is those two paths and nothing else. `python -m omoe.smoke`
**PASS** before and after.

## 7. Regressions and provenance

**Peak MLX memory moved.** Paired untimed capacity probe (`evidence/peak-memory.json`,
512-prompt + 128 decode steps per arm, peak counter reset between them):
**2.1070 → 2.2659 GiB, +162.72 MiB (+7.5%)** — the compiled kernels' retained
per-signature buffers. That is 19% of this box's 11.84 GiB recommended working
set and it did not move any gate stage, so it is reported as a cost, not a
blocker. The product A/B record carries no peak-memory field, which is why this
needed a separate probe. No other guardrail moved.

Host provenance (recorded **only** as provenance, per the noise budget; no
admission wait, no sidecar, no quiescence gating, no outlier removal, no retry):
load average **7.72 → 11.79** across the A/B, on AC power, 23 h uptime, active
swap — `evidence/host-provenance-pre.txt`, `evidence/host-provenance-post.txt`.
The contended host is why the symmetric ABBA/BAAB block design carries the
verdict rather than absolute latencies; the 0.5025% block CV shows the drift was
absorbed.

**Environment ambiguity (recorded as instructed).** The session directive set
`ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`. That path does not exist on
this box, and it names a different repository than the contract's
`Qwen/Qwen3-0.6B`, so `resolve_snapshot` raises with it set. TASK.md is the
environment source of truth and pins Qwen3-0.6B at
`c1899de289a04d12100db370d81485cdf75e47ca`, so **`ANE_MODEL_DIR` was unset** for
every command; the snapshot resolved to the Hugging Face cache at that exact
commit (`manifest_sha256 042737e1…`, 311 BF16 tensors). Venv
`SoundMind/.venv` was used unmodified — no install, upgrade, or uninstall.
Every GPU command ran under `flock /tmp/ane-m1pro-metal.lock`.

## 8. Budget

One product A/B, one positive gate, one negative control — the full authorized
allowance, no retries and no overwrites. Two untimed probes outside that
allowance: the mandated kernel-count mechanism check (procedure step 3) and the
peak-memory capacity probe. Evidence written under `evidence/` only; this
`RESULT.md` is left untracked at the worktree root by design. Wall ~1 h, well
inside the ≤4 h limit.

## 9. Verdict and disposition

`verdict: WIN`, `gate: PASS`, `default_on: false`. The candidate stays an
external variant; flipping `DEFAULT_MLX_VARIANT` is a separate owner decision
and this run did not touch the tip default path.

What would reopen or extend this: the fuse stops at the `Sum` reduction and the
`rotate_half` `Concatenate`, which together still cost 113 `Square` + 113 `Sum` +
56 `Negative` + 56 `Full` + 112 `Concatenate` per token. A reduction-aware fuse
(or an order-preserving `rotate_half` that avoids the concat) is the next
dispatch lever on this path, and the +162.72 MiB peak is the cost line any
follow-up should watch.

TASK-DONE mlx-compile-parity-seams

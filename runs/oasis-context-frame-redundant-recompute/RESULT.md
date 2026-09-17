---
slug: oasis-context-frame-redundant-recompute
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 123.73
metric_after: 39.49
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: per-call-orchestration-cache-fixed-contract=HELD;adarms-modulation-table-precompute=NOT_APPLICABLE;autoregressive-rollout-compounds-fusion-drift=HELD;growing-window-ramp-cost-is-first-touch=HELD;iterative-denoise-graph-replay=HELD
direction_id: oasis-context-frame-redundant-recompute
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Oasis-500M temporal attention is causal over the frame axis and the frozen rollout rewrites only the last frame, so caching each block's post-rotary context K/V on DDIM step 1 and running steps 2-10 at T=1 deletes 87.2% of the saturated-window denoiser's device work — 123.73 -> 39.49 ms/frame (-68.08%) at rel-L2 0.000e+00, verified bit-identical at the full 200-frame production length.
direction_evidence: RESULT.md,runs/oasis-context-frame-redundant-recompute/paired-ab.json,runs/oasis-context-frame-redundant-recompute/step-split.json,runs/oasis-context-frame-redundant-recompute/gate-final.log,runs/oasis-context-frame-redundant-recompute/ulp-origin.json
direction_reopen_trigger:
summary: ms_per_frame_saturated 123.73 -> 39.49 (-68.08%, median-of-5 round-blocked, all 5 rounds same sign) at an unchanged omoe.gate_oasis bar with rel-L2 0.000e+00 and 0/138,240,000 decoded bytes differing at production length.
---

# Stop recomputing the causally-independent context every DDIM step

**WIN.** `ms_per_frame_saturated` **123.73 → 39.49 ms** (−68.08%, 3.13×) against
a **6.19 ms / 5%** win bar, at an unchanged gate: rel-L2 **0.000e+00**, worst
single-frame **0.000e+00**, **0 of 138,240,000** decoded uint8 bytes differing
over the full 200-frame production rollout.

## 1. Evidence — where the time was

`python -m omoe.bench_oasis --num-frames 40 --repeats 1 --warmup 1 --path graph
--profile --profile-at saturated` on this box, before any change
(`runs/.../baseline-profile.json`):

| | tip (`graph`) |
|---|---|
| wall | 129.13 ms/frame |
| GPU busy | 128.31 ms/frame |
| wall − busy (host gap) | **0.82 ms/frame** |
| launches | 8814/frame = **881/denoiser forward** |
| host scalar reads | 2/forward |

Buckets: copy_cast 52.66 (386 launches/fwd), gemm 41.37 (198), other 18.50
(135), elementwise 15.78 (162). Top kernel
`nvjet_sm100_hsh_128x256_64x6_2x1_2cta_v_bz_bias_TNT` at 18.45 ms/frame, 96/fwd.

**The tip is 99.4% GPU-busy.** Graph replay and the pointwise layer already took
the launch and per-kernel costs. The only remaining lever is deleting device
*work* — which is exactly what the dispatched direction claims is there.

## 2. Falsification FIRST (TASK §2.1)

`runs/.../probe_causality.py`, on the real model at a real saturated window,
before any optimization work:

```
[B] steps 1..9: x_ctx equal True   t_ctx equal True   actions equal True   last-frame moved True
[B] t_ctx unique values: [14];  t_last across steps: [999,899,...,199,99]
[A] perturb x[:,-1:] by +1.0*N(0,1): context bit-identical True (max|d| 0.000e+00)
[A] perturb x[:,-1:] by +7.5*N(0,1): context bit-identical True (max|d| 0.000e+00)
[A] perturb x[:,-1:] by -3.0*N(0,1): context bit-identical True (max|d| 0.000e+00)
[A'] perturbing context frame T-2 DOES move the last frame: True (max|d| 2.754e+00)
PROBE PASS
```

The `[A']` line matters: it proves `[A]` is not vacuous — frames *do* influence
each other, just not backwards. Redundant fraction confirmed at
`(9/10) × (31/32) = 87.2%`. Pinned in the repo as
`tests/test_oasis_context_cache.py` (CPU claim on a tiny upstream block, plus
the real-model claim on CUDA).

## 3. Hypothesis

> Under a causal temporal mask the *only* thing the context contributes to the
> last frame is the temporal-attention K/V for positions `0..T-2`, post-
> projection and post-rotary. Cache it on DDIM step 1 and run steps 2-10 as
> `dit(x[:,-1:], t[:,-1:], actions[:,-1:])`. Falsifiable by the gate: if
> anything else crosses the frame axis, rel-L2 will not be 0.

Implemented in `omoe/oasis_context.py` (new; outside `omoe/model*` so the
guard's ambient-node check does not fire) plus non-frozen method bodies and one
new method in `omoe/model_oasis.py`. Guard-clean: no frozen oracle function
changed, no ambient/`__init__` change, upstream `open-oasis` byte-identical.

## 4. Mechanism — the split TASK §5 asks for

`runs/.../step-split.json`, 20 timed repeats per body at the saturated shape:

| body | GPU busy | launches | wall |
|---|---|---|---|
| `graph_nocontext` forward (tip, all 10 steps) | 12.705 ms | 843 | 12.277 ms |
| `graph` **fill** — DDIM step 1 (`T=32`) | 13.086 ms | 889 | 12.786 ms |
| `graph` **incr** — DDIM steps 2-10 (`T=1`) | **2.959 ms** | **867** | 3.438 ms |

Per frame: GPU busy **127.05 → 39.72 ms (−68.74%)**, which tracks the measured
wall (−68.08%) almost exactly — the win is entirely device work.

**Launches per frame go UP: 8430 → 8692.** The incremental body issues nearly as
many kernels as the full one (867 vs 843); it deletes the work *inside* them.
That also caps the win: the `T=1` body is 4.3× cheaper, not 32×, because those
867 kernels are occupancy-bound at ~3.4 µs each. Fill costs +0.38 ms over the
tip forward (the K/V copies), paid once per frame.

## 5. The paired A/B (the metric)

```
python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2 \
  --ab graph_nocontext,graph
```

Round-blocked, one process, one model load, both arms prewarmed:

| round | `graph_nocontext` | `graph` |
|---|---|---|
| 0 | 123.78 | 39.60 |
| 1 | 123.78 | 39.60 |
| 2 | 123.73 | 39.42 |
| 3 | 123.69 | 39.46 |
| 4 | 123.70 | 39.49 |

| | before | after |
|---|---|---|
| **`ms_per_frame_saturated`** (median of 5) | **123.73** | **39.49** |
| span / budget | 0.10 / 5.00 NOISE OK | 0.18 / 5.00 NOISE OK |
| `ms_per_denoiser_forward` | 12.37 | 3.95 |
| `ms_per_frame_ramp` | 287.22 | 289.15 |

**−68.08%**, median of per-round deltas −68.07%, `all_rounds_same_sign: true`.
Win bar 6.19 ms; delivered 84.24 ms. The ramp is unchanged by design (`T < 32`
runs the original bound `t_attn.forward`); the +0.67% there is inside its own
round-to-round spread (243.84–290.55 on the baseline arm).

## 6. Acceptance

| stage | 36 frames (contract default) | 200 frames (production length) |
|---|---|---|
| [1] latents rel-L2 | **0.000e+00** (bar 8e-3), cosine 1.000000 | **0.000e+00**, cosine 1.000000 |
| [2] worst single frame | **0.000e+00** | **0.000e+00** |
| [3] decoded uint8 | **0/24,883,200** bytes differ | **0/138,240,000** bytes differ |
| [4] determinism | PASS | PASS |
| [5] weights untouched | PASS (302 tensors) | PASS |
| [6] coverage | 5 saturated frames | 169 saturated frames |
| | **GATE PASS** | **GATE PASS** |

Negative control: `CONTROL PASS — the gate convicts a broken denoiser`
(rel-L2 6.700e-01, worst frame 9.451e-01). The cache did not blind the gate.
`python -m omoe.smoke` PASS. `tests/test_oasis_context_cache.py` 15/15.

## 7. What was falsified — and it nearly shipped

**The first version of this candidate passed the 36-frame gate at rel-L2
0.000e+00 with zero decoded bytes differing, and FAILED the 200-frame gate at
rel-L2 1.637e-01, worst single frame 3.969e-01 at frame 142, 43.55% of decoded
bytes differing.** Same code, same box, same seed.

I had claimed "bit-identical by construction". That was true of the cached K/V —
they are literally the fill step's own tensors — and **false of the last frame's
own kernels**, which is exactly the surface TASK §4 warned about. An
out-of-distribution probe (`runs/.../probe_ulp_scope.py`) exposed it in seconds
where the real workload showed nothing: 7/10 steps exact, max|Δ| up to 1.819e-02
≈ one fp16 ULP at magnitude 16-32.

Hooking every submodule (`runs/.../ulp-origin.json`) named the culprit
unambiguously — with `x_embedder` and `t_embedder` still at exactly 0:

```
FIRST divergence in execution order: external_cond (max|d| 9.537e-07)
```

`DiT.forward` runs `self.external_cond(actions)` — an `nn.Linear(25, 1024)` —
over the whole window, so the full body computes it at M=32 and the incremental
body at M=1. Different cuBLAS kernels, and a K=25 reduction they do not always
round the same way. Real action vectors are sparse, so their reductions are
insensitive to accumulation order — which is why the real workload hid it for
36 frames and then diverged.

**Fix:** cache `external_cond(actions)[:, -1:]` from the fill step, at a fixed
address, exactly like the K/V. The action window is invariant within a frame
(the reuse key proves it every call), so this is memoization, not approximation.
Result: every synthetic scale went 7/10 → **10/10 bit-identical**, an 81-step
sweep over 9 seeds found **no divergence at all**, and the 200-frame gate went
1.637e-01 → **0.000e+00**.

The bar was never widened. Recorded as
`recipes/feedback-rollout-gate-length-must-match-production.md`.

## 8. Design notes / hazards handled

- **Reuse is keyed, never assumed.** `x_curr[:, :-1]`, `t[:, :-1]` and the whole
  action window are compared for exact equality; the three reductions are `&`-ed
  on device and read back with ONE `bool()` (one drain, not three). Any mismatch
  refills. NaN compares unequal → fails safe. Dispatch counters (`fill`/`incr`/
  `bypass`) are asserted in the tests so a never-reused cache cannot masquerade
  as a win.
- **`is_causal=False` in the incremental body is not a relaxation** — it *is* the
  last row of the causal mask. `is_causal=True` with `q_len=1` would mask
  everything but position 0 (torch aligns top-left).
- **Two captures, one set of buffers.** K/V buffers are allocated eagerly outside
  both captures (asserted against `is_current_stream_capturing`) and refilled in
  place at fixed addresses, so neither graph's private pool owns memory the other
  reads. Both are cached per `(variant, negative_control)` key alongside the
  shadows, or a re-enable would leave a replayed graph reading freed memory.
- **`(B, 1, C, H, W)` return is contract-safe.** The frozen rollout folds `v`
  into `x_start` against `alphas_cumprod[t]` of shape `(B,T,1,1,1)` and keeps
  only `x_pred[:, -1:]`, so a one-frame `v` broadcasts to identical per-element
  arithmetic at the only index written back.
- **Rotary phase.** The incremental query/key are rotated with row `T-1` of the
  full frequency table; `apply_rotary_emb` is elementwise per position, so this
  is bit-identical to rotating the whole sequence and slicing (pinned by
  `test_rotary_last_row_equals_the_full_table_last_row`).

## 9. Variants kept (each with a VERDICT docstring)

| variant | verdict |
|---|---|
| `graph` | **WIN, default-ON** — const_tables + pointwise + context K/V cache + two captures |
| `graph_nocontext` | baseline (not a candidate) — the tip this task was dispatched against; the A/B baseline arm |
| `eager` / `const_tables` / `graph_base` / `pointwise` / `compile` | unchanged from the tip |

Kill switch `OMOE_OASIS_CONTEXT=0` restores `graph_nocontext` behaviour exactly.

## 10. Recipes consulted

- **`per-call-orchestration-cache-fixed-contract` — HELD.** Its prescription
  (key the cache on an exact equality test of the invariant inputs; rebuild on
  mismatch) is implemented verbatim and is what makes the reuse safe. Its
  *caution* — "don't expect >2% unless orchestration dominates" — did not bound
  this case, and the qualification is worth recording: there the cached thing was
  orchestration metadata (masks, layouts) whose share was ~1.5%; here it is the
  model's own intermediate state, whose share is 87.2%.
- **`iterative-denoise-graph-replay` — HELD.** Fixed-address persistent
  read-buffers refilled in place, captured once and replayed. Its "capture ONE
  graph" failure-mode needed qualification: two graphs are safe when the shared
  buffers are allocated eagerly outside both private pools.
- **`autoregressive-rollout-compounds-fusion-drift` — HELD**, and it earned its
  keep. It is why I read the worst-single-frame stage rather than the trajectory
  norm, why I went looking for a non-bit-identical surface after a green gate,
  and why I did not widen the bar when I found one. Its mechanism (a per-op
  rounding difference is an initial-condition perturbation, not a fixed error)
  predicted the 200-frame failure exactly.
- **`growing-window-ramp-cost-is-first-touch` — HELD.** It predicted that adding
  a `T=1` shape family needs both ladders prewarmed; `--warmup 2` with the
  bench's global prewarm, and ramp reported separately (287.22 → 289.15, not
  averaged into the metric).
- **`adarms-modulation-table-precompute` — NOT_APPLICABLE.** TASK §3 offered it
  as the cheaper fallback if the K/V cache proved too invasive. It did not, and
  the K/V cache *subsumes* it: in the incremental body the adaLN heads run at
  M=1, so the context's modulation columns are never computed at all rather than
  tabled. What remains — the last frame's own adaLN — is genuinely per-step
  (`t_last` moves 999→99), and its other input (the action window) changes every
  frame, so a per-frame 10-row table would cost what it saves.

## 11. Judge

**MERGED (WIN, default-ON).** 3.13× on the primary metric against a 5% bar, at
rel-L2 0.000e+00 verified at the declared production length, guard-clean, with a
kill switch and a negative control that still convicts.

New ideas observed but **not** self-dispatched (manager's call whether to
register them): the incremental body is now occupancy-bound at ~3.4 µs across
867 kernels for 2.96 ms of work, so the next lever on this cell is kernel-count
/ fusion on the `T=1` body specifically — a regime where the ANTI recipe's
feedback-drift objection is weaker, because 9 of every 10 steps' arithmetic no
longer touches the context at all. The ramp (289 ms/frame, 30 of 200 frames) is
also now 7.3× the saturated cost and untouched by this work.

TASK-DONE oasis-context-frame-redundant-recompute

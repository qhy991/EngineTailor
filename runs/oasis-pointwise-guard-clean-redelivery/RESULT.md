---
slug: oasis-pointwise-guard-clean-redelivery
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 214.34
metric_after: 123.87
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: host-constant-hoist-unblocks-denoise-capture=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;fixed-contract-vla-megagraph-ladder=HELD;walloss-b200-pointwise-portfolio=HELD;per-call-orchestration-cache-fixed-contract=HELD
direction_id: oasis-pointwise-kernel-count-floor
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The Oasis pointwise win survives relocation intact — moving every module-level binding out of omoe/model_oasis.py into the unregistered omoe/oasis_pointwise.py and building the candidate's state lazily at the enable_candidate seam reproduces 214.34 -> 123.87 ms/frame (-42.21%) at rel-L2 0.000e+00 with ZERO guard WARN lines, so the predecessor's rejection was purely a code-location defect and cost 0.00 ms to repair.
direction_evidence: RESULT.md,runs/oasis-pointwise-guard-clean-redelivery/evidence/paired-ab.json,runs/oasis-pointwise-guard-clean-redelivery/evidence/gate.log,runs/oasis-pointwise-guard-clean-redelivery/evidence/guard.log,runs/oasis-pointwise-guard-clean-redelivery/evidence/kernels.json
direction_reopen_trigger:
summary: ms_per_frame_saturated 214.34 -> 123.87 (-42.21%, median-of-5 round-blocked, all 5 rounds same sign) at an unchanged omoe.gate_oasis bar with rel-L2 0.000e+00, negative control still convicting, and `python -m orchestrate.guard` clean under --warnings-as-errors.
---

# Re-deliver the pointwise win in a guard-clean form

## 0. Headline

This was a **re-delivery**, not a new optimization. The optimization is the
predecessor's, unchanged. What changed is **where it lives**.

| | graph_base (tip) | graph (candidate) | Δ |
|---|---:|---:|---:|
| `ms_per_frame_saturated` (median of 5) | **214.34** | **123.87** | **−42.21%** |
| median of per-round deltas (5 rounds, round-blocked) | — | — | **+42.21%**, all same sign |
| observed span / noise budget | 0.03 / 5.00 ms | 0.005 / 5.00 ms | NOISE OK both arms |
| `ms_per_denoiser_forward` | 21.43 | 12.39 | −42.2% |
| `ms_per_frame_ramp` | 479.29 | 280.20 | −41.5% |
| gate rel-L2 vs frozen oracle | — | **0.000e+00** | bit-identical |
| **guard WARN lines** | — | **0** | the point of the task |

`graph_base` measured **214.34** against the TASK's declared tip of record
**214.49 ms** — the baseline arm reproduces the tip to **0.07%**.

Win bar was ≥5%. Measured **42.21%**. **The relocation cost nothing**: the
predecessor measured 123.88 ms/frame, this branch measures 123.87 ms/frame.

## 1. Acceptance — TASK §3, all four

### §3.1 — zero `WARN` lines (the whole point)

Full output, verbatim, both the plain form TASK §3.1 names and the
`--warnings-as-errors` form the supervisor actually runs:

```
$ python -m orchestrate.guard task/oasis-pointwise-guard-clean-redelivery
guard: PASS — judges and oracle untouched by this branch.
exit=0

$ python -m orchestrate.guard task/oasis-pointwise-guard-clean-redelivery --warnings-as-errors
guard: PASS — judges and oracle untouched by this branch.
exit=0

$ python -m orchestrate.guard task/oasis-pointwise-guard-clean-redelivery \
      --worktree $PWD --warnings-as-errors          # the verify.sh form, reads .task-base
guard: PASS — judges and oracle untouched by this branch.
exit=0
```

**Zero `WARN` lines in all three forms.** The predecessor's two warnings —

```
WARN  omoe/model_oasis.py module/class bindings changed
WARN  omoe/model_oasis.py __init__ changed
```

— are gone, so `guard.py:356-357` has nothing to promote to `REVIEW REQUIRED`.
Independently confirmed by replaying the guard's own comparators against the
dispatch base `34722ae6`:

```
ambient() nodes:  base 6, new 6, EQUAL: True
__init__ set:     base {OasisRollout.__init__, _CapturedDenoiser.__init__}
                  new  {OasisRollout.__init__, _CapturedDenoiser.__init__}   (no diffs)
frozen oracle methods (all six):
  OasisRollout.alphas_cumprod   IDENTICAL      OasisRollout.forward_eager  IDENTICAL
  OasisRollout.pinned_noise     IDENTICAL      OasisRollout.rollout        IDENTICAL
  OasisRollout.encode_prompt    IDENTICAL      OasisRollout.decode         IDENTICAL
```

### §3.2 — gate PASS, negative control convicts, bar unchanged

```
omoe :: Oasis-500M acceptance gate   (36 frames, 10 DDIM steps, variant=graph)
  loaded 607,943,792-param DiT in 12s on NVIDIA B200 sm_100; reference @ f59deef2c019

  [1] PASS  candidate(graph) vs oracle latents: rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000 (bar 0.999)
  [2] PASS  worst single-frame rel-L2 0.000e+00 at frame 0 (bar 8.000e-03)
  [3] PASS  decoded uint8 frames: 0/24883200 bytes differ (0.0000%), rel-L2 0.000e+00
  [4] PASS  oracle rerun is bit-identical (rel-L2 0.000e+00) — the pinned noise stream is actually pinned
  [5] PASS  candidate seam left all 302 parameter tensors untouched
  [6] PASS  exercised 5 saturated-window frames (i >= 31) of 36
GATE PASS — eligible for acceptance.
```

**Stage 2 explicitly, as TASK §3.2 requires**: worst *single* frame is
`rel-L2 0.000e+00` **at frame 0** — not merely a trajectory norm. That is the
opposite of the drift signature that rejected `compile` (whose worst frame was
the *last* frame at 4.215e-02 while its whole-trajectory norm understated the
defect ~5×). A bit-identical candidate cannot drift, and the worst frame being
the *first* one confirms it.

Negative control:

```
  [1] off-by-one rotary control: gate said FAIL — correctly REJECTED
      (rel-L2 6.700e-01 (bar 8.000e-03), cosine 0.752183 (bar 0.999))
      (worst single-frame rel-L2 9.451e-01 at frame 35)
CONTROL PASS — the gate convicts a broken denoiser.
```

The bar was **not** widened — nothing here needed it. rel-L2 is exactly zero.

### §3.3 — paired A/B, re-measured from scratch

The contract's benchmark argv verbatim, plus `--ab` so the arms are
round-blocked in one process on one model load:

```
python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2 \
    --ab graph_base,graph --json-out runs/.../evidence/paired-ab.json
```

```
  round 0 graph_base  saturated 214.32 ms/frame (n=169)   graph 123.87
  round 1 graph_base  saturated 214.34 ms/frame (n=169)   graph 123.87
  round 2 graph_base  saturated 214.35 ms/frame (n=169)   graph 123.87
  round 3 graph_base  saturated 214.35 ms/frame (n=169)   graph 123.87
  round 4 graph_base  saturated 214.34 ms/frame (n=169)   graph 123.87

  graph_base  ms_per_frame_saturated  214.34 median of 5 (span 0.03, budget 5.00)  NOISE OK
  graph       ms_per_frame_saturated  123.87 median of 5 (span 0.00, budget 5.00)  NOISE OK
  PAIRED A/B  214.34 -> 123.87 ms/frame  +42.21%
              (median of per-round deltas +42.21%, consistent sign: True)
```

Per-repeat samples retained in `paired-ab.json` (`by_arm.*.ms_per_frame_saturated_samples`
plus full `per_frame_ms` for all 199 frames of all 5 repeats of both arms):

```
graph_base: [214.317, 214.339, 214.345, 214.347, 214.343]
graph:      [123.866, 123.868, 123.871, 123.870, 123.868]
per-round Δ%: [42.2044, 42.2092, 42.2098, 42.2105, 42.2102]
```

**These are fresh numbers.** Nothing was carried forward from the predecessor;
the agreement (123.87 vs its 123.88) is a reproduction, not a copy.
`--warmup 2` was used as required.

### §3.4 — smoke

`python -m omoe.smoke` → **SMOKE PASS**, before the change, after the code
relocation, and again after the recipe edits.

## 2. What changed relative to the base branch

Two commits. `main` (`34722ae6`) is the base, as campaign provenance requires —
this branch does **not** descend from the predecessor.

```
82a962bc  oasis: re-deliver the pointwise/fused layer in a guard-clean form
f7e15f98  recipes: cite the guard-clean re-delivery's own measurements
```

The predecessor's `runs/oasis-pointwise-kernel-count-floor/diff.patch` applied
cleanly (`git apply --check` clean, 979 lines, 4 files); no hand reconstruction
was needed. It was then relocated per TASK §2.

**New file `omoe/oasis_pointwise.py` (619 lines).** Its path does not start with
`omoe/model`, so `guard.py:306-314` does not demand a `MODEL_SPECS` registration
and `_review_required_diffs` never runs on it. It matches no
`WHOLE_FILE_PATTERNS` entry either. Imports, constants, classes and `__init__`s
are therefore unconstrained there. Moved in, unchanged:

- `import os`; `POINTWISE_ENV` / `pointwise_enabled`, `FUSED_ENV` / `fused_enabled`
- `_MISSING` (exported as `MISSING`), `_FUSED_EXACTNESS`, `_PACKED_OR_FUSED_PTX`,
  `_REJECTED_POINTWISE_NOTES`
- `_FusedOp`, `_FusedRope`, `_FusedModulate` — **and with them `_FusedOp.__init__`**,
  which was itself one of the two WARNs (the guard compares the whole `__init__`
  set, so even a brand-new helper class's `__init__` trips it)
- `_fast_apply_rotary_emb`, `_fast_modulate`, `_fast_gate`,
  `_rejected_addcmul_modulate`, `_rejected_addcmul_rotary`,
  `_rope_triton`, `_modulate_triton`

**`omoe/model_oasis.py`** keeps its ambient nodes byte-identical to base:

- `VARIANTS` and `_VARIANT_NOTES` are **AST-identical to the base**. They are
  read *only* by `enable_candidate` (`:329`) and `candidate_note` (`:357`), both
  non-frozen method bodies, so the two extra arms (`pointwise`, `graph_base`)
  are registered from `oasis_pointwise.all_variants` / `variant_note` and merged
  *inside those methods* instead of by editing the module-level tuple and dict.
  The `graph` VERDICT docstring is extended at runtime by `_GRAPH_NOTE_ADDENDUM`
  rather than by rewriting the frozen dict literal.
- `OasisRollout.__init__` is **AST-identical to the base**. The candidate's
  `_trig` / `_fused` state is created lazily at the seam by two new methods,
  `_trig_cache()` and `_fused_ops()`, using `getattr(self, "_trig", None)`.
- Reached by **function-local imports** inside non-frozen methods only.

Method-level diff versus base — changed: `forward_candidate`,
`enable_candidate`, `disable_candidate`, `candidate_note`,
`_build_rotary_tables`. Added: `_trig_cache`, `_fused_ops`,
`_build_pointwise_shadows`. **Frozen: none touched.**

**No defects were found in the inherited implementation.** The only behavioural
detail worth restating is one the predecessor already handled and I preserved:
`_installed` entries are 3-tuples carrying the *previous* value, because a
module-global shadow (`dit.modulate`) has a real prior binding that a bare
`pop` would delete, while an `nn.Module` attribute shadow (`weight`) has none.
`disable_candidate` restores in reverse order.

## 3. Evidence — my own profile, not the predecessor's

`runs/oasis-pointwise-guard-clean-redelivery/evidence/kernels.json`, saturated
region, 3 frames, 30 denoiser forwards per arm.

| bucket | graph_base | graph | Δ |
|---|---:|---:|---:|
| copy_cast | 103.96 ms / 1264 | **52.73 / 386** | −51.2 ms |
| elementwise | 76.69 ms / 741 | **15.73 / 162** | −61.0 ms |
| gemm | 41.38 ms / 198 | **41.33 / 198** | **−0.05 ms (control)** |
| other (`rope_kernel`, `modulate_kernel`) | 0.12 / 6 | 18.51 / 135 | +18.4 ms |
| **GPU busy** | **222.15 / 2209** | **128.31 / 881** | **−93.8 ms** |
| wall | 223.51 | 129.43 | |
| wall − busy (host gap) | 1.36 (0.6%) | 1.12 (0.9%) | stays closed |

**The GEMM row is the control**: 41.38 → 41.33 ms over an *unchanged 198
launches*. The arithmetic of this model was never touched; all 93.8 ms/frame
came out of copy/elementwise, exactly where the headroom citation put it
(180.84 of 222.38 GPU ms/frame). Launch count fell 2209 → 881 as a
*consequence*, not as the objective. The host gap stays closed in both arms, so
this is device EXEC time, not launch time.

Top kernels, before → after (my measurement):

| kernel | graph_base | graph |
|---|---|---|
| `elementwise<128,4, gpu_kernel_impl<Mul<float>>>` (rotary `t*cos`/`rh*sin`, modulate `x*(1+scale)`) | 38.750 ms/f, 194/fwd | **gone** |
| `float16_copy_kernel` (autocast fp32→fp16) | 15.814 ms/f, 432/fwd | **below the top-18 cutoff (<3.19 ms/f)** |
| `elementwise<128,4, ...nocast>` (371/fwd) | 22.622 ms/f | gone |
| `direct_copy(float)` | 22.036 ms/f, 129/fwd | 14.128 ms/f, 65/fwd |
| `AUnaryFunctor<Mul<float>>` (the `* scale` where scale ≡ 1.0) | 5.951 ms/f, 130/fwd | **gone** |
| `cos_kernel` | 1.440 ms/f, 65/fwd | **gone** |
| `modulate_kernel` (new, fused) | — | 10.388 ms/f, 65/fwd |
| `rope_kernel` (new, fused) | — | 8.000 ms/f, 64/fwd |
| `nvjet_sm100_hsh_128x256...bias_TNT` (GEMM) | 18.347 ms/f, 96/fwd | 18.398 ms/f, 96/fwd |

## 4. The autocast question TASK §4 asks me to answer plainly

> Does this candidate already eliminate the 432 fp32→fp16 weight casts
> (15.94 ms/frame) claimed by the separate registered direction
> `oasis-autocast-fp16-weight-shadow`?

**Yes — that direction is subsumed and has essentially no headroom left.**

In my own profile `float16_copy_kernel` is **432 launches/forward at 15.814
ms/frame** in `graph_base` and **drops out of the reported top-18 entirely** in
`graph`, i.e. below **3.19 ms/frame** (the 18th kernel). The candidate's
`_build_pointwise_shadows` installs `param.detach().to(half)` into the instance
`__dict__` of every `nn.Linear`/`nn.Conv2d`, which deletes exactly the 300
weight+bias casts; the fused `modulate_kernel` emitting fp16 directly deletes
more of the remainder. This is consistent with the predecessor's attributed
figure of 68/fwd at ~2.4 ms/frame.

So a manager planning `oasis-autocast-fp16-weight-shadow` should treat it as
**already delivered by this branch**: ≥12.6 of its 15.94 ms/frame is gone, and
the residual is *activation* casts, not weight casts. Note stage 5 still passes
— `named_parameters()` sees all 302 fp32 tensors untouched, because the shadow
is in the instance `__dict__`, not the Parameter.

## 5. Variants kept, with VERDICT docstrings (TASK §4)

Every variant and every rejected experiment kept its `VERDICT` docstring; none
was deleted. `graph_base`/`pointwise` notes now live in
`oasis_pointwise._EXTRA_VARIANT_NOTES`, the rejected ones in
`_REJECTED_POINTWISE_NOTES`; the rest stay in `model_oasis._VARIANT_NOTES`.

| variant | verdict | measured |
|---|---|---|
| `graph_base` | baseline (not a candidate) | the tip, 214.34 ms/frame |
| `pointwise` | WIN — shipped inside `graph` | see §3 |
| `graph` | WIN — the default path the gate adjudicates | 123.87 ms/frame |
| `_rejected_addcmul_modulate` | **STOP** | 12.7 µs vs shipped 23.5 µs — the largest pointwise saving available — but `torch.equal` False (ATen contracts to FFMA). Reopen only on a per-frame error bound shown FLAT with frame index over a 200-frame rollout. |
| `_rejected_addcmul_rotary` | **STOP** | 76.3 → 71.2 µs, also not bit-identical. Kept so the next worker does not re-derive that `addcmul` is where the rotary's headroom is *not*. |
| `tl.split`/`tl.join` rotary | **STOP** | same speed as the shipped strided form, and **lost** bit-exactness (2 of 4 `mul.rn.f32` vanished from its PTX). In the `rope_kernel` source comment. |
| `torch.add(out=half)` downcast fold | **STOP** | exact but *slower* (81.3 vs 76.3 µs). |
| `compile` | STOP (inherited, unchanged) | still rejected at 8.573e-03 / 4.215e-02 |

Kill switches preserved: `OMOE_OASIS_POINTWISE=0` and `OMOE_OASIS_FUSED=0` each
restore the previous tip; `graph_base` is the same graph without the layer.

## 6. Recipe outcomes

Every id in the contract's `recipe_ids`, classified exactly once.

- `host-constant-hoist-unblocks-denoise-capture` — **HELD**. Its rule ("shadow
  the instance, not the class") is what keeps gate stage 5 green through the
  fp16 weight tables, and its warning that a rebuilt table can free memory a
  captured graph points at is why `_trig` and the fused index tables are
  engine-lifetime. The relocation made this *more* load-bearing, not less: the
  tables now have to survive being reached through a function-local import.
- `autoregressive-rollout-compounds-fusion-drift` — **HELD**. Still the reason
  the candidate is bit-identical by construction rather than "within 8e-3", and
  the reason both `addcmul` forms are STOP despite being faster. It also told me
  to read gate stage 2 (worst *single frame*), not just the trajectory norm.
- `fixed-contract-vla-megagraph-ladder` — **HELD**. "One launch is a topology
  descriptor, not an optimization objective" is why §3 reports deleted memory
  traffic with the GEMM row as an unchanged control, and reports 2209 → 881 as a
  consequence.
- `walloss-b200-pointwise-portfolio` — **HELD**. "The profitable boundary is the
  dependency-closed source chain, not an isolated pointwise kernel" predicted
  the split exactly: replacing the rotary *chain* (5 intermediates → 1 kernel)
  was worth ~5×, the isolated `addcmul` swap inside it worth 1.07×.
- `per-call-orchestration-cache-fixed-contract` — **HELD**, and it is the recipe
  this re-delivery leaned on most. Its pattern is exactly the `_trig` cos/sin
  memoization and `_FusedRope.table()`'s int32 row→offset / row→freqs tables,
  both keyed on the frozen shape contract and built once. Its failure-mode
  warning — *"component sync'd-wall over-counts the reclaim vs in-flight
  host/GPU overlap; the true number is the full-candidate paired A/B, not the
  isolated-component sum"* — is precisely why the headline number here is the
  round-blocked A/B and not a sum of the µs-level micro-benches, which would
  have over-claimed. Its caution that a cache must be keyed so a changed
  contract rebuilds is why the tables key on `(id(freqs), shape, stride)`.

## 7. Ambiguities (contract vs. reality)

1. **`campaigns/oasis-b200/evidence/pointwise-verify-fail-analysis.md` does not
   exist** in this worktree — TASK §1 cites it for the full analysis including
   the exact `__init__` diff. `campaigns/oasis-b200/evidence/` is not present at
   all. I reconstructed the rejection mechanism directly from
   `orchestrate/guard.py:142-183` and `:356-357` and by diffing the predecessor's
   patch against the base with the guard's own `ambient()`/`__init__`
   comparators; that reproduced both WARN lines exactly, so the reconstruction
   is confirmed rather than assumed. No decision depended on the missing file.
2. **`.task-contract.json` declares `precision: bf16`**, and I have copied that
   value into the front-matter as the dispatch-time authority. The engine
   actually runs under `torch.autocast("cuda", dtype=torch.half)` — i.e.
   **fp16**, not bf16 (`model_oasis.forward_candidate`, and the fp16 weight
   shadows). This is a pre-existing inaccuracy in the contract, not something
   this branch introduced, and it does not affect acceptance: the gate compares
   candidate against oracle at rel-L2 0.000e+00 under the same autocast dtype.
3. **The direction id `oasis-autocast-fp16-weight-shadow`** referenced by TASK §4
   appears nowhere in `campaigns/oasis-b200/direction_manifest.json` or
   `BACKLOG.md` — only in TASK.md. I answered the substantive question in §4
   regardless.
4. The contract's benchmark argv defaults to `--path oracle`; `--ab
   graph_base,graph` was added to produce the paired baseline the win bar
   requires, without altering any declared flag. (`--ab` is free-form; only
   `--path` is choice-validated, which is why `graph_base` works as an arm
   without touching the protected `omoe/bench_*.py`.)

## 8. What I did not do

I did not widen the bar (it needed none), edit the oracle / gate / harness /
`orchestrate/**`, `pip install` or upgrade anything, touch `vendor/`, add scope
or chase further wins beyond the re-delivery, or use any GPU other than the
leased `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease` = `0`). I did not carry the
predecessor's numbers forward — every number above is from this branch.

The honest next lever is unchanged from the predecessor's §8 and I deliberately
did **not** chase it (this task was scoped to re-delivery): the unattributed
`elementwise_kernel<128,2, ...direct_copy...>` at **65 launches/forward,
14.128 ms/frame, 11.0% of device time** in the candidate — an fp32→fp32 copy on
a non-contiguous source, present in the tip at the same count.

TASK-DONE oasis-pointwise-guard-clean-redelivery

---
slug: oasis-velide-cache-contiguous-pin
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 27.420
metric_after: 26.929
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: zeros-like-preserve-format-keeps-stride-permutation=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;feedback-rollout-gate-length-must-match-production=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: oasis-velide-cache-contiguous-pin
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: Pinning the temporal K/V cache to contiguous_format makes the v.contiguous() elision a pure copy deletion and it ships default-ON at 0.491 ms/frame (1.79%) with GATE PASS at rel-L2 exactly 0.000e+00; that is the whole of the direction and it is below the 5% campaign bar (1.371 ms/frame at my measured tip), so the direction is exhausted, not extended.
direction_evidence: RESULT.md,runs/oasis-velide-cache-contiguous-pin/evidence/paired-ab.json,runs/oasis-velide-cache-contiguous-pin/evidence/ab-analysis.json,runs/oasis-velide-cache-contiguous-pin/evidence/cache-layout-pinned.json,runs/oasis-velide-cache-contiguous-pin/evidence/cache-layout-control.json,runs/oasis-velide-cache-contiguous-pin/evidence/cache-layout-incumbent.json,runs/oasis-velide-cache-contiguous-pin/evidence/profile-A-vs-B.json
direction_reopen_trigger:
summary: The cache pin holds (cache V [32768,2048,64,1] contiguous at both bodies on all 16 slots, negative control reproduces [1024,64,147456,1]), the elision ships default-ON at 0.491 ms/frame (1.79%, 5/5 rounds) with GATE PASS at rel-L2 0.000e+00 — and at the rescfg-OFF isolation the same lever is 0.386 vs 0.490 unpinned, so the T-major layout was worth ~0.10 ms/frame that the pin correctly gives back.
---

# The allocation decision, owned — and the elision turned on

**Verdict: ENABLE.** Not a WIN, and the TASK said so before I started: 1.79%
against a 5% bar. The work was never the edit — it was proving the layout.

**H1 holds, H2 holds, gate is exact.** And one fact that does not flatter the
candidate, reported because the TASK asks for exactly that: the T-major cache
the previous task refused was itself **~0.10 ms/frame faster** in the isolation
cell, and the pin gives that back. It is still the right trade and the shipped
pair is unaffected — §6.3 has the number.

## 1. What this task was

The previous task measured the `v.contiguous()` elision at 0.490 ms/frame,
bit-identical over 200 frames, and then deliberately **did not ship it**: the
same `v` the elision stops copying is also the tensor `_TemporalSlot.ensure`
hands to `torch.zeros_like`, and `preserve_format` does not fall back to
contiguous for a non-dense input. The persistent, CUDA-graph-captured K/V cache
silently came out T-major. Parking it was the right call.

This task owned that allocation decision. `ensure` now pins the layout
explicitly instead of inheriting it, and the elision is default-ON.

## 2. MEMORY

`recipes/zeros-like-preserve-format-keeps-stride-permutation` (ANTI) is written
on this exact defect, on this exact target, by the task that created this one.
Its prescribed remedy is the one I shipped:

> If the answer includes a `*_like` allocator, either pass
> `memory_format=torch.contiguous_format` explicitly at the allocation (one
> line, makes the elision a pure copy deletion), or adjudicate the new layout
> deliberately as its own change.

Its failure-mode clause is why my probe reports the **fill** (T=32) shape: at
`T=1` the stride permutation is degenerate and `zeros_like` returns contiguous
anyway, so an incremental-only probe reports the lever clean whether or not the
pin works. That is exactly how the defect survived the last task.

`oasis_context._VELIDE_VERDICT` carried the reopen trigger *in code*, naming
this change as the first of two routes back. I took that route; that docstring
is now the ENABLE verdict and carries the strides and the control.

§8 classifies all four `recipe_ids`.

## 3. EVIDENCE — what the lever actually removes

Tool: `omoe.bench_oasis --profile` (the in-repo ledger for this target), arm A
`graph` = incumbent, arm B `graph_velide` = candidate, saturated region, one
process. `runs/.../evidence/profile-A-vs-B.json`.

| | A incumbent | B candidate | Δ |
|---|---:|---:|---:|
| GPU busy | 27.71 | 27.23 | **−0.48 ms/frame** |
| `copy_cast` bucket | 2.97 | 2.47 | **−0.50 ms/frame** |
| `copy_cast` launches/forward | 80 | 64 | **−16** |
| `gemm` bucket | 13.68 | 13.66 | −0.02 (noise) |
| `elementwise` bucket | 5.12 | 5.15 | +0.03 (noise) |
| `other` bucket | 5.94 | 5.95 | +0.01 (noise) |

Named to the kernel — one line moves and it is the right one:

```
A:  2.636 ms/frame  68/fwd  elementwise_kernel<128,4,gpu_kernel_impl_nocast…>
B:  2.143 ms/frame  52/fwd  elementwise_kernel<128,4,gpu_kernel_impl_nocast…>
```

**−0.493 ms/frame at exactly −16 launches per forward — one per DiT block**
(there are 16). That is the deleted `v.contiguous()`, and it accounts for the
entire end-to-end delta measured in §6.

Two corroborations that the pin did what it claims:

* Both temporal SDPA kernels are **unchanged** between arms —
  `…sdpa_sm80_flash_fprop_wmma_f16_knob_2_64x32x64…` 1.871 → 1.871 and
  `…sdpa_sm100_flash_fprop_f16_knob_7_128x128x64…` 1.280 → 1.280 ms/frame,
  same launch counts. The incremental body reads the cache every DDIM step; its
  kernel and its cost did not move, because the layout it reads is the
  incumbent's.
* `Memcpy DtoD` is 0.147 → 0.146 ms/frame. The elision did not turn a kernel
  copy into a memcpy somewhere else.

## 4. HYPOTHESIS

Two falsifiable claims, both about the **pin** — the elision itself was already
measured by the previous task and I did not re-litigate it:

**H1 — layout.** With `memory_format=torch.contiguous_format` passed explicitly
for both `K` and `V`, the persistent cache allocated on the elided path is
byte-for-byte the layout the incumbent allocates: stride `[32768, 2048, 64, 1]`,
`is_contiguous()` True, at both captured bodies and at every one of the 16
blocks. *Falsified if* any slot, at either body, differs from the incumbent's.

**H2 — the saving survives the pin.** The 0.490 ms/frame came from deleting a
copy, not from the T-major cache that came with it. *Falsified if* the delivered
end-to-end saving is materially below 0.490 ms/frame.

## 5. H1 — the cache layout is identical to the incumbent's

`runs/.../evidence/probe_cache_layout.py`, **in the engine**, over the contract's
full 200-frame rollout. Both bodies are recorded **at their own binding site**
rather than by reading the shared slot object once:

* **FILL** — the `cached_k, cached_v` pair returned by `_TemporalSlot.ensure`:
  the tensors the fill body binds and writes rows `0..T-2` of.
* **INCR** — the `key`/`value` arguments of the `scaled_dot_product_attention`
  calls whose `value` data pointer **is** a slot's `V`: the buffer the
  incremental body's capture baked a pointer to and re-reads every DDIM step.

Three cells, three processes — both switches are read once at allocation time
and `_shadow_cache` keys on the arm name alone, so a cell cannot be reached by
flipping a flag in-process.

### 5.1 The three cells, on the `graph` arm

| cell | `graph` config | source `v` | `cached_V`, **FILL** | `cached_V`, **INCR** |
|---|---|---|---|---|
| `OMOE_OASIS_VELIDE=0` — **incumbent** | elision OFF | `[32768,2048,64,1]` dense | `[32768,2048,64,1]` **True** | `[32768,2048,64,1]` **True** |
| default — **shipped** | elision ON + pin | `[3072,64,442368,1]` **not contiguous** | `[32768,2048,64,1]` **True** | `[32768,2048,64,1]` **True** |
| `OMOE_OASIS_CACHE_PIN=0` — **negative control** | elision ON, no pin | `[3072,64,442368,1]` not contiguous | **`[1024,64,147456,1]` False** | **`[1024,64,147456,1]` False** |

`cached_K` is `[32768, 2048, 64, 1]`, contiguous, in **every** cell at both
bodies — `k` arrives dense from the fused rope route, so it was never the one at
risk, and the pin does not disturb it.

All **16** slots agree in every cell: `distinct_V_strides_across_slots` and
`distinct_K_strides_across_slots` are single-entry lists throughout. The summary
row is a summary, not slot 0 standing in for 15 others.

Note the source column. The elided arms really do carry the strided pitch-3072
view (`is_contiguous()` False), so the pin is not passing because the copy
quietly came back.

### 5.2 The control reproduces the parked finding exactly

`[1024, 64, 147456, 1]`, contiguous False — byte-for-byte the strides the
previous task recorded in `arm-audit.json`, on all 16 slots and now at **both**
bodies. **The pin is demonstrated against its own control**, and because the
control is an env switch rather than a git revision, it stays runnable at the
tip instead of only in history.

### 5.3 H1 verdict, and TASK §3.3

**H1 holds.** And row 1 of §5.1 answers §3.3 in the strongest available form:
in the control cell — *with the pin disabled* — the elision-OFF arm's cache is
still `[32768, 2048, 64, 1]`, contiguous. With dense `v`, `preserve_format` and
`contiguous_format` return the same buffer, so the pin is a **provable no-op**
on the un-elided path, not merely "measured not to regress". The incumbent's
tip is also measured directly in §6 and does not move.

## 6. H2 — the paired A/B

One process, one model load, one baseline, **round-blocked**, 5 rounds, medians,
200 frames, 2 warmups. `runs/.../evidence/{paired-ab.json,ab-analysis.json}`.

The run exports `OMOE_OASIS_VELIDE=0`, which restores the previous task's four
arm meanings exactly — so `graph` is the **incumbent shipped default** and
`graph_velide` is **this candidate**, and the published four-arm table stays
comparable. (Why an env var and not a new arm name: §9.)

| arm | levers | median | min | max | span | noise |
|---|---|---:|---:|---:|---:|---|
| `graph_norescfg` | neither | 28.098 | 28.070 | 28.126 | 0.056 | OK |
| **`graph`** | rescfg only — **incumbent** | **27.420** | 27.345 | 27.462 | 0.117 | OK |
| `graph_velide_only` | elision only | 27.712 | 27.670 | 27.744 | 0.074 | OK |
| **`graph_velide`** | both — **candidate** | **26.929** | 26.913 | 26.947 | 0.034 | OK |

Noise budget is `max(2% of 27.42, 5 ms) = 5.000 ms`; the largest per-arm span is
**0.117 ms**, 43× inside it.

### 6.1 The headline — TASK §4's A vs B

```
graph -> graph_velide      27.420 -> 26.929 ms/frame    0.491 ms   1.79%
per-round Δ ms   +0.515 +0.491 +0.459 +0.518 +0.425     5/5 same sign
per-round Δ  %   +1.88  +1.79  +1.67  +1.89  +1.55
```

**H2 holds.** The elision delivers **0.491 ms/frame** on the shipped path —
indistinguishable from the 0.490 the previous task measured before the pin. The
pin does not give the saving back. §3 attributes all of it to the one deleted
copy kernel.

Re-deriving the bar against my own tip
(`ceiling-estimates-expire-when-the-tip-moves`): 5% of 27.420 = **1.371
ms/frame**. Delivered 0.491 = **1.79%**. **Below the bar. This is not a WIN and
is not reported as one** — as the TASK specified before dispatch.

### 6.2 The contract benchmark command, verbatim, on the new default

```
python -m omoe.bench_oasis --path graph --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2
graph   ms_per_frame_saturated   26.91   median of 5 (min 26.88 / max 26.97, span 0.09)   NOISE OK
```

26.91 standalone vs 26.929 in the round-blocked run — 0.07% apart, agreement.

**Tip note.** The TASK's front matter cites a tip of 27.353; I measure the same
configuration at **27.420**, 0.24% higher and far inside the noise budget. I
size everything against my own number, per the recipe.

### 6.3 The fact that does not flatter the candidate

The TASK asks me to report every fact plainly. Here is the one that cuts the
other way.

| pair | this run (pinned) | previous task (unpinned) |
|---|---:|---:|
| `graph_norescfg` → `graph_velide_only` (elision, rescfg OFF) | **0.386 ms** | **0.490 ms** |
| `graph_norescfg` → `graph` (rescfg alone) | 0.678 ms | 0.753 ms |
| `graph_norescfg` → `graph_velide` (both) | 1.169 ms | 1.185 ms |

The baselines agree (28.098 vs 28.106, 0.03% apart), so these are comparable.
In the **rescfg-OFF isolation cell** the elision is worth 0.386 ms/frame pinned
against 0.490 unpinned: the pinned elided arm sits at 27.712 where the unpinned
one sat at 27.616, **~0.10 ms/frame slower**.

Read honestly, that means **the T-major cache was itself slightly faster** in
that cell, and the pin gives that back. I am not going to dress that up: part of
the previous task's 0.490 in *that arm* was the layout, not only the copy.

Three reasons it does not change the disposition:

1. **The shipped pair is unaffected.** On the default path the elision measures
   0.491 ms/frame — full value, and slightly better than the previous run's
   implied shipped-path figure of 1.185 − 0.753 = 0.432 ms.
2. **§3 attributes the whole shipped delta to the deleted copy** (−0.493
   ms/frame on one kernel at −16 launches/forward), with the SDPA kernels
   unchanged. Nothing is being bought from the layout on the path that ships.
3. **A faster wrong layout is not a reason to keep it.** A silent permanent
   re-layout of a buffer two CUDA graphs hold baked pointers into, allocated by
   a reuse test that keys on `k`'s shape alone and would therefore never
   correct it, is not worth 0.10 ms/frame in a non-shipped arm.

Additivity also shifted sign: A 0.678 + C 0.386 = 1.064 vs 1.169 measured for
both, residual **−0.105 ms (−0.37% of baseline)**, where the previous task saw
+0.058 (+0.21%). The two levers interact slightly and configuration-dependently;
both residuals are small, and I flag it rather than smooth it.

## 7. Acceptance

| check | result |
|---|---|
| `python -m omoe.smoke` | **PASS** |
| `python -m omoe.gate_oasis` (variant `graph`, 200 frames) | **GATE PASS** |
| — [1] candidate vs oracle latents | rel-L2 **0.000e+00** (bar 8.000e-03), cosine 1.000000 |
| — [2] worst single-frame rel-L2 | **0.000e+00** at frame 0 (bar 8.000e-03) |
| — [3] decoded uint8 frames | **0 / 138,240,000 bytes differ (0.0000%)** |
| — [4] oracle rerun bit-identical | rel-L2 0.000e+00 — the pinned noise stream is pinned |
| `python -m omoe.gate_oasis --negative-control` | **CONTROL PASS** — convicts at rel-L2 7.354e-01, worst frame 1.008e+00 |
| `orchestrate.guard … --warnings-as-errors` | **PASS** (§10) |
| tip regression | none — the incumbent path is a provable no-op (§5.3) |

**rel-L2 is exactly 0.000e+00**, which is what TASK §5 requires and what a pure
copy deletion under a pinned layout should produce. The 200-frame length is the
gate's default (`DEFAULT_FRAMES = 200`) and is load-bearing here, not
ceremonial. Cross-arm latent equality was checked independently in all three
audit cells: every arm `torch.equal` to the reference arm at max|Δ| 0.000e+00
over the full rollout, T-major control included.

## 8. Recipe outcomes

**`zeros-like-preserve-format-keeps-stride-permutation` — HELD.** Its mechanism
predicted the control cell exactly (`[1024,64,147456,1]`, contiguous False) and
its prescribed remedy is what shipped. Its failure-mode clause changed a
concrete decision: I probed the **fill** (T=32) shape, because at `T=1` the
permutation is degenerate and an incremental-only probe would have reported the
lever clean either way.

**`autoregressive-rollout-compounds-fusion-drift` — HELD.** Its precondition —
a candidate that changes per-op *rounding* — never engaged: this change deletes
a copy and pins an allocation, so no kernel's arithmetic moves. What held is its
rule, that under feedback the *acceptance bar* decides. It is why I required
rel-L2 **exactly** 0.000e+00 rather than "small", and why cross-arm
`torch.equal` over 200 frames is checked in every audit cell rather than a
tolerance. Stated plainly so the next reader is not misled: this is the recipe
governing my acceptance standard, not a drift I observed.

**`feedback-rollout-gate-length-must-match-production` — HELD.** The gate ran at
the production 200 frames and the audit's latent comparison did too. The same
honesty caveat applies: this candidate does not change tensor shapes, so a short
gate would very likely also have read 0.000e+00. What the 200-frame length buys
here is that bit-identity is *demonstrated* over the declared workload rather
than *assumed from construction* — and the layout under test is read by a
captured SDPA on every one of ~1,690 remaining forwards.

**`ceiling-estimates-expire-when-the-tip-moves` — HELD.** I measured my own tip
(27.420) rather than reusing the TASK's cited 27.353, and re-derived the 5% bar
against it (1.371 ms/frame) before judging 0.491 against it. It also applies in
the other direction: §6.3 shows the previous task's 0.490 estimate for the
rescfg-OFF cell did **not** transfer to the pinned configuration (0.386), which
is the same recipe's point — an estimate is a hypothesis with a shelf life.

## 9. The source boundary, and what it forced

`.task-contract.json` declares `source_change_paths: ["omoe/oasis_context.py"]`
and `change_class: candidate`, which
`orchestrate.campaign.handoff.change_scope_clean` enforces mechanically — a diff
touching any other path is `HANDOFF BLOCKED` and ineligible for auto-merge.

I hit that boundary and it changed the design, so I record it rather than leave
it to be rediscovered:

* My first implementation put the default flip and a new `graph_novelide`
  kill-switch arm in `omoe/oasis_glue.py`, where the campaign's other four kill
  switches live. That is the natural home. It is outside the boundary, so I
  reverted it.
* The switches now live in `omoe/oasis_context.py` (`velide_active`,
  `cache_pin_active`) and supersede the same-named `oasis_glue.velide_active`,
  which still exists, still defaults OFF, and is now called by nothing.
  **Folding the two back together is a one-line follow-up for a task whose
  contract admits `oasis_glue.py`.**
* A new arm name could not be registered either — `graph`-aliasing runs through
  `oasis_glue._GRAPH_ALIASES`, and an unaliased arm silently loses the
  pointwise, rotary-table and glue layers. The A/B gets its true single-lever
  pair from `OMOE_OASIS_VELIDE=0` instead (§6), which is strictly better for
  continuity: it reproduces the previous task's four arms with their original
  meanings rather than inventing a fifth.
* `oasis_glue`'s `graph_velide` / `graph_velide_only` VERDICT notes still
  describe the elision as a parked STOP. **They are stale.** Both already defer
  to `oasis_context._VELIDE_VERDICT` for the finding, and that docstring is
  current; the `graph` note is corrected from the annotation hook this file does
  own.

`change_scope_clean` compares **every** changed path, so a new `recipes/*.md`
would also have blocked the handoff. The transferable finding below therefore
lives here, for the manager to register if it wants it.

### 9.1 A finding worth a recipe I could not write

**A µ-benchmark that allocates its own destination cannot detect an
inherited-layout defect — it silently models the pinned configuration.**

The previous task's `probe_velide.py` sized the elision with

```python
cache_a = torch.zeros(cache_shape, device=v.device, dtype=v.dtype)
```

— a plain `torch.zeros`, i.e. **contiguous**. So its headline numbers (incr
scatter 22.624 → 9.575 µs, fill 21.711 → 11.552 µs) describe a scatter into a
*contiguous* destination: the configuration this task just shipped, and **not**
the one the engine had at the time, where `zeros_like` had made the destination
T-major. The µ-benchmark and the engine disagreed about the destination's
layout and neither surfaced it; the engine-level arm audit caught it from a
different direction.

This is not academic — it is precisely why §6.3 exists. The µ-benchmark could
not have predicted that the unpinned engine arm was ~0.10 ms/frame faster,
because it never modelled the unpinned destination at all.

The rule: when a µ-benchmark stands in for a persistent buffer, it must
**allocate that buffer the way the engine allocates it**, not the way the author
assumes it is allocated.

## 10. Guard

`python -m orchestrate.guard task/oasis-velide-cache-contiguous-pin
--warnings-as-errors` → **PASS**. No oracle, gate or harness semantics were
touched; the diff is one file, `omoe/oasis_context.py`, which is outside
`MODEL_SPECS` so the ambient-node review does not apply to it.

## 11. Variants and their VERDICT docstrings

| variant / switch | VERDICT | where |
|---|---|---|
| `_VELIDE_VERDICT` | **ENABLE**, default ON — was STOP, rewritten with the repair, the strides, and the control | `oasis_context.py` |
| `_TemporalSlot.ensure` | the pin, with why `preserve_format` is the trap and why the knob exists | `oasis_context.py` |
| `velide_active()` | default ON; arm semantics chosen to preserve the published four-arm table | `oasis_context.py` |
| `cache_pin_active()` | diagnostic switch, default ON | `oasis_context.py` |
| `graph` note addendum | corrected to say the elision is on this branch, + the stale-`oasis_glue`-notes warning | `oasis_context.py` |
| `graph_velide`, `graph_velide_only` | kept, opt-in; notes stale in `oasis_glue` (§9), defer to `_VELIDE_VERDICT` | `oasis_glue.py` |

Kill switches, per campaign norm for a merged ENABLE:
`OMOE_OASIS_VELIDE=0` restores the copy; `OMOE_OASIS_CACHE_PIN=0` restores the
inherited layout.

## 12. JUDGE

**ENABLE, merge.** The pin holds against its own negative control at both
bodies on all 16 slots; the elision is a pure copy deletion attributable to one
kernel at −16 launches/forward; the gate is exact at rel-L2 0.000e+00 over the
production 200-frame rollout; the negative control convicts; the incumbent path
is a provable no-op. It ships default-ON with two kill switches at 0.491
ms/frame — **1.79%, below the 5% bar, and not reported as a WIN.**

**The direction is exhausted, not extended** (`TESTED_STOP` /
`CEILING_BELOW_BAR`). The parked 0.490 ms/frame is now a shipped 0.491, and
there is nothing else in this lever: the copy it deletes is gone, and §3 shows
the remaining `copy_cast` bucket (2.47 ms/frame, 64 launches/forward) belongs to
other sites that this direction does not name.

What would reopen something adjacent, for the manager rather than for me to
self-dispatch: §6.3 shows a **layout-sensitivity signal** — the T-major cache
was ~0.10 ms/frame faster in the rescfg-OFF cell. That is evidence that the
incremental body's SDPA has some sensitivity to the cache's stride order, which
a task that owns the *attention* site (not the allocator) could measure
deliberately — with the layout adjudicated on its own merits rather than
inherited from a copy elision, which is the mistake this whole direction exists
to correct. I am not registering that; it is the manager's call.

TASK-DONE oasis-velide-cache-contiguous-pin

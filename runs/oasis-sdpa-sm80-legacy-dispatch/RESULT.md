---
slug: oasis-sdpa-sm80-legacy-dispatch
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 32.46
metric_after: 30.74
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: sdpa-layout-dispatch=DID_NOT_HOLD;attn-backend-gputime-under-graph=HELD;autoregressive-rollout-compounds-fusion-drift=HELD;feedback-rollout-gate-length-must-match-production=HELD;growing-window-ramp-cost-is-first-touch=HELD
direction_id: oasis-sdpa-sm80-legacy-dispatch
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Replacing the legacy sm_80 cuDNN temporal attention is worth a real +5.30% e2e (32.46 -> 30.74 ms/frame, temporal site 3.02 -> 1.20 ms/frame) but no bit-identical route to it exists — every torch.equal SDPA arm IS the incumbent cuDNN kernel — and the only faster route, a correct Triton pair, fails omoe.gate_oasis at 200 frames with rel-L2 4.296e-01 against an 8.000e-03 bar.
direction_evidence: RESULT.md,runs/oasis-sdpa-sm80-legacy-dispatch/paired-ab.json,runs/oasis-sdpa-sm80-legacy-dispatch/gate-fastattn-200f.log,runs/oasis-sdpa-sm80-legacy-dispatch/backend-probe.json,runs/oasis-sdpa-sm80-legacy-dispatch/triton-verify.json
direction_reopen_trigger:
summary: Temporal sm_80 dispatch is real headroom (+5.30% e2e, 1.72 ms/frame, consistent sign 5/5) but unreachable at the current bar — bit-identical <=> same cuDNN kernel <=> same time, and the Triton candidate that wins the latency bar fails the 200-frame gate at rel-L2 4.296e-01 (worst frame 6.526e-01 at 126/200, 73.06% of decoded bytes differ); default path untouched and re-gated at 0.000e+00.
---

# STOP — the sm_80 temporal dispatch is real headroom behind a razor that does not move

**Verdict in one line:** the lever works and is worth **+5.30%**, and it is
still a STOP, because on this target *being different from the oracle* costs
more than *being slow* — and no bit-identical route to the speedup exists.

This was task 6 of 6 and the last of the campaign budget. One candidate was
built. It cleared the latency bar and failed the acceptance bar.

---

## 1. What was already established (TASK §2), and one correction

TASK §2 supplied the site mapping, which I re-confirmed rather than re-derived:
the sm_80 cuDNN kernel serves the **temporal** site in both saturated bodies,
sm_100 serves the **spatial** site, and the two sm_80 sites are 3.01 ms/frame.
My in-graph ledger reproduces that exactly (3.0157 ms/frame). Confirmed.

**One correction to the headroom citation, which changed how I attacked this.**
The citation sizes the opportunity as "the sm_80 kernel does the *tiny* temporal
attention in 208.2 µs/forward while sm_100 does the much larger 144x144 spatial
attention in 106.6 µs — 1.95x the cost for far less work." That comparison is
not sound, because the two sites do not move comparable bytes:

| site (incremental body) | shape | K+V bytes / forward | µs / forward | GB/s |
|---|---|---:|---:|---:|
| temporal (sm_80) | 2304 pairs x (q=1, kv=32, d=64) | **301.99 MB** | 208.2 | ~1450 |
| spatial (sm_100) | 16 pairs x (144x144, d=64) | **14.16 MB** | 106.6 | ~133 |

The temporal attention is tiny in FLOPs and **21x larger in bytes**. It is a
streaming K/V read, and at ~1.45 TB/s it was already running at roughly **11x
the effective bandwidth** of the sm_100 spatial kernel it was being unfavourably
compared against. The site is worth attacking, but not for the stated reason,
and the real ceiling is far smaller than "1.95x for less work" implies.

---

## 2. Evidence — the dispatcher was enumerated before any kernel was written

`sdpa-layout-dispatch` (WIN) says layout decides dispatch and the fallback is
silent, so the first move was to measure every torch SDPA backend x layout at
both body shapes rather than assume one.
(`runs/oasis-sdpa-sm80-legacy-dispatch/backend-probe.json`; profiler self-device
kernel time, which is what transfers under graph replay.)

**`incr` body — q=1, kv=32, non-causal (144 launches/frame):**

| arm | kernel that fired | kernel µs | bit-identical |
|---|---|---:|---|
| **default / cudnn** | `sdpa_sm80_..._knob_2_64x32x64` | **12.37** | **yes (incumbent)** |
| default, batch folded into heads | *same sm_80 kernel* | 12.40 | yes |
| mem-efficient | `fmha_cutlassF_f16_aligned_64x64_rf_sm80` | 25.84 | no (4.9e-04) |
| flash | `pytorch_flash::flash_fwd_kernel` | 46.01 | no (2.4e-04) |

**`fill` body — q=kv=32, causal (16 launches/frame):**

| arm | kernel that fired | kernel µs | bit-identical |
|---|---|---:|---|
| **default / cudnn** | `sdpa_sm80_..._knob_6_128x64x64` | **68.97** | **yes (incumbent)** |
| mem-efficient | `fmha_cutlassF_f16_aligned_64x64_rf_sm80` | 27.38 | no (2.0e-03) |
| flash | `pytorch_flash::flash_fwd_kernel` | 48.65 | no (9.8e-04) |

Two findings decided the task:

1. **Every bit-identical arm *is* the incumbent cuDNN kernel.** Folding the
   144-token batch axis into the head axis — attention is independent per
   (batch, head) pair, so this is a pure view on contiguous tensors and the same
   per-pair problem — did **not** change dispatch or time. Naming
   `CUDNN_ATTENTION` explicitly did not either. So on this target
   **bit-identical ⟺ same kernel ⟺ same time**: there is no free lunch through
   the dispatcher, and TASK §3's preferred "feed it a layout that dispatches to
   `pytorch_flash`" route does not exist as a *bit-identical* option.
2. **At the incremental shape the legacy sm_80 kernel is already the FASTEST
   backend available** (12.37 µs vs 25.84 and 46.01). The premise that a legacy
   kernel is obviously leaving time on the table holds only for the `fill` body.

So the only remaining lever was a kernel with a different reduction order.

---

## 3. Hypothesis (falsifiable)

> A hand-written Triton attention for the two saturated temporal bodies recovers
> ≥1.48 ms/frame of the 3.02 ms/frame sm_80 exposure, and — despite not being
> bit-identical — stays inside the 8.000e-03 rel-L2 bar over the full 200-frame
> rollout.

**First half confirmed. Second half falsified, by 54x.**

---

## 4. The candidate

`omoe/oasis_temporal_attn.py` — one program per (batch, head) pair (or a small
tile of pairs) that streams K/V once and keeps the whole 32-row window in
registers; no `triton.autotune`, because the config must be fixed before CUDA
graph capture. Reached from `oasis_context._temporal_forward`, selected by the
new `graph_fastattn` variant, resolved **once at shadow-build time** (the choice
must be identical on a graph's warmup and its capture or replay re-issues the
wrong kernel). The default `graph` path is untouched.

**The kernels are correct, not merely close.** Checked against a float64
reference rather than against cuDNN — agreeing with cuDNN proves nothing if both
are wrong the same way (`triton-verify.json`):

| body | incumbent rel-err vs float64 | Triton rel-err vs float64 |
|---|---:|---:|
| `fill` | 4.178e-04 | 5.118e-04 |
| `incr` | 3.492e-04 | **2.906e-04** (Triton is *more* accurate) |

That last row is the whole problem in miniature: on the incremental body the
candidate is **closer to the true answer than the incumbent is**, and the gate
does not care, because the gate measures agreement with the *eager oracle*, not
agreement with truth.

---

## 5. Measured result — mechanism visible (TASK §4)

Round-blocked, median of 5, one process, `--warmup 2`, every arm prewarmed
(`growing-window-ramp-cost-is-first-touch`); saturated region only (169 frames
of 200), ramp reported separately, never averaged in.

### Per-body attention kernels, in-graph (TASK §4's explicit ask)

| kernel | body | site | ms/frame BEFORE | ms/frame AFTER |
|---|---|---|---:|---:|
| `sdpa_sm80_..._knob_6_128x64x64` | `fill` | temporal | 1.1417 | — (gone) |
| `_fill_attn` (Triton) | `fill` | temporal | — | **0.1233** |
| `sdpa_sm80_..._knob_2_64x32x64` | `incr` | temporal | 1.8741 | — (gone) |
| `_incr_attn` (Triton) | `incr` | temporal | — | **1.0767** |
| `sdpa_sm100_..._knob_7_128x128x64` | both | spatial | 1.2758 | 1.2815 (untouched) |
| | | **temporal total** | **3.0157** | **1.2000** |

Backend that actually fired, asserted not assumed (`LAST_DISPATCH`):
`{"fill": "triton _fill_attn", "incr": "triton _incr_attn pair_tile=8"}`.

### End to end

```
graph          ms_per_frame_saturated  32.46  median of 5 (min 32.46 / max 32.48, span 0.02, budget 5.00)  NOISE OK
graph_fastattn ms_per_frame_saturated  30.74  median of 5 (min 30.00 / max 30.77, span 0.77, budget 5.00)  NOISE OK
PAIRED A/B  graph -> graph_fastattn  32.46 -> 30.74 ms/frame  +5.30%
            (median of per-round deltas +5.32%, consistent sign: True)
```

GPU busy 30.303 → 28.435 ms/frame (−1.868), against a temporal-site kernel
saving of −1.816 ms/frame. **The device ledger and the wall agree**, so the win
is real device work removed, not a host-gap artifact.

*Absolute-tip note:* the recorded tip is 29.53 ms/frame (`fc74eb89`); this
session's box measured `graph` at 32.46. The A/B is same-session and paired, so
the **+5.30%** is the valid quantity; the absolute 1.72 ms/frame also exceeds
the 1.48 ms bar as written.

**The latency win bar was met. The candidate is still not a WIN**, because a
WIN requires `GATE PASS` and the gate is the only acceptance authority.

---

## 6. Why it is a STOP — the 200-frame gate

```
python -m omoe.gate_oasis --variant=graph_fastattn        (200 frames)

  [1] FAIL  candidate(graph_fastattn) vs oracle latents: rel-L2 4.296e-01
            (bar 8.000e-03), cosine 0.910838 (bar 0.999)
  [2] FAIL  worst single-frame rel-L2 6.526e-01 at frame 126 (bar 8.000e-03)
  [3] FAIL  decoded uint8 frames: 101003031/138240000 bytes differ (73.0635%)
  [4] PASS  oracle rerun is bit-identical — the pinned noise stream is pinned
  [5] PASS  candidate seam left all 302 parameter tensors untouched
  [6] PASS  exercised 169 saturated-window frames (i >= 31) of 200
GATE FAIL — not a win.
```

54x over the bar, and **the worst frame is at 126 of 200** — the compounding
signature, not a fixed error. This is exactly what
`autoregressive-rollout-compounds-fusion-drift` (ANTI, written on this target)
predicts: frame `i`'s latent is frame `i+1`'s initial condition, so a per-step
rounding difference is an initial-condition perturbation with ~2,000 forwards
left to grow in. A 9.537e-07 single-op difference already reached 1.637e-01 on
this target; a genuine kernel-level difference never had a chance.

An early 40-frame probe read rel-L2 **1.154e-02** — already over the bar, and
37x smaller than the 200-frame number, with the worst frame (126) lying beyond a
40-frame gate entirely. `feedback-rollout-gate-length-must-match-production`
held in both directions: the short probe was a cheap early warning, and it was
**not** an acceptance result.

**Default path re-gated, no regression:**

```
python -m omoe.gate_oasis                                 (200 frames, variant=graph)
  [1] PASS  rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000
  [2] PASS  worst single-frame rel-L2 0.000e+00 at frame 0
  [3] PASS  decoded uint8 frames: 0/138240000 bytes differ (0.0000%)
GATE PASS — eligible for acceptance.
```

**The gate still convicts, and the bar was not touched:**

```
python -m omoe.gate_oasis --negative-control               (200 frames)
  [1] off-by-one rotary control: gate said FAIL — correctly REJECTED
      rel-L2 7.354e-01 (bar 8.000e-03), cosine 0.715705 (bar 0.999)
      worst single-frame rel-L2 1.008e+00 at frame 52
CONTROL PASS — the gate convicts a broken denoiser.
```

`REL_L2_BAR` remains 8.000e-03 and `COSINE_BAR` 0.999 — `omoe/gate_oasis.py` is
whole-file protected and was not touched. Note the candidate's 4.296e-01 is the
same order as the deliberately-broken control's 7.354e-01: this is not a
marginal miss that a slightly wider bar would absorb.

---

## 7. The measurement that was nearly wrong, and the check that now prevents it

The **first** A/B on this candidate read **−28.03%** — round-blocked, median of
5, NOISE OK, consistent sign in all 5 rounds. It was a clean measurement of the
wrong engine: `graph_fastattn` had been registered in four of the five layer
tuples that compose the tip and was missing from `GLUE_VARIANTS`, so the
candidate arm was really `graph_noglue + my kernel` — a baseline this campaign
had separately measured at 39.38 vs 29.53.

Nothing in the timing distribution could reveal this. The **launch profile**
could, immediately: a candidate that replaces one kernel cannot change the launch
count, and the invalid run showed 6186 vs **9076** launches/frame with the
`copy_cast` bucket at 2.99 vs **14.39** ms/frame. After the fix both arms show
6186 launches/frame and matching non-attention buckets.

`assert_arms_differ_only_at_attention` in `omoe/oasis_temporal_attn.py` is that
check, kept so the next worker on this stack gets it for free. Both logs are
retained (`paired-ab-INVALID-noglue.log`, `paired-ab.log`) — recipe
`layered-variant-stack-arm-registration`.

*Honest limitation of that helper as run here:* the bench artifact stores only
the **top 18** kernels, and run against a truncated list the checker reports
three tail entries (`Memcpy DtoD`, an `index_elementwise_kernel`, an
`elementwise_kernel<128,2>`, ~0.13 ms/frame each) that are simply swapping
across the cut, not real differences. The load-bearing evidence that the arms
match is the **identical 6186 launches/frame** and the matching `copy_cast`
(2.99 / 2.98) and `elementwise` (5.24 / 5.23) buckets. Run the helper on a full
per-kernel list, not a top-N one — noted in the recipe.

---

## 8. Acceptance

```
python -m omoe.smoke                                       -> SMOKE PASS
python -m orchestrate.guard task/oasis-sdpa-sm80-legacy-dispatch --warnings-as-errors
                                                           -> guard: PASS  (0 WARN lines)
python -m omoe.gate_oasis                                  -> GATE PASS   (rel-L2 0.000e+00)
python -m omoe.gate_oasis --negative-control               -> CONTROL PASS
python -m omoe.gate_oasis --variant=graph_fastattn         -> GATE FAIL   (rel-L2 4.296e-01)  <- the finding
python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5 \
        --warmup 2 --ab graph,graph_fastattn --profile --profile-at saturated
```

*Contract-command note.* `.task-contract.json` pins
`python -m omoe.bench_oasis --num-frames 200 --ddim-steps 10 --repeats 5
--warmup 2`, whose `--path` defaults to `oracle` (the eager reference, ~600
ms/frame) and which cannot express a paired A/B. TASK §5 additionally requires
"round-blocked, median of 5", which is the `--ab` form. I ran the contract's
workload arguments verbatim and added `--ab graph,graph_fastattn` to satisfy the
round-blocking requirement — the same resolution the previously merged
`oasis-incremental-body-kernel-count-floor` used (`--ab graph_noglue,graph`).
Recording the ambiguity as the worker prompt asks.

Guard output verbatim:

```
guard: PASS — judges and oracle untouched by this branch.
```

---

## 9. Recipes consulted

| recipe | outcome | what it changed here |
|---|---|---|
| `sdpa-layout-dispatch` | **DID_NOT_HOLD** | its *discipline* (enumerate backends, print which fired, never assume) was decisive and I kept it — but its *lever* failed: folding the batch axis into the head axis, a pure view, changed neither dispatch nor time. Layout did not decide dispatch here; shape did. |
| `attn-backend-gputime-under-graph` | **HELD** | forced every claim onto CUDA-event/profiler kernel time. My eager-loop microbenchmark projected a 1.38 ms/frame saving; the in-graph ledger measured 1.82. The eager number was wrong in the *optimistic-for-the-incumbent* direction (L2-resident K/V), so the recipe's "settle it under the graph" rule mattered in both directions. |
| `autoregressive-rollout-compounds-fusion-drift` | **HELD** | predicted the outcome exactly: worst frame late (126/200), whole-trajectory norm understating the per-frame damage (4.296e-01 vs 6.526e-01). |
| `feedback-rollout-gate-length-must-match-production` | **HELD** | 40-frame probe 1.154e-02 vs 200-frame 4.296e-01, worst frame beyond any short gate. Used the short run as an early warning only; acceptance was taken at 200. |
| `growing-window-ramp-cost-is-first-touch` | **HELD** | `--warmup 2`, every arm prewarmed in-process, saturated region (169 frames) reported alone; ramp/sat 8.29x kept separate. |

New recipes drafted: `legacy-sdpa-dispatch-is-not-free-headroom` (ANTI),
`layered-variant-stack-arm-registration` (CONDITIONAL).

---

## 10. Variants kept

`graph_fastattn` — kept, **env-gated OFF**, not on the default path, with its
`VERDICT` docstring in `omoe/oasis_temporal_attn.py` (REJECTED; the measured
+5.30% and the gate number are recorded there). `OMOE_OASIS_TEMPORAL_ATTN=0`
forces the incumbent SDPA even if the arm is selected.

## 11. What would reopen this

Not a better kernel — the kernel already wins. Reopen only if the **acceptance
standard** changes:

1. **The gate stops being whole-trajectory latent agreement against an eager
   oracle.** A perceptual / decoded-frame bar, or any metric tolerant of a
   different-but-equally-correct reduction order, admits a ready **+5.30%**
   today; the code is on this branch and passes smoke and guard.
2. **The oracle is redefined to use these kernels**, making bit-identity
   measurable against them instead of against cuDNN.
3. Someone finds an SDPA formulation that is `torch.equal` to
   `sdpa_sm80_..._knob_2` *and* faster. My enumeration says every bit-identical
   arm is that same kernel, so this would need a cuDNN/driver change, not a
   layout trick.

What will **not** reopen it: a more accurate kernel. On the incremental body
this candidate is already more accurate than the incumbent and the gate rejected
it anyway — accuracy is not the axis the bar measures.

## 12. Discovered, not self-dispatched

Reported for the manager, not acted on: the `fill` temporal body alone is
1.14 ms/frame served by a kernel a Triton pass does in 0.12 (**9.3x**), i.e.
~3.5% of the tip sitting in one kernel. It is blocked by the same razor. It is
also the site where a *bit-identical* opportunity is most plausible, because
unlike the incremental body its shape (q=kv=32, causal) is a shape cuDNN has
many kernels for — a cuDNN-internal knob/heuristic override that keeps the same
arithmetic was not explored here and is not something I should self-dispatch.

TASK-DONE oasis-sdpa-sm80-legacy-dispatch

---
slug: oasis-outofgraph-capture-and-t-hoist
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 27.0483
metric_after: 26.7364
metric_direction: lower
sla_target:
metric_level: L2
cell: oasis-b200
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: host-constant-hoist-unblocks-denoise-capture=DID_NOT_HOLD;captured-body-hoist-armed-slot-value-keyed=HELD;autoregressive-rollout-compounds-fusion-drift=NOT_APPLICABLE;single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: oasis-outofgraph-capture-and-t-hoist
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Both TASK levers are dead as specified and the region still moved 1.153% bit-identically, by a third route the TASK's framing excludes. Lever 1 is UNREACHABLE: the t/t_next build is inside OasisRollout.rollout, which orchestrate/guard.py:80-87 freezes AST-identical, and the guard's own _frozen_diffs convicts a one-line semantics-preserving edit to it; its stated exactness requirement is also unmeetable, because the incumbent t is a slice of a history-length tensor and takes 169 distinct strides over the rollout against a hoist's one (values match 1690/1690, stride 10/1690); and it is worth 0.0570 ms/frame DEVICE only (0.21%), not the launches-plus-host-cost the TASK expected, because its host cost is already on the hidden side of the drain. Lever 2 is BLOCKED or DOMINATED: the F1->F0 segment is not lexically reachable (no worker-owned statement exists between the two forward calls), and every operand the reachable segments consume moves -- x_curr 488 distinct addresses over 1690 saturated calls, t 171, actions 169, the adaLN table 24 per 80 frames. What DOES move the region is position, not capture: a device->host drain the guard forbids weakening splits each step into a hidden side (the GPU still owes 2.5 ms of replay) and an exposed side (the drain returns with the GPU idle by definition), and the exposed side costs 10-20 us of host per op. Moving the captured body's three input copy_s and the adaLN row copy across that drain -- same kernels, same operands, same relative stream order -- cuts the exposed window 0.7811 -> 0.3310 ms/frame and the wall 27.0483 -> 26.7364 (+1.153%, 5/5 rounds same sign) at rel-L2 exactly 0.000e+00, WHILE ADDING 34 launches per frame (5630 -> 5664, profiler-confirmed). The single-lever arms show why this must be measured as a composition: the row pre-stage ALONE reads -0.259% with disagreeing per-round signs, and only pays (+0.373%, 5/5) once the copy pre-stage has shortened the window. Floor: 0.2238 of the remaining 0.3310 ms/frame is the one graph.replay() the predicate genuinely gates, and ~16-17 us/step of it is host re-entry after a blocking wait that merely migrates to whatever op is now first (22.8 us in situ vs 5.3 us standalone)."
direction_evidence: RESULT.md,runs/oasis-outofgraph-capture-and-t-hoist/evidence/ab-4arm.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/host-attribution-graph.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/host-attribution-graph_nostage.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/launch-ledger.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/prestage-verify.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/lever1-t-hoist.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/capture-reachability.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/replay-floor.json,runs/oasis-outofgraph-capture-and-t-hoist/evidence/gate.txt,runs/oasis-outofgraph-capture-and-t-hoist/evidence/gate-negative-control.txt
direction_reopen_trigger:
summary: "Both TASK levers are unreachable or dominated on measured evidence; the region moved anyway by pre-staging two launches across the reuse-key drain -- 27.0483 -> 26.7364 ms/frame (+1.153%, 5/5 same sign) at rel-L2 0.000e+00, with launches/frame RISING 5630 -> 5664."
---

# Position, not count: 34 more launches per frame and 1.153% faster

## 0. Acceptance (TASK §5)

| check | result |
|---|---|
| `python -m omoe.smoke` | **SMOKE PASS** |
| `python -m omoe.gate_oasis` | **GATE PASS**, rel-L2 **0.000e+00**, cosine 1.000000, worst single-frame 0.000e+00, **0/138,240,000 decoded bytes differ**, 169 saturated frames of 200 |
| `python -m omoe.gate_oasis --negative-control` | **CONTROL PASS** — convicts at rel-L2 7.354e-01, worst frame 1.008e+00 |
| `python -m orchestrate.guard task/oasis-outofgraph-capture-and-t-hoist --warnings-as-errors` | **PASS** — judges and oracle untouched, zero warnings |
| default-ON with a kill switch | `OMOE_OASIS_PRESTAGE=0`, `OMOE_OASIS_ROWSTAGE=0`, plus arm `graph_nostage` |
| 200-frame gate length | yes — the gate ran at benchmark length (`feedback-rollout-gate-length-must-match-production`) |

The TASK required rel-L2 **exactly** 0.000e+00 and said anything nonzero means
one of the levers is not what it claims. It is 0.000e+00, at production length,
including the decoded uint8 frames.

## 1. Baseline, measured

Contract command on the dispatch base, before any edit:

> **26.98 ms/frame** — median of 5, min 26.91 / max 27.00, span **0.09 ms**
> (budget 5.00), NOISE OK, 169 saturated frames.

The TASK header carries 26.8705. Mine is +0.41%, inside the 2% budget, so this
is agreement — and every number below is sized against **27.0483**, the
same-session A/B baseline arm, not against the inherited figure
(`ceiling-estimates-expire-when-the-tip-moves`). **The 5% WIN bar is 1.352
ms/frame. This result is 0.312 ms/frame and does not claim it.**

---

## 2. The evidence that redirected the task

### 2.1 Where the host gap actually is — and it is not 1.0413 ms/frame

`evidence/host-attribution-*.json` · `evidence/host_attribution.py`

The previous task derived the genuine host gap as a *residual* (wall − device =
1.0413 ms/frame). I measured the same quantity **directly**, with
`perf_counter_ns` stamps at the seams of `ContextRuntime.forward` — 13 stamps
per step, ~0.5 µs/frame of instrument, against the 41 CUDA events per frame at
~9.5 µs each that its own ledger charged +0.3886 ms/frame for.

The measurement rests on one fact about `.item()`: it returns **with the GPU
idle by definition**, because it blocked until everything issued so far had
completed. So host time after the drain is exposed one-for-one on the wall
clock, and host time before it is hidden behind the 2.5 ms replay still running.

| arm A (`graph_nostage`, the tip) | ms/frame | µs/step |
|---|---:|---:|
| **post-drain, incremental steps** (×9) | **0.7202** | 72.87 |
|   three graph-input `copy_`s | 0.3114 | 32.74 |
|   `_serve` → adaLN `select` | 0.2313 | 22.65 |
|   `graph.replay()` | 0.1753 | 16.53 |
| **post-drain, the fill** (×1) | **0.0612** | 61.2 |
| **exposed total** | **0.7811** | |

**The previous task's 1.0413 over-states what a candidate can compete for, and
I can say where the difference went.** Its ledger charged the fill's whole
post-drain tail as gap; `_remember` + `_arm` are issued *behind* the fill's
8.3 ms replay and are hidden — measured **0.3092–0.3262 ms/frame** of hidden
tail, almost exactly the 0.29 discrepancy. I split it out
(`hidden_tail_us`) rather than inheriting it. The attackable budget is
**0.7811 ms/frame = 2.89% of tip**, not 3.88%.

### 2.2 The exposed side costs 2–4× the hidden side, per op

`evidence/replay-floor.json`

| op | in situ, after the drain | the same op standalone-cold |
|---|---:|---:|
| one eager `copy_` | 10.9 µs | 6.54 µs |
| `graph.replay()`, first launch after the drain | 22.83 µs | 5.34 µs |
| `graph.replay()`, later in the window | 16.53 µs | 5.34 µs (hot 3.48) |

This reproduces `captured-body-hoist-armed-slot-value-keyed`'s 8.6–12 µs/op
figure and adds the part that decides the candidate: **the first launching op
after the drain carries a further ~16–17 µs**, and that penalty is host re-entry
after a blocking wait, not launch cost. It does not disappear when you delete
the op — it migrates to whichever op is now first (§4.2).

### 2.3 TASK lever 1 — unreachable, its exactness requirement unmeetable, and worth 0.21%

`evidence/lever1-t-hoist.json` · `evidence/lever1_t_hoist.py`

**Reachability — blocked.** The seven launches are `model_oasis.py:253-264`,
inside `OasisRollout.rollout` (lines 217–290). `orchestrate/guard.py:80-87`
lists that method in `MODEL_SPECS`. I did not assert this from the source
comment; I ran the guard's own `_frozen_diffs` on a one-line, *semantics-
preserving* rewrite of the very line the TASK names (`t_next < 0` →
`t_next.lt(0)`):

> `['omoe/model_oasis.py::OasisRollout.rollout CHANGED']`

The TASK already ruled `x.clone()` out for living inside the frozen oracle
(§3). The `t`/`t_next` build is **three lines above it, in the same function**.
Lever 1 has the blocker the TASK had already accepted for its neighbour.

**Exactness — values pass, stride cannot.** Over a real 200-frame rollout,
1690 saturated `t` tensors: **1690/1690 equal in value and dtype (int64)** to
the hoist. But the TASK's requirement was *"identical dtype **and stride**, at
every step index"*, and the incumbent `t` is `cat(t_ctx, t)[:, start_frame:]` —
a slice of a tensor whose length is the history:

> **169 distinct strides observed. Only 10 of 1690 match a contiguous (32, 1)
> hoist.**

A precomputed table cannot meet that requirement as written. (The differing
stride is on a size-1 leading dim and is semantically inert, so an owner could
relax the clause — but it is the clause the TASK wrote, and it fails.)

**Value — 0.21%, and device-only.** Batched-64 graph replay of the seven-op
build: 7.03 µs at history 32, 7.11 at 116, 7.88 at 199, mean **7.34 µs/step =
0.0734 ms/frame**. The hoisted `index_select` replacement: 1.64 µs/step =
0.0164. **Recoverable: 0.0570 ms/frame = 0.21% of tip.**

> The TASK says lever 1 "removes launches *and* the host cost of issuing them."
> **The second half is wrong, and §2.1 is why.** Those seven launches are issued
> in the `F1→F0` span, which is on the *hidden* side of the drain — the host is
> running under a 2.5 ms replay there. Their host cost is already free. Only
> their device time is on the critical path.

### 2.4 TASK lever 2 — the capture route, blocked or dominated

`evidence/capture-reachability.json`

A CUDA graph bakes pointers; replay is correct only if every operand sits at the
same address with the same shape. Over 1690 saturated calls:

| operand | distinct addresses | distinct shapes |
|---|---:|---:|
| `x_curr` (the rollout's `x.clone()[:, start:]`) | **488** | 1 |
| `t` | **171** | 1 |
| `actions` slice | **169** | 1 |
| `mstack.table` (rebuilt every fill) | **24** per 80 frames | — |

| TASK segment | verdict |
|---|---|
| `F1→F0` DDIM arithmetic + `t`-build + `clone` (0.857 ms/frame) | **not lexically reachable.** Capture is lexical — `capture_begin`/`capture_end` must be issued from worker-owned code. Between two `forward` calls every statement is inside the frozen `rollout`; there is no such point. Independently blocked by `x` growing one frame per iteration. |
| `F0→R0` pre-drain probe | reachable, but reads the three unstable operands above; capturing it needs a copy-in to fixed buffers, which costs the launches it removes — **and it is on the hidden side, so it is worth ≈0 on the wall.** |
| `F0→R0` post-drain `select` | reachable, but `table` moves every frame → re-capture per frame; and it trades 1 eager launch for 1 graph launch. **Strictly dominated** by §3, which deletes it from the exposed window entirely. |

TASK §1 asked me to count graph launches added against eager launches deleted.
For the capture route the count is **+1 graph launch per segment per step for 0
eager launches deleted**, which is why I did not build it.

---

## 3. What I built instead

Same principle the TASK identified — *"only removing launches, or removing the
host cost of issuing them, can move it"* — applied to the half of that sentence
the capture framing skips. **Neither lever removes a launch. Both move one to
the hidden side of the drain.** Bit-identical by construction: same kernels,
same operands, same relative stream order.

`omoe/oasis_context.py::_PRESTAGE_VERDICT` is the full docstring; both levers
are default-ON with a kill switch each.

**Lever B — `OMOE_OASIS_PRESTAGE`, arm `graph_instage_only`.** The captured
incremental body's three graph-input `copy_`s read `x_curr`/`t`/`actions` and
write `incr.static_*`. No op of the reuse-key probe reads `incr.static_*`, so
issuing them before the probe instead of after the drain changes no data
dependency. On a step that turns out to be a fill they are wasted — the fill
uses `full.static_*` and the next incremental step overwrites them.

**Lever C — `OMOE_OASIS_ROWSTAGE`, arm `graph_rowstage_only`.** `select(k)`
copies `table[:, k:k+1]` into the fixed-address row the captured body reads, and
`k` comes out of the drain — so it *looks* undrainable. It is not: `k` is a pure
function of `t`, which is already on the device. `_prestage` computes it there
(`argmax(t_stack == t[:, -1])`) and gathers with `index_select(..., out=row)`.

### 3.1 The guard is untouched, and that is checked three ways

TASK §1's hard constraint. `_matches` is **byte-identical** — the pre-stage runs
*before* it and reads nothing it produces. `same` is computed by the same ops on
the same operands and still packs into the same single drain with `t_last`.
Independently confirmed by the profiler: **host scalar reads are 30/frame in
both arms** (`evidence/launch-ledger.json`). And the host still adjudicates
hit/miss from `row_for(t_last)` exactly as before — the pre-stage only means
there is nothing left to *issue* on a hit.

The one new hazard the design creates is that a `t` outside the table gathers
row 0. It is corrected after the drain by the same `direct()` fallback, and the
razor `captured-body-hoist-armed-slot-value-keyed` demands is run
(`evidence/prestage-verify.json`):

| probe | result |
|---|---|
| all four arms vs arm A, 48-frame rollout | **`torch.equal` True, max\|Δ\| 0.0** |
| pre-staged row vs the `select` it replaces, live | **`torch.equal` True** |
| **forced miss** — every `row_for` forced to −1 | **153/153 corrected, latents still `torch.equal`, max\|Δ\| 0.0** |
| the run after restoring `row_for` | `torch.equal` True (the forcing was reversible) |

The forced-miss test is *louder* under the pre-stage than without it: the wrong
row is already in the buffer the captured body reads, so if `direct()`'s
correction were not stream-ordered ahead of the replay, that run comes back
wrong. It does not.

---

## 4. The measurement (TASK §4)

Round-blocked, **one process, one model load, one baseline**, every arm
pre-warmed before any round, 5 rounds, 200 frames.
`evidence/ab-4arm.json` · `evidence/ab-4arm.txt`

### 4.1 Four arms

| arm | lever | median | min | max | span | Δ vs A | per-round median | all rounds same sign |
|---|---|---:|---:|---:|---:|---:|---:|:--:|
| **A** `graph_nostage` | neither (the tip) | 27.0483 | 27.0097 | 27.1342 | 0.1245 | — | — | — |
| **B** `graph_instage_only` | input copies | 26.8366 | 26.8000 | 26.8848 | 0.0847 | **+0.783%** | +0.776% | **yes (5/5)** |
| **C** `graph_rowstage_only` | row copy | 27.1182 | 27.0655 | 27.1466 | 0.0810 | **−0.259%** | −0.207% | **no (4− / 1+)** |
| **D** `graph` (shipped) | both | **26.7364** | 26.7299 | 26.7610 | **0.0311** | **+1.153%** | +1.078% | **yes (5/5)** |
| B → D | C on top of B | | | | | **+0.373%** | +0.351% | **yes (5/5)** |

Per-round deltas A→D: +1.008, +1.078, +1.176, +1.490, +1.062 %.

**Against the declared noise budget, honestly.** The contract says "2% or 5 ms".
The bench applies the 5 ms span test and all four arms are NOISE OK. Against the
stricter 2% reading, 2% of 27.0483 is 0.541 ms and **the 0.312 ms result is
below it** — I am not going to call 1.153% "outside the noise budget" when the
budget as written is 2%. What I can say is what was measured: the observed
run-to-run span is 0.031–0.125 ms, the paired per-round deltas are all the same
sign for B and D, and D has the *tightest* span of the four arms.

**Lever C alone is not established, and I am reporting it as such.** Four of
five rounds negative, one positive, median −0.259% — and that is the *opposite*
sign from what the exposed-window model predicts for it in isolation (−0.38%,
i.e. faster). It only pays as a composition. A two-arm A/B would have shipped
lever B and thrown lever C away on a real number that is not the number that
matters.

### 4.2 The mechanism, and it closes to 94%

`evidence/host-attribution-graph.json` vs `evidence/host-attribution-graph_nostage.json`

| exposed post-drain window | arm A | arm D |
|---|---:|---:|
| incremental steps (×9) | 72.87 µs | **27.20 µs** |
|   three input `copy_`s | 32.74 | 0 (pre-staged) |
|   `_serve` | 22.65 | 3.85 (host branch only, no launch) |
|   `graph.replay()` | 16.53 | **22.83** |
| the fill (×1) | 61.2 µs | 63.0 µs |
| **ms/frame** | **0.7811** | **0.3310** |

**0.4501 ms/frame of exposed window removed — and 0.312 landed.** The other
0.138 is accounted for, not hand-waved. Device costs, batched-64 graph replay:

| | µs/step |
|---|---:|
| the three input copies | 5.555 |
| `select` (388 KiB `copy_`) | 1.670 |
| lever C's bundle: `eq` 1.35 → `+cast` 2.92 → `+argmax` 5.13, `index_select` 2.34 | **7.459** |

Per incremental step, A → D:

    GPU idle removed    (72.872 − 7.226) − 27.198  = −38.448 µs
    device added        7.459 − 1.670              = + 5.789 µs
                                              net   −32.66 µs
    × 9 steps                                       −0.294 ms/frame  predicted
    measured                                        −0.312 ms/frame

**94% agreement.** And note what §2.2 predicted and the table confirms:
`graph.replay()` got *more expensive* in arm D (16.53 → 22.83 µs) because it is
now the first launching op after the drain. The ~16–17 µs re-entry penalty
migrated; it was never the `select`'s.

### 4.3 The launch ledger — the candidate adds launches and gets faster

`evidence/launch-ledger.json`, profiler over the saturated region:

| | arm A | arm D |
|---|---:|---:|
| launches / frame | **5630** | **5664** |
| host scalar reads / frame | 30 | 30 |

Arm A's 5630 reproduces the previous task's census exactly (5090 in-graph + 540
out-of-graph). The **+34** decomposes exactly:

| | /frame |
|---|---:|
| eager `select` deleted (9 incremental steps) | **−9** |
| lever C's 4 pre-stage ops × 10 steps | +40 |
| 3 incremental input copies wasted on the fill step | +3 |
| **net eager** | **+34** |
| **graph launches added** | **0** |

> **9 eager launches deleted, 43 added, net +34 per frame, and the wall is
> 1.153% shorter.** `captured-body-hoist-armed-slot-value-keyed`'s "each replay
> you add is a launch term you pay" is true only for launches on the *exposed*
> side. Launch position relative to the drain dominates launch count.

---

## 5. What is left, and what would reopen this

Arm D's exposed window is **0.3310 ms/frame (1.22% of tip)**, and **0.2238 of it
is the single `graph.replay()` the predicate genuinely gates**. That one cannot
move: replaying speculatively before the drain would run 2.4 ms of denoiser on a
step that turns out to be a fill, which is exactly what the guard exists to
catch. Of its 22.83 µs, only ~5.3 µs is `cudaGraphLaunch` (measured standalone,
cold); the rest is host re-entry after the blocking wait.

So the remaining ~0.17 ms/frame of re-entry penalty is reachable **only by
removing or restructuring the drain itself**, which TASK §1 places out of scope
as a correctness-contract decision. Per TASK §1 I am reporting it, not doing it.

**Would reopen:** an owner ruling on the reuse-key contract that permits the
`same` predicate to be evaluated without a per-step host drain (e.g. a
device-side conditional dispatch, or amortising the check across a frame with a
proven-safe invariant). That is worth the ~0.17 ms/frame above plus whatever of
lever 1's 0.057 ms/frame device cost a contract change to the frozen `rollout`
would unlock — still ~0.85% total, still far under the 5% bar. **The
bit-identical frontier in this region is now within ~0.33 ms/frame of its floor,
and no route to the 5% bar exists here.**

## 6. Recipes consulted, and what each one changed

| recipe | outcome | the concrete recommendation it changed |
|---|---|---|
| `host-constant-hoist-unblocks-denoise-capture` | **DID_NOT_HOLD** | Its pattern *is* TASK lever 1, and it is unreachable here — the constant is built inside a frozen oracle function (§2.3). Its **sizing rule did hold as a diagnostic**: I counted `aten::_local_scalar_dense` alone, got 30/frame, and used its invariance across arms as the proof that the guard's drain is untouched (§3.1). But the recommendation it produced — hoist it — could not be acted on, and would have been worth 0.21% device-only. |
| `captured-body-hoist-armed-slot-value-keyed` | **HELD** | Its exposed-eager-work accounting is the whole mechanism of this candidate; I re-measured 10.9 µs/op against its 8.6 and extended it with the first-op-after-drain term (§2.2). Its forced-miss razor is run verbatim and passes 153/153 (§3.1). It made me build the row lookup value-keyed rather than step-counter-keyed even on the device side. |
| `autoregressive-rollout-compounds-fusion-drift` | **NOT_APPLICABLE** | Its precondition never arose: nothing was fused. The change is a re-issue-time change with byte-identical kernels, so there is no per-op rounding difference for a 200-frame feedback rollout to compound — confirmed at rel-L2 0.000e+00 with 0/138,240,000 decoded bytes differing at production length. It is why I did **not** cut the 11-launch probe down to fewer kernels, which was the obvious move. |
| `single-launch-bytes-set-the-bandwidth-roofline` | **HELD** | Its fixed-term line is what says there is no bandwidth to recover here, and my device numbers sit on it: a 388 KiB row copy at 1.67–2.09 µs and an 18 KiB copy at 1.61 µs are both the fixed term, not traffic. It stopped me sizing the `select` as a bandwidth problem. It needs one addition from this run: a **position** term — the same launch costs 6.5 µs or 22.8 µs depending on which side of the drain it is issued from. |
| `ceiling-estimates-expire-when-the-tip-moves` | **HELD** | Twice. The tip moved (26.8705 declared → 27.0483 measured for the baseline arm), and the **ceiling itself expired**: the attackable exposed host is 0.7811 ms/frame, not the inherited 1.0413, because that figure charged the fill's hidden tail as gap (§2.1). I re-measured rather than cited, which is the recipe's own instruction. |

**Draft recipe** for this run's transferable lesson —
*`prestage-across-the-guard-drain`* — is at
`runs/oasis-outofgraph-capture-and-t-hoist/recipe-draft/`, **not on the
branch**: this task's `.task-contract.json` declares
`source_change_paths: omoe/model_oasis.py, omoe/oasis_context.py,
omoe/oasis_glue.py`, and `handoff.change_scope_clean` is fail-closed on any
committed path outside that set. I did not widen the boundary to fit the
addendum's "commit recipes" clause; the orchestrator can land it from the
archive. **The contract and the addendum disagree here, and the contract won.**

## 7. Delivery

Committed (worker-owned source only): `omoe/oasis_context.py`,
`omoe/oasis_glue.py` — commit `9e298a03`. `RESULT.md` and everything under
`runs/oasis-outofgraph-capture-and-t-hoist/` are present and untracked.
No oracle, gate, or harness file was touched; `orchestrate.guard
--warnings-as-errors` reports zero warnings. Budget used: one worker, ~4 h,
**1 candidate of the 3 allowed** — the other two were disposed of by measurement
(§2.3, §2.4) rather than by implementation.

Every variant carries a `VERDICT` docstring: `_PRESTAGE_VERDICT` in
`omoe/oasis_context.py` for the levers, and `_STAGE_ARM_NOTES` in
`omoe/oasis_glue.py` for arms A/B/C, reachable through
`OasisRollout.candidate_note`.

TASK-DONE oasis-outofgraph-capture-and-t-hoist

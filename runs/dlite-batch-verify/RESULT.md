---
slug: dlite-batch-verify
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: weighted_request_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen35-dlite-m4
gate_module: enginetailor.models.qwen35_dlite.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: mlx-padded-batch-retains-m1-projection-reduction=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD;speculative-attention-arithmetic-changes-cycle-count=NOT_APPLICABLE
direction_id: dlite-batched-verify-projections
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The registered precondition is false at these shapes on MLX 0.32.3: the incumbent verify projections already dispatch as folded single GEMMs per projection (248 matmuls per 8-row forward, no per-row GEMV) whose M=8 wall equals the M=1 weight-streaming wall (ratio 1.020) at 92-97 GB/s over 7.14 GB of weights (~100% of the same-weights M=1 streaming rate), and the padded-batch lane measured 2.3x SLOWER (29-45 GB/s) at the exact role shapes with a changed K-boundary reduction (max rel diff 0.005) — the task's own PRECONDITION_FALSE branch, taken at minute ~38 of the budget.
direction_evidence: RESULT.md,runs/dlite-batch-verify/probe_ab.json,runs/dlite-batch-verify/probe_arms.json,runs/dlite-batch-verify/probe_census.json,runs/dlite-batch-verify/probe_dispatch.json
direction_reopen_trigger:
summary: Precondition probe falsified the padded-batch lane at the Qwen3.5-4B verify shapes (MLX 0.32.3, M4): incumbent M=8 projections are already folded at ~100% of practical streaming bandwidth with no per-row GEMV pattern, and the lane itself measured 2.3x slower; no source beyond the applied base was written.
---

# dlite-batch-verify: padded-batch verify projections — precondition falsified

Candidate-class task, **probe-falsified early exit** per the contract's own
branch: "If the precondition probe falsifies, STOP by minute 40." The probe
falsified it at ~minute 38; no optimization source beyond the applied base was
written, so there is no candidate to gate or bench and the gate/bench/semantic
stages were not run (gate: n/a). All GPU work ran one at a time under
`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock
~/.cache/enginetailor/metal-measure.lock`.

## Stage record

1. **Apply base** (18:25Z): `git cherry-pick 24addb7a` applied cleanly on
   `task/dlite-batch-verify` (dispatch base `2e4aa7b4`) as commit
   **`74d167de`** — byte-identical engine.py to `3e26038e` (the verified
   rollback-removal tip). Tracked tree clean; branch attached. The known
   shared-`.git` `packed-refs.lock: Operation not permitted` message prints on
   git operations but blocks nothing (recorded by prior workers).
2. **Smoke**: target-family smoke
   `python -m enginetailor.models.qwen35_dlite.smoke` → **PASS** before and
   after every stage. (The generic `python -m enginetailor.smoke` cannot pass in
   this Metal-only venv — torch absent — the recorded property of `clef-m4-env`;
   no source was edited after the cherry-pick.)
3. **Precondition probe** (18:26–18:50Z, under both Metal locks): four
   complementary measurements, all bound to worktree `74d167de`. Details below.

## The precondition and how it was tested

The task's registered lever: pad each consumed vector into an owned K+1-element
row, use the public strided view `shape=(rows,1,K), strides=(K+1,K,1)`, share
the transposed weight as a batch view with batch stride zero — per
`mlx-padded-batch-retains-m1-projection-reduction`. The task's own STOP branch:
"a falsified precondition (the incumbent verify projections already dispatch as
folded M=8 GEMMs at near-peak bandwidth with no per-row GEMV / launch-bound
pattern)".

Four probes, all at the exact production shapes (hidden 2560, intermediate 9216,
32 layers = **24 GDN + 8 FA** (see note), M=8, BF16, real weights where loaded,
one `mx.eval` per timed unit, median-of-21/31, MLX 0.32.3):

> **Layer-mix note**: the TASK prose says "4 FA", but `full_attention_interval=4`
> over 32 layers gives 8 full-attention layers (indices 3,7,...,31); the
> probes measured the real model (24 GDN + 8 FA, 248 projection calls per
> forward). This does not change the conclusion — the FA share only grows the
> folded-GEMM population.

### 1. Dispatch census — one matmul per projection, no per-row GEMV

Counting at the `nn.Linear` seam over a real 8-row verify forward (a 2048-token
prefill, then the stock `Target.forward` round at the production cache state):
**248 projection calls**, every one `x=[1,8,K] @ W.T` (census in
`probe_census.json`):

| x shape | W shape | count | role |
|---|---|---:|---|
| [1,8,2560] | [9216,2560] | 64 | MLP gate/up (32 layers) |
| [1,8,9216] | [2560,9216] | 32 | MLP down |
| [1,8,2560] | [8192,2560] | 32 | GDN in_proj_qkv (24) + FA q (8) |
| [1,8,2560] | [4096,2560] | 24 | GDN in_proj_z |
| [1,8,4096] | [2560,4096] | 32 | GDN out_proj (24) + FA o_proj (8) |
| [1,8,2560] | [1024,2560] | 16 | FA k/v (8 each) |
| [1,8,2560] | [32,2560] | 48 | GDN in_proj_b/a (24 each) |

A note on method: `mx.matmul` is a C-level binding that the `@` operator
bypasses, so a Python monkeypatch of `mx.matmul` counts zero (verified — a
first attempt did exactly that and caught nothing; recorded in
`probe_dispatch.json` as a null result). The census therefore counts at the
`nn.Linear.__call__` seam, which the whole stock `qwen3_5.py` path goes
through. Per-call launch was not separately observable (Metal capture layer not
inserted in this headless session; the retained dispatch-observer dylib is
manifest-bound to "never run outside a new registered observer task"), but the
folding proof below makes the launch question moot.

### 2. Folding proof — M=8 wall equals the M=1 weight-streaming wall

One `[9216,2560]` projection (the largest, 47.2 MB weight): **M=8 0.674 ms vs
M=1 0.661 ms — ratio 1.020** (`probe_census.json`). If the backend dispatched
per-row GEMVs or left tile headroom at M=8, the 8-row call would cost
measurably more than the 1-row call over the same weight bytes; it does not.
The whole 8-row verify forward tells the same story: 101.7 ms vs 97.1 ms for a
1-row forward (+4.7% for 8× the rows), both streaming the same ~7.1 GB of
weights (`probe_dispatch.json`).

### 3. Incumbent bandwidth vs the padded-batch lane, at the exact role shapes

Direct A/B (`probe_ab.json`, `probe_arms.json`; real weight magnitudes, one
`mx.eval` per arm, median-of-31, effective GB/s over the weight bytes only):

| set (count × [N,K]) | incumbent | padded lane | per-row M1 GEMV arm |
|---|---:|---:|---:|
| gdn_qkv (24 × [8192,2560]) | 92–95 GB/s | 42 GB/s | 11.8 GB/s |
| gdn_z (24 × [4096,2560]) | 86–95 GB/s | 45 GB/s | — |
| gdn_out (24 × [2560,4096]) | 93 GB/s | 60 GB/s | — |
| fa_q (8 × [8192,2560]) | 88–92 GB/s | 46 GB/s | — |
| fa_o (8 × [2560,4096]) | 88–89 GB/s | 58–60 GB/s | — |
| mlp_gate (32 × [9216,2560]) | 96–97 GB/s | 42 GB/s | 11.9 GB/s |
| mlp_up (32 × [9216,2560]) | 92–96 GB/s | 42 GB/s | — |
| mlp_down (32 × [2560,9216]) | 94–96 GB/s | 29 GB/s | 11.7 GB/s |
| **total 7.14 GB** | **92.5 GB/s (77.2 ms)** | **39.8 GB/s (179.4 ms)** | — |

The padded lane is **2.3× slower** than the incumbent at every large shape. A
manufactured per-row M1 GEMV arm — the pattern the recipe targets — runs at
**11.7–11.9 GB/s** (8× slower), which both validates that the probe can see the
pattern and confirms the incumbent does not have it. An M=64 sweep over the
same weights is also *slower* per byte (48–55 GB/s): bigger GEMM tiles buy
nothing; this box's large-GEMM path is not a better streaming reference than
its folded M≤8 path.

A flat ~2 GiB `sum` read reference measured 19.2 GB/s — far below the GEMM
streaming rate (the reduction kernel is not a bandwidth benchmark); it is
recorded only to document that the 92–97 GB/s figures are not inflated by any
cheap-read artifact, and that no measured peak above the incumbent was found by
any arm of this probe.

### 4. Lane arithmetic (secondary)

With the weight view correctly taken from the row-major `(N,K)` weight
(`mx.as_strided(w, (M,K,N), (0,1,K))` — an earlier attempt that strided `w.T`
garbage, and a first attempt that never validated, are both recorded in the
run's raw JSON and were discarded), the padded lane's outputs differ from the
incumbent's by max rel diff 0.005–0.006 (i.e., the backend reduces the strided
batch differently — at K-boundary block granularity — not per-row M1). So at
this backend revision the lane does not even preserve each row's BF16
reduction, and any candidate using it would be an arithmetic change subject to
`speculative-attention-arithmetic-changes-cycle-count`, on top of being 2.3×
slower.

## Why STOP (the task's own branch)

The registered precondition — "the incumbent verify projections already
dispatch as folded M=8 GEMMs at near-peak bandwidth with no per-row GEMV /
launch-bound pattern" — is **true**, on three independent lines of evidence
(248 folded single-dispatch projections; M=8/M=1 wall ratio 1.020; 92–97 GB/s
= ~100% of the same-weights M=1 streaming rate), and the lever itself measured
**2.3× slower** at the exact shapes. Implementing the lane would be a large
measured regression with changed arithmetic; there is nothing to admit, no
candidate to gate or bench, and the gate/bench/semantic-review stages are
consequently not applicable (gate: n/a). The task's win bar cannot be met by a
slower lane; STOP is the terminal verdict.

What would reopen it: **a different backend revision whose dispatch actually
folds these projections into per-row GEMVs or launch-bound patterns** (e.g., a
shape-dependent regression in a future MLX), or a *different* mechanism for the
~47–50%-of-round projection share (a genuinely faster GEMM at M=8, weight
quantization, or layer-wise projection fusion that concatenates weights — the
`vendor-gemm-reshape-problem-not-substitute-kernel` family). The manager decides
whether either becomes a registered direction.

## Decision-protocol record

- **MEMORY**: recipes INDEX + EXPERIENCE read for this op-class
  (`gemm.projection` / launch-bound rows). Recipe outcomes:
  - `mlx-padded-batch-retains-m1-projection-reduction` = **NOT_APPLICABLE** —
    its stated precondition ("the installed backend preserves GEMV for matrix
    M1; consumed noncontiguous batch stride prevents M folding"; the regime
    where a width-8 consumer issues per-row M1 GEMVs at 2360 dispatches) does
    not hold on this target's installed backend: MLX 0.32.3 folds `[1,8,K] @
    W.T` into one fast dispatch (M8/M1 ratio 1.020 at 70–97 GB/s), and the
    lane measured 2.3× slower with changed arithmetic. The recipe's own
    failure-modes list names exactly this: "another wheel/compiler/shape can
    change dispatch."
  - `ceiling-estimates-expire-when-the-tip-moves` = **HELD** — this task's
    fresh probe again replaced a stale ceiling (the dlite-verify-split
    77–115 GB/s cross-check) with direct same-weights M=1 references, and the
    numbers here are tagged to tip `74d167de` / MLX 0.32.3 and expire with the
    next move.
  - `speculative-attention-arithmetic-changes-cycle-count` = **NOT_APPLICABLE**
    — its scope is arithmetic changes that feed a drafter's hidden taps; no
    arithmetic change was implemented (the probe-falsified lane never entered
    source). Its discipline (measure whole-request acceptance, not isolated
    ops) is what stopped a slower-with-changed-reduction lane from being tried
    end-to-end.
- **EVIDENCE**: skills read: `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` with
  `references/metal.md` (the eval-boundary-per-unit rule, one-owner/both-locks
  rule and the M4 host row shaped every probe; every timed unit here is one
  `mx.eval`, both Metal locks held, one model process at a time). No Neural
  Engine work → apple-ane not applicable. Metal KernelWiki queries
  (`mwiki query 'batched GEMV M1 dispatch folding strided batch matmul small M
  decode projection'`): pages `gemm-moe`, `msl-quantized-gemv`, `msl-gemv`,
  `mlx-custom-rms`, `mlx-deployment` returned; `gemm-moe` read in full — it
  frames small-M dense decode as "GEMV / fused decode / contiguous reads" and
  warns that dispatch thresholds must be confirmed from the installed version,
  which is precisely what this probe did (with a direct measurement rather
  than a threshold citation); `msl-matrix` was consulted for accumulate/
  reduction-order properties (no portable thresholds used). No page changed
  the lever ranking. Top wall share (from the prior verified diagnostic, this
  tip): verify-forward projections ~47–50% of the decode round — the share
  this task was registered to attack; the probe shows its recoverable term at
  this backend revision is ~0.
- **HYPOTHESIS** (pre-registered by the task): either (a) the incumbent is
  per-row-GEMV/launch-bound and the padded lane wins, or (b) the incumbent is
  already folded at near-peak bandwidth and the task stops. **(b) confirmed**
  — with the lane measured 2.3× slower, so the falsification is over-determined.
- **TRY/JUDGE**: apply → smoke → probe (four arms) → judge. No source variant
  was created, so there is no VERDICT docstring to attach beyond the base
  commit's (the cherry-picked `74d167de` carries `3e26038e`'s own VERDICT
  docstring unchanged). JUDGE = **STOP**, probe-falsified early exit, ~112
  unused budget minutes returned per the contract's plan.

## Recipe draft

`runs/dlite-batch-verify/recipes/m4-folded-m8-projection-dispatches-do-not-need-padded-batch.md`
(hypothesis + local measurement; independent acceptance would be a future
direction's gate). Curation is the manager's call per AGENTS.md step 7.

## Environment and host notes

- `ENGINETAILOR_MODEL_DIR` = `models/Qwen3.5-4B-851bf6e`, draft =
  `models/Qwen3.5-4B-DLite-bf98d74` (unchanged pinned inputs; no CUDA probe —
  this is a Metal target). MLX 0.32.3 / mlx-lm 0.32.0, macOS 27.0.1, M4 16 GiB.
- Host during collection (`probe_census.json`): thermal level 0, swap used
  1.87 GB (flat, the recorded idle-desktop baseline of this box), load ~2.4.
- All probes hold both Metal locks via `orchestrate.lock_run`; no model
  process overlapped another campaign's timing.
- Evidence artifacts (untracked, orchestrator-owned): `probe_dispatch.json`
  (whole-forward 8-row vs 1-row timing + the null monkeypatch census + weight
  inventory), `probe_ab.json` (12-role-shape incumbent-vs-padded A/B),
  `probe_arms.json` (per-row GEMV / M-sweep / max-rel-diff arms),
  `probe_census.json` (Linear-seam census + M=8/M=1 folding proof + flat-read
  reference + host snapshot), and this run's three probe scripts.
- The known `packed-refs.lock: Operation not permitted` shared-`.git` message
  prints on git operations but blocks nothing; flagged for the manager as
  before.

TASK-DONE dlite-batch-verify

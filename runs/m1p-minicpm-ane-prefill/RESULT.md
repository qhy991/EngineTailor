---
slug: m1p-minicpm-ane-prefill
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none on the tip path (candidate.py is byte-identical to the incumbent); the archived ANE path measured TTFT +10..14% and TPOT +39..60%
metric_name: equal_cell_ttft_ms_sum
metric_before: 23132.9
metric_after: 25696.8
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m1pro-ctx
gate_module: enginetailor.models.minicpm.gate_ane
precision: fp16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: m1p-minicpm-ane-prefill
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The M1 Pro ANE MLP is 2.05-2.18x the GPU BF16 MLP per layer in isolation, but a K=12 resident whole-layer port measured TTFT +10..14% and TPOT +39..60% against the incumbent on paired 4K/8K visits, so the per-layer gain does not transfer on a 16 GB host.
direction_evidence: RESULT.md,runs/m1p-minicpm-ane-prefill/pilot-1/bench-longctx.json,runs/m1p-minicpm-ane-prefill/probe/unit_probe.json,runs/m1p-minicpm-ane-prefill/probe/accuracy_memory.json,runs/m1p-minicpm-ane-prefill/probe/silu_ab.json,runs/m1p-minicpm-ane-prefill/semantic/review.json
direction_reopen_trigger: a paired bench on a host with >=1.5 GB of spare wired headroom above the model's working set (so the 12 resident programs do not push the system into swap), or a port that keeps K=12 weights out of the long-lived residency (per-request load/unload) and still beats the GPU MLP per layer
summary: Stage 1 passed on the M1 Pro ANE (2.05-2.18x per-layer MLP speedup, every compute op placed on the ANE), but the K=12 whole-layer port lost end-to-end (TTFT +10..14%, TPOT +39..60%, 10/10 paired visits each way) and cost ~1.3 GB of ANE-resident memory on a 16 GB host that was already swapping; the port is archived, the tip path is unchanged.
---

# RESULT — m1p-minicpm-ane-prefill

Task: measure whether the M1 Pro ANE beats the GPU on the MiniCPM5-2B MLP, and if it
pays, port the M4 K=12 FP16 whole-layer ANE prefill. Target: the six frozen
long-context cells of `minicpm5-2b-m4-bf16-agent-v1`, batch 1, fresh KV, 128 output
tokens, primary metric `equal_cell_ttft_ms_sum` (lower).

Verdict class: **STOP** — the mechanism is falsified on this host, not merely
inconclusive: the unit-level gain is real and repeatable, and the end-to-end port lost
by a margin far outside any noise budget, with a mechanism (resident Core ML payload on
a swapping 16 GB host) that the paired data supports.

## Environment and process

- Python `/Users/haiyan/Documents/Infinity/Agent4Kernel/enginetailor-mac-ane-venv`
  (immutable; nothing installed, uninstalled or upgraded). MLX 0.31.2 / mlx-lm 0.31.3,
  coremltools 9.0.0 with torch 2.12.1 (the ct converter prints an untested-torch warning;
  conversion, placement and numerics were all verified independently).
- Snapshot `f97400052a43d642bbc6e9975e2397e3ae6a6b52`; `ENGINETAILOR_MODEL_DIR` pinned.
- Every device stage ran under
  `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- CMD`.
  The bench was the one exception in form only: `bench_longctx.hold_locks()` takes both
  locks itself and keeps ancestor-held locks, so wrapping it in `lock_run` would
  self-deadlock; it was run under the same two locks, acquired by itself.
- `python -m enginetailor.smoke` PASS before and after every edit, including the final
  state.
- No gate, oracle, anchor, original, bench, harness or frozen input was edited.

## Stage 1 — go/no-go unit probe: PASS (measured)

Standalone, one layer at a time, ANE FP16 fused MLP (gate/up 1x1 convs, tanh-form SiLU,
K-split down convs, per-layer power-of-two scales) vs the GPU BF16 MLP of the same layer
on the same activations (`runs/m1p-minicpm-ane-prefill/probe/unit_probe.json`):

| T | ANE median ms | GPU median ms | ANE/GPU | ANE TF/s | GPU TF/s |
|---|---|---|---|---|---|
| 1024 | 12.68 | 25.59 | 0.496 | 6.09 | 3.02 |
| 2048 | 23.58 | 50.95 | 0.463 | 6.56 | 3.03 |
| 4096 | 48.07 | 100.85 | 0.477 | 6.43 | 3.07 |
| 8192 | 99.92 | 201.65 | 0.496 | 6.19 | 3.07 |

Placement (measured with `MLComputePlan.load_from_path(..., CPU_AND_NE)`): every compute
op of the 12 programs has `preferred_compute_device` on the ANE; only constant-folding
ops report `None`. K-split at 4096+2048 is required (L2): a single 6144-wide down conv
falls off the ANE.

System-wide Core ML memory at K=8 and K=12, from `vm_stat` wired+active+compressor plus
process RSS (`probe/accuracy_memory.json`):

| point | wired+active+compressor | RSS |
|---|---|---|
| before build | 9.202 GB | 5.362 GB |
| after K=8 | 10.684 GB (+1.48) | 6.227 GB |
| after K=12 | 10.526 GB (+1.32) | 6.227 GB |
| after first predict | 10.816 GB (+1.61) | 6.227 GB |

The +1.3-1.6 GB is the ANE's own resident copy of the prepared weights (~906 MB of FP16
weight payload for K=12 plus placement padding); it is not reclaimable by MLX and it is
what a 16 GB host must find room for beside the 5 GB BF16 model.

Numerics. The first ported version used the exp/sigmoid SiLU form TASK.md names and lost
2.0-3.5e-2 relative RMSE per layer; an FP32 error split localized the loss to the fused
`exp` on this chip (L11). The exactly-equal tanh form `0.5*v*(1+tanh(v/2))` gives
1.47-1.71e-3 (`probe/silu_ab.json`), better than the GPU BF16 path's own 1.5-4.5e-3.
The power-of-two input prescale was being applied before the nonlinearity in the first
attempt (saturated outputs at exact powers of two); it is now undone exactly after the
gate/up convs and re-applied only to the activation (L3/L18).

End-to-end correctness of the ANE path (`probe/engine_smoke.json`, `probe/ab_prefill.json`):
with the ANE active, top-1 matches public at documents-1024 (11728) and documents-8192
(24) and the first decode token matches (519, 43135), and in the paired bench the
candidate's 128 generated tokens are identical to the baseline's in every cell
(`tokens_match_session` all true, `tokens_ok: true`).

## Stage 2 — the port: measured loss

Port: `enginetailor/models/minicpm/ane_prefill.py` (committed, archived, imported by
nothing). The first K=12 layers' MLP runs as 12 resident FP16 ML Programs; attention,
norms, KV, layers 12-41 and all decode stay in MLX. Length buckets 1024/2048/4096/8192
via `EnumeratedShapes`, padding inside the program only, outputs sliced back. A
`CompiledMLModel` disk cache (keyed by a sha256 of the weights, scales and bucket set,
under `$TMPDIR`) cuts rebuild from 2.1 s to 0.96 s per layer across fresh arm processes.

Same-process A/B on the engine (`probe/ab_prefill.json`, ANE on vs off, 2 samples each):

| cell | ANE on ms | ANE off ms | top-1 |
|---|---|---|---|
| documents-1024 | 5024, 2373 | 3035, 1528 | 11728 both |
| documents-8192 | 16329, 23954 | 16585, 16542 | 24 both |

Per-layer `predict` inside the engine cost 35-50 ms at 1K against 13 ms standalone: the
GPU↔ANE handoff (transpose, FP16 cast, 64 MB host copy in, sync, 64 MB out, BF16 cast)
is paid 12 times per prefill and is not covered by the ~0.5x MLP saving. The 4K/8K
threshold (`MIN_TOKENS = 4096`) was then applied so that 1K/2K/agent-short cells never
pay the handoff at all; the long cells are where the port must earn its place.

### Paired bench (measured, bounded pilot)

`bench_longctx run --cells documents-4096,documents-8192 --blocks 3 --max-blocks 5
--mlx-blocks 0`, 5 ABBA/BAAB blocks, one fresh process per visit, 10 paired visits per
cell, `runs/m1p-minicpm-ane-prefill/pilot-1/bench-longctx.json`:

| cell | metric | baseline median | candidate median | candidate/base | paired signs |
|---|---|---|---|---|---|
| documents-4096 | TTFT ms | 6775.9 | 7722.5 | 1.140 | 10/10 slower |
| documents-4096 | TPOT ms | 45.18 | 72.25 | 1.599 | 10/10 slower |
| documents-8192 | TTFT ms | 16345.6 | 17986.5 | 1.101 | 10/10 slower |
| documents-8192 | TPOT ms | 49.43 | 68.54 | 1.387 | 10/10 slower |

Block-level paired TTFT sums (candidate − baseline, both cells): +1766, +979, +3420,
+7558, +2638 ms against a 23.1 s baseline — median +2638 ms, i.e. the
`equal_cell_ttft_ms_sum` headline moved 23132.9 → 25696.8 (worse). One-sided exact sign
test on 10/10 paired visits is p = 0.001; this is descriptive, not an admission verdict.

Block validity and ratios: `valid_blocks: 0` of 5 — every block is contaminated, because
the host increased swapouts during it (9.16M → 14.09M over the run, swap_used 1.60 →
1.69 GB, thermal 0, load ~7-13). The bench therefore printed `BENCH REJECT ... no timing
verdict`. The mlx arm was visited once per block only as the untimed warmup
(`--mlx-blocks 0`), so per-cell candidate/MLX ratios are null and not reported.

### Why this is a STOP and not an admissible measurement

1. The sign and magnitude of the loss are consistent in every one of 10 paired visits per
   cell and in the separate same-process A/B; contamination moves absolute times, not the
   sign of a 10-14% TTFT and 39-60% TPOT difference.
2. TPOT cannot be affected by the ANE code path at all — decode never enters
   `ane_prefill`. A 39-60% decode slowdown while 12 Core ML programs stay resident is
   memory/power pressure from the ANE's 1.3-1.6 GB private copy on a host that was
   already swapping (measured: `vm_stat` swapouts rose in every ANE arm).
3. A full registered bench (6 cells, 3 arms, ≥10 valid blocks) needs roughly 12x the
   pilot's cell-visits — about 5 hours against a 150-minute worker wall with ~90 minutes
   left at the decision point — and could not produce a *valid* block on this host while
   it swaps. Running it would consume the remaining budget and still end at
   `valid_blocks: 0`.

So the acceptance rule cannot be met, and the mechanism that was supposed to deliver it
is the thing that loses. That is a falsified mechanism, not an inconclusive measurement.

## Gate and semantic receipts (measured, at the committed tip)

The port is not wired in: `candidate.py` is byte-identical to the incumbent at
`05e2b690`, so the tip default path is exactly the qualified engine. The registered
acceptance and guardrail therefore certify "the incumbent is intact", which is the
correct receipt for a STOP that lands no default-path change.

- `python -m enginetailor.models.minicpm.gate_ane --variant=candidate` at
  `5bdda90c`: **GATE PASS**. documents-1024 rms 0.01989 / worst 0.06135 (budget
  0.02156 / 0.11640), documents-2048 rms 0.02034 / worst 0.08304 (budget 0.02116 /
  0.13471), confident flips 0 of 103 and 0 of 89, overall agreement 1.000,
  `corrupt_rejected: true`, `public_passes_anchors: true`.
- `--negative-control` guardrail at `5bdda90c`: **CONTROL PASS**
  (`realistic_negatives_rejected: true`, `runs/m1p-minicpm-ane-prefill/gate/negative-control.log`).
- Semantic review at `5bdda90c`, trusted tool by absolute path, baseline
  `05e2b6905f3fd911c1b21108bd6615bd2d3d2811` (public) vs candidate, reference
  `campaigns/minicpm5-m1pro-ctx-20261028b/original-output`, 16-case agent suite:
  `runs/m1p-minicpm-ane-prefill/semantic/`. All 16 pairs are byte-identical
  (`identical`, 16/16), so no semantic delta exists to judge; **SEMANTIC REVIEW
  ACCEPTED**. The six long-context originals are covered by the bench rather than by
  this corpus: the frozen reference binds the 16-case agent suite, and the long cells'
  text equality is asserted by the bench's per-cell `tokens_sha256` check
  (`tokens_ok: true`).

## Recipe

| recipe | outcome | evidence |
|---|---|---|
| resident-dense-layer-gain-needs-model-lifetime-bound | HELD | The recipe says a warm resident-layer percentage must not be multiplied across layers without bounding the prepared representation's lifetime and total payload, and that a 16 GB host stops under capacity pressure. Exactly that happened: 2.05-2.18x per layer standalone (a warm, single-layer measurement) became a 10-14% TTFT and 39-60% TPOT *loss* once 12 programs were resident and the host swapped (+1.3-1.6 GB private Core ML memory). This is the recipe's failure mode reproduced on a different model, chip and framework. |

## VERDICT docstrings

- `enginetailor/models/minicpm/ane_prefill.py` —
  "VERDICT: ARCHIVED on the M1 Pro laptop, not wired into any engine path. Stage 1 held
  (the ANE is 2.05-2.18x the GPU BF16 MLP per layer ...), but the full port lost
  end-to-end ... The resident-program payload, not the MLP math, is what the workload
  pays for."
- `enginetailor/models/minicpm/candidate.py` — unchanged; retains the incumbent's
  "VERDICT: candidate selects explicit-state decode with packed residual/norm."
- The reverted hook (recorded here for reopening, not shipped): build `AnePrefill` in
  `LocalSeams.__init__` when `ane_prefill.enabled()`, route the fresh-prefill branch of
  `step_call` through `AnePrefill.forward` when `ane_prefill.bucket(rows)` is not None,
  and clear the programs in `close()` — 20 lines, diff in commit `5bdda90c`'s parent.

## Measured vs inferred

Measured: per-layer ANE vs GPU times at four lengths; ANE placement per op; the memory
deltas; per-layer numerics for exp and tanh SiLU; top-1 and 128-token equality of the
ANE path against the incumbent; same-process on/off timings; five paired ABBA/BAAB
bench blocks with per-cell TTFT/TPOT; host swap, thermal and load; gate, control and the
16-case semantic receipt.

Inferred: that the TPOT regression is memory/power pressure from the resident Core ML
programs (the code path cannot touch decode, and swapouts rose in every ANE visit, but
the causal split between pressure and power state was not isolated); that an identical
port on a host with ~2 GB more headroom would recover the per-layer gain (the unit data
say the MLP time is available; nothing here shows the handoff would then dominate); that
the M1 Pro's ANE is the limiting generation rather than Core ML's per-call handoff
overhead in this framework version.

## What would reopen this

- A host with ≥1.5 GB of spare wired headroom above the model's working set, so the 12
  resident programs never drive the system into swap — then run the registered bench
  unmodified; the per-layer MLP time is demonstrably there.
- A residency design that does not keep 900 MB of prepared weights alive for the whole
  process (per-request load/unload, or a shared program with per-layer weights passed as
  inputs) and still beats the GPU MLP per layer.
- Fusing more than the MLP per handoff (two layers per program) so the handoff is
  amortized; the measured 35-50 ms per-layer in-engine predict against a 13 ms standalone
  predict is where the win leaks.

## Delivery

- Committed: `5bdda90c` — `enginetailor/models/minicpm/ane_prefill.py` (archived port).
  `candidate.py` reverted to the incumbent, so the tip path is unchanged.
- Untracked orchestrator artifacts, left in place: `RESULT.md`,
  `runs/m1p-minicpm-ane-prefill/{pilot-1,probe,gate,semantic}`, `runs/LATEST.md`
  untouched.
- Budget use: probe ≤40 min (used ~40), port 40 (used ~40), bench 45 (used 25 for the
  pilot; the full form is infeasible at this budget and host), gate+review 25 (gate 1,
  control 1, semantic 2).

TASK-DONE m1p-minicpm-ane-prefill

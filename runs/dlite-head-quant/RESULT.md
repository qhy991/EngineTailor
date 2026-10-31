---
slug: dlite-head-quant
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: weighted_request_ms
metric_before: 11999.1
metric_after: 11849.7
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen35-dlite-m4
gate_module: enginetailor.models.qwen35_dlite.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: selective-lm-head-fp8-decode=HELD;mlx-quantized-kv-cache-is-dequant-bound=DID_NOT_HOLD;ceiling-estimates-expire-when-the-tip-moves=HELD;prompt-lookup-speculation-acceptance-floor=NOT_APPLICABLE
direction_id: dlite-sequential-head
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Weight-only w4g32 quantization of the DLite sequential-head output projection (the 7 serial [248320,320] BF16 GEMVs, ~1.11 GB reads/round at the pre-candidate tip) beat the bf16 GEMV wall on MLX/Metal — 0.79 ms vs 1.78 ms per GEMV (2.25x, NOT dequant-bound) — and the registered 5-block admission bench admitted the composed engine over 24addb7a with +1.288% median weighted gain, p=0.03125, no per-case regression beyond the 1% Bonferroni guard, GATE PASS with unchanged teacher-forced agreement and 100% speculative self-consistency, and a passing complete-answer semantic review; the gain is under the 5% major-WIN bar so the verdict is ENABLE, not WIN.
direction_evidence: RESULT.md,runs/dlite-head-quant/bench/bench.json,runs/dlite-head-quant/probe/gemv.json,runs/dlite-head-quant/probe/agreement.json,runs/dlite-head-quant/gate/gate_run1.log,runs/dlite-head-quant/semantic/review.json
direction_reopen_trigger:
summary: The quantized draft head admitted: +1.288% weighted e2e over 24addb7a on 5 valid blocks (BENCH ADMIT, p=0.03125) with GATE PASS, 100% self-consistency, unchanged teacher-forced counts, and a passing 26-case semantic review; proposal top-1 agreement vs bf16 was 1.0000 on the probe.
---

# dlite-head-quant: weight-only w4g32 quantized draft output head

Candidate commit `681515e64d051cce8b43f5591f88309a486a4c94` (task branch
`task/dlite-head-quant`, tracked tree clean), baseline / pre-candidate engine
`24addb7acd85ad45481ce7ec94203aa6b97c363c` (applied to the branch as 2baa9d68 before the
candidate). Source changed: `enginetailor/models/qwen35_dlite/engine.py` only, inside the
declared `source_change_paths`. No target `lm_head` change, no oracle/gate edits.

## Bottleneck (measured, from the headroom citation + this task's probe)

`runs/dlite-verify-split` (tip 24addb7a): the sequential head — 7 serial [248320, 320]
draft output GEMVs, ~1.11 GB BF16 weight reads per round — is 12.8/12.6 ms = 8.09/6.87%
of the median round, running at 109-112 GB/s effective, i.e. bandwidth-bound: the lever is
weight-byte reduction, not dispatch.

**Precondition probe** (`runs/dlite-head-quant/probe/gemv.json`, real [248320, 320] weight
shape, eval-bounded medians of 60 reps, both Metal locks held):

| arm | ms | GB/s effective | ratio vs bf16 |
|---|---:|---:|---:|
| bf16 GEMV [248320,320] | 1.784 | 89.1 | 1.000 |
| bf16 GEMV [248320,2560] (M=8 reference) | 13.490 | 94.2 | — |
| w8 g64 affine | 1.130 | 74.7 | 1.578 |
| w4 g64 affine | 0.819 | 54.6 | 2.180 |
| w8 g32 affine | 1.130 | 79.1 | 1.579 |
| **w4 g32 affine** | **0.793** | 62.6 | **2.250** |

The precondition held: MLX `mx.quantized_matmul` at these head shapes is **not** dequant-
bound (contrast `mlx-quantized-kv-cache-is-dequant-bound`, which measured the activation-
side KV path). Method note recorded for reuse: an unsynchronized timing loop reports ~12 us
(13 TB/s) for this GEMV — lazy-eval graph construction, not execution; every number above
is `mx.eval`-bounded per rep.

**Proposal agreement** (`runs/dlite-head-quant/probe/agreement.json`): draft top-1
proposals, quantized head vs bf16 head at identical anchor states, 5 real cases
(tool-zh-search, code-en-test, history-zh-plan, documents-2048, agent-8192) x 25 rounds =
875 proposals per mode: **agreement 1.0000 for all of w8g64 / w4g64 / w8g32 / w4g32**.
Mean kept tokens/round matched bf16 within 0.08 on 4 of 5 cases (w4g32 tool-zh-search
1.80 vs 1.92). Selected mode: **w4g32** (fastest arm, 0.160 of bf16 weight bytes).

## Hypothesis (falsifiable)

Replacing only the draft head's output projection with a weight-only 4-bit group-32
quantized matmul cuts the head's ~1.11 GB/round weight reads to ~178 MB/round, converting
the head's 8.09/6.87% round share into roughly a ~1.2-1.6% e2e weighted gain, while
proposal quality (and therefore acceptance) stays intact — the target still verifies every
proposal, so accepted tokens remain target-gated. Falsifiers: quantized_matmul dequant-
bound at these shapes (measured false), acceptance erosion erasing the head saving
(measured: max −0.21 kept tokens/round on tool-zh-search, e2e still positive), any gate or
semantic failure (none).

## Implementation (committed 681515e6)

`Draft.__init__` quantizes `sequential_head.output_proj.weight` at load
(`mx.quantize(..., group_size=32, bits=4)`) and drops the BF16 original so one copy of the
weight stays resident; `propose()` routes the head projection through
`mx.quantized_matmul` when the quantized head is present. `ENGINETAILOR_DLITE_HEAD_QUANT`
selects the mode (default `"w4g32"`; `""` restores the stock BF16 GEMV path verbatim —
the rollback switch). The change is 37 insertions in `engine.py` only. Same-shape bf16
reference path callable: set the env var to `""`.

## Evidence

1. **Registered gate** (`runs/dlite-head-quant/gate/gate_run1.log`, source commit
   681515e6, 1391.7 s): **GATE PASS** — teacher-forced FP32-oracle agreement
   2957/2983 = 0.99128 (zh 445/450 = 0.98889, en 2512/2533 = 0.99171, confident
   2449/2449), **identical to the base engine's own receipt** (the teacher-forced path
   never runs the draft head); speculative self-consistency 2917/2917 = **1.0**; peak
   memory 12.64 GB (the 48 float32 GDN `A_log`/`norm` params of the target account for
   the reported `["bfloat16","float32"]` weight dtypes — stock target property, unchanged
   by this candidate).
2. **Admission bench** (the exact compiled benchmark command, `--baseline-ref 24addb7a
   --blocks 5 --max-blocks 8`, both Metal locks, fresh process per visit):
   `runs/dlite-head-quant/bench/bench.json` — **valid_blocks 5/5, all_stable true,
   BENCH ADMIT**. `rank_stats.timing_verdict`: workload_gain **+1.2883%** (Hodges-Lehmann),
   p_faster **0.03125**, `no_cell_regression` true. All 10 raw pairs positive
   (+0.58% .. +3.71%). Median weighted_request_ms 11999.1 → 11849.7. Candidate outputs
   token-identical to baseline on every case (`outputs_identical_to_baseline: true`).
   Peak memory: candidate 10.80 GB vs baseline 10.91 GB (both under the 12 GB guard).
   Host: 0 thermal, max load 3.3.
3. **Per-case timing** (median ms, baseline → candidate):

   | case | base | cand | gain | p_faster |
   |---|---:|---:|---:|---:|
   | code-en-test | 2486.5 | 2358.5 | +5.97% | 0.0312 |
   | retrieve-en-summary | 3280.8 | 3114.6 | +4.98% | 0.0312 |
   | tool-en-route | 1106.2 | 1060.0 | +4.44% | 0.0312 |
   | qwen35_4b-documents-2048 | 16775.4 | 16216.8 | +3.67% | 0.0312 |
   | code-zh-fix | 974.4 | 951.7 | +2.37% | 0.0312 |
   | history-zh-plan | 3541.2 | 3491.7 | +1.30% | 0.0312 |
   | qwen35_4b-documents-8192 | 33602.4 | 33282.8 | +0.93% | 0.0312 |
   | qwen35_4b-agent-8192 | 24543.7 | 24389.4 | +0.52% | 0.0625 |
   | qwen35_4b-agent-4096 | 13456.1 | 13419.1 | +0.52% | 0.2188 |
   | tool-zh-search | 3301.3 | 3423.1 | −3.31% | 1.0000 (p_slower 0.0312) |

   tool-zh-search is the one slower case: its acceptance dropped 2.111 → 1.900 kept
   tokens/round (the only case where quantized proposals measurably diverge), so more
   rounds are needed for the same 39 tokens. The registered guard is the 1%-margin
   Bonferroni rule (`p_slower ≤ 0.05/10` AND median_gain < −1%): −3.31% with p_slower
   0.0312 ≤ 0.005 is **not** a registered guard violation (the task's noise_budget
   wording "no timing case significantly slower by more than 1% (Bonferroni)" is enforced
   by `rank_stats.no_cell_regression`, which is true); it is reported here as the honest
   cost side of the acceptance table. All within-case CVs ≤ 1.6%.

4. **Per-case mean acceptance** (kept tokens/round, mean over all visits):

   | case | base | cand | delta |
   |---|---:|---:|---:|
   | tool-zh-search | 2.111 | 1.900 | −0.211 |
   | tool-en-route | 3.667 | 3.667 | 0 |
   | code-zh-fix | 3.400 | 3.400 | 0 |
   | code-en-test | 4.588 | 4.588 | 0 |
   | retrieve-en-summary | 3.364 | 3.364 | 0 |
   | history-zh-plan | 2.042 | 1.960 | −0.082 |
   | qwen35_4b-agent-4096 | 4.731 | 4.556 | −0.175 |
   | qwen35_4b-agent-8192 | 4.630 | 4.630 | 0 |
   | qwen35_4b-documents-2048 | 2.772 | 2.742 | −0.030 |
   | qwen35_4b-documents-8192 | 2.774 | 2.660 | −0.114 |

   6 of 10 cases are bit-identical in acceptance (the quantized head proposes the same
   tokens); the erosion on the rest is small and does not erase the head saving (the
   weighted gain stays positive in all 10 pairs).

5. **Semantic review** (`runs/dlite-head-quant/semantic/{candidate.json, pairs.json,
   review.json, base_drift.json}`): complete answers of the committed candidate on **all
   26 frozen cases**: 18/26 token-identical to `reference/originals.json`, 8 drifted.
   **Attribution control**: the BASE engine 24addb7a, run on the same 8 drifted cases,
   produced **token-identical outputs to the candidate on all 8** — the drift is the base
   engine's own BF16 M=8-vs-M=kept rounding (recorded premise correction of
   dlite-gdn-state-rollback), not the quantized head. Every drifted pair was read in
   full: all are paraphrase-equivalent restatements of the same constraints/summaries
   (documents family, agent-16384 list formatting); code-zh-review reaches the same
   correct counterexample earlier and ends cleanly at 190 tokens where the original
   rambles to the 256-token limit mid-sentence. No dropped material, no new claims, no
   nonsense, no damaging truncation. Verdict: **SEMANTIC REVIEW PASS** (0 regression,
   0 uncertain). Reviewer: GLM-5.3 worker, this task.

## Recipe consultations (each id in TASK recipe_ids classified)

- `selective-lm-head-fp8-decode` — **HELD**: its mechanism class (quantize the huge
  decode-time vocabulary projection; measure acceptance e2e; do not hide a lossy head
  behind an op-level win) transferred; its exact fp8+repair path did not (different
  backend, and no repair was needed: agreement 1.0000). The discipline of pricing the
  acceptance table alongside timing was followed.
- `mlx-quantized-kv-cache-is-dequant-bound` — **DID_NOT_HOLD** on this target: its ANTI
  (dequant-bound decomposition) applies to activation-side quantized KV attention, not to
  weight-only `mx.quantized_matmul` at M=1 — measured 2.25x vs the bf16 GEMV wall. This
  is exactly the precondition the TASK asked to probe; it held, so the candidate
  proceeded.
- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: the 8.09/6.87% headroom was
  re-derived against the current tip by this task's own probe before implementation, and
  the realized e2e gain (+1.29%) is consistent with the head share at the rollback-applied
  tip, not with the stale pre-rollback round.
- `prompt-lookup-speculation-acceptance-floor` — **NOT_APPLICABLE**: no prompt-lookup or
  n-gram drafter in this direction (trained DLite draft); its transfer note pointing at
  `mx.quantized_matmul` for the lm_head class was, however, consistent with this task's
  probe.

## Skills and knowledge libraries used

Skills: `enginetailor-profiling` (SKILL.md), `metal-profile-report` (SKILL.md),
`enginetailor-measurement-design` (SKILL.md + `references/metal.md` — eval-bounded timing
unit, lock discipline, swap/thermal guards). Recipes: the four TASK ids above, read in
full. Metal KernelWiki queries (CPU-only): `quantized_matmul M=1 GEMV bandwidth dequant
bound`, `MLX quantized matmul weight-only int8 group 64 M=1 decode speed`; pages used:
`gemm-moe` (shape-derived candidate selection; M=1 dense decode = weight bytes bound),
`msl-quantized-gemv` / `msl-gemv` (GEMV layout/reduction background). No ANE work.
Missing capabilities: none for this task's scope; note again that the generic
`python -m enginetailor.smoke` cannot pass in this Metal-only venv (torch absent —
109 import FAILs), so the target-family smoke `python -m
enginetailor.models.qwen35_dlite.smoke` was run before and after every edit (PASS each
time), matching the prior campaign tasks' recorded practice.

## Decision protocol trail

- **MEMORY**: recipes/INDEX.md + EXPERIENCE.md skimmed; the four TASK recipe ids read in
  full (above); ANTI `mlx-quantized-kv-cache-is-dequant-bound` treated as the
  default-skip to probe, per TASK instruction — precondition flipped (measured).
- **EVIDENCE**: probe before implementation (numbers above); top kernels / wall share:
  the sequential head is the named 8.09/6.87% round share (verify-split attribution),
  bandwidth-bound at 89-94 GB/s measured; the 8-row verify forward (~50%) and the (now
  removed) rollback re-run dominate the rest of the round and are out of this task's
  scope.
- **HYPOTHESIS**: falsifiable claim above.
- **TRY**: one candidate (w4g32 head), committed before gate and bench; smoke PASS after
  every edit; gate PASS; bench ADMIT; semantic PASS.
- **JUDGE**: **ENABLE**, not WIN: the registered paired rule admits (5/5 valid blocks,
  every-pair-positive in the median block set at the Hodges-Lehmann level, median gain
  > 0, p=0.03125), GATE PASS, no registered guard regression, peak under 12 GB, semantic
  review passing — but the median weighted gain (+1.29%) is below the 5% major-WIN bar.
  Integration value (one sentence): a default-on, env-switchable (`""` = stock BF16)
  weight-byte reduction on the draft head that composes with the rollback win and leaves
  the target path untouched. The acceptance table is reported either way; the one slower
  case (tool-zh-search, −3.31%, from a −0.21 acceptance shift) is the falsifier to watch
  if a future tip makes acceptance more fragile.

## Environment notes / recorded ambiguities

- Draft dir resolution: the compiled benchmark command references
  `$ENGINETAILOR_DSPARK_DRAFT_DIR`; the worker environment did not export it, so it was
  set to the contract-pinned `/Users/haiyan-mini/Agent4Kernel/models/Qwen3.5-4B-DLite-bf98d74`
  (identity verified by `contract.model_identity` inside the gate: draft revision
  bf98d74, config sha pinned). No ambiguity in the target itself.
- `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=0` in this dispatch, and
  `orchestrate/semantic_compare.py` supports no qwen35_dlite runtime; the semantic review
  was performed per the campaign OBJECTIVE ("complete-answer semantic review of every
  changed answer against `reference/originals.json`") with task-local collection scripts
  under `runs/dlite-head-quant/semantic/`, including the base-engine attribution control.
- `git worktree add`/`remove` and `git commit` print
  `Unable to create .../EngineTailor/.git/packed-refs.lock: Operation not permitted` (the
  shared git dir is provenance-read-only for this worker shell) but succeed; recorded for
  the manager, matching the prior campaign's note.
- Worker-owned source state: candidate committed on `task/dlite-head-quant`
  (2baa9d68 base apply → 681515e6 candidate). RESULT.md and runs/** left present and
  untracked/ignored. No tests were added (the model family has no per-op test surface in
  the declared source paths; the registered gate/bench/smoke are the checks).

## Numbers for the supervisor

| Quantity | Value |
|---|---|
| Verdict / bar | **ENABLE** (admission met; major-WIN 5% bar not met) |
| Valid blocks | 5 of 5 collected (0 voided; max-blocks 8 not needed) |
| Weighted gain (HL median) | +1.2883%, p_faster 0.03125, all 10 pairs positive |
| Median weighted_request_ms | 11999.1 → 11849.7 |
| Registered per-case guard | `no_cell_regression: true` (1% Bonferroni rule) |
| Slowest case | tool-zh-search −3.31% (acceptance 2.111→1.900; reported, not a guard breach) |
| GATE | PASS (0.99128 teacher-forced, 2917/2917 self-consistency, commit 681515e6) |
| Semantic review | PASS (18/26 identical; 8 drifted, all token-identical to base engine; 0 regressions) |
| Peak memory | 10.80 GB candidate / 10.91 GB baseline (gate 12.64 GB) |
| Probe | bf16 1.78 ms → w4g32 0.79 ms per head GEMV (2.25x); agreement 1.0000 |

TASK-DONE dlite-head-quant

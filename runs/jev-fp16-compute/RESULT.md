---
slug: jev-fp16-compute
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_ms
metric_before: 23728.8
metric_after: 20252.0
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: vendor-gemm-reshape-problem-not-substitute-kernel=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD;cross-backend-norm-rope-cast-parity=HELD;mlx-row-pruning-shape-fidelity=NOT_APPLICABLE
direction_id: jev-fp16-compute
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: A consistent whole-forward FP16 (weights, embeddings, activations; FP32 norms, A_log, logits and two-class head) beats the BF16 tip by a stable +14.65 % HL suite gain (12/12 valid blocks, p_faster 2.4e-4, twin usable at +0.022 % spread, every one of the 8 timing rows +15.3-17.4 %, no row slower) with GATE PASS at better-than-stock numerics (mean KL 0.084 x stock, worst error 0.42 x stock, control rejected), because no op promotes when the tower's memoized pos/rpe are also produced in FP16 — the prior FP16-weights-only attempt lost exactly to that per-op promotion.
direction_evidence: RESULT.md,runs/jev-fp16-compute/bench/bench.json,runs/jev-fp16-compute/gate/gate.json
direction_reopen_trigger:
summary: Whole-forward FP16 with FP16 tower pos/rpe: registered twin bench ADMITTED at +14.65 % suite (20252.0 vs 23728.8 ms, 12/12 blocks, all 8 rows +15-17 %) and gate_final PASS with mean KL 0.084 x stock; default-on with JEV_FP16_COMPUTE=0 rollback.
---

# RESULT — jev-fp16-compute: run the whole forward in FP16 end to end

Candidate commit `36938c0` on `task/jev-fp16-compute`, baseline (tip) `f43e74c`
(vision-compile ENABLE integrated). All measurements on this host under **both
Metal locks** (`/tmp/enginetailor-metal.lock`,
`~/.cache/enginetailor/metal-measure.lock` via `orchestrate.lock_run`; the
home-lock EPERM blocker of earlier rounds did not reproduce — both locks opened
O_RDWR from this executor).

## What was measured first (evidence before code)

Knowledge sources used: skills `enginetailor-profiling`, `metal-profile-report`,
`enginetailor-measurement-design` (with `references/metal.md`); Metal
KernelWiki queries (CPU-only) `fp16 vs bf16 matmul speed Apple Silicon GPU`,
`FP16 BF16 GEMM throughput apple gpu tflops`, `dtype conversion cast promotion
mlx` — relevant pages: `wiki/metal-profiling.md` (trace the request critical
path before kernel work), `wiki/mlx-execution.md` (lazy evaluation must
complete before timing; stable subgraph compile), `wiki/gemm-moe.md`
(shape-dependent candidates, no ported thresholds), `wiki/msl-matrix.md`
(half-precision matrix API notes — no perf conclusion transferred). No ANE
work; `apple-ane` skill not needed (contract keeps coremltools/ANE out of
scope).

**Stage 1 — pricing probe (decision gate), rows 655 and 1567** (scripts
`runs/jev-fp16-compute/probe_fp16.py`, `probe_sections.py`; receipts
`probe-gemm.json`, `probe-shapes.json`, `sections-{655,1567}-{bf16,fp16}.json`,
`probe-range.json`):

1. *Per-family GEMM pricing at the real shapes* (M = 2786/266 text tokens, 4820/652
   vision patch rows, 1205/163 merger rows; every family from the r2b
   attribution): FP16/BF16 wall ratio **1.03x-1.24x faster in FP16 on every
   family at every row** (e.g. text MLP gate 23.73→19.71 ms at M=2786;
   vision fc1 13.60→11.17 ms at M=4820). Full table in `probe-gemm.json`.

2. *FP16 range check on real activations* (whole forward cast FP16, hooks at
   every eval-bounded section boundary): worst max-abs activation **685.5**
   (MLP output, row 1567), **zero inf/nan**, all values far inside FP16's
   65504 max. Full per-hook table in `probe-range.json` /
   `sections-*-fp16.json`.

3. *Dtype-promotion check*: with the whole forward cast, **every** section
   boundary (embed, tower pre/body, GDN in/out, MLP, attention, final norm,
   head) reports dtype `float16` — no op promotes.

4. *Full-forward section timing* (same input-eval-first protocol as
   runs/jev-profile-r2b): row 655 wall 5307.4 → 4579.8 ms (**+15.9 %**),
   row 1567 wall 774.1 → 699.5 ms (**+10.7 %**). Per-section: MLP +14.6 %,
   tower body +19.4 %, GDN in_proj +11.4 %, GDN recurrence +76.1 % (row 655;
   the FP16 q/k/v inputs feed the fused GDN kernel), attention projections
   +11 %. `attn_sdpa` regressed -9.3 % on row 655 only — SDPA is 2.3 % of the
   request, and the end-to-end row is +15.9 %, so it is absorbed.

Decision gate: the weighted probe gain (+10.7 % to +15.9 % on the two probe
rows, uniform across families) clearly exceeds the twin spread (registered A/A
visit CV 0.16 %; this bench's twin arm moved +0.022 %), and the range check
passed. Per the staged budget, the candidate was written.

**Mechanism confirmation (why the prior attempt failed and this one works):**
an initial probe that cast weights but left the tower's memoized
`pos`/`rpe` BF16 measured row 655 *slower* than BF16 — the eager
`h + pos` add promoted the tower input back to BF16 and every tower GEMM
followed, exactly the per-op promotion failure of the earlier
"FP16 weight copies" attempt (runs/jev-text-qwen35-kernels §4). Casting
`pos`/`rpe` to the tower's compute dtype before the add (the
`compute_dtype` parameter added to `CompiledVisionTower`) removes every
promotion; the boundary-dtype check above is the direct evidence.

## Candidate

- `enginetailor/models/jev/engine.py`: `JEV_FP16_COMPUTE != "0"` (default on)
  casts every floating parameter to FP16 except norm weights
  (`.input_layernorm/.post_attention_layernorm/model.norm/.q_norm/.k_norm`),
  GDN `.A_log` and `score.weight` — so norms, softmax accumulation, GDN decay
  and the two-class head keep the stock path's FP32 precision, and logits
  materialize in FP32 (the FP32 `score.weight` promotes the head GEMM; `predict`
  casts logits to `float32` before softmax, unchanged). Engine identity keeps
  `precision="bf16"` (the registered gate binds candidate arms to the BF16
  checkpoint class via `gate.validate_receipt`); the real compute dtype is
  recorded as `identity["compute"]`.
- `enginetailor/models/jev/kernels.py`: `CompiledVisionTower(tower,
  compute_dtype)` casts the per-grid memoized `pos`/`rpe` before the eager
  `h + pos` add; compiled-graph structure is otherwise the verified incumbent.
- `enginetailor/models/jev/README.md`: documents the path, the promotion
  mechanism and the rollback.
- Rollback: `JEV_FP16_COMPUTE=0` restores the stock BF16 forward (verified:
  request-level predict under the env var returns stock-class probabilities;
  `JEV_VISION_COMPILE=0` additionally restores the eager tower).
- Prompt, preprocessing, positions, pooling and head wiring are untouched; no
  oracle/gate/harness file was modified; no new dependency.

VERDICT docstrings: the module docstrings of `engine.py` and `kernels.py`
carry this task's VERDICT note (mechanism + rollback), alongside the prior
tasks' verdicts.

Committed as `36938c0` immediately after the candidate ran end to end
(engine-level sanity: 540.4→462.1 ms row 1567, 4654.2→3983.2 ms row 655),
before the gate and bench, per the staged-commit mandate.

## Registered gate (acceptance authority)

`python -m enginetailor.models.jev.gate_final` at `36938c0`:
**GATE PASS** — 72 cases, `numerical_passed: true`, `repeatable: true`
(two byte-identical candidate collects), mean KL 1.350e-5 vs stock 1.611e-4
(**0.084 x stock**, budget 1.5 x), worst |dp| 0.01035 vs stock 0.02489
(**0.42 x stock**, budget 2.0 x), no stock-supported decision change. Receipt:
`runs/jev-fp16-compute/gate/gate.json`, log `gate/gate-final.log`.

`python -m enginetailor.models.jev.gate_final --control`: **CONTROL PASS** —
the class-reversed candidate is rejected on all three rules (72 decision
changes, worst error 0.99996, mean KL 2.99). Receipt:
`runs/jev-fp16-compute/gate-control.log`.

Notably the FP16 forward is *closer to the FP32 oracle than stock BF16 is* on
68/72 cases (per-case table in `gate/gate.json`): the checkpoint's BF16
rounding error dominates the FP16 mantissa effect at these magnitudes.

## Registered paired twin bench

Exact `benchmark_command`, one run, 12/12 valid blocks (0 contaminated),
`all_stable: true` (candidate probabilities byte-identical across all visits),
`contended: true` (desktop load — same conditions as the calibration), twin
`usable: true`. Receipt: `runs/jev-fp16-compute/bench/bench.json` (raw
per-visit samples in `bench/visits/`, block journal `bench/blocks.jsonl`).

| arm | suite_ms (mean of 12 blocks) |
|---|---:|
| baseline (tip f43e74c, BF16) | 23728.8 |
| twin (A/A) | 23723.7 |
| **candidate (FP16, 36938c0)** | **20252.0** |

- **rank_stats verdict: ADMITTED** — workload_gain **0.17171 HL**
  (suite-level 1 − 20252.0/23728.8 = **14.65 %**), p_faster **2.44e-4**,
  p_slower 1.0.
- Twin spread +0.022 % (0.02 % class) — the gain clears it by ~650x.
- Per-row median gains (no row slower; Bonferroni per-row guard satisfied —
  `no_cell_regression: true`):

| row | baseline ms | candidate ms | gain |
|---|---:|---:|---:|
| 673 text-en | 541.1 | 466.2 | +16.1 % |
| 1567 text-zh | 543.8 | 468.3 | +16.1 % |
| 357 formula-en | 1065.5 | 924.2 | +15.3 % |
| 323 formula-zh | 556.0 | 478.8 | +16.1 % |
| 1177 table-en | 4663.1 | 3985.5 | +17.0 % |
| 1481 table-zh | 6839.6 | 5826.2 | +17.4 % |
| 655 table-en | 4663.7 | 3972.8 | +17.4 % |
| 1196 table-en | 4841.0 | 4124.7 | +17.4 % |

Candidate CV per row 0.09-1.07 %, comparable to baseline's 0.14-0.83 %.

## Verdict against the win bar

- Stable gain ≥ 5 % with GATE PASS → **WIN** (amendment ENABLE-BAR-20261101:
  ≥ 5 % is a WIN; 14.65 % ≫ 5 %).
- No timing row slower (all 8 rows +15.3-17.4 %); twin usable; unchanged
  candidate would not have been admitted (twin p_faster 0.28).
- `default_on: true` is justified: gate margins are not just comfortable,
  they are better than stock (KL 0.084 x, worst 0.42 x, 72/72 decisions
  preserved vs FP32), with the BF16 path retained as `JEV_FP16_COMPUTE=0`
  rollback. L2 metric level as declared.

## Recipe outcomes (contract recipe_ids)

- `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: the BF16 GEMM
  ceiling that stopped jev-text-qwen35-kernels (2.96 TFLOP/s roofline) was a
  property of the BF16 dtype, not the end of the road; the tip moved by
  changing dtype and the measured suite gain (14.65 %) exceeded that round's
  stopped ceiling projection. Re-check ceilings when the dtype/graph changes.
- `cross-backend-norm-rope-cast-parity` — **HELD**: keeping norms, softmax
  accumulation, GDN A_log and the head in FP32 while casting GEMM operands to
  FP16 preserved semantics well enough to *beat* stock's own error budget; the
  cast parity discipline the recipe demands is what made the gate pass with
  margin.
- `vendor-gemm-reshape-problem-not-substitute-kernel` — **NOT_APPLICABLE**: no
  GEMM was reshaped and no kernel substituted; the same MLX matmul path runs
  with different operand dtypes.
- `mlx-row-pruning-shape-fidelity` — **NOT_APPLICABLE**: no row pruning or
  shape change anywhere in the forward.

## Deviations / notes

- `identity["precision"]` stays `"bf16"` under FP16 compute because the
  registered gate's receipt validator requires exactly that string for a
  candidate arm; the actual compute dtype is recorded as
  `identity["compute"]` ("fp16"/"bf16"). No gate/oracle semantics were
  changed. Recorded here as the one judgment call with contract visibility.
- The repo-wide `python -m enginetailor.smoke` FAIL is the **pre-existing
  environment gap** documented since runs/jev-profile (qwen35_dlite imports
  `mlx_lm`, absent from the Jev-pinned venv) — present before any action of
  this task, unrelated to Jev, unfixable under the immutable-venv policy.
  `python -m enginetailor.models.jev.smoke` (the Jev-scoped smoke) PASSes.
- Budget: probe ≈ 25 min, candidate + commit ≈ 20 min, bench ≈ 155 min,
  gate + control ≈ 60 min (gate collects 72 rows twice per invocation),
  report ≈ 20 min — within the 240-minute worker wall.
- `attn_sdpa` regressed 9.3 % on row 655 in the section probe (MLX's fused
  SDPA is slower on FP16 inputs at that width); it is 2.3 % of the request
  and every end-to-end row is +15 % or better, so no action was taken. A
  follow-up task could probe an FP16-path SDPA variant if the tip regresses.

## Reproducibility

- Source: commit `36938c0` on `task/jev-fp16-compute` (engine.py, kernels.py,
  README.md only).
- Probe scripts + receipts: `runs/jev-fp16-compute/probe_fp16.py`,
  `probe_sections.py`, `probe-gemm.json`, `probe-shapes.json`,
  `probe-range.json`, `sections-{655,1567}-{bf16,fp16}.json`,
  `probe-e2e.json` (the promotion-artifact arm is retained inside
  `probe-e2e.json` as the negative control).
- Gate: `runs/jev-fp16-compute/gate/` (candidate-1/2.json, gate.json,
  gate-final.log) and `gate-control.log`.
- Bench: `runs/jev-fp16-compute/bench/bench.json`, `blocks.jsonl`, `visits/`
  (raw per-visit stdout/stderr for all 72 visits), `bench-launch.log`.
- Environment: minicpm-ocr-env (MLX 0.32.4, mlx-vlm 0.7.11), snapshot
  56960237, workload a26c4b32, `JEV_VISION_COMPILE` default on,
  `JEV_FP16_COMPUTE` default on.

TASK-DONE jev-fp16-compute

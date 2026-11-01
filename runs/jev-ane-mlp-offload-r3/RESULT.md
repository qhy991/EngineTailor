---
slug: jev-ane-mlp-offload-r3
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_ms
metric_before: 24345.6
metric_after: 26696.9
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm-ocr-jev-m1pro
gate_module: enginetailor.models.jev.gate_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ane-resident-mlp-gain-needs-unified-memory-headroom=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: jev-ane-offload
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The fused whole-MLP ANE offload's isolated per-layer advantage (41.1 ms vs 72.3 ms GPU MLP kernel at T2786, 1.75x) is fully consumed by the process-boundary bridge the immutable-venv constraint forces: pipe transport 11.9 ms + engine-side GPU feed/join 11.0 ms + eval serialization ~9 ms per layer makes the wired path 72.9 ms vs the GPU MLP's 70.75 ms (1.03x), and every offloaded timing row is 14-18 % slower end to end (row 655: 4788 -> 5656 ms, +18.2 %).
direction_evidence: RESULT.md,runs/jev-ane-mlp-offload-r3/evidence-summary.json,runs/jev-ane-mlp-offload-r3/per-layer-e2e.json,runs/jev-ane-mlp-offload-r3/bridge-cost.json,runs/jev-ane-mlp-offload-r3/in-engine-correctness.json
direction_reopen_trigger: a Jev-interpreter-inprocess coremltools path (owner-approved env change) or a zero-copy GPU<->ANE handoff (IOSurface / MLTensor) that removes the 23 ms/layer host round-trip; the ANE compute itself is proven fast and resident-safe (24/24 layers swap-clean, 1.69 GB).
summary: Measured falsifier: the cross-process bridge consumes the whole isolated ANE MLP advantage at every offloaded shape; all four offloaded timing rows regress 14-18 %, so the env-gated offload stays default-off and the stock GPU MLP path is unchanged.
---

# RESULT — jev-ane-mlp-offload-r3: hybrid fused whole-MLP ANE offload (STOP, MEASURED_STOP)

Third dispatch of the `jev-ane-offload` direction. The two prior attempts died on the
executor, not the science; this run used their preserved head start (the `ane.py`
partial, the engine hook diff and the manager's flex-shape probe) and reached a
complete measured conclusion inside the stage budget.

## What was built (committed on the task branch)

- `enginetailor/models/jev/ane.py` (commits `b0b8b76`, `d8b6137`): one fused FP16
  Core ML program per text layer (gate + tanh-form SiLU * up + down in ONE MIL
  program, iOS18, CPU_AND_NE, conv layout, tanh-form SiLU per apple-ane lesson L11;
  MIL builder + content-addressed cache reused from the Clef
  `enginetailor/models/clef_flash/ane.py` pattern), **fixed shape T2786** — the
  design change forced by the flex-shape probe (flex RangeDim re-bins to a slower
  plan at long T: 113.8 ms vs 72.3 ms GPU at T2786). Calls with crossover < T <= 2786
  are **zero-padded** to 2786 on the GPU: 1x1 convs are position-independent, so the
  first T output columns are exactly the T-column program's outputs — one 1.69 GB
  resident program set serves every long shape without duplicated weights (L14).
  T <= crossover (default 1600, from the measured flex-vs-GPU crossover) keeps the
  stock GPU MLP, so the 5 short/medium rows are the untouched stock path.
- `enginetailor/models/jev/engine.py`: 4-line install hook, `JEV_ANE_MLP` env-gated,
  **default off** (rollback = the env var; stock path bit-identical when unset).
- `enginetailor/models/jev/README.md`: boundary record (commit `fa0cbc3`).
- The Core ML work runs in a persistent child of the ANE venv
  (`enginetailor-mac-ane-venv`, coremltools 9.0 / MLX 0.31.2) because `coremltools`
  must not enter the immutable Jev venv (owner decision, TASK hard constraint);
  length-prefixed FP16 frames over a pipe, engine-side transposes on the GPU (L16).

## Stage 1 — bring-up (committed early per the staged-commit budget)

Child spawn + weight load 2.1 s; all 24 per-layer programs compiled and cached in
**38.6 s** (host cache outside the evidence tree, SHA-addressed per weight digest);
`vm.swapusage` unchanged (1277.31 MB before and after) — the 1.69 GB resident set
holds beside the loaded model exactly as the handoff probe measured. Jev CPU smoke
PASS before and after every edit. (Repo-wide `enginetailor.smoke` FAIL is the
documented pre-existing `qwen35_dlite`/`mlx_lm` environment gap, present at the
dispatch base before any action — see runs/jev-profile/RESULT.md and
runs/jev-profile-r2b/RESULT.md; unrelated to Jev, unfixable under the immutable-venv
policy. Recorded, not worked around.)

## Stage 2 — the falsifier: bridge cost (TASK.md Measurements step 1, the go/no-go)

The task pre-registered this exact test: *"Measure the pipe round-trip and the
GPU->CPU->ANE activation transfer inside the per-layer budget... If the bridge alone
erases the advantage, STOP and report the measured bridge cost — that is the
falsifier, not a failure."* The bridge erased the advantage. At T2786:

| piece | ms/layer |
|---|---:|
| ANE predict, child-side (handoff probe, isolated) | 41.11 |
| ANE predict through our pipe (11.4 MB FP16 in + 11.4 MB out) | 52.97 |
| **pipe transport overhead** | **11.86** |
| engine-side feed ops (fp16 cast, pad, transpose, eval) | 0.44 |
| engine-side GPU->host copy (`np.asarray(feed).tobytes()`) | 9.52 |
| engine-side host->GPU + join ops + eval | 1.05 |
| **wired ANE path total (measured directly, layer 0, real row-655 activations)** | **72.91** |
| stock GPU MLP (same input, same process) | **70.75** |

`runs/jev-ane-mlp-offload-r3/per-layer-e2e.json`: layer 0 GPU/ANE = 0.970, layer 23 =
0.966 — the wired offload is **3-4 % slower than the GPU MLP it replaces**, per layer,
at the shape where the isolated advantage was largest (1.75x). The isolated 31.2
ms/layer advantage is consumed by 11.9 ms pipe transport + 11.0 ms engine-side bridge
+ ~9 ms of `mx.eval` serialization of the feed/join graph against the serial forward.

Supporting measurements (`runs/jev-ane-mlp-offload-r3/bridge-cost.json`): the padded
predict is shape-independent (T2786 full 52.97 ms, T2288 padded 53.25 ms, T512 padded
53.19 ms) — the ANE runs the full 2786-wide convolution regardless of true T, so
padding is free relative to the full call and the fixed-shape design is sound; the
cost is the boundary, not the compute.

## Stage 2b — end-to-end row timing (warm engine, same process, 3 calls/row)

Against the stock tip's registered A/A anchor row medians
(`et-jev-m1pro/anchors/aa-bench`, commit 73c3f52, 12 valid blocks, visit CV 0.16 %):

| row | tokens | stock tip ms | ANE-wired ms | delta |
|---|---:|---:|---:|---:|
| 655 | 2786 | 4788.3 | 5656.0 | **+18.2 %** |
| 1481 | 2676 | 6994.7 | 8022.0 | **+14.7 %** |
| 1196 | 2733 | 4983.8 | 5688.8 | **+14.1 %** |
| 1177 | 2288 | 4793.6 | 5524.8 | **+15.3 %** |
| 673 (GPU path, crossover) | 318 | 560.4 | 549.1 | within noise |

Every offloaded row regresses far beyond the win bar's 1 % per-row guard
(Bonferroni over 8 rows); the suite-level projection is ≈ +9.6 % (worse). The four
un-measured rows (1567, 357, 323, and the gate rows) route through the unchanged
stock GPU path by the crossover policy. **The win bar cannot be met on this
design; per the pre-registered go/no-go this is STOP.** The paired A/B
(`enginetailor.models.jev.bench`) and `gate_final` were therefore not run: with
every offloaded row 14-18 % slower in a same-process comparison against a 0.16 %
CV anchor, the registered A/B could only confirm the regression, and the budget's
stage ordering (bridge go/no-go first) exists precisely to stop here.

## Correctness (measured, though not the deciding axis)

- Per-layer MLP output rel-RMSE vs the stock GPU path on real row-655 activations:
  **0.0021-0.0219 across the 24 layers** (monotonically better in depth), in the
  0.026 class the handoff probe measured for the isolated program.
- All 8 timing rows through the ANE-wired engine complete; probabilities match the
  stock anchors to <= 0.0016 absolute (e.g. row 655: [0.1213, 0.8787] vs stock
  [0.1209, 0.8791]; row 1481: [0.7833, 0.2167] vs [0.7817, 0.2183]). No
  stock-supported decision changes. The FP16 numerics are not the failure mode.

## Evidence inventory (all untracked, orchestrator-owned)

`runs/jev-ane-mlp-offload-r3/`: `bridge-cost.json` (pipe round-trips),
`per-layer-e2e.json` (GPU vs ANE-wired per layer), `in-engine-correctness.json`
(per-layer rel-RMSE + row probabilities + warm-engine row timings),
`evidence-summary.json` (consolidated). Compiled packages stay in the host cache
(`~/.claude/cache/enginetailor-jev-ane-mlp/2786.mlpackage/`, 24 packages,
SHA-addressed) outside the evidence tree per the 128 MB archive rule.

## Recipes and skills consulted

- Recipe `ane-resident-mlp-gain-needs-unified-memory-headroom` — **HELD**: its
  memory preconditions were satisfied this time (the fixed-shape 1.69 GB set held
  resident swap-clean; no swap growth in any measured pass), which is exactly why
  the failure moved to the next boundary the recipe family warns about: the
  transfer cost of the offload. The recipe's failure-mode list ("multiplying an
  isolated per-layer ANE speedup across layers") predicted this result's shape.
- Recipe `ceiling-estimates-expire-when-the-tip-moves` — **HELD**: the -13.1 %
  suite ceiling from the handoff probe was an isolated-predict projection; the
  wired-path measurement at the actual tip supersedes it, and the direction
  disposition now records the measured (negative) wired ceiling, not the stale
  positive one.
- Skills: `.claude/skills/apple-ane/SKILL.md` + `references/lessons.md` (L11
  tanh-SiLU, L14 resident limit, L16 GPU-side transpose — all applied);
  `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` (paired-visit protocol, A/A
  anchor reuse) read per the decision protocol. Metal KernelWiki queried
  (`mwiki query "Core ML ANE conv layout FP16 flexible shape RangeDim"` and
  `"ANE Neural Engine coremltools program placement speed"`): no directly
  applicable page (top hits were MLX quantization-path and MSL references);
  cited pages: `mlx-qmm-path-comparison`, `msl-optimization` (reviewed, not relied
  on for a decision).
- Head-start artifacts consumed as instructed: `ane.py.partial-v1` (pipe protocol,
  child design — reviewed, fixed two real bugs: the mlpackage staging suffix that
  crashed `model.save`, and a closure-capture miss on `crossover`),
  `engine.py.diff.partial-v1` (hook applied verbatim),
  `flex-shape-probe/lean-probe.py` + RESULT (working RangeDim/fixed program
  reference and the measured shape policy that forced the fixed-T2786 design).

## What would reopen the direction

1. **An in-process Core ML path in the Jev interpreter** (owner-approved
   `coremltools` in a rebuilt frozen venv): removes the 11.9 ms/layer pipe
   transport; the remaining engine-side 11 ms could then shrink inside one runtime.
   The wired math then becomes 41.1 + ~11 = 52 ms vs 70.75 — a real ~26 % per-layer
   win at T2786, projecting roughly -8 % suite before serialization effects.
2. **A zero-copy GPU<->ANE handoff** (IOSurface / MLTensor-backed array instead of
   host bytes): removes most of the 9.5 ms GPU->host copy and the 11.9 ms pipe
   payload transport.
3. The ANE compute itself is proven: fastest measured whole-MLP fabric on this chip
   at these shapes, numerically in class, resident-safe at 24/24 layers.

The committed source stays default-off (`JEV_ANE_MLP` unset/0 = stock bit-for-bit);
it is the direction's measured boundary record, not a runtime variant. Per the
verdict contract, a routine reject does not become a permanent variant, and no
default path changed (regressions: none — the tip is the stock path).

## Deviations from the plan (implementation notes)

- The hybrid flex+fixed policy was replaced by fixed-only + zero-padding: the
  flex-shape probe's own numbers (flex 113.8 ms vs GPU 72.3 at T2786; flex only
  1.41x at T512 where the fixed program is 1.50x) make the flexible program
  strictly dominated once padding is free, and one program set respects L14.
- The paired A/B and gate_final stages were not run — the pre-registered bridge
  go/no-go (TASK Measurements step 1) failed, which the task defines as the STOP
  point. Their omission is the budget working as designed, not a skipped
  acceptance: no win is claimed.
- Two bring-up bugs in the preserved partial were fixed rather than rewritten
  (staged-commit budget stage 1: review, fix, commit).

TASK-DONE jev-ane-mlp-offload-r3

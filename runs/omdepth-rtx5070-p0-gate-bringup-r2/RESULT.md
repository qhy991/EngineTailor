---
slug: omdepth-rtx5070-p0-gate-bringup-r2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: median_latency_ms_per_pair@1280
metric_before: 396.86
metric_after: 288.54
metric_direction: lower
sla_target:
metric_level: L1
cell: omdepth-rtx5070-latency
gate_module: omoe.gate_omdepth
precision: fp16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: omdepth-p0-bringup
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Under omoe.gate_omdepth on the RTX 5070 Laptop (sm_120, torch 2.13.0+cu130) the registered gate is green — oracle self-consistent (max|Δ|=0), candidate vs oracle EPE=0.0132/D1=0.02% within bars — the negative control convicts a broken stereo path (EPE=49.23), and the board tip re-measures at 288.54 ms median-of-3 (peak 1286.5 MiB) with guardrail EPE 0.7727/D1 0.60%, matching the standalone tip in $ANE_OMDEPTH_ROOT/RESULT.md; the P0 bring-up/verify direction is complete as a measurement SLA and claims no e2e WIN."
direction_evidence: RESULT.md,runs/omdepth-rtx5070-p0-gate-bringup-r2/gate.log,runs/omdepth-rtx5070-p0-gate-bringup-r2/bench-repeat-3-summary.json
direction_reopen_trigger: "manager opens an optimize phase and dispatches a change_class=candidate task against omdepth-rtx5070-latency (this measurement direction only re-verifies; it does not itself pursue a speedup)."
summary: "Measurement-only re-verify green on this box: GATE PASS + CONTROL PASS + guardrail PASS, board median-of-3 288.54 ms — r1 harness precondition (intake substrate) now satisfied."
---

# RESULT: OMDepth P0 (re-verify) — stereo tip under `omoe.gate_omdepth`

## Verdict: STOP (measurement SLA met) — no e2e WIN claimed

Measurement-only, `change_class: measurement`, `integration_policy: archive_only`.
No OMDepth or omoe product source was edited (git tree at `HEAD == .task-base`
`7b6e00ac`, empty diff). This task **re-verifies** the registered gate + board
harness on the RTX 5070 box and archives numbers; the `win_bar` explicitly says
"no e2e WIN claim this task", so this is `verdict: STOP` with direction outcome
`TESTED_STOP / MEASURED_STOP`, not WIN/ENABLE. Everything is green.

### Why r2 (what r1's independent verify tripped)

r1 was green in science (GATE PASS, CONTROL PASS, guardrail PASS, best-of-3
274.24 ms) but the supervisor's independent verify failed a **harness
precondition**: the registered `optimization_intake_path`
(`targets/omdepth-modelv3-rtx5070-pp1280/ecosystem/intake.json`) was absent from
the worktree because the substrate base excluded `targets/.../ecosystem/`. That is
now fixed on the campaign integration branch (base commit `7b6e00ac`). Confirmed
in this worktree:

- `intake.json` **present and git-tracked**.
- `sha256 = 8dc9db65b068e37757ec46ecc61b29f93a96bb2cb56d051f5015ac0a318a9201`
  — **exactly matches** contract `optimization_intake.sha256` /
  `optimization_intake_sha256`. Contract step-0 passes.

Nothing about the measurement changed; this is a clean re-verify.

## Environment / manifest

| field | value |
|---|---|
| GPU (leased) | NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120 · `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`) |
| stack | python 3.12.13 · torch 2.13.0+cu130 · cuda 13.0 · conda env `ane` |
| engine | `$ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth` (BridgeDepth + `checkpoints/modelv3.pth`) |
| workload | B=1 stereo @1280×720 fp16, dataset `20260616train_test_random20` (20 pairs) |
| vendor probe | `runs/omdepth-rtx5070-p0-gate-bringup-r2/vendor-env.md` — tip-critical `torch`+`flashinfer 0.6.14` present (exit 0); `deep_gemm`/`sgl_kernel`/`flash_attn.cute` absent but only tip-recommended and irrelevant to this torch-only stereo gate. |

## Decision protocol trace

1. **MEMORY** — op-class is stereo-depth (BridgeDepth/OMDepth-modelv3), not an LLM
   tip; `recipe_ids: none`, so no recipe/ANTI to consult. The standalone tip
   (`$ANE_OMDEPTH_ROOT/RESULT.md`) already establishes the optimized default
   (`DEFAULT_OPT = "cudnn,tf32,clast,monohalf,compile"`) as a verified WIN
   (274 ms steady / ~290 ms cold vs 396.86 ms baseline). This task's mandate is
   **re-verify, do not re-optimize** (out-of-scope: speedups, `bridgedepth.py`
   edits, merging the prior WIN).
2. **EVIDENCE** — no new speedup, so no new profiling required. The gate's own
   timing + the pinned bench are the measurement surface. Faithful gate reports
   e2e candidate median 284.9 ms; the exact `benchmark_command` reports
   per-pair medians (below).
3. **HYPOTHESIS** — falsifiable claim: *"With the intake substrate now committed,
   `omoe.gate_omdepth` prints GATE PASS + CONTROL PASS on this box and the board
   tip re-measures within the standalone tip's 274–293 ms band with the quality
   floor held (EPE ≤ 0.95, D1 ≤ 1.5)."*
4. **TRY** — smoke → gate → negative control → bench ×3 → guardrail (results
   below). Smoke re-run PASS after the (zero) edits.
5. **JUDGE** — claim **HELD**. STOP for this measurement direction: SLA met,
   numbers archived, no optimization WIN claimed. Reopen only via a dispatched
   `change_class=candidate` optimization task (see `direction_reopen_trigger`).

## Results (this box, this session)

### Gate — `python -m omoe.gate_omdepth` → **GATE PASS**
(`runs/omdepth-rtx5070-p0-gate-bringup-r2/gate.log`)

- `[1]` oracle self-consistency `max|Δ| = 0.000e+00` (atol 1e-4)
- `[2]` candidate vs oracle **EPE = 0.0132** (bar ≤ 0.05), **D1 = 0.02%** (bar ≤ 1.0)
- `[3]` shape/finite OK, cand `(1, 720, 1280)`
- e2e candidate **284.9 ms** median of 3 (min 268.2 / max 311.3)

### Negative control — `--negative-control` → **CONTROL PASS**
(`runs/omdepth-rtx5070-p0-gate-bringup-r2/gate-negctl.log`)

- broken candidate (`OMDEPTH_OPT=break_stereo`, stereo encoder zeroed) vs oracle
  **EPE = 49.2345, D1 = 100.00%** (bar EPE > 0.05) → gate correctly **REJECTS**.

### Benchmark — pinned `benchmark_command` ×3 (fresh cold `conda run` each) 
(`runs/omdepth-rtx5070-p0-gate-bringup-r2/bench-repeat-{1,2,3}-summary.json`)

| repeat | median ms | mean ms | p90 ms | peak MiB |
|---|---|---|---|---|
| 1 | 291.20 | 290.43 | 293.26 | 1286.5 |
| 2 | 275.10 | 275.32 | 281.21 | 1286.5 |
| 3 | 288.54 | 288.68 | 293.47 | 1286.5 |
| **median-of-3** | **288.54** | — | — | **1286.5** |

Primary metric `median_latency_ms_per_pair@1280` = **288.54 ms**. The 275–291 ms
spread across cold fresh processes is the laptop GPU's boost-clock/thermal state
under the pinned `warmup=1`, documented in `$ANE_OMDEPTH_ROOT/RESULT.md` (steady
boost ≈ 269–276 ms; cold ≈ 289–293 ms) — not a regression.

### Guardrail — `check_disp_regression.py` on repeat-3 `pred_disp` → **GATE PASS**
(`runs/omdepth-rtx5070-p0-gate-bringup-r2/guardrail.log`)

- **MEAN EPE = 0.7727** (floor ≤ 0.95), **D1 = 0.60%** (floor ≤ 1.5) over all 20 pairs.

## Match to the standalone tip (`$ANE_OMDEPTH_ROOT/RESULT.md`) — not merged

| metric | standalone tip | this re-verify | match |
|---|---|---|---|
| median ms/pair @1280 fp16 | 274.22 steady / 289–293 cold | 288.54 (median-of-3, cold) | ✓ within documented boost band |
| peak allocated MiB | 1286.5 | 1286.5 | ✓ identical |
| guardrail mean EPE | 0.7730 / 0.7733 | 0.7727 | ✓ |
| guardrail mean D1 % | 0.60 | 0.60 | ✓ identical |
| gate | PASS | PASS | ✓ |

Numbers reproduce the standalone tip. Per scope, **no source was merged** — the
optimized default already lives in the external `$ANE_OMDEPTH_ROOT` engine; this
worktree only re-verifies it under `omoe.gate_omdepth`.

## Scope / delivery boundary

- **No source edits** (measurement task; `source_change_paths` empty; git diff
  `base..HEAD` empty). No variants produced (nothing to keep with a VERDICT
  docstring — measurement-only).
- Oracle / gate / harness semantics untouched.
- `RESULT.md` and all `runs/**` left **untracked/ignored** for the orchestrator
  to archive; no `git add -f`.
- GPU lease honored: only `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`), all GPU work
  under `flock /tmp/ane-rtx5070-gpu.lock`.
- `recipe_ids: none` → `recipe_outcomes: none` (nothing to classify).

TASK-DONE omdepth-rtx5070-p0-gate-bringup-r2

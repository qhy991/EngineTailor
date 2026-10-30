---
slug: minicpm-ane21-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: "n/a (A/A roles, same commit)"
metric_after: "n/a (A/A roles, same commit)"
metric_direction: lower
sla_target: "registered mode=calibrate GATE PASS and CONTROL PASS with unchanged dispatch HEAD"
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD;native-control-family-alarm-is-not-hardware-diagnosis=HELD;ceiling-estimates-expire-when-the-tip-moves=NOT_APPLICABLE
direction_id: minicpm-ane21-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On the new CPython 3.13.3 ANE interpreter the unchanged 5f38bc4e candidate is usable for v3 timing — registered mode=calibrate GATE PASS with 10/10 valid ABBA/BAAB quartets, familywise A/A usable, numerics passing all 16 cases, all 16 semantic pairs reviewed and CONTROL PASS; no source or speed claim follows.
direction_evidence: RESULT.md,runs/minicpm-ane21-calibration/gate-v2-final/paired-calibrate-1792627236990878000/receipt.json,runs/minicpm-ane21-calibration/gate-v2-final.log,runs/minicpm-ane21-calibration/control.log,runs/minicpm-ane21-calibration/semantic/receipt.json,runs/minicpm-ane21-calibration/breakdown.json,runs/minicpm-ane21-calibration/ane-smoke/receipt.json
direction_reopen_trigger: A different interpreter, boot, or host load regime invalidates this noise distribution; re-dispatch one bounded calibration draw on the new state. No source or ceiling conclusion was formed, so nothing else is reopened by this report.
summary: Read-only calibration PASSED on the new ANE interpreter; A/A is usable at 10/10 valid quartets, numerics and 16/16 semantic pairs pass, CONTROL PASS, and the ANE placement smoke reports one ANE-placed conv at 3.45e-4 relative RMSE.
---

# RESULT — MiniCPM v3 calibration on the new ANE interpreter (2026-10-22)

## 1. Outcome

**STOP / GATE PASS / CONTROL PASS.** The bounded calibration question — *is the
unchanged candidate usable for v3 timing on the new CPython 3.13.3 interpreter,
and what is the noise distribution?* — is **answered yes**, with a measured
A/A distribution. Per the task's verdict contract this is `TESTED_STOP` with
`MEASURED_STOP`: the calibration is complete and terminal, and it makes **no
source, speed, headroom or qualification claim**. `default_on` stays false and
`win_bar_met` stays false because no candidate was measured against anything.

The one composed calibration draw was spent exactly once. The separate negative
control ran once. The bounded ANE placement smoke ran once (no retry, no tuning).
HEAD is unchanged.

## 2. Exact scope and starting state

| Item | Value |
|---|---|
| Branch | `task/minicpm-ane21-calibration` |
| HEAD and `.task-base` | `5f38bc4e8ba8a8874a41ec8827ffa0105192a57a` (identical) |
| Tracked source changes | none (measurement class; no commit created) |
| Model | `openbmb/MiniCPM5-2B`, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| Precision / workload | BF16, `agent-v1-b1-ctx4096-o256`, fresh KV, native greedy non-thinking, normal EOS |
| Interpreter | `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv`, CPython 3.13.3 |
| Packages | mlx 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.4.0, numpy 2.4.3, coremltools 9.0, safetensors 0.7.0 — all identical to `targets/minicpm5-2b-m4-bf16-agent-v1/environment-ane.lock` |
| GPU lease | `CUDA_VISIBLE_DEVICES=0` (dispatch-owned; never overridden; no CUDA probe ran) |
| Frozen originals | controller `campaigns/minicpm5-m4-ane-20261021/original-output` at `5f38bc4e` (reused, never regenerated) |
| Dispatch / deadline | 2026-10-21T23:55:49Z / 2026-10-22T01:45:48Z (not extended) |

`git status --porcelain --untracked-files=no` is empty at closeout. No tracked
source, judge, harness, frozen input, recipe, TASK or contract file was edited;
the oracle and anchors were not recaptured or re-frozen.

**The previous campaign's blocker did not reproduce.** The r3 flowtest attempt
(interpreter 3.14.3) was parked because the worker sandbox denied
`git worktree add` under the controller's `.git/worktrees`. In this worker
context that path is writable (write probe OK) and the trusted collector created
and removed both detached source worktrees without error (`cleanup_errors: []`).
This is the structural reason the calibration could run here.

## 3. Stage evidence

| Required stage | Observed result |
|---|---|
| Initial `python -m enginetailor.smoke` | **SMOKE PASS** ([log](runs/minicpm-ane21-calibration/evidence/smoke-initial.log)) |
| Registered MiniCPM CPU smoke | **PASS** (not target qualification) ([log](runs/minicpm-ane21-calibration/evidence/minicpm-smoke.log)) |
| Branch / HEAD / versions / clean source | recorded before any model job ([log](runs/minicpm-ane21-calibration/evidence/initial-state.log)) |
| CPU host check | M4 Mac16,10, 16 GiB, 10 GPU cores, 81 % free, swap used 630 MiB, thermal pressure 0, no lock holders, no heavy processes ([json](runs/minicpm-ane21-calibration/evidence/host-check.json)) |
| Common-lock usability | `lock_run.py -- true` exit 0 ([log](runs/minicpm-ane21-calibration/evidence/lock-usability.log)) |
| Skills / recipes provenance | read from this dispatch base at `5f38bc4e`; sha256 recorded in [skill-provenance.log](runs/minicpm-ane21-calibration/evidence/skill-provenance.log) |
| ANE placement smoke | completed; receipt below ([receipt](runs/minicpm-ane21-calibration/ane-smoke/receipt.json), [log](runs/minicpm-ane21-calibration/evidence/ane-smoke.log)) |
| Semantic collection and review | 16/16 complete pairs collected, all reviewed `identical`, `--check-review` **ACCEPTED** ([receipt](runs/minicpm-ane21-calibration/semantic/receipt.json), [check log](runs/minicpm-ane21-calibration/evidence/semantic-check.log)) |
| Registered composed calibration | invoked **once**, **GATE PASS**, 45 min 13 s ([log](runs/minicpm-ane21-calibration/gate-v2-final.log)) |
| Separate negative control | invoked **once**, **CONTROL PASS**, 72 s ([log](runs/minicpm-ane21-calibration/control.log)) |
| Paired A/A timing | 10/10 valid ABBA/BAAB quartets, 40 arms, 0 contaminated ([receipt](runs/minicpm-ane21-calibration/gate-v2-final/paired-calibrate-1792627236990878000/receipt.json)) |
| Per-case / category / suite breakdown | [breakdown.json](runs/minicpm-ane21-calibration/breakdown.json) |
| CPU admission power | script rejects the receipt schema (`ValueError: receipt has no blocks`); no adapter was written, per TASK ([log](runs/minicpm-ane21-calibration/evidence/admission-power.log)) |
| Final smokes | both **PASS** ([smoke](runs/minicpm-ane21-calibration/evidence/smoke-final.log), [minicpm smoke](runs/minicpm-ane21-calibration/evidence/minicpm-smoke-final.log)) |

Skill/recipe provenance at Git source `5f38bc4e8ba8a8874a41ec8827ffa0105192a57a`:
`skills/enginetailor-measurement-design/SKILL.md` `181efc62…`,
`skills/enginetailor-measurement-design/references/metal.md` `89119043…`,
`skills/enginetailor-hillclimb/SKILL.md` `c977ab26…`, `recipes/INDEX.md`
`c901db2c…`, `growing-window-ramp-cost-is-first-touch.md` `5ff07853…`,
`native-control-family-alarm-is-not-hardware-diagnosis.md` `fb1a1b78…`,
`ceiling-estimates-expire-when-the-tip-moves.md` `3998fac0…`. The apple-ane
skill (`SKILL.md`, `references/protocol.md`, lessons L26/L27/L31/L32/L51) was
read for the smoke.

## 4. Registered calibration result

Command (trusted runner under the common outer lock; the runner selected the
immutable `gate_command`, mode `calibrate`):

```sh
python <controller>/orchestrate/lock_run.py \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  python <controller>/orchestrate/acceptance_runner.py "$PWD" --timeout-seconds 4800
```

| Part | Result |
|---|---|
| Semantics | ACCEPTED (`SEMANTIC REVIEW ACCEPTED`) |
| Numerics (gate_v2, FP32 oracle + anchors) | **PASS**, 16/16 cases, no confident-position flips, `corrupt_rejected: true`, `public_passes_anchors: true`, `realistic_negatives_rejected: true`, `oracle_content_sha256=2883ef8a…` |
| V1 continuity (reported only) | en 262/262 (1.0000), zh 168/171 (0.9825) |
| Timing (paired v3, A/A) | `completed`, `usable: true`, 10 quartets, 40 arms, 5 ABBA + 5 BAAB, 0 contaminated |
| Gate verdict | **GATE PASS** (exit 0, exactly one verdict line) |

A/A workload numbers (roles A/B are the *same* commit, not a speedup):
one-sided exact Wilcoxon `p_faster = 0.9199`, `p_slower = 0.0967`,
Hodges–Lehmann `workload_gain = −0.1906 %` (log-ratio −0.001906). Familywise
usability rule: 34 directional tests (workload both ways + 16 cases both ways),
threshold `0.05/34 = 0.001471`; smallest observed directional p is
`0.024414` (`retrieve-en-exception`, p_slower), so no family member reaches the
threshold — **usable**.

Per-quartet log gains (A/B), in collection order:

```text
-0.002093  -0.000055  +0.003596  -0.006759  -0.003031
-0.004788  -0.005525  +0.000349  +0.002753  -0.001908
```

mean `-0.001746`, SD `0.003440` (0.344 %), min `-0.006759`, max `+0.003596`.
Contamination: none — every arm recorded zero swap-out growth, no swap-used
growth, and thermal level 0 before and after; all 10 quartets are valid and no
replacement draw was needed. Arm wall times were 29.40–30.05 s (median 29.65 s)
including the untimed prewarm pass and model load.

## 5. Per-case and aggregate breakdown (descriptive only)

From the 40 retained arms (medians across arms; prompt/output tokens are fixed
by the frozen trajectories):

| case | prompt tok | out tok | latency ms | TTFT ms | decode ms/tok | TTFT share |
|---|---:|---:|---:|---:|---:|---:|
| tool-zh-search | 342 | 25 | 1673.9 | 473.8 | 50.01 | 28.3 % |
| tool-en-read | 338 | 21 | 1472.3 | 472.6 | 49.97 | 32.1 % |
| tool-zh-json | 89 | 19 | 1043.0 | 149.4 | 49.66 | 14.3 % |
| tool-en-route | 89 | 26 | 1391.1 | 148.8 | 49.63 | 10.7 % |
| code-zh-fix | 76 | 26 | 1389.4 | 147.2 | 49.71 | 10.6 % |
| code-en-fix | 83 | 44 | 2289.2 | 148.1 | 49.78 | 6.5 % |
| code-zh-review | 77 | 20 | 1090.2 | 147.1 | 49.63 | 13.5 % |
| code-en-test | 91 | 45 | 2334.3 | 149.0 | 49.68 | 6.4 % |
| retrieve-en-exception | 2029 | 42 | 4901.1 | 2779.2 | 51.90 | 56.7 % |
| retrieve-zh-exception | 2032 | 33 | 4458.0 | 2798.1 | 51.98 | 62.8 % |
| retrieve-en-summary | 126 | 41 | 2160.5 | 172.3 | 49.70 | 8.0 % |
| retrieve-zh-table | 100 | 7 | 464.6 | 167.1 | 49.46 | 36.0 % |
| history-zh-plan | 181 | 36 | 1987.3 | 242.8 | 49.84 | 12.2 % |
| history-zh-correction | 183 | 5 | 441.9 | 241.9 | 50.05 | 54.8 % |
| history-en-plan | 168 | 38 | 2084.7 | 240.5 | 49.85 | 11.6 % |
| history-en-correction | 169 | 5 | 437.7 | 238.9 | 50.07 | 54.6 % |

Per category (equal weight; geometric means within an arm, medians across arms):

| category | latency ms | TTFT ms | decode ms/tok | TTFT share |
|---|---:|---:|---:|---:|
| tool_use | 1376.4 | 265.4 | 49.84 | 19.3 % |
| coding | 1687.9 | 147.9 | 49.72 | 8.8 % |
| retrieval | 2163.8 | 687.5 | 50.71 | 31.8 % |
| conversation | 947.7 | 240.9 | 50.02 | 25.5 % |
| **suite** | **1477.4** | **284.0** | **50.08** | **19.2 %** |

Suite metric spread across the 40 arms: min 1470.07 ms, median 1477.44 ms,
max 1498.30 ms — a 1.91 % min-to-max band. Peak MLX memory was identical in
every arm (`5 837 574 252` bytes ≈ 5.44 GiB). Every arm's swap and host-state
fields are in `breakdown.json` (`arms[]`): zero swap-out growth, zero thermal
pressure, swap used 630–652 MiB. Arm identities are all
`source_commit = 5f38bc4e…`, `variant = candidate`, `trajectory =
frozen-original`, `reference_sha256 = 622b5c1e…`, `suite_sha256 = 9d7c0174…`.

## 6. ANE placement smoke (environment evidence, not a speed claim)

One task-owned script ([ane_placement_smoke.py](runs/minicpm-ane21-calibration/ane-smoke/ane_placement_smoke.py))
built **one** MIL 1×1 conv from JSON `model.layers.0.mlp.gate_proj.weight`
(BF16 read with safetensors and cast exactly to FP16; [6144, 2048]) on input
[1, 2048, 1, 512], `compute_precision=FLOAT16`, `CPU_AND_NE`, iOS18 target, with
its compiled cache in a temporary directory outside `runs/`. The MLX model was
not loaded in that process. It ran under the common lock once.

| Field | Value |
|---|---|
| Convert / save / load | 0.125 s / 0.006 s / 0.260 s |
| MLComputePlan placement | `ios18.conv` (the only non-const op) → `MLNeuralEngineComputeDevice`; `all_on_neural_engine: true` |
| Predicts | 3 warmups + 10 timed |
| Core ML internal (`last_predict_duration`) | median 1.732 ms (1.668–2.011 ms) |
| Python wall | median 3.023 ms (2.793–4.024 ms) |
| Process CPU / wall over the 10 predicts | 0.0190 s / 0.0319 s = **0.596** |
| Accuracy vs float64 product | relative RMSE **3.454e-4**, worst-row relative L2 3.637e-4 |
| Free disk `/System/Volumes/Data` | 100 GiB before and after |
| `ANECompilerService` "Validation failure" log | **not retrievable**: `log show` exited 64, `log: Cannot run while sandboxed` |

Honest reading of the CPU-time rule: the receipt marks
`completed_on_cpu` because 0.596 ≥ 0.5, which is the literal L31 fallback
criterion. It is not a clean fallback diagnosis here: the compute plan places
the only non-const op on the ANE, Core ML's own internal time is 1.73 ms of a
3.02 ms call, and the residual ≈1.3 ms is host marshalling of an 8 MB I/O pair.
Because the L26 compiler-log check is denied in this sandbox, a silent ANE
compile rejection cannot be fully excluded. No retry or tuning was attempted.
This smoke grants nothing; the successful gate above does not depend on it.

## 7. Recipes, memory and semantics

- `growing-window-ramp-cost-is-first-touch` — **HELD**. The registered collector
  warms every arm with one untimed whole-suite pass before its measured pass, and
  the A/A arms show no cold-first-arm penalty (spread 1.91 %, first-quartet gain
  −0.21 %, well inside the quartet SD of 0.34 %). The prewarm lesson is
  preserved; the recipe's CUDA first-touch *cause* is **not** claimed to be
  proved on Metal.
- `native-control-family-alarm-is-not-hardware-diagnosis` — **HELD**. The single
  directional p = 0.0244 was evaluated as one member of the pre-registered
  34-test family (threshold 0.001471), not read as a hardware alarm; the protocol
  was frozen before data, every arm and every quartet is retained, and nothing
  was retried until pass.
- `ceiling-estimates-expire-when-the-tip-moves` — **NOT_APPLICABLE**. This
  read-only calibration forms no headroom/ceiling estimate and closes or skips
  no direction against a profile, so the recipe's mechanism had no object here;
  the task explicitly makes no inference about recoverable source headroom.

Memory: `recipes/INDEX.md` shows the MiniCPM entries and these three recipes;
`EXPERIENCE.md` contains no previous calibration of this 3.13.3 interpreter, so
no prior trial was redrawn and no rejected mechanism was retried.

Semantics: a named reviewer (flame-chase first chaser, deepseek-v4.1-flash-1017)
read all sixteen complete original/candidate pairs — tool-call XML, JSON, Python
fixes, retrieval facts, multi-turn history, language, finish reason, token
counts and truncation. All sixteen are **exactly identical** (byte-identical
decoded text and identical token IDs); no case needed a change judgment. The
`pairs.json` sha256 (`eedbab5e…`) matches the archived flowtest A/A collection,
as expected for the same commit and variant.

## 8. Admission power

The task asks for CPU-only admission power from the retained A/A blocks if
`admission_power.py` accepts their schema. It does not: the paired v3 receipt
stores `quartets`/`arms`, not `blocks`/`weights`, and the script exits
`ValueError: receipt has no blocks`. No adapter was written, as TASK directs.
The actual receipt path for the manager's adapter is
`runs/minicpm-ane21-calibration/gate-v2-final/paired-calibrate-1792627236990878000/receipt.json`
(40 arm files beside it). Direct usability evidence instead: familywise A/A
usable at n = 10 with the smallest one-sided exact p of 1/1024 representable.

## 9. Cost and cleanup

| Interval (UTC) | Wall |
|---|---|
| Dispatch → closeout | 23:55:49 → about 00:50 (≈ 55 min), inside the 110-minute budget |
| CPU checks, lock probe, ANE smoke, semantic collection | about 23:56 → 23:59 (≈ 3 min) |
| Registered calibration invocation | 23:59:22 → 00:44:35 (45 min 13 s; collector arm window 43 min 58 s) |
| Negative control invocation | 00:44:41 → 00:45:53 (72 s) |
| Breakdown, admission-power attempt, final smokes, report | 00:46 → closeout |

One measurement owner throughout; the common lock was never nested. No model job
is resident at closeout, no Core ML process from the smoke survives, and
`cleanup_errors` is empty. No package was installed, upgraded or removed; the
shared venv and stock site-packages were not mutated. No downloads, oracle
captures or anchor freezes occurred; no CUDA vendor probe ran. Temporary Core ML
packages live only under `TMPDIR`, not in `runs/`.

## 10. What this does and does not establish

Established: the new interpreter + unchanged candidate is a usable measurement
apparatus for paired v3, with a measured A/A distribution (quartet log-gain SD
0.344 %, suite spread 1.91 %), numerics PASS against the frozen FP32 oracle and
anchors, semantic parity on all 16 real requests, and CONTROL PASS.

Not established: any speedup, any default-on change, any recoverable source
headroom, any ANE model-level benefit, and any final qualification or scientific
saturation. A/A A and B are roles of the same commit, never a speedup. The
supervisor's fresh independent verification is outside this worker and is not
replaced by these results.

TASK-DONE minicpm-ane21-calibration

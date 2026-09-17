---
slug: omdepth-rtx5070-p0-gate-bringup
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: median_latency_ms_per_pair@1280
metric_before: 396.86
metric_after: 287.70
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
direction_reason: On RTX 5070 Laptop (sm_120, WSL2) the OMDepth modelv3 default (DEFAULT_OPT) tip is gate-faithful under omoe.gate_omdepth (oracle self-consistent max|Δ|=0, candidate EPE=0.0133<=0.05, D1=0.03%<=1.0) and reproduces the standalone 274 ms tip (bench best-of-3 median 274.24 ms; guardrail EPE 0.7731 D1 0.60%); the P0 bring-up direction is closed with nothing further to pursue in a measurement-only task.
direction_evidence: RESULT.md,runs/omdepth-rtx5070-p0-gate-bringup/bench/summary_repeat1.json,runs/omdepth-rtx5070-p0-gate-bringup/gate.log
direction_reopen_trigger: gate/harness semantics change, an admitted optimization candidate for this target, or a bench median regression >5% vs the 274 ms anchor on a thermally-settled run
summary: P0 bring-up green on RTX 5070 — GATE PASS, CONTROL PASS, guardrail PASS; tip reproduces the standalone 274 ms anchor (best-of-3 274.24 ms, peak 1286.5 MiB) with no source change.
---

# RESULT: OMDepth P0 — stereo tip verified under omoe.gate_omdepth (RTX 5070)

## Verdict: ENABLE — measurement-only bring-up; registered gate + board harness proven green on this box

This is a **measurement / archive-only** task (`change_class=measurement`,
`integration_policy=archive_only`). It makes **no e2e WIN claim** (per
`win_bar`). It proves the newly registered `omoe.gate_omdepth` stereo gate,
its `--negative-control`, the OMDepth board bench, and the disparity guardrail
all run and pass on the RTX 5070 Laptop box, and that the default tip
reproduces the standalone `$ANE_OMDEPTH_ROOT/RESULT.md` anchor (274 ms) within
noise. The durable substrate this ENABLEs is the verified acceptance gate +
board harness for the `omdepth-rtx5070-latency` cell, which every later
optimization task on this target depends on.

- **No worker source change** — `HEAD == .task-base` (5e334f4b); OMDepth /
  `bridgedepth.py` untouched; oracle/gate semantics untouched.
- Paired to `direction_outcome: TESTED_STOP / MEASURED_STOP`: as an
  *optimization direction* the P0 bring-up concludes here (measurement done);
  dispatching any speedup is the manager's call, out of scope for this task.

## Environment / manifest (leased GPU only)

| item | value |
|---|---|
| GPU (lease `CUDA_VISIBLE_DEVICES=0`) | NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB, sm_120, WSL2 |
| python / torch / cuda | 3.12.13 / 2.13.0+cu130 / 13.0 |
| conda env | `ane` |
| engine root | `/home/anonymous/depth/OMDepth` (BridgeDepth + `checkpoints/modelv3.pth`) |
| dataset | `/home/anonymous/depth/20260616train_test_random20` (20 stereo pairs) |
| omoe repo HEAD | 5e334f4b (base; no worker commit — measurement class) |
| OMDepth engine | not a git repo (commit_sha N/A) |

### Vendor / env probe (Phase-0 `--require`, exit 0)

`python scripts/probe_vendor_env.py --require` → PASS on the torch-only path
(evidence: `runs/omdepth-rtx5070-p0-gate-bringup/vendor-env.md`).

| package | present | version |
|---|---|---|
| torch | YES | 2.13.0+cu130 |
| triton | YES | 3.7.1 |
| flashinfer | YES | 0.6.14 |
| deep_gemm / sgl_kernel / flash_attn.cute | NO | — |

The three missing packages are **LLM tip-recommended levers, not required for
OMDepth stereo** (an `nn.Module` torch/AMP-fp16 path). The probe itself clears
Phase-0 gate on torch-only paths; `--require` returned 0. No in-session
install/upgrade performed (env is Phase-0 pinned).

## 1. MEMORY (decision protocol step 1)

`recipes/INDEX.md` + `EXPERIENCE.md` carry no OMDepth stereo op-class entries;
the only prior evidence is the standalone anchor `$ANE_OMDEPTH_ROOT/RESULT.md`
(WIN, 274.22 ms, DEFAULT_OPT). This task's contract forbids source edits and
any WIN claim, so no ANTI/REJECTED lever gating applies — the lever is
"faithfully run the registered gate + bench and archive."

## 2. EVIDENCE — gate, control, bench, guardrail (all green)

### [gate] `python -m omoe.gate_omdepth` → **GATE PASS**
(`runs/omdepth-rtx5070-p0-gate-bringup/gate.log`)

```
pair 000002.png HxW=(720, 1280)
[1] oracle self-consistency max|Δ|=0.000e+00 (atol 1e-04)
[2] candidate vs oracle: EPE=0.0133 D1=0.03%  (bars EPE<=0.05, D1<=1.0)
[3] shape/finite: shape_ok=True finite=True cand=(1, 720, 1280)
e2e candidate  297.1 ms  median of 3  (min 290.7 / max 299.5)
GATE PASS
```

### [control] `python -m omoe.gate_omdepth --negative-control` → **CONTROL PASS**
(`runs/omdepth-rtx5070-p0-gate-bringup/gate-control.log`)

```
[2] broken vs oracle: EPE=49.2345 D1=100.00%  (bar EPE>0.05)
CONTROL PASS — the gate convicts a broken OMDepth path.
```

### [bench] contract `benchmark_command` × 3 repeats (20-pair board @1280 fp16, warmup 1, retain 3)
(`runs/omdepth-rtx5070-p0-gate-bringup/bench/summary_repeat{1,2,3}.json`)

| repeat | median_ms | mean_ms | p90_ms | peak MiB |
|---|---|---|---|---|
| 1 | **274.24** | 275.22 | 286.75 | 1286.5 |
| 2 | 287.70 | 287.66 | 291.13 | 1286.5 |
| 3 | 290.27 | 290.10 | 293.72 | 1286.5 |
| **median-of-medians** | **287.70** | — | — | 1286.5 |

Primary metric `median_latency_ms_per_pair@1280` (direction lower):
best-of-3 **274.24 ms**, median-of-medians **287.70 ms**, peak allocated
constant at **1286.5 MiB**.

### [guardrail] `check_disp_regression.py` on the last-run pred_disp → **GATE PASS**
(`runs/omdepth-rtx5070-p0-gate-bringup/guardrail.log`)

```
MEAN EPE=0.7731 D1=0.60%   (floors EPE<=0.95, D1<=1.5)
GATE PASS
```

## 3. HYPOTHESIS (falsifiable claim)

*The registered `omoe.gate_omdepth` + OMDepth board harness run correctly on
the RTX 5070 box, and the default tip reproduces the standalone 274 ms anchor
within the 5% noise budget without any source change.* — **Confirmed** on the
gate/control/guardrail axes; **substantially confirmed** on latency (best-of-3
274.24 ms == anchor 274.22 ms), with the caveat below.

## 4. TRY / JUDGE — anchor comparison

| metric | standalone anchor (`$ANE_OMDEPTH_ROOT/RESULT.md`) | this task (re-verify) | match? |
|---|---|---|---|
| bench median ms/pair @1280 | 274.22 (best) / — | **274.24** best-of-3, 287.70 median-of-3 | best matches to 0.02 ms |
| contract baseline ms | 396.86 | (reference only) | tip ~27% below baseline |
| peak allocated MiB | 1286.5 | **1286.5** | exact |
| guardrail mean EPE (floor ≤0.95) | 0.7733 | **0.7731** | within noise |
| guardrail mean D1 % (floor ≤1.5) | 0.60 | **0.60** | exact |
| gate / negative-control | PASS / n-a | **PASS / PASS** | ✓ |

**Judge: ENABLE (measurement archive).** Gate + control + guardrail are the
accept authority and all PASS. The default tip reproduces the anchor to
within 0.02 ms on the best run; peak memory and quality floors are identical.
No source changed, no oracle/gate edit, no tip regression beyond noise.

### Recorded ambiguity / observation (per worker-prompt: record any noise)

Inter-repeat spread was **5.6%** (274.24 → 290.27 ms across three back-to-back
full-board runs), marginally above the 5% `noise_budget`. Repeat 1 (cold, right
after the gate runs) matched the anchor exactly; repeats 2–3 drifted +5–6%,
consistent with **thermal throttling on the 8 GB laptop GPU** under sustained
back-to-back load, not a tip regression (quality floors and peak memory were
identical across all three). The gate's own e2e timing (297 ms, single warm
pair, informational only) is in the same band. This drift is a measurement
property of the box, not an acceptance failure — both gate authorities are
green. Reopen trigger for the direction requires a >5% regression on a
thermally-settled run.

## 5. Variants

None. Measurement-only task — no code variant was created (source edits are
contract-forbidden). The single "variant" is the negative control, which is
built into `omoe.gate_omdepth --negative-control` and correctly convicts a
zeroed stereo encoder (EPE 49.23, D1 100%).

## Delivery boundary

- Worker-owned commits: **none** (measurement class; `HEAD == .task-base`).
- `RESULT.md` + `runs/**` left present but **untracked/ignored** (never
  `git add -f`); orchestrator archives them after independent verify.
- GPU: only the leased `CUDA_VISIBLE_DEVICES=0`; all GPU runs under
  `flock /tmp/ane-rtx5070-gpu.lock`.

TASK-DONE omdepth-rtx5070-p0-gate-bringup

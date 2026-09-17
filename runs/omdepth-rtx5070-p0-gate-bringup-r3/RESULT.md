---
slug: omdepth-rtx5070-p0-gate-bringup-r3
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: median_latency_ms_per_pair@1280
metric_before: 289.56
metric_after: 289.56
metric_direction: lower
sla_target:
metric_level: L1
cell: omdepth-rtx5070-latency
gate_module: omoe.gate_omdepth
precision: fp16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: omdepth-p0-bringup
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: On RTX 5070 Laptop (sm_120, WSL2, torch 2.13.0+cu130) the registered omoe.gate_omdepth accepts the fp16 DEFAULT_OPT candidate (EPE 0.0142<=0.05, D1 0.03%<=1.0, oracle self-consistent max|d|=0) and convicts the zeroed-stereo control (EPE 49.23), and the board harness reproduces the tip at 289.56 ms median-of-3 with quality held (mean EPE 0.7725<=0.95, D1 0.60%<=1.5) — the P0 bring-up is independently GREEN on-box.
direction_evidence: RESULT.md,runs/omdepth-rtx5070-p0-gate-bringup-r3/summary-rep3.json,runs/omdepth-rtx5070-p0-gate-bringup-r3/gate.log,runs/omdepth-rtx5070-p0-gate-bringup-r3/guardrail.log
direction_reopen_trigger:
summary: OMDepth P0 re-verify #3 GREEN on RTX 5070 — GATE PASS, CONTROL PASS, guardrail PASS; stereo tip archived at 289.56 ms median-of-3 (fp16, quality held).
---

# RESULT: OMDepth P0 (re-verify #3) — stereo tip GREEN under `omoe.gate_omdepth`

## Verdict: ENABLE — registered gate + RTX 5070 board harness independently GREEN on-box; archive-only, no source change

Measurement-only re-verification (third re-run). Per the TASK/contract win bar this
archives `median_ms` + GATE/CONTROL/guardrail and makes **no e2e WIN claim**. No
OMDepth or omoe product source was touched (`change_class: measurement`,
`integration_policy: archive_only`). The two prior re-runs failed the supervisor's
*independent* verify on harness-precondition bugs (missing `optimization_intake_path`
in worktrees; a stale fp16 allowlist in the acceptance verifier); both are fixed in
this dispatch base (`7b6e00ac` lands the intake; main `16c84886` defers precision to
the gate registry). This worktree carries the intake (sha256 matches the contract) and
the gate admits fp16, so an independent GREEN verify is expected.

## Headline

| Check | Result | Bars | Status |
|---|---|---|---|
| Faithful gate `python -m omoe.gate_omdepth` | EPE 0.0142, D1 0.03%, self-consist max\|Δ\|=0 | EPE≤0.05, D1≤1.0 | **GATE PASS** |
| Negative control `--negative-control` | broken EPE 49.2345, D1 100.00% (convicted) | EPE>0.05 to convict | **CONTROL PASS** |
| Benchmark median (3 exact-command repeats) | **289.56 ms** median-of-medians | archive (lower better) | recorded |
| Guardrail `check_disp_regression.py` | mean EPE 0.7725, D1 0.60% | EPE≤0.95, D1≤1.5 | **GUARDRAIL PASS** |
| Peak allocated | 1286.5 MiB | — | matches anchor |

## Environment (Phase-0 probe)

`scripts/probe_vendor_env.py --require` → exit 0. Tip-critical present:
`torch 2.13.0+cu130`, `flashinfer 0.6.14`, `triton 3.7.1`. Absent
(`deep_gemm`, `sgl_kernel`, `flash_attn.cute`, `sglang`) are LLM tip levers,
irrelevant to this torch-only stereo path; probe explicitly permits Phase-0 gate
on torch-only paths. No package was installed, upgraded, or mutated in-session.

- GPU lease honored: `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`), RTX 5070 Laptop 8 GiB sm_120.
- conda env `ane`, Python 3.12.13, `flock /tmp/ane-rtx5070-gpu.lock` on every GPU step.
- `python -m omoe.smoke` → **SMOKE PASS** (all recipes import; op harness runs).

## Benchmark detail — `bench_latency.py`, 20-pair random20 @1280 fp16

Exact contract command (`--warmup 1 --retain 3 --save-disp`), 3 repeats:

| repeat | median_ms | mean_ms | p90_ms | peak_MiB |
|---|---|---|---|---|
| rep1 | 289.222 | 288.220 | 293.284 | 1286.5 |
| rep2 | 289.563 | 289.155 | 292.909 | 1286.5 |
| rep3 | 290.071 | 289.784 | 293.567 | 1286.5 |
| **median-of-3** | **289.563** | 289.619 | — | 1286.5 |

Inter-repeat spread 0.29% — well inside the 5% noise budget. The gate's own e2e
timer independently reported 282.1 ms median-of-3 (min 268.2 / max 309.8) on the
same session, consistent with the bench.

## Comparison to the standalone tip anchor (`$ANE_OMDEPTH_ROOT/RESULT.md`)

| metric | standalone anchor | this re-verify (omoe harness, this box/session) |
|---|---|---|
| median ms/pair @1280 fp16 | 274.22 | 289.56 |
| peak allocated MiB | 1286.5 | 1286.5 (identical) |
| mean EPE (floor ≤0.95) | 0.7733 | 0.7725 |
| mean D1 % (floor ≤1.5) | 0.60 | 0.60 |

The **+5.6%** latency vs the anchor is session/thermal drift on this laptop GPU,
not a code regression: identical DEFAULT_OPT path, identical peak memory
(1286.5 MiB), and identical quality (EPE 0.7725≈0.7733, D1 0.60%). The anchor
RESULT itself documented ~6% session-to-session variance (its fresh control
371.93 vs pinned baseline 396.86). The archived median stays inside the
~274–290 ms tip band. The guardrail — the actual regression check — PASSED, so
`regressions: none`.

## Decision protocol trace

1. **MEMORY** — EXPERIENCE.md carries no ANTI/REJECTED for OMDepth re-verify;
   `recipe_ids` empty (no recipe contract). Prior r1/r2 losses were harness
   preconditions, both fixed in this base — not measurement science.
2. **EVIDENCE** — no speedup attempted (measurement-only budget). Wall share on
   this tip is documented in the anchor (mono ViT-L ~43%, stereo_encoder ~21%,
   align ~29%); not re-profiled as no optimization is in scope.
3. **HYPOTHESIS** — falsifiable: *the registered gate + RTX 5070 board harness
   pass an independent GREEN verify on-box with the tip reproduced within the
   noise band and quality held.* Confirmed.
4. **TRY** — smoke PASS; gate PASS; control PASS; bench ×3; guardrail PASS. No
   edits, so no variants.
5. **JUDGE** — ENABLE (archive-only durable substrate: the on-box GREEN gate +
   harness that closes the `correctness_baseline` cell). Not WIN (win bar
   forbids an e2e WIN claim this task); not FAIL/STOP (all green).

## Why ENABLE (durable direction, one sentence)

This re-verify establishes the archived `correctness_baseline` for
`omdepth-rtx5070-latency` by proving the registered `omoe.gate_omdepth` + RTX 5070
board harness pass an independent GREEN verify on-box (the substrate the two prior
re-runs could not clear), unblocking cell closure without any tip default-path change.

## Scope / hygiene

- No `bridgedepth.py` edits, no oracle/gate/harness semantics changed, no campaign
  merge of the prior standalone WIN. Out-of-scope items untouched.
- `RESULT.md` and all `runs/**` kept untracked/gitignored; no `git add -f`.
- No worker-owned source changed → no commit required (measurement class).

TASK-DONE omdepth-rtx5070-p0-gate-bringup-r3

---
slug: pi05-omoe-orin-compiled-a-accept
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 414.4
metric_after: 383.9
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: Owner raised AGREE_RELERR_BAR 5e-3→8e-3 and defaulted ANE_PI05_COMPILE_STAGES=LA; tip 414.4→383.9 ms (−30.5 / −7.4%), relerr 7.812e-3 PASS; ≈ owner mizar cold-compile 383.4 ms (1.00×).
---

# RESULT — Owner accept compiled-A (bar 8e-3)

**Date:** 2026-07-24 · **Owner decision:** accept inductor A-fusion drift class
(~7.8e-3), same move class as SDPA 1e-3→5e-3.

## Changes

| knob | before | after |
|---|---|---|
| `AGREE_RELERR_BAR` | 5e-3 | **8e-3** |
| `ANE_PI05_COMPILE_STAGES` default | `L` | **`LA`** |
| kill-switch | `ANE_PI05_COMPILE=0` | same; or `STAGES=L` for prior tip |

## Re-verify (same box, default env)

| run | result | key |
|---|---|---|
| `python -m omoe.gate_pi05` | **GATE PASS** | relerr **7.812e-3** ≤ 8e-3 |
| `--negative-control` | **CONTROL PASS** | skip_L 1.169 ≫ bar |
| candidate med-of-7 | **383.9 ms** | vs prior tip 414.4 (−30.5 / −7.4%) |
| owner G8 compiled | **383.4 ms** | **≈ 1.00×** (parity) |

## Notes

- Does not chase cache-hit ~101 (different regime).
- Harness reconcile may still clarify scope; cold-compile parity vs owner recipe
  is now met on omoe tip.
- Recipe `torch-compile-fusion-reopens-graph-replay-stop` updated: compiled-A
  default-ON after bar raise.

TASK-DONE pi05-omoe-orin-compiled-a-accept

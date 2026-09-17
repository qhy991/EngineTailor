---
slug: pi05-omoe-orin-attn-sdpa
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: e2e_infer_ms
metric_before: 870.3
metric_after: 840.3
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: Owner recalibrated AGREE_RELERR_BAR 1e-3→5e-3 (faithful bf16 mem-efficient SDPA class); SDPA default-ON; gate PASS (relerr 4.395e-3); tip 870.3→840.3 ms (−30.0 ms / 3.4% vs recorded tip; matrix −42.8 ms / 4.8%).
---

# RESULT — Pi05 omoe Orin, attention path (eager → SDPA)

**Verdict: WIN (owner reopen of STOP).** Owner accepted the faithful bf16
mem-efficient SDPA reordering class (~4.4e-3 e2e) and recalibrated
`AGREE_RELERR_BAR` from `1e-3` → `5e-3`. With that bar, `ANE_PI05_ATTN=sdpa`
(now the default) is GATE PASS and clears the ≥20 ms WIN bar. Tip advances
eager **870.3 ms → candidate SDPA 840.3 ms**.

## Owner decision (2026-07-23)

Reopen condition #1 from the prior STOP RESULT fired: owner recalibrated the
Pi05 flow-matching relerr bar to the measured faithful bf16-attention class.
Precedent: Qwen/Llama bit-exact → top-1 (EXPERIENCE 2026-07-11).

| change | before | after |
|---|---|---|
| `omoe.gate_pi05.AGREE_RELERR_BAR` | 1e-3 | **5e-3** |
| `ANE_PI05_ATTN` default | eager | **sdpa** |
| kill-switch | — | `ANE_PI05_ATTN=eager` restores Phase-0 identity |

## Evidence (carried from STOP + re-verify)

**Per-stage A/B matrix** (prior STOP, med-of-7 interleaved):

| L | A | e2e ms | Δ vs eager | rel err | gate @1e-3 | gate @5e-3 |
|---|---|---|---|---|---|---|
| eager | eager | 879.6 | — | 0 | PASS | PASS |
| sdpa | eager | 861.2 | −22.2 | 5.86e-3 | FAIL | FAIL |
| eager | sdpa | 856.4 | −27.0 | 3.91e-3 | FAIL | PASS |
| sdpa | sdpa | 840.6 | −42.8 | 4.39e-3 | FAIL | **PASS** |

**Authoritative re-gate after bar flip** (`python -m omoe.gate_pi05`, default sdpa):

| run | result | key number |
|---|---|---|
| default (sdpa) | **GATE PASS** | stage-2 rel err **4.395e-3** ≤ 5e-3 |
| `--negative-control` | **CONTROL PASS** | skip_L rel err 1.169 ≫ bar |
| candidate e2e (med-of-7) | **840.3 ms** | tip; vs prior eager tip 870.3 → **−30.0 ms / 3.4%** |

(`omoe.bench_pi05` still times the frozen eager oracle — 880.5 ms — and is not
the tip metric. Tip is `forward_candidate` under the default attn backend.)

## What landed

- `omoe/model_pi05.py` — `_candidate_attn_impl` + per-call config flip in
  `forward_candidate`; default **sdpa**; per-stage env knobs retained.
- `omoe/gate_pi05.py` — `AGREE_RELERR_BAR = 5e-3` (owner).
- Recipe `recipes/sdpa-relerr-acceptance-bar-vla.md` — acceptance resolved.

Frozen oracle `forward` + guard-protected helpers untouched.

## Guardrails

- Negative control still convicts (CONTROL PASS).
- `ANE_PI05_ATTN=eager` is the correctness kill switch (identity vs oracle).
- No mizar import; torch-only SDPA path on Orin sm_87.

## Artifacts

- `runs/pi05-omoe-orin-attn-sdpa/{ab_run1,matrix_run1,gate_default,gate_sdpa_accept,bench_candidate_sdpa}.txt`
- `runs/pi05-omoe-orin-attn-sdpa/vendor-env.md`
- `scratch/{probe_sdpa_backends,ab_pi05_attn,matrix_pi05_attn}.py`

TASK-DONE pi05-omoe-orin-attn-sdpa

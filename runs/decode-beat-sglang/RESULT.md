---
slug: decode-beat-sglang
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: gen_tps_4k
metric_before: 76.9
metric_after: 78.3
metric_direction: higher
sla_target: 86.7
metric_level: L2
cell: 6
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: selective-lm-head-fp8-decode=HELD;decode-m1-gemv-vs-e2e-hbm=HELD;decode-gemm-flashinfer-tail=HELD
summary: omoe tip decode gen@4k 78.3 t/s is 0.912x same-day SGLang fp8 (85.86) — ~8.8% behind; the one legal gate-safe lever (flashinfer-cudnn-tail +2.9%) does not clear the x1.01 bar, landed as durable same-day board + reaffirmed opt-in lever.
---

# RESULT — Beat SGLang on decode (C9)

Worker: `task/decode-beat-sglang`, tip SHA `fc2db11`
(`fc2db113f716e6517fbc35a61c2febd2e0d80bbd`). Box: RTX 5070 Laptop 8GB WSL2
sm_120, `CUDA_VISIBLE_DEVICES=0` (lease), env `ane` + `ane-anchors` (SGLang
0.5.15). All GPU work under `flock /tmp/ane-rtx5070-gpu.lock`, stacks unloaded
between omoe and SGLang.

## Decision protocol trace

**(1) MEMORY.** `recipes/INDEX.md` + the three cited recipes:
`selective-lm-head-fp8-decode` (CONDITIONAL — the tip lm_head fp8+top4 `dot` path),
`decode-m1-gemv-vs-e2e-hbm` (ANTI — do not chase M=1 GEMV as e2e),
`decode-gemm-flashinfer-tail` (CONDITIONAL — env-gated flashinfer role map, opt-in).
OBJECTIVE STOP list noted (bf16 GEMV / megakernel / decode-body-bytes / … ) and
not reopened.

**(2) EVIDENCE.** Decode on this graph path is HBM-bandwidth-bound (bytes/token
dominated by body GEMMs + large-vocab lm_head), per `decode-m1-gemv-vs-e2e-hbm`
attribution; tip SHA unchanged in op-class vs the decode-diff archive, so no
re-attribution needed. Cheapest evidence = the same-day paired board rather than
a fresh nsys/ncu pass.

**(3) HYPOTHESIS.** H: omoe tip decode is within a few % of SGL fp8 and a single
legal env-gated GEMM-backend lever (`flashinfer-cudnn-tail`) can close it to
≥ SGL fp8 ×1.01 with GATE PASS. Falsifier: lever median < 86.7 t/s or < +5%
Board-A same-session.

**(4) TRY.** Same-day dual board + Board-A A/B (below). Smoke PASS before/after;
gate is the only accept authority.

**(5) JUDGE.** Hypothesis falsified for WIN, confirmed for a durable ENABLE.
Details below.

## Same-day board B — fp8 (WIN authority), 2026-07-25

| stack | gen t/s @4k | detail |
|---|---:|---|
| **omoe tip** (lm_head fp8 + top4 `dot`) | **78.3** | median-of-3 (78.3 / 78.2 / 83.2) |
| **SGLang fp8** (`--quantization fp8`, mem=0.5) | **85.86** | benchmark-pass median-of-3 (85.37 / 85.86 / 88.60) |

**omoe / SGL fp8 = 0.912× → ~8.8% behind.** WIN bar (≥ 85.86 ×1.01 = 86.7) NOT
met. Note SGL fp8 drifted **up** day-over-day (80.58 on 07-24 → 85.86 on 07-25),
so the residual widened vs the morning citation even though omoe tip nudged up
(76.9 → 78.3). Same-day re-anchoring is mandatory; the stale 07-24 SGL number
would have understated the gap.

## Fair bf16 arm (scoreboard-required, not the WIN bar)

| stack | gen t/s @4k | detail |
|---|---:|---|
| omoe bf16 (`ANE_QWEN35_DECODE_LM_HEAD=bf16`) | 73.9 | median-of-3 (73.8 / 76.9 / 73.9) |
| SGLang bf16 (mem=0.85) | *thrash* | 17–19 t/s; avail mem=0.00 GB after graph capture; **gen<50 → discarded** per noise budget |

SGL bf16 at mem=0.85 OOM-thrashes on this 8GB box today (KV pool 68352 tokens,
0.46 GB avail pre-capture). Fair-bf16 falls back to the 07-24 parity read
(omoe 71.1 ≈ SGL best-single 70.9). lm_head fp8 buys **+5.9%** over the bf16
lm_head arm (78.3 vs 73.9) — `selective-lm-head-fp8-decode` is load-bearing.

## Gate + negative control (tip default, 07-25)

- `omoe.gate_qwen35 128` → **PASS** top-1 127/128 = 99.2% (bar 98%); "Paris" probe PASS.
- `omoe.gate_qwen35 128 --negative-control` → **CONTROL PASS**, convicts broken kernel 111/128 = 86.7%.

## Board A — legal lever, same-session A/B

`ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail` (routes attn.v / gdn.a /
gdn.b / gdn.out to cuDNN; default stays torch):

| arm | gen t/s @4k | detail |
|---|---:|---|
| tip baseline (gemm=torch) | 79.7 | 79.2 / 82.9 / 79.7 |
| flashinfer-cudnn-tail | **82.0** | 73.7 / 82.0 / 85.9 |

**+2.9% same-session**, gate PASS 127/128 with the lever ON. Consistent with the
recipe's ~2.3% worker read (noisy on WSL). **Insufficient**: below the ≥5%
Board-A WIN threshold and short of SGL fp8 ×1.01. Kept opt-in / default-OFF.

## Verdict: ENABLE (`strategic_merge: true`, `default_on: false`)

Behind SGL fp8 and no single legal decode lever clears the bar, but this is not
a bare STOP: the durable **same-day decode measurement pack** (authoritative
board that corrects a stale, drifting SGL anchor) plus the **reaffirmed
gate-safe env-gated lever** (`flashinfer-cudnn-tail`, +2.9%) are wired substrate
for the next legal consumer. Worker-owned commit: recipe
`decode-beat-sglang-same-day-board` + INDEX row (smoke-validated). No oracle/gate
edits, no default-path change, no tip regression. **Residual named: ~8.8% vs SGL
fp8 (median); ~5.6% vs SGL fp8 best-single-day.**

**Next legal consumer / reopen trigger:** expand the flashinfer-cudnn-tail role
map to more byte-heavy roles under same-session gate, or tune the lm_head fp8
repair (`ANE_QWEN35_DECODE_LM_HEAD_TOPK_BF16` / `_REPAIR`). Reopen for WIN only
if a same-day board shows SGL fp8 back near ~80 t/s AND a role-map stack clears
×1.01 with GATE PASS + negative control.

## recipe_outcomes

- **selective-lm-head-fp8-decode = HELD.** Tip lm_head fp8 + top4 `dot` repair is
  gate-safe (127/128) and worth +5.9% over the bf16 lm_head arm; it is the reason
  omoe tip (78.3) leads its own bf16 arm (73.9).
- **decode-m1-gemv-vs-e2e-hbm = HELD.** ANTI reaffirmed: the flashinfer role-map
  touches only a slice of the HBM-bound byte path → +2.9% e2e, exactly the weak
  composition the recipe predicts. No bf16 GEMV/megakernel arm dispatched.
- **decode-gemm-flashinfer-tail = HELD.** flashinfer-cudnn-tail reproduced its
  small same-session lift (+2.9%, gate PASS 127/128), noisy, still opt-in — the
  recipe's CONDITIONAL/never-default-on stance holds.

## Variants (kept, env-gated)

- `ANE_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail` — VERDICT: CONDITIONAL,
  +2.9% same-session, gate-safe, default-OFF. Insufficient for the ×1.01 bar.
- `ANE_QWEN35_DECODE_LM_HEAD=bf16` — VERDICT: reference arm only; 73.9 t/s, −5.9%
  vs fp8 tip. Not a lever, used to attribute the lm_head fp8 win.

TASK-DONE decode-beat-sglang

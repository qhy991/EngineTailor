# OBJECTIVE — π₀.₅ Orin INT8 L-quant rescue (omoe)

## Target

| Field | Value |
|---|---|
| Model | π₀.₅ / Pi05 (`pi05_libero_base`) |
| Hardware | 1× Jetson AGX Orin (sm_87) |
| Engine | **omoe** (not FlashRT / mizar tip) |
| Weights | `/home/wwxq/Projects/models/pi05_libero_base` |
| Cell | 13 |
| Direction | `cold-tip-200` via L W8A8 default-ON rescue |

## Goal (one sentence)

Finish the L-quant rescue ladder so `ANE_PI05_QUANT_L` can flip **default-ON**
under the stock **8e-3** gate (≥5% / ≥20 ms vs tip), or exhaust the ladder with
a measured frontier and stop further SmoothQuant variants.

## Current tip / scoreboard (2026-07-31)

| item | status |
|---|---|
| Default tip (A-quant ON, L OFF) | ~300–305 ms; gate already **7.812e-3** |
| #7 A-weight-quant | MERGED default-ON |
| #8 L W8A8 SmoothQuant | MERGED **default-OFF** (−44 ms @ 1.37e-2) |
| Rung A g128 | STOP |
| Rung B hotlayer | STOP (floor ~1.0e-3–1.0e-2) |
| Rung C rolesubset | **ENABLE substrate MERGED**; WIN unmet; best `gate,up` skip2 α0.6 = **9.766e-3 @ −25.7 ms** |
| Next | **Rung D → E** per `campaigns/pi05-omoe-orin-int8/PLAN.md` |

## Success metrics

1. **WIN:** composed e2e action relerr ≤ **8e-3** (un-loosened) AND ≥5%/≥20 ms →
   flip `ANE_PI05_QUANT_L` default-ON.
2. **ENABLE:** ≤2e-2 + net-positive substrate, default-OFF (already have C).
3. **STOP chain:** if D/E cannot enter the WIN box, close L-quant razor and
   propose orthogonal next levers (V/KV/steps) — do not burn more per-channel SQ.

## Hard rules

- Accept authority = composed candidate-vs-oracle action relerr on compile-ON tip.
- act-quant **FUSED**; no L-W8A16; no FP8 on sm_87; no oracle/gate edits.
- One GPU, one worker at a time; do not skip ladder rungs.
- Clean-room RESULT; never open worker transcripts (manager).
- FlashRT/mizar = external reference only.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 8 |
| max_wall_hours | 48 |
| min_e2e_gain | 0.05 |
| max_consecutive_stops | 3 |
| auto_merge | false until owner re-enables |

## Attachments

- Plan: `campaigns/pi05-omoe-orin-int8/PLAN.md`
- Parent campaign: `campaigns/pi05-omoe-orin/`
- Recipe: `recipes/l-stage-w8a8-int8tc-smoothquant-sm87.md`
- Archive C: `runs/pi05-omoe-orin-l-w8a8-rolesubset/`

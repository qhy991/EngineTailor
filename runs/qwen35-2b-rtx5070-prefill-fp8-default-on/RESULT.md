# RESULT — qwen35-2b-rtx5070-prefill-fp8-default-on

**Date:** 2026-07-23  
**Tip:** post-`origin/main` merge (`9cab776`+)  
**Verdict:** **STOP** — do **not** flip tip default to `auto`. Keep opt-in
`ANE_QWEN35_PREFILL_GEMM=auto`.

## Why attempted
`migrate-fp8-role-select` on older tip: clean PP@4k bf16 **7385→8392 (1.136×)**
with gate PASS. Seemed ready for default-on.

## Evidence on current tip (empty GPU, `bench_ollama_std`)

| order | config | prompt_tps (table) | gen_tps |
|---|---|---:|---:|
| A | bf16 kill then auto | 7514 → 7333 | 77.4 → 68.5 |
| B | auto then bf16 | 7128 → 7411 | 67.6 → 77.3 |

Auto is **≲ bf16** on PP and **regresses gen** (~−12%) — consistent with 8GB
fp8 weight-copy VRAM pressure (peak graph already ~7.8GB).

Gate (after smoke soft-skip for `serve_openai`): tip default path **PASS**
127/128 when default temporarily `auto`.

## Collateral SHIP (small)
`omoe/smoke.py`: mark `omoe.serve_openai` **optional** (needs `uvicorn`).
Post-merge tip otherwise false-FAIL'd every `gate_qwen35` on lean `ane` env.

## Decision
- Tip default remains **`bf16`**.
- Opt-in auto stays documented for long-prompt PP when VRAM allows.
- Reopen default-on only after a tip where clean same-session auto ≥1.03× PP
  **and** gen guardrail ≤3% drop.

## Artifacts
- `clean_ab.log`, `confirm_ab.log`, `gate_default_auto.log`

`TASK-DONE qwen35-2b-rtx5070-prefill-fp8-default-on`

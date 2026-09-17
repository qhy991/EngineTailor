# RESULT — qwen35-2b-rtx5070-migrate-fa4-attn

**Date:** 2026-07-22  
**Tip:** `8cf7816`  
**Verdict:** **STOP** — keep tip SDPA (`F.scaled_dot_product_attention` + `enable_gqa`). FA4/Cute does **not** run on Qwen3.5 full-attn shapes here.

## Evidence

### Env
| env | FA4 (`flash_attn.cute`) |
|---|---|
| `ane` (tip) | **missing** (`ModuleNotFoundError`) |
| `ane-anchors` | import OK |

### CUDA-event leaf (anchors), shapes B=1 H=8 HKV=2 D=256 bf16 causal GQA

| T | SDPA ms | FA4 |
|---:|---:|---|
| 512 | 0.065 | **FAIL** `AttributeError: 'NoneType' object has no attribute '_trait'` (Cute/TMA compile) |
| 1024 | 0.148 | FAIL (same) |
| 4096 | 1.807 | FAIL (same) |

No e2e wiring: cannot clear gate/PP without a working FA4 path on tip.

## Decision
- Do **not** add `ANE_QWEN35_PREFILL_ATTN=fa4` default or opt-in until FA4 compiles for D=256 GQA on sm_120 **and** tip env ships `flash_attn`.
- Measurement discipline held: GPU-time under event timing; do not claim wall-only wins.

## Artifacts
- `backend_probe.log`, `scratch/fa4_sdpa_bakeoff.py`

`TASK-DONE qwen35-2b-rtx5070-migrate-fa4-attn`

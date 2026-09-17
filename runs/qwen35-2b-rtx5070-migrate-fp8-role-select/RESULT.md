# RESULT — qwen35-2b-rtx5070-migrate-fp8-role-select

**Date:** 2026-07-22  
**Tip base:** `08bda37`  
**Verdict:** **SHIP** — port B28 *selection policy* (per-role layer masks) onto existing sm_120 `fp8_gemm` / `_scaled_mm` prefill path. Reconfirm opt-in `mlp_gate_up` PP win; **DeepGEMM N/A** on sm_120.

## What shipped

```bash
# existing (still the PP winner; default tip stays bf16)
ANE_QWEN35_PREFILL_GEMM=auto
ANE_QWEN35_PREFILL_FP8_ROLES=mlp_gate_up   # default when fp8/auto
ANE_QWEN35_PREFILL_FP8_MIN_T=1024

# NEW — B28-style bands (same grammar as decode masks)
ANE_QWEN35_PREFILL_FP8_<ROLE>_LAYERS=all|even|odd|full|linear|lo-hi|i,...
# or global: ANE_QWEN35_PREFILL_FP8_LAYERS=...
```

Quantize + apply fp8 only on masked layers. Oracle `forward` / decode unchanged.

## DeepGEMM

| check | result |
|---|---|
| B200 B28 mechanism | DeepGEMM block-scaled **`down` only** on B=1 PP |
| sm_120 runtime | **N/A** — `Unsupported architecture` (inventory) |
| This task | Port **policy**, not kernel |

## Gate128 role×mask matrix

| config | top-1 | verdict |
|---|---:|---|
| tip bf16 | 127/128 | PASS |
| `auto` `mlp_gate_up` (all) | 127/128 | PASS |
| `auto` `mlp_gate_up` + `even` | 127/128 | PASS |
| `auto` `mlp_gate_up` + `linear` | 127/128 | PASS |
| `fp8` `mlp_down` `12-23` | 126/128 | PASS |
| `fp8` `mlp_down` `18-23` | 124/128 | FAIL |
| `fp8` `mlp_down` all / even / 0-11 / linear | ≤125/128 | FAIL |
| `fp8` `gate_up` + late/even `down` | FAIL | reject compose |

## Clean PP A/B @4k (`bench_ollama_std`, empty GPU)

Medians of 3 tries (prompt_tps). Peak after graph alloc ≈ **7.83 GB / 8 GB** — thrash A/Bs are invalid.

| config | prompt_tps | × bf16 | gen_tps | note |
|---|---:|---:|---:|---|
| bf16 | 7385 | 1.000× | 75.0 | baseline |
| `auto` gate_up **all** | **8392** | **1.136×** | 76.4 | **WIN** (reconfirm + beat historical 1.065×) |
| `auto` gate_up **linear** | 7999 | **1.083×** | 73.8 | WIN, milder |
| `auto` gate_up **even** | 7383 | ~1.00× | 66.4 | gate OK; PP noisy/flat |
| `fp8` down **12-23** | 7308 | 0.99× | 76.6 | gate OK; **no PP win** |

**ANTI:** a prior same-session run reported `auto` ≈1555 t/s (~0.21×). That was **VRAM thrash**, not a kernel regression — discarded.

## Decision

1. **Ship** layer-mask plumbing (this branch).
2. Keep tip default **bf16**; recommend opt-in `ANE_QWEN35_PREFILL_GEMM=auto` for PP.
3. Do **not** default-on `mlp_down` masks — no PP lift; many bands fail gate.
4. Do **not** reopen DeepGEMM until sm_120 proof.
5. Complements (does not reopen) `decode-body-bytes` STOP on decode HBM.

## Cite

- Transfer: `docs/B200-TO-5070-TRANSFER.md` row #4
- Prior PP win: `runs/qwen35-2b-rtx5070-prefill-fp8/`
- B200 policy source: EXPERIENCE B28 / tip-scoreboard-refresh

## Artifacts

- `pp_ab_clean.log`, `gate_sweep.log`, `gate_auto_{even,linear}.log`, `pp_ab_and_extra_gates.log`

`TASK-DONE qwen35-2b-rtx5070-migrate-fp8-role-select`

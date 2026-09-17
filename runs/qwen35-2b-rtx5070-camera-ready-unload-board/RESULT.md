---
slug: qwen35-2b-rtx5070-camera-ready-unload-board
verdict: MEASUREMENT
gate: PASS
gate_stage1: 127/128
default_on: false
metric_name: gen_tps_4k
metric_after: 82.2
summary: same-day unload tip gen 82.2 vs SGL fp8 81.98 (1.003x); PP tip 8130.8 vs SGL fp8 13141. Gate PASS 127/128.
---

# Camera-ready unload board — Qwen3.5-2B / RTX 5070

**Date:** 2026-07-25 (utc `20260725T152102Z`)  
**Tip SHA:** `f323316` (`f3233160ed0377d6977c6b4a23beb018f0d367ce`)  
**SGLang:** 0.5.15 · fp8 `mem-fraction-static=0.5` · bf16 `mem-fraction-static=0.85`  
**Protocol:** unload between arms; `flock /tmp/ane-rtx5070-gpu.lock`; depth 4096, n_gen=128; omoe median-of-3; SGL process median-of-3 (benchmark pass).

## Decode gen_tps @4k

| stack | gen t/s | notes |
|---|---:|---|
| **omoe tip** (lm_head fp8) | **82.2** | tries [82.2, 83.2, 81.7] |
| **SGLang fp8** | **81.98** | tries [81.98, 76.67, 83.8]; mem=0.5 |
| omoe bf16 lm_head | 74.9 | `ANE_QWEN35_DECODE_LM_HEAD=bf16` |
| SGLang bf16 | 61.57 | tries [60.58, 62.31, 61.57]; mem=0.85 |

- tip / SGL-fp8 = **1.003×** (+0.3% vs SGL)

## Prefill prompt_tps @4k

| stack | PP t/s |
|---|---:|
| omoe tip | 8130.8 |
| omoe bf16 | 8120.2 |
| SGLang fp8 | 13141.02 |
| SGLang bf16 | 7864.45 |

## Gate

- `omoe.gate_qwen35 128` → **PASS 127/128 = 99.2%**
- `--negative-control` → **CONTROL PASS** (111/128 = 86.7% correctly rejected)

## Kill-switches (declared surfaces)

- `ANE_QWEN35_PREFILL_GEMM`
- `ANE_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS` / `ANE_QWEN35_PREFILL_FP8_ROLES`
- `ANE_FP8_ACT_QUANT`
- `ANE_FP8_DG_MIN_FREE_GB`
- `ANE_QWEN35_DECODE_LM_HEAD`

Artifacts under `/home/anonymous/omoe/runs/qwen35-2b-rtx5070-camera-ready-unload-board/evidence/`.


# RESULT — qwen35-2b-rtx5070-omoe-vs-sglang-20260724

**Date:** 2026-07-24  
**Measured tip:** `f6fa4cd` (pre-merge; docs land after `origin/main` merge)  
**Verdict:** MEASUREMENT — same-day dual board @4096, `n_gen=128`

## Precision (omoe tip)

| path | default |
|---|---|
| decode body GEMMs | **bf16** |
| decode `lm_head` | **fp8 + top4 bf16 repair (`dot`)** |
| prefill GEMMs | **bf16** |

Tip is **mixed**, not full-stack fp8. SGLang `--quantization fp8` is full-stack fp8. Both stacks use **bf16** activations (not fp16).

## Decode gen_tps @4k

| stack | gen t/s | notes |
|---|---:|---|
| **omoe tip** (lm_head fp8) | **76.9** | median-of-3 in-process (75.1 / 76.9 / 78.4) |
| **SGLang fp8** | **80.58** | process median-of-3 (81.69 / 80.58 / 79.73), `mem-fraction-static=0.5` |
| **omoe bf16** (`ANE_QWEN35_DECODE_LM_HEAD=bf16`) | **71.1** | median-of-3 (70.9 / 71.1 / 71.2) |
| **SGLang bf16** | **67.14** | process median-of-3 (70.89 / 67.14 / 64.39), `mem=0.85` (`0.5` OOM) |

- tip vs SGL-fp8: **0.95×** (~4.6% behind) — Board B re-anchor today  
- bf16 vs SGL-bf16: median **1.06×**, but SGL-bf16 is VRAM-tight (~0.27 GB free); best single **70.89 ≈ omoe 71.1 (parity)**

## Prefill prompt_tps @4k

| stack | PP t/s |
|---|---:|
| omoe tip | 7890 |
| omoe bf16 | 7812 |
| SGLang fp8 | **13161** (med) |
| SGLang bf16 | 8562 (med) |

## Artifacts

`SCOREBOARD.md` / `SCOREBOARD.json`, omoe + SGLang logs, OOM evidence `sglang_bf16_mem05_oom_try1.log`, `ollama_std_*.json` snapshots.

Also mirrored under `scratch/bench_results/omoe_vs_sglang_20260724T102437Z/`.

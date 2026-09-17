# Fair remasure — omoe tip vs PhyAI (same protocol)

**Date:** 2026-07-25  
**Purpose:** Reviewer CRITICAL — replace mixed wall/CUDA-Event + unequal N comparison
with one timer and one sample plan on both sides.

## Protocol

| field | value |
|---|---|
| timer | CUDA Event around model step |
| warmup / timed | 3 / 5 |
| contract | B=1, bf16, 10 flow steps, dense M=968 |
| omoe tip env | COMPILE=1 STAGES=LA CUSTOM_OPS=down GRAPH=1 ADARMS_TABLE=1 ORCH_CACHE=1 FUSED_A=1 FUSED_A2=1 |
| harness | `scratch/align_pi05_omoe_vs_phyai.py` |
| script | `scratch/remeasure_fair_tip_vs_phyai.sh` |

## Results

| side | median | IQR | range [min,max] |
|---|---:|---:|---|
| omoe tip | **313.27** | 6.29 | [309.46, 320.35] |
| PhyAI | **333.88** | 1.43 | [333.33, 334.90] |

delta (PhyAI − omoe) = **+20.61 ms**.

Logs: `omoe_align.log`, `phyai_align.log`, `SUMMARY.md`.

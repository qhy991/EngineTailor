# RESULT — Omoe vs SGLang evolution board (2026-07-22)

## Drawing idea (from your references)
- **X = Round** (optimization milestone), not wall-clock days.
- **Y = speedup = SGLang_ms / Omoe_ms** (1.0 = parity; >1 Omoe faster).
- **Panels** = TPOT / B=1 TTFT / batched TTFT (like the 3-metric figure).
- **Callouts** on step jumps (like the VibeServe annotated ladder).
- Hollow **green** markers = **fresh same-day tip** remeasure.

## Fresh tip (this session)

| metric | Omoe | SGLang | speedup |
|---|---:|---:|---:|
| TG@4k bf16 | **2.692** | 3.250 | **1.207×** |
| TG@8k bf16 | **2.829** | 3.473 | **1.227×** |
| PP@4k bf16 | **28.200** | 29.562 | **1.048×** |
| PP@8k bf16 | **63.800** | 64.323 | **1.008×** |
| PP@4k fp8 | **23.700** | 24.718 | **1.043×** |
| PP@8k fp8 | **53.200** | 53.859 | **1.012×** |
| B16×512 bf16 | **48.040** | 49.970 | **1.040×** |
| B16×512 fp8 | **33.600** | 39.950 | **1.189×** |

## Method gains (largest verified jumps)

| round / method | cell | before→after (Omoe) | vs SGLang effect |
|---|---|---|---|
| FlashInfer RMSNorm | B=1 TPOT | 18.1→13.6 ms/tok | still ≪ SGL then; foundation |
| CUDA-graph decode maturity | B=1 TPOT | ~13→**2.79** | crosses/beats SGL (~3.1) |
| CUDA-graph prefill | B=1 TTFT@128 | 15.5→**4.25** | overtakes SGL short TTFT |
| Split-QKV + fusions | B16×512 bf16 | 59.5→~48–50 | near SGL parity |
| DeepGEMM FP8 block-scale | B16×512 fp8 | 38.9→**33.7** | **~1.19×** vs SGL fp8 |
| B28 selective `down` DG | B=1 FP8 PP | 25.4/55.8→**23.7/53.0** | clears SGL FP8 SLA |

## Provenance honesty

- Historical rounds cite EXPERIENCE / `runs/*/RESULT.md` **same-session A/B** where available.
- Early TPOT uses a fixed early SGL decode anchor (3.093); tip TG uses **fresh** SGL medians.
- Absolute ms drift across days ±0.5–1; judge method wins on paired A/B, tip on fresh board.

## Figures

- `fig_ratio_panels.png` — 3-panel ratio evolution
- `fig_annotated_ladder.png` — annotated step ladders


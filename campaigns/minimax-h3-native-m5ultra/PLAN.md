# Campaign PLAN — minimax-h3-native-m5ultra (DRAFT, owner-dispatched on owner/minimax-h3-native-engine)

Suite = five frozen cells, wall-time weighted (owner 2026-11-24), ~779 s. Admission is byte-identical only:
Layer N was calibrated and found unusable (`runs/minimax-h3-native-engine/layer-n/LAYER-N.md`).

## Where the time goes (warm medians)

| stage | suite seconds | share | 1344x768 alone | note |
|---|---:|---:|---:|---|
| DiT denoise | 566 | 72.7% | 433 | 1344 has 3.3x the video tokens of 768 but 6.3x the denoise time: superlinear, attention-heavy at 32k tokens |
| video VAE decode | 91 | 11.6% | 56 | 2x2+ tiles; wait >> root-gpu (MPSGraph child buffers) |
| DiT load (int8 prep + mapping) | 73 | 9.4% | 14.5 | constant per process |
| Qwen text encoder | 25 | 3.2% | 4.9 | constant |
| audio VAE | 2 | 0.3% | 0.6 | — |

## Directions (one task each; exact = must stay byte-identical)

| id | direction | target | exact-compatible? | status |
|---|---|---|---|---|
| T0 | `denoise-1344-attribution` — xctrace Metal System Trace of t2v-1344 and t2v-768 denoise: per-kernel GPU share (SDPA vs QKV/FC1/FC2 int8 GEMM vs AdaLN/RoPE glue), achieved TF vs MPP peak | 73% stage | measurement only | **first; decides T1/T2** |
| T1 | `denoise-exact-glue` — remove copies/transposes/casts and dispatch overhead around the GEMMs and SDPA that do not change arithmetic | denoise | yes, by construction | after T0 |
| T2 | `denoise-attention` — at 32k tokens attention likely dominates; a faster SDPA almost certainly reorders the softmax/accumulation | denoise 1344 | **no** under current rules | needs owner protocol decision |
| T3 | `video-vae-1344` — VAE decode tiling/encoding at 1344x768 (56 s); exact only if tile overlap/blend arithmetic is unchanged | 11.6% | partly | after T0 |
| T4 | `dit-load-prep-a` — overlap load with the text encoder, faster bit-identical int8 quantizer | 9.4% | yes | task file ready |
| T5 | `text-encoder-overlap` — overlap Qwen streaming with DiT mapping (pairs with T4) | 3.2% | yes | merge into T4 |

Judge cost: fast ~13 min (t2v-512 + t2v-768), full ~80 min (5 cells x 3 pairs), so at most ~6 full trials per 8 h.

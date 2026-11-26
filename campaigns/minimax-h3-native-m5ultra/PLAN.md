# Campaign PLAN — minimax-h3-native-m5ultra (DRAFT, owner-dispatched on owner/minimax-h3-native-engine)

Suite = six frozen 22-frame shots of the owner's micro-drama 《第十七层晴光》 ep.2, wall-time weighted
(owner 2026-11-26). Admission is byte-identical only: Layer N was calibrated and found unusable
(`runs/minimax-h3-native-engine/layer-n/LAYER-N.md`).

The script-length long takes (1344×768, 243/362 frames) are **milestone-only** and never enter
`suite_generate_s`.

## Where the time goes

Measured facts that survive the workload change (bring-up profile, 2026-11-24 → 11-26):

| stage | measured | note |
|---|---:|---|
| DiT load (int8 prep + first-touch mapping) | 12.7–14.5 s | constant per process: every cell maps the same 134 GB |
| Qwen text encoder | 4.8–5.1 s | constant per process |
| audio VAE | 0.5–1.7 s | mostly host command encoding |
| video VAE decode | 128 s at 1344×768×243 | scales with frames; the long-take probe |
| DiT denoise | 2020 s at 1344×768×243 (20 steps) | superlinear in tokens: attention-heavy |

**Per-cell medians for the new 22-frame shape are not measured yet.** The freeze that produces them
was stopped partway at the owner's request, so the suite total, the stage shares and the tier times
below stay unset until it finishes. What is already clear is the shape of the trade:

- A fresh process pays ~18 s of fixed cost (load + text encoder) whatever the shot is. At 22 frames
  a 896×512 shot is expected to be roughly 35–45 s end to end, so **fixed cost is expected to be on
  the order of half of it**, against ~25% at 56 frames and ~4% at the 243-frame long take.
- That moves leverage toward everything that overlaps or removes per-process work (T4/T5 below) and
  away from raw denoise throughput — the reverse of the 768p/1344 production story, which is why the
  milestone long takes exist.

## Directions (one task each; exact = must stay byte-identical)

| id | direction | target | exact-compatible? | status |
|---|---|---|---|---|
| T0 | `attribution-22f` — xctrace Metal System Trace of `s1-establish` and `s4-water` denoise: per-kernel GPU share (SDPA vs QKV/FC1/FC2 int8 GEMM vs AdaLN/RoPE glue), achieved TF vs MPP peak; plus a host-side view of the fixed ~18 s | measurement only | n/a | **first; decides T1/T2** |
| T1 | `denoise-exact-glue` — remove copies/transposes/casts and dispatch overhead around the GEMMs and SDPA that do not change arithmetic | denoise | yes, by construction | after T0 |
| T2 | `denoise-attention` — a faster SDPA almost certainly reorders the softmax/accumulation | denoise | **no** under exact-only admission | needs an owner protocol decision |
| T3 | `video-vae-decode` — tile plan and conv kernels; exact only if tile overlap/blend arithmetic is unchanged | VAE | partly | after T0; matters most if a long take is judged |
| T4 | `dit-load-prep-a` — overlap load with the text encoder, faster bit-identical int8 quantizer; leverage rises with the shorter shots | fixed cost | yes | task file ready |
| T5 | `text-encoder-overlap` — overlap Qwen streaming with DiT mapping (pairs with T4) | fixed cost | yes | merge into T4 |

## Judge cost

Per run: one cell, fresh process. Tier composition is in `orchestrate/minimax_h3_judge.py`:

| tier | cells | pairs | runs (incl. warm-up) | estimate | owner budget |
|---|---|---:|---:|---|---|
| fast | `s1-establish` + `s3-intervene` | 2 | 5 | ~3–4 min | ≤ 20 min |
| full | all six | 2 (AB/BA) | 13 | ~9–11 min | ≤ 50 min |

Both estimates are pending the A/A twin that also sets `noise.cell` / `noise.suite`; the twin is
paused with the freeze. The tier composition is fixed by the cells and the pair count, so if the
measured numbers come out badly the pair count drops before the cell list does.

## Order of work

1. Finish the freeze → `testdata/h3-baseline-capture.json` + the reference store, and the per-cell
   medians that fill the two tables above and the worker template's weights.
2. A/A twin at `full` → `noise.cell`, `noise.suite`; write the judge config, pin its sha256 in
   `gate_judge.py`.
3. T0 attribution.
4. T1/T4/T5 as exact-compatible candidates; T2/T3 only if the owner opens a numeric protocol.
5. Milestone long take (one or two shots) to confirm a win at production shape.

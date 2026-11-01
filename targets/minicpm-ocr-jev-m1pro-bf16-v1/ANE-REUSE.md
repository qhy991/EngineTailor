# ANE reuse brief for MiniCPM-OCR-Jev on the M1 Pro (owner 2026-10-31)

Owner direction: the Neural Engine is the primary lever for this campaign, and every ANE task reviews
and reuses the earlier recipes and successful experience before it designs anything. This brief is the
index; the sources are authoritative. Cite the lesson or ledger id you rely on in RESULT.md.

## Required reading for every ANE task

1. `.claude/skills/apple-ane/SKILL.md` and `references/lessons.md` (L1-L25). Load the skill; use
   `scripts/ane_probe.py` and `scripts/gpu_ane_overlap.py` rather than writing new probes.
2. `recipes/ane-resident-mlp-gain-needs-unified-memory-headroom.md` (CONDITIONAL): why every
   MiniCPM5 ANE port lost end to end on 16 GiB hosts.
3. `enginetailor/models/clef_flash/ane.py` and `a04.py`: the one ANE design admitted on this chip.
   Reuse `ane.py` (MIL builder, content-addressed cache, `seal()`), its conv layout and its scaling.
4. `~/Documents/Infinity/Agent4Kernel/clef-stack-ane-20261016/evidence/LEDGER.jsonl` and the
   `stk*/` receipts: the measured candidate ladder on this exact host.
5. `$ENGINETAILOR_METAL_KERNELWIKI/mwiki` queries for Core ML / ANE, conv layout and FP16 scaling.

## What worked on this chip (reuse first)

| source | design | measured |
|---|---|---|
| Clef stk004 (A04) | 5632 of 12288 MLP columns per layer as per-channel int8 on the ANE, 512-token tiles, both shares summed on the GPU | +20.0 % workload, 32 layers 2629 ms vs C14 3286 (1.25x); qualified on text and images (L21, L25) |
| Clef stk001 / stk002 | GPU-side handoff, GPU share issued first | +5.1 % / +8.4 % (L15, L16: the handoff transpose belongs on the GPU) |
| Clef stk015 / stk016 | CPU share beside GPU + ANE | +3.8 % / +3.7 % |
| L6, L13 | GPU and ANE overlap almost perfectly; one layer split near 50/50 is 1.8-1.9x the GPU MLP | paired |
| L1, L7 | FP16 conv layout beats plain matmul on the ANE | measured |
| L11 | tanh-form SiLU after an ANE conv; sigmoid/SiLU loses ~7.5 % | measured |

## What failed (do not repeat)

| source | design | measured |
|---|---|---|
| Clef stk008 | 1024-token tiles | -2.1 % |
| Clef stk011 | mixed-precision split | -12.9 % |
| L5 | per-block int8/int4 weights | fall off the ANE |
| L14 | more than ~2.4 GB of resident program weights | every switch reloads |
| L15 | CPU-side handoff, 0.23 split | -37 % on 32 layers |
| L20 | one static activation scale chosen on a few layers | FP16 overflow in deep layers; bound per layer or per call |
| MiniCPM5 M1 Pro (`m1p-minicpm-ane-prefill`) | K=12 resident FP16 MLP layers | 2.05-2.18x per layer, yet TTFT +10..14 % with the host already swapping |
| MiniCPM5 M4 length-gated K=12 | numeric gate PASS | failed semantic review; keep complete-answer checks for precision changes |

Contested, so measure it on Jev before choosing: per-channel int8 ANE weights. Clef A04 put 5632
columns per MLP on the ANE as per-channel int8 and qualified on text and images (L25), while L4 measured
8.7e-3 relative RMSE on whole Clef GEMMs (budget 2.5e-3) and the MiniCPM5 recipe saw 2.9-6.9x the GPU
error with no gain. m4a012 (M4) ranks neurons by their int8 error and keeps the worst on FP16 or the
GPU. Price a partial, error-ranked int8 share against gate_final; do not port a whole matrix as int8.

## Jev-specific fit (what each task must establish on Jev's shapes)

- Text: 24 layers, hidden 2048, MLP 6144. All 24 MLPs as FP16 programs would hold ~1.8 GB of ANE
  weights, per-channel int8 ~0.9 GB; a Clef-style column share is a fraction of that.
  Timing rows hold 266-2786 tokens, so fixed 512-token tiles with a padded tail cover every row with at most 6 calls per layer.
- Vision tower: 24 blocks, width 1024, MLP 4096, 652-4820 patches per request (two images). Lesson
  L25: once the language model is faster, the BF16 vision tower dominates and competes for the same
  ~2.4 GB resident budget. Price tower MLP and text MLP shares against that one budget.
- Memory: the BF16 engine already reached a 7.1 GiB buffer cache and one 12 GB visit
  (`CALIBRATION.md`); every benchmark visit caps the MLX buffer cache at 1 GiB. Watch `vm_stat`
  swap-outs through every measured pass; a swapping arm is not a measurement.
- Environment: `coremltools==9.0` is not yet in the immutable Jev interpreter. A task that needs it
  states the exact install as a prerequisite for owner approval, or probes in
  `~/Documents/Infinity/Agent4Kernel/enginetailor-mac-ane-venv` (coremltools 9.0, MLX 0.31.2) and
  records the version difference.
- Judge: `enginetailor.models.jev.gate_final` decides every precision-changing candidate (owner
  2026-10-27); lessons L23 and the recipe above say to also report decision margins near threshold.

## Suggested order (the manager decides from measured evidence)

1. ANE fit probe (read-only): per-GEMM `ane_probe.py` on Jev's text MLP and tower MLP shapes at the
   timing-row token counts, FP16 and per-channel int8, placement, error against the FP32 oracle,
   `gpu_ane_overlap.py` beside the real tip kernels, and the resident budget split.
2. Clef-A04-style text MLP column split, sized by step 1 and by memory headroom.
3. Vision-tower MLP on the ANE inside the remaining budget.
4. Compose with any int8_g64 GPU lane only after each part is admitted alone.

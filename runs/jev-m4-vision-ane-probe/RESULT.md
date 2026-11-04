# jev-m4-vision-ane-probe — bounded feasibility probe: can one Jev vision-tower block run on the ANE?

Measurement-only probe. No source edits. Environment: `$PY` (mlx 0.32.4 / mlx-vlm 0.7.11 /
coremltools 9.0), `$MODEL` = MiniCPM-OCR-Jev-56960237, row 655 (grid 4820 patches,
timing split of jev-corpus/workload.json).

## Step 1 — capture real block-0 input/output + GPU block time

DONE (receipt: `runs/jev-m4-vision-ane-probe/step1-meta.json`, tensors
`block0-input.npy` / `block0-rpe.npy` / `block0-cu_seqlens.npy` /
`block0-output-gpu.npy`).

- Row 655, tokens 2786, grid_thw (1,54,54, 1,34,56) → seq_len 4820 patches,
  cu_seqlens [0, 2916, 4820] (2 segments, max seg 2916), block 0, hidden 1024.
- Engine built exactly as `bench.visit` does (Engine() = FP16 compute + compiled
  tower). Block-0 input reproduced via the verbatim stock pre-block
  (patch_embed conv3d, h+pos, pos/rpe cast to fp16) — input dtype fp32.
- GPU block time (eager block 0, eval-bounded, 5 samples, median): **77.48 ms**
  samples [79.12, 78.61, 77.03, 76.46, 77.48].
- Production compiled 24-block body median: 1729.04 ms → per-block ≈ 72.0 ms.
  (The task's ≈55 ms/block estimate came from the pre-FP16 1326 ms tower; with
  the current FP16 incumbent the per-block GPU price is ~72-77 ms — the ANE bar
  to beat is re-stated at verdict time with both numbers.)
- Capture run: eager block-0 output saved (fp32, shape (4820, 1024)).

## Step 2 — Core ML program for block 0

(pending)


## Step 2 outcome — blocked (recorded by the orchestrator after the worker stalled)

The worker captured the step-1 tensors and GPU block time, then spent its budget attempting to express the
tower block (attention over cu_seqlens + layernorms + MLP + rotary) as a Core ML program, and stalled in a
long thinking/design loop before producing a compilable program. No ANE block measurement was obtained.

**What is established**: the unit-level bar for the vision-on-ANE lever (L1) is the measured GPU block time
**77.5 ms eager / ~72 ms in the compiled 24-block body** — an ANE block must beat ~72 ms at 4820 patches to
make the whole-tower idea worth building. That bar, plus the step-1 captured tensors
(`block0-input.npy`, `block0-rpe.npy`, `block0-cu_seqlens.npy`, `block0-output-gpu.npy`), is the reusable
state for a future attempt (a stronger model or manual MIL build).

**Verdict**: feasibility UNPRICED (blocked at Core ML conversion of the attention block). The lever stays
open with a concrete falsifier bar (~72 ms/block on the ANE at 4820 patches). Note the lane-probe result
re-ranked int8-ANE above this lever anyway (predict lane ~1.4 s/row, column-linear, ~-15..-18% suite if
int8 is ~2x), and int8 reuses the existing per-layer MLP program pattern instead of a new attention program.

## Deliberately not done

- No whole-tower Core ML build; no two-image GPU/ANE split measurement; no source change.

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

## Step 1 (MLP unit) — ANE vs GPU for the block's MLP sublayer

DONE (receipt: `runs/jev-m4-vision-ane-probe/step1-mlp-meta.json`; tensors
`block0-h2.npy`, `block0-mlp-out-gpu.npy`).

Setup: real block-0 h2 (post-attention) computed on the GPU from the captured
block-0 input (`sanity: recomputed block0 max|Δ| vs captured GPU block output
= 0.0062`, fp16 rounding scale). The priced unit is
`y = fc2(gelu_tanh(fc1(LN2(h2))))` on the (4820, 1024) production tensor.

**GPU MLP (part of the 77.5 ms block), fp16, eval-bounded, 5 samples, median:**
**24.53 ms** (samples [24.76, 24.22, 24.52, 24.20, 24.49]). So the MLP is
~32 % of the eager block's 77.5 ms.

**Core ML MLP program** (layer_norm + linear fc1 4096×1024 + gelu(tanh) +
linear fc2 1024×4096, fp16, content-addressed cache under
`~/.cache/enginetailor-jev-vision-ane/`):

| pad | compile_s | placement (MLComputePlan) | predict median (5 samples) | max\|Δ\| | rel-RMSE |
|-----|-----------|---------------------------|----------------------------|---------|----------|
| 4820 (exact) | 0.4 | 5/5 compute ops on `MLNeuralEngineComputeDevice` (9 consts unplaced) | **13.77 ms** | 0.0498 | 0.00327 |
| 4864 (+44 zero-pad) | 0.4 | identical — all 5 compute ops on NE | **12.98 ms** | 0.0498 | 0.00326 |

- Placement: `ios18.layer_norm`, `ios18.linear`, `ios18.gelu`, `ios18.linear`,
  `identity` all report `MLNeuralEngineComputeDevice` as preferred. The program
  runs on the ANE end to end.
- The ANE MLP unit is **1.89x faster** than the GPU MLP unit (24.53 → 13.77 ms
  at exact length; 12.98 ms padded). fp16 max-abs 0.05 / rel-RMSE 3.3e-3 vs the
  GPU fp16 reference — the ANE fp16 rounding envelope, consistent with the
  text-MLP ANE programs already admitted (`runs/jev-ane-wavefront-probe`).
- Extrapolated tower-MMLP saving if all 24 blocks' MLPs ran on the ANE at this
  rate: 24 × (24.5 − 13.8) ≈ 257 ms of the 1729 ms compiled body.

## Step 2 — attention sublayer

MEASURED (receipt: `runs/jev-m4-vision-ane-probe/step2-attn-meta.json`; note this
file's `predict_*`/`seg*` fields are from a rope-stubbed debug program, see below).
GPU attn branch timing (fp16, eager, 5 samples, median): **30.98 ms**
(samples [30.92, 30.98, 30.77, 31.18, 31.54]) — attn ≈ 40 % of the 77.5 ms block.
(sanity: attn 31.0 + MLP 24.5 ≈ 55.5 ms of the 77.5 ms block; remainder is the two
residual adds + split/concat overheads.)

Program without rope (LN1 + qkv + SDPA over the two 2916-token windows + proj,
fp16, windows = cu_seqlens segments placed side by side):

- compile 0.5 s; placement: 14/14 compute ops (layer_norm, linear, reshape,
  transpose, split, squeeze, **ios18.scaled_dot_product_attention**, linear,
  identities) report `MLNeuralEngineComputeDevice`.
- predict median (5 samples): **443.87 ms** — vs GPU attn **30.98 ms**.
  The ANE attention unit is ~14x SLOWER than the GPU attention unit on this
  chip/shape. Numerics without rope are garbage as expected (rope stubbed out;
  seg rel-RMSE ~1.1 recorded in the receipt, not a correctness measurement).
- Root cause (to be confirmed by an MLComputePlan cost dump, not done): the
  stock block is 16 heads x head_dim 64 — the ANE's native attention tile is
  16x16x256 per head; this shape either falls off the NE fast path entirely or
  runs a NE-unfriendly attention kernel. The text-stack ANE wavefront avoids
  attention on the ANE entirely (ANE lesson from jev-ane-wavefront: mixer on
  GPU, MLP on ANE).

**cu_seqlens handling itself was expressible**: split each cu_seqlens segment
into its own window of PAD = 2916 (segments are independent under
cu_seqlens; zero-padding fills positions whose outputs are discarded).
The rope-on-ANE MIL build (fp16 cos/sin, [c0..c31, c0..c31] pairing to match
rotate_half) hit a MIL broadcast-inference issue (broadcast (1,8,P,64) vs
(1,16,P,64) rejected with a stale shape in the type checker) and was not
finished within budget — recorded as the remaining integration detail, but it
cannot change the verdict given the 443.87 ms attention number.

## Verdict — vision tower on the ANE, unit-priced

The vision tower on ANE, priced at the block level, is **not feasible as a whole
tower offload** on this chip: the attention branch alone costs 443.9 ms on the
ANE vs 31.0 ms on the GPU, while the MLP branch is the only one where the ANE
wins (13.8 vs 24.5 ms, ~1.8x).

- Block split (fp16, eager): attn 30.98 ms + MLP 24.53 ms ≈ 55.5 ms of the
  77.48 ms measured eager block; the compiled 24-block body is 1729 ms
  (≈72 ms/block). GPU per-block ~72-77 ms.
- ANE vs GPU at the 4820-patch row 655 grid:
  - **MLP**: 13.77 ms ANE vs 24.53 ms GPU → saves ~10.8 ms/block if offloaded.
    Over 24 blocks ≈ 258 ms of the 1729 ms compiled body, at the price of one
    GPU→ANE→GPU host round-trip per block (the wavefront's diagonal schedule
    could overlap them; not priced here).
  - **Attention**: 443.87 ms ANE vs 30.98 ms GPU → 14x regression. Attention
    stays on the GPU, exactly as the text-stack ANE wavefront already does.
- The whole-tower ANE lever (all 24 blocks on the ANE, ~55 ms/bar estimate) is
  dead at the unit level: attention alone already exceeds the bar by 8x. The
  remaining lever is a vision-wavefront (MLP on ANE while the GPU runs the
  next block's attention) worth at most ~258 ms/tower row (≈15 % of the
  compiled body), comparable in shape and mechanism to the already-landed text
  wavefront, and needs a full task to qualify.

### Deliberately not done

- No rope-on-ANE debug (MIL broadcast issue) — attention is priced as a unit,
  and the 443.9 ms number stands regardless of rope.
- No GPU→ANE host round-trip / overlap pricing (the vision-wavefront's join
  cost); the 13.77 ms MLP is the pure program time with a warm host feed.
- No multi-block or whole-tower extrapolation beyond the arithmetic in the
  verdict; the L1 ceiling statement (≈258 ms of 1729 ms) is arithmetic only.
- No gate run: this probe is measurement-only and the harness's e2e gate is
  the acceptance authority for any future wavefront candidate.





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

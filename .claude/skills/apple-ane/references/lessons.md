# ANE lessons ledger

One entry per finding, newest last. Status: `measured` (a receipt exists), `inferred` (derived from
measurements), `unverified` (external or reasoned, not reproduced here). Correct an entry by adding a
dated note under it; do not delete it.

Shapes below are transformer MLP GEMMs with hidden 4096 and MLP 12288 (Clef Flash9B and Qwen-Image
2.1 share them): gate/up [T,4096]x[4096,12288], down [T,12288]x[12288,4096]. "GPU arm" = MLX 0.32.3
per-call dequantize of the affine Q4/group-64 weights + BF16 matmul, same inputs, same process.

## 2026-10-16, M1 Pro (16-core ANE, 14-core GPU), macOS 27.0.1, coremltools 9.0, 67 W adapter

Source: owner baseline `Agent4Kernel/ane-explore-20261016` (PLAN.md written before data, RESULT.md),
Clef layer-0 MLP weights, Gaussian inputs, 5 warmups and 30 timed calls.

**L1 - FP16 conv runs the MLP GEMMs on the ANE faster than the GPU arm.** `measured`
Gate, FP16 weights, conv layout [1,C,1,T]: 4.74 / 4.05 / 5.03 TF/s Core ML time at T = 128 / 256 /
512 (Python wall 3.58 / 3.27 / 3.97); GPU arm 2.22 / 2.59 / 2.94. Every compute op on the ANE.
Overturned by: a different OS/coremltools placing the conv elsewhere, or a faster GPU kernel.

**L2 - Long K hurts: split down's K = 12288 into 4096-wide convs.** `measured`
One conv over K = 12288: 1.49 TF/s at T = 256, 1.54 at 512. Three 4096-wide convs summed: 4.00 and
4.72 TF/s, same accuracy. Likely an on-chip buffer limit (inferred, not proven).

**L3 - ANE FP16 products underflow at small input scale; prescale by a power of two.** `measured`
Down, FP16, K-split, T = 256: relative RMSE 9.3e-3 at input RMS 0.05, 1.7e-3 at 0.25, 5.4e-4 at
1.0 (GPU-derived budget 2.5e-3). Multiply the input by 2^s and the output by 2^-s (exact in FP16)
so products stay normal; measure real activation scales per layer first.
Confirmed with `ane_probe.py --prescale 16` at input RMS 0.05: relative RMSE 6.2e-4 (was 9.3e-3),
3.82 TF/s, still all on the ANE.

**L4 - Only FP16 weights met the accuracy budget, so ANE weights cost 4x Q4 memory.** `measured`
Gate T = 512 relative RMSE: FP16 4.3e-4; int8 per-channel 8.7e-3; LUT6 per-grouped-channel(16)
2.3e-2; LUT4 9.0e-2; int8 per-block 64/32 1.06e-2 / 1.03e-2; uint4 per-block 32 6.0e-2 (budget
2.5e-3). Compressed formats are faster (int8 per-channel 8.11, LUT6 8.58, LUT4 8.99 TF/s) because they
re-quantize the Q4 weights into a different model. No 4-bit Core ML format reproduces affine
Q4/group-64 (ANEMLL reports the same limitation).

**L5 - Per-block int8/int4 fall off the ANE.** `measured`
`constexpr_blockwise_shift_scale` with per-block int8 or uint4: the conv is not placed on the ANE,
and down at T = 512 drops to 0.7 TF/s. Per-channel int8 and LUT stay on the ANE.

**L6 - GPU and ANE overlap almost perfectly.** `measured`
Gate shape, two processes started together, 12 s each: combined 5.35 TF/s at T = 256 (2.10x GPU
alone) and 6.32 at T = 512 (2.27x); the GPU keeps 99-100% of its alone rate, the ANE 88-93%.
Down shape (K-split, prescaled, T = 256): combined 5.16 TF/s, 2.20x GPU alone; GPU keeps 99.9%,
ANE 87.5%. Not yet measured: overlap against the faster production GPU kernels, and with per-layer
handoffs.

**L7 - Conv layout beats plain matmul.** `measured`
Gate T = 256 FP16: conv 4.05, matmul 3.75 TF/s; down: conv 1.49, matmul 1.41. Matmul programs also
compiled 8x slower (15.7 s vs 1.8 s).

**L8 - Python call overhead is ~20%.** `measured`
Core ML internal time vs Python wall at T = 512 gate: 5.03 vs 3.97 TF/s (numpy <-> MLMultiArray
conversion and call). An IOSurface-backed path or a native helper is the candidate fix (unverified).

**L9 - The private in-memory API does not compile on macOS 27.0.1.** `measured`
maderix/ANE `inmem_peak.m` (`_ANEInMemoryModel compileWithQoS`) builds but every compile returns -3.

**L10 - Environment: plain pip fails, uv works; a local `concurrent.py` breaks coremltools.** `measured`
On this laptop `pip install coremltools` failed with an SSL EOF while curl and uv succeeded. A script
named `concurrent.py` in the working directory shadows the standard library and makes `import
coremltools` fail.

## 2026-10-16 (evening), M1 Pro, same stack: one real Clef MLP layer split GPU/ANE

Source: `Agent4Kernel/ane-explore-20261016/mlp_split_proto.py`, `paired_split.py`; real q3 request
(878 tokens), layer-0 MLP input captured through the harness stack; GPU share = C14's own MLP kernels
on the first c intermediate columns, ANE share = one Core ML program for the remaining columns
(gate conv, up conv, SiLU, multiply, down convs), sum on the GPU.

**L11 - SiLU / sigmoid fused after an ANE conv loses ~7.5%; the tanh form does not.** `measured`
silu(conv(x)) and conv(x)*sigmoid(conv(x)) in one program: relative RMSE 7.55e-2 against float64.
The same SiLU on an exact input: 4.4e-4; conv alone: 2.2e-3. 0.5*v*(1 + tanh(v/2)), which is exactly
SiLU: 2.4e-3. Use the tanh form after a conv; check any other fused activation the same way.

**L12 - Real MLP activations are tiny (RMS 0.013), so down underflows unless scaled.** `measured`
Down on the exact activation: 4.7e-2 at scale 1, 5.6e-4 at x64, 3.5e-4 at x256 (fed scaled input).
Inside the fused program: multiply the activation by 2^8 before K-split down convs (each <= 4096
wide; use `split_sizes` when K is not a multiple of 4096) and by 2^-8 after. Whole ANE share then
3.2e-3 combined with the GPU share (C14 alone 2.58e-3): close to, and not yet within, a 1.05x
budget. A scale chosen from per-layer statistics, or fewer columns on the ANE, may close the gap.

**L13 - One layer split near 50/50 is ~1.8-1.9x C14's MLP (paired).** `measured`
ABBA blocks, 20 per fraction: ANE fraction 0.50 -> 1.76x median (1.59-1.98), 0.54 -> 1.93x (1.62-2.12).
Single-shot shares at 0.54: GPU 47.9 ms, ANE 32.3 ms, handoff in 4.0 ms; split 52.6 ms. The GPU share
is still the longer one: the balance point is above 0.55. C14's MLP alone in this isolated setting
ran 78-106 ms between runs (unpaired timing is not usable). FP16 weights for a 0.55 share: 166 MB per
layer, 5.3 GB for 32 layers. Compile 2.4-7 s per program.

**L14 - The ANE keeps only ~2.4 GB of program weights resident; past that every switch reloads.** `measured`
M1 Pro, macOS 27.0.1, 22:40 (laptop under memory pressure: 7 GB swap). Cycling predict over K loaded
programs at T = 512 (`ane-explore-20261016/program_switch*.py`): 151 MB FP16 weights each -> K <= 16
(2.4 GB) 16.5-16.7 ms per call, K = 20 (3.0 GB) 48.5 ms, K = 24-32 50-56 ms. 32 programs of 8 MB or
32 MB: no change (3.3 / 5.7 ms). So the limit is on total weights, not program count.
Consequence: a one-layer or four-layer test cannot show it. A 0.5 MLP split (151 MB per layer) was
1.22x faster than C14 on layers 0-3 but 17% slower on all 32 layers (4355 vs 3719 ms weighted, CV up
to 25%). Budget ANE weights for the whole model (here ~70 MB per layer for 32 layers), count every
distinct program (each tile shape holds its own weight copy), and time the complete model.
Overturned by: the same test on a quiet machine giving a different threshold (re-measure after reboot).

## 2026-10-16 (night), after reboots: Clef 32-layer gate (M1 Pro) and Qwen-Image Phase 0 (M4 mini)

Sources: `clef-stack-ane-20261016/verify/evidence/gate/` (laptop, 65 W adapter, rebooted);
`ane-explore-m4-20261016/results/` on the mini (Mac16,10, 16 GB, macOS 27.0.1, rebooted, alone).

**L15 - A 0.23 MLP split with a CPU-side handoff lost 37% on all 32 Clef layers.** `measured`
Owner smoke split (70 MB FP16 per layer, 512-token tiles, NumPy transpose in/out): weighted complete
request 4945 ms vs C14 3609 ms in the same session (q1 CV 14%). The 4-layer unit's process RSS grew
1.18 GB (277 MB of compiled ANE weights); 32 layers peaked at 3.93 GB RSS vs C14's 1.05 GB, i.e.
~60 MB per layer plus ~0.9 GB fixed. Being under the resident limit is not enough: per-layer fixed
costs (handoff, Python calls, synchronization) times 32 decide.

**L16 - The handoff transpose belongs on the GPU.** `measured` (M4)
MLX BF16 [1,T,4096] -> FP16 [1,4096,1,T]: NumPy on the CPU 4.96 ms (T 1024) / 16.99 ms (T 2304);
`mx.contiguous(mx.transpose(x[0]).astype(mx.float16))` + eval + NumPy view 0.78 / 1.60 ms. Back
(ANE output -> MLX BF16 via a GPU transpose) 0.59 / 1.05 ms. A trivial predict costs 0.034 ms.

**L17 - M4 ANE: ~2x the GPU on Qwen-Image GEMMs, no resident limit up to 4 GB.** `measured` (M4)
FP16 conv on real captured inputs (Core ML time / wall): 4096->12288 6.6/5.1 TF/s (T 1024),
7.8/5.7 (T 2304); 4096->4096 6.1-7.2/4.7-5.5; 12288->4096 (K split 4096) 5.9-7.2/5.4-6.4. MLX GPU on
the same shapes 3.4-3.65 TF/s. Cycling 1..40 distinct 100.7 MB programs at T 1024: 20.9 ms per call
throughout (21.8 ms at 4.0 GB). The M1 Pro's ~2.4 GB limit (L14) is not an M4 property up to 4 GB.
GPU+ANE at once (gate shape, T 2304): 2.28x the GPU alone; the GPU kept 98.5%, the ANE 87%.

**L18 - Qwen-Image's MLP input is tiny (RMS 0.029): scale the input too.** `measured` (M4)
gate_layer on the raw input: 1.91e-3 vs the GPU's 1.75e-3 budget (over). Input x 2^8 before the
gate/proj convs and / 2^8 after, plus the L12 activation x 2^8 before out: whole ANE share at 2.3-2.4e-3
(the GPU MLP 1.76e-3). out alone at x256: 3.5e-4 (GPU 1.7e-3). Choose each scale as the largest
power of two <= 2^8 that keeps every FP16 value <= 16384 on the case's own maxima; inputs at 4x the
real scale (robustness cases) need the same headroom.

**L19 - One real Qwen-Image block0 MLP split: up to 2.9x the GPU MLP (paired).** `measured` (M4)
GPU = native MLX qmm on Q4 slices, ANE = one fused program, GPU-side handoff. Paired speedup at ANE
fraction 0.125/0.25/0.375/0.5/0.625/0.75: T 1024 1.12/1.30/1.55/1.92/2.50/2.52; T 2304
1.13/1.31/1.56/1.93/2.55/2.86 (223 -> 78 ms). Balance point ~0.7 at T 2304. FP16 weights: 37.7 MB per
0.125. Build 0.5-3.7 s per program. Error flat at 2.3-2.4e-3 across fractions.

## 2026-10-17 (early morning): both GPU+ANE campaigns, first complete-model results

Sources: `clef-stack-ane-20261016/evidence/transfers/` (laptop); mini judge
`qwen-image21-q4-ane-m4-judge-20261017/transfers/` and `ane-explore-m4-20261016/results/program-switch-64x50MB*.json`.

**L20 - A static activation scale that is safe on the unit's layers can overflow FP16 in deep layers.** `measured`
Clef stk001/stk002 (x256 before down, chosen on layers 0-3): layer-31 MLP error 60-84x the engine module on every
request, new confident flip; the 4-layer unit passed. Bound the scale per layer (or per call from max|x|) and
check every layer, not the unit.

**L21 - Unit gains of a few percent do not predict the complete model; check all layers.** `measured`
Clef: stk004 (int8 columns, +20% unit) 2629 ms on 32 layers vs C14 3286 (1.25x); stk005/stk006 (+0.6/+0.8% unit
each) 2789/2800 ms. Qwen-Image M4: A001 1.21x C011 on the block -> complete image 153.3 vs 184.0 s (1.20x, holds);
A003 +12.8% on the block -> 151.9 s (-0.9%), with 0.68 GB swap growth that A001 did not have.

**L22 - M4: FP16 programs cycle free up to 64 x 50 MB; int8 programs pay ~9% at 64.** `measured` (M4)
4096->6144 FP16 at T 1152: 11.9 ms per call for 1 program, 11.8 ms cycling 64 distinct (3.2 GB). 4096->12288 int8
per-channel at T 1152: 15.5 ms for 1, 15.3 at 32, 16.9 at 64 (3.2 GB of int8).

**L23 - ANE error moves near-threshold decisions; flips follow the arithmetic.** `measured` (Clef)
FP16/int8 ANE MLP shares moved borderline teacher probabilities by 1.0-2.2% where C14 moved them 0.2-0.6%; which
decision flips (needs_review, urgency) changed with each int8 variant, not with scheduling changes. Check the
decision watch on the complete model for every frontier.

**L24 - Owner tooling: hold model objects weakly when patching a pipeline that frees them.** `measured` (M4)
Patching mflux's step functions while keeping `tr = model.transformer` in a frame stopped --low-ram from freeing
the transformer before VAE decode: 11.68 GB MLX peak and 4.1 GB swap, wrongly blamed on the frontier.

**L25 - An int8 ANE MLP share qualified on text holds on image tokens; the vision tower then dominates.** `measured`
M1 Pro, 2026-10-17 (`clef-image-test-20261017/RESULT.md`). Clef A04 (5632 of 12288 MLP columns per layer as
per-channel int8 on the ANE) on 16 image requests (72-1072 image tokens, mRoPE position ids (3,1,T)): 0 flips,
max probability drift 0.84% (C14, all GPU: 1.65%), 31/31 image-dependent answers equal to stock. The language model
kept ~2x over stock; the unoptimized BF16 vision tower (27 layers, ~1.6-2 s per 1024x768 image) grew from 17% to 30%
of the request. Put the vision encoder in the ANE/GPU budget too: on the M1 Pro it competes with the MLP share for
the ~2.4 GB resident limit (L14).

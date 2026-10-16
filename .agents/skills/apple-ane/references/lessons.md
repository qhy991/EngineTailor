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

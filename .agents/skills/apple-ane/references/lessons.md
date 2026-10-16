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

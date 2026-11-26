# Recipe (candidate, measured locally): exact gemv_t with a once-permuted BF16 weight copy (Apple GPU)

**Status:** local measurement on one target (Inkling-2-Mini exact MTP verify + decode, M5 Ultra, MLX 0.32.4, macOS 27.0).
This is a hypothesis for other targets, not an acceptance; the judge trial of this task's final commit is the acceptance
record.

**Symptom.** A narrow transposed gemv (`x @ W`, W [K, N] row-major, N = 64 BF16 = 128 bytes per row, K = 2304) in MLX's
`gemv_t` layout (SM 8 x SN 4 lanes, TM 4, BM 1; each lane owns one column and accumulates K rows
`thrM*4 + i*32 + tm` in that order, then `simd_shuffle_down` by 16, 8, 4) ran at ~46 GB/s (11.7 us per call, 0.59 MB).

**Diagnosis** (`r0/price-v2.json`, GPU-ahead dependent chains of real calls with an SLC-evicting head):
- weight loads replaced by constants: 11.3 -> 5.1 us;
- no shuffle tree: 11.2; vector (x) loads replaced: 10.9;
- 4x more threadgroups, U 12/24, TN 2, x staged in threadgroup memory, all rows per threadgroup: neutral or slower.
So it was bound by the 2-byte, 128-byte-strided weight loads of each lane, not by reduction, occupancy or load rounds.

**Mechanism.** Keep every column's arithmetic sequence and change only where the weight bytes live. Re-lay the BF16 copy once:
`P[b, g, j, t*4 + cn, v] = W[b, (2j + v/4)*32 + t*4 + v%4, g*4 + cn]`, v = 0..7. Lane (t, cn) of simdgroup g then reads its own
K sequence as 16-byte chunks (`uint4`, widened with `as_type<float>(w << 16)` / `& 0xFFFF0000`, the exact BF16 widening),
and the 32 lanes of a chunk read 512 contiguous bytes. The accumulate line, order, shuffle tree and epilogue stay
textually the same.

**Evidence.**
- R0: 288/288 real calls array_equal; 11.72 -> 5.49 us per verify call, 11.01 -> 5.33 us per decode call (`perm_s2_u6`).
- R1 exactness: 1776/1776 audited calls; verify cycles bit-equal to sequential decode.
- The paired e2e result is in `r1/paired-ab-R1.json`.

**Preconditions / reopen checks.**
- The weight is static (a prepared copy; extra memory = one more copy of the matrix).
- K is a multiple of 64 * U; TN = 1.
- U 6 was best; U 9 and U 12 were slower (register pressure).
- Check that the column's lane mapping and order are MLX's for the shape. Here MLX's choice depends only on SM/TM for BM = 1.

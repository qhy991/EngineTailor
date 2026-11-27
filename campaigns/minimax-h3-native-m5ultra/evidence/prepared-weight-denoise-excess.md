# Residual denoise excess on mapped prepared weights (manager, 2026-11-27, judge trial 14 run records)

| cell | candidate denoise s | same-trial baseline denoise s | excess |
|---|---|---|---:|
| s1-establish | 16.914, 17.092 | 15.948, 15.947 | +1.06 |
| s2-conflict | 22.519, 22.498 | 21.501, 21.519 | +1.00 |
| s3-intervene | 22.092, 22.131 | 21.147, 21.139 | +0.97 |
| s4-water | 58.242, 58.259 | 58.347, 58.257 | −0.05 |
| s5-realize | 22.112, 22.103 | 21.103, 21.110 | +1.00 |
| s6-night | 22.099, 22.102 | 21.113, 21.116 | +0.99 |
| **total** | | | **+4.96 s (2.0% of the 247.9 s tip suite)** |

- The candidate maps the prepared int8 weights no-copy (`mmap MAP_PRIVATE` + `newBufferWithBytesNoCopy`) and warms
  them with a background `pread`.
- The baseline quantizes into `newBufferWithLength` (Metal-allocated) buffers.
- Major faults per candidate run: 0.08–0.31 M. Reclaims: 3.6 M.

**Inference.** The excess is the same ~1 s at every 896×512 shape, and zero at the compute-heavier 1344×768 shape.
That fits a per-step weight-access cost that compute hides at s4: for example, GPU TLB or page-table cost of 16 KiB
file-backed pages against Metal's own allocation, or residual GPU faults. Either way the remedy is the same: give the
kernels Metal-allocated memory with the same bytes.

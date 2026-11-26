## Floor by Anchor (dd4cfdf3 e1k = 7.924 GB, e10k = 8.238 GB, e100k = 11.244 GB)

| Anchor | Rate (GB/s) | e1k floor (ms) | e10k floor (ms) | e100k floor (ms) | Source |
|---|---:|---:|---:|---:|---|
| `r2_copy_min_time_max_GBps` | 1075.8 | 7.366 | 7.658 | 10.452 | R2.1 copy_neg max GB/s (min time) |
| `r2_copy_median` | 1033.1 | 7.670 | 7.975 | 10.884 | R2.1 copy_neg median GB/s |
| `r2_sum_max_GBps` | 1110.0 | 7.139 | 7.422 | 10.130 | R2.1 sum max GB/s (min time) |
| `r2_sum_median` | 1088.7 | 7.278 | 7.567 | 10.328 | R2.1 sum median GB/s |
| `r2_rowsum_median` | 1069.0 | 7.412 | 7.706 | 10.518 | R2.1 rowsum median GB/s |
| `r2_prod_gemv_926MB_ladder_best` | 1090.3 | 7.268 | 7.556 | 10.312 | R2.2 multirow_gemv 925MB ladder dep best GB/s (7-weight cold pool, T(7)-T(1)/6) |
| `r2_prod_gemv_926MB_single_max` | 909.7 | 8.710 | 9.056 | 12.360 | R2.1 multirow_gemv 926MB single dispatch max GB/s (includes host submit/wait) |
| `r2_prod_gemv_25MB_max` | 955.0 | 8.297 | 8.627 | 11.774 | R2.1 multirow_gemv 25MB chain max GB/s (24-weight cold pool) |
| `r1_e1k_1_capture_copy_max` | 1047.5 | 7.565 | 7.865 | 10.734 | R1 e1k-1 same-capture copy_neg max GB/s |
| `r1_e1k_1_capture_sum_max` | 1078.9 | 7.344 | 7.636 | 10.421 | R1 e1k-1 same-capture sum max GB/s |
| `mgr_e1k_2_capture_copy_max` | 1043.5 | 7.594 | 7.895 | 10.775 | manager-s4-tip-dd4cfdf3-e1k-2 same-capture copy_neg max GB/s |
| `mgr_e1k_2_capture_sum_max` | 1069.6 | 7.408 | 7.703 | 10.512 | manager-s4-tip-dd4cfdf3-e1k-2 same-capture sum max GB/s |
| `r1_e100k_1_capture_copy_max` | 1048.3 | 7.559 | 7.859 | 10.726 | R1 e100k-1 same-capture copy_neg max GB/s |
| `r1_e100k_1_capture_sum_max` | 1084.6 | 7.306 | 7.596 | 10.367 | R1 e100k-1 same-capture sum max GB/s |

## Per-Class Attainable Table — e1k (ctx=1152)

| Class | Named ms | Measured ms | Disp (named/code) | Bytes MB | Floor@sum_med ms | Attainable ms | Byte-Exp ms | Meas-Att ms | Meas/Att |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wide in_proj 9x2304x8600 (core sliding p1-2) | 0.972 | 1.005 | 20.0/20 | 792.6 | 0.728 | 0.873 | - | +0.132 | 1.15x |
| target attention xattn (ctx 1152) | 0.693 | 0.716 | 96.0/96 | 205.5 | 0.189 | 0.627 | - | +0.090 | 1.14x |
| attn_res (regs=True) | 0.409 | 0.423 | 87.9/120 | 0.0 | 0.000 | 0.337 | - | +0.086 | 1.26x |
| argmax (2 draft Markov steps) | 0.083 | 0.086 | 2.0/2 | 0.0 | 0.000 | 0.006 | - | +0.080 | 15.21x |
| draft attention (sdpa_vector) | 0.093 | 0.096 | 6.0/6 | 12.8 | 0.012 | 0.049 | - | +0.047 | 1.94x |
| verify lm_head screen tail (lstar/select/gather/final) | 0.031 | 0.032 | 4.0/4 | 0.0 | 0.000 | 0.011 | - | +0.021 | 2.87x |
| draft rnn_proj (2 steps) | 0.036 | 0.037 | 2.0/2 | 15.7 | 0.014 | 0.027 | - | +0.010 | 1.35x |
| experts w13+swiglu NVFP4 (L0-19) | 2.537 | 2.623 | 44.0/44 | 2200.9 | 2.022 | 2.630 | 2.337 | -0.007 | 1.00x |
| experts w2 MXFP8 (L20-23) | 0.152 | 0.205 | 3.1/4 | 183.4 | 0.168 | 0.212 | 0.197 | -0.007 | 0.97x |
| draft q4 Markov fold (2 steps) | 0.073 | 0.075 | 2.0/2 | 57.9 | 0.053 | 0.083 | - | -0.008 | 0.91x |
| experts w13+swiglu MXFP8 (L20-23) | 0.371 | 0.383 | 4.0/4 | 366.8 | 0.337 | 0.392 | 0.364 | -0.008 | 0.98x |
| verify lm_head certified q8 screen | 0.438 | 0.453 | 1.0/1 | 506.6 | 0.465 | 0.468 | - | -0.015 | 0.97x |
| draft q4 head (2 rows) | 0.235 | 0.243 | 1.0/1 | 260.5 | 0.239 | 0.289 | - | -0.046 | 0.84x |
| experts w2 NVFP4 (L0-19) | 1.313 | 1.798 | 33.7/44 | 1100.5 | 1.011 | 1.848 | 1.336 | -0.050 | 0.97x |
| dense q_proj full 3x2304x6552 | 0.207 | 0.214 | 8.0/8 | 241.5 | 0.222 | 0.281 | - | -0.067 | 0.76x |
| dense k/v_proj full 3x2304x1056 | 0.092 | 0.095 | 6.2/16 | 77.9 | 0.072 | 0.173 | - | -0.077 | 0.55x |
| dense in_proj 3x2304x8600 (multirow) | 0.713 | 0.738 | 20.0/20 | 792.6 | 0.728 | 0.873 | - | -0.135 | 0.85x |
| dense o_proj 3x3072x2304 | 0.753 | 0.778 | 48.0/48 | 679.5 | 0.624 | 0.935 | - | -0.156 | 0.83x |
| dense router BF16 3x2304x128 (w16) | 0.134 | 0.139 | 47.9/48 | 28.3 | 0.026 | 0.326 | - | -0.188 | 0.43x |
| loop-mix down perm (BF16 copies) | 0.110 | 0.113 | 24.0/48 | 56.6 | 0.052 | 0.353 | - | -0.240 | 0.32x |
| loop-mix gates_mix (BF16 copies) | 0.075 | 0.078 | 24.0/48 | 56.6 | 0.052 | 0.353 | - | -0.275 | 0.22x |
| draft layers (q8 affine, 8-row block) | 0.139 | 0.144 | 7.0/27 | 278.3 | 0.256 | 0.429 | - | -0.285 | 0.34x |
| glue (rms, clip, conv, topk, combine, copies) | 1.324 | 1.369 | 771.8/- | 0.0 | 0.000 | 2.243 | - | -0.873 | 0.61x |

Totals: named=10.983 ms, shader_est=11.357 ms, reconciled_meas=11.845 ms, attainable_primary=13.817 ms (byte-experts=12.970 ms, T1-fit=11.891 ms), in_buf_bubbles=3.442 ms, gpu_busy_mean=14.800 ms, untraced_cycle=15.779 ms, untraced_idle=0.980 ms.

## Per-Class Attainable Table — e100k (ctx=102464)

| Class | Named ms | Measured ms | Disp (named/code) | Bytes MB | Floor@sum_med ms | Attainable ms | Byte-Exp ms | Meas-Att ms | Meas/Att |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| target attention xattn (ctx 102464) | 4.366 | 4.496 | 52.1/96 | 3525.3 | 3.238 | 3.656 | - | +0.840 | 1.23x |
| wide in_proj 9x2304x8600 (core sliding p1-2) | 0.971 | 1.000 | 20.0/20 | 792.6 | 0.728 | 0.873 | - | +0.127 | 1.15x |
| attn_res (regs=True) | 0.415 | 0.427 | 113.6/120 | 0.0 | 0.000 | 0.337 | - | +0.090 | 1.27x |
| argmax (2 draft Markov steps) | 0.082 | 0.085 | 2.0/2 | 0.0 | 0.000 | 0.006 | - | +0.079 | 15.06x |
| draft attention (sdpa_vector) | 0.093 | 0.095 | 6.0/6 | 12.8 | 0.012 | 0.049 | - | +0.046 | 1.93x |
| verify lm_head screen tail (lstar/select/gather/final) | 0.031 | 0.032 | 4.0/4 | 0.0 | 0.000 | 0.011 | - | +0.020 | 2.82x |
| draft rnn_proj (2 steps) | 0.036 | 0.037 | 2.0/2 | 15.7 | 0.014 | 0.027 | - | +0.010 | 1.37x |
| draft q4 Markov fold (2 steps) | 0.074 | 0.076 | 2.0/2 | 57.9 | 0.053 | 0.083 | - | -0.007 | 0.91x |
| experts w2 MXFP8 (L20-23) | 0.151 | 0.202 | 3.1/4 | 183.4 | 0.168 | 0.212 | 0.197 | -0.010 | 0.95x |
| verify lm_head certified q8 screen | 0.433 | 0.446 | 1.0/1 | 506.6 | 0.465 | 0.468 | - | -0.023 | 0.95x |
| dense k/v_proj full 3x2304x1056 | 0.146 | 0.150 | 6.4/16 | 77.9 | 0.072 | 0.173 | - | -0.023 | 0.87x |
| experts w13+swiglu MXFP8 (L20-23) | 0.357 | 0.367 | 4.0/4 | 366.8 | 0.337 | 0.392 | 0.364 | -0.025 | 0.94x |
| draft q4 head (2 rows) | 0.226 | 0.232 | 1.0/1 | 260.5 | 0.239 | 0.289 | - | -0.056 | 0.80x |
| experts w13+swiglu NVFP4 (L0-19) | 2.486 | 2.559 | 44.0/44 | 2200.9 | 2.022 | 2.630 | 2.337 | -0.070 | 0.97x |
| experts w2 NVFP4 (L0-19) | 1.317 | 1.760 | 34.5/44 | 1100.5 | 1.011 | 1.848 | 1.336 | -0.088 | 0.95x |
| loop-mix gates_mix (BF16 copies) | 0.253 | 0.260 | 48.0/48 | 56.6 | 0.052 | 0.353 | - | -0.093 | 0.74x |
| loop-mix down perm (BF16 copies) | 0.177 | 0.182 | 33.6/48 | 56.6 | 0.052 | 0.353 | - | -0.171 | 0.52x |
| dense router BF16 3x2304x128 (w16) | 0.142 | 0.146 | 48.0/48 | 28.3 | 0.026 | 0.326 | - | -0.181 | 0.45x |
| dense q_proj full 3x2304x6552 | 0.004 | 0.004 | 0.1/8 | 241.5 | 0.222 | 0.281 | - | -0.277 | 0.01x |
| draft layers (q8 affine, 8-row block) | 0.141 | 0.145 | 7.0/27 | 278.3 | 0.256 | 0.429 | - | -0.283 | 0.34x |
| dense o_proj 3x3072x2304 | 0.398 | 0.410 | 25.6/48 | 679.5 | 0.624 | 0.935 | - | -0.525 | 0.44x |
| glue (rms, clip, conv, topk, combine, copies) | 1.248 | 1.285 | 720.3/- | 0.0 | 0.000 | 2.084 | - | -0.799 | 0.62x |
| dense in_proj 3x2304x8600 (multirow) | 0.012 | 0.012 | 0.3/20 | 792.6 | 0.728 | 0.873 | - | -0.861 | 0.01x |

Totals: named=13.556 ms, shader_est=13.958 ms, reconciled_meas=14.409 ms, attainable_primary=16.688 ms (byte-experts=15.840 ms, T1-fit=14.766 ms), in_buf_bubbles=5.270 ms, gpu_busy_mean=19.228 ms, untraced_cycle=20.075 ms, untraced_idle=0.847 ms.

## Tip Distance Summary (dd4cfdf3)

| Metric | Measured | Attainable | Ratio (x) | Share (%) | Gap |
|---|---:|---:|---:|---:|---:|
| e1k verify cycle (R1 untraced vs primary attainable) | 15.779 | 13.817 | 1.142x | 87.6% | +1.962 |
| e1k verify cycle GPU busy (R1 busy mean vs primary attainable) | 14.800 | 13.817 | 1.071x | 93.4% | +0.982 |
| e1k verify cycle (owner/manager 15.78 ms vs primary attainable) | 15.779 | 13.817 | 1.142x | 87.6% | +1.962 |
| e1k verify cycle (R1 untraced vs concurrency-adjusted glue sensitivity) | 15.779 | 13.429 | 1.175x | 85.1% | +2.350 |
| e1k verify cycle (R1 untraced vs byte-formula-experts sensitivity) | 15.779 | 12.970 | 1.217x | 82.2% | +2.810 |
| Suite R0 vs Variant (i) decode-only attainable (measured R0 TTFT) | 304.046 | 268.738 | 1.131x | 88.4% | +35.308 |
| Suite R0 vs Variant (i) decode-only (concurrency-adjusted glue sensitivity) | 304.046 | 263.184 | 1.155x | 86.6% | +40.862 |
| Suite R0 decode-only portion vs attainable decode sum | 250.548 | 215.240 | 1.164x | 85.9% | +35.308 |
| Suite R0 vs Variant (ii) prefill+decode attainable (coarser prefill) | 304.046 | 254.188 | 1.196x | 83.6% | +49.859 |
| Suite Trial 69 (304.46 s) vs Variant (i) decode-only attainable | 304.458 | 269.095 | 1.131x | 88.4% | +35.364 |
| Suite Trial 69 (304.46 s) vs Variant (ii) prefill+decode attainable | 304.458 | 254.541 | 1.196x | 83.6% | +49.917 |
| Suite Trial 69 (304.46 s) vs Variant (i) at constant 1.832 tok/cycle | 304.458 | 280.264 | 1.086x | 92.1% | +24.194 |
| e100k verify cycle (R1 untraced vs primary attainable) | 20.075 | 16.846 | 1.192x | 83.9% | +3.229 |
| e100k verify cycle GPU busy (R1 busy mean vs primary attainable) | 19.228 | 16.846 | 1.141x | 87.6% | +2.382 |

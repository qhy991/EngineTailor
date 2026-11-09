# Per-step compute times

The harness writes one `qimage-timing: step N <ms> compute` line per denoise
step. EngineTailor does not track `*.log` under `experiments/`, so the times
are curated here; every per-step median and spread in the write-up is
computed from these lists. Step 0 is the priming step (~1.6 ms, not a denoise
step) and is excluded.

The harness script `step_spread.py` drops step 0 with an `ms > 1.0` filter,
which that 1.6 ms line passes, so it medians 30 values instead of 29 and
lands half a rank low. The tables below exclude it by step index. The
difference is at most 0.5 pp of the ratio and falls the same way on every
arm; the figures here are the ones the write-up quotes.

Spread is `(slowest - median) / median`, the discriminator the round-18
swapout rule is a proxy for: a render that lost pages to swap stalls on the
steps where the faults land, so its slowest steady-state step pulls away.

| arm | heads | n | median ms | slowest | spread |
|---|---:|---:|---:|---:|---:|
| `sched-control-a` | 0 | 29 | **3031.9** | 3062.3 | 1.00% |
| `phase-c-h4` | 4 | 29 | **3368.5** | 3779.2 | 12.19% |
| `phase-c-h8-cached` | 8 | 29 | **3662.6** | 3883.5 | 6.03% |
| `phase-c-h16` | 16 | 29 | **14351.2** | 17379.7 | 21.10% |
| `phase-c-rollback-int8` | 0 | 29 | **3023.6** | 3177.1 | 5.08% |

Versus the `sched-control-a` control, on the median:

| arm | median ms | vs control |
|---|---:|---:|
| `phase-c-h4` | 3368.5 | +11.1% |
| `phase-c-h8-cached` | 3662.6 | +20.8% |
| `phase-c-h16` | 14351.2 | +373.3% |
| `phase-c-rollback-int8` | 3023.6 | -0.3% |

## The series

`sched-control-a` (h=0), ms per step, step 1 onward:

```
   2869.9    2854.4    2851.2    2863.5    2852.8    2850.8    2868.1    2901.6    2934.8    3004.6
   3031.9    3040.8    3020.7    3028.0    3062.3    3047.8    3060.8    3018.7    3038.9    3051.7
   3052.2    3043.5    3051.3    3056.1    3061.9    3047.4    3016.4    3054.0    3058.8
```

`phase-c-h4` (h=4), ms per step, step 1 onward:

```
   3222.8    3214.3    3196.0    3222.7    3232.7    3253.6    3214.7    3275.6    3258.3    3253.1
   3366.6    3273.7    3281.6    3328.7    3443.9    3368.5    3516.4    3592.4    3475.9    3453.8
   3430.2    3477.6    3453.1    3660.9    3625.3    3634.2    3779.2    3682.1    3473.5
```

`phase-c-h8-cached` (h=8), ms per step, step 1 onward:

```
   3596.5    3611.8    3883.5    3616.2    3625.6    3583.8    3526.6    3481.5    3453.6    3523.1
   3505.7    3481.0    3548.2    3677.9    3662.6    3732.1    3682.3    3831.2    3547.6    3493.7
   3692.4    3747.4    3709.5    3840.8    3798.1    3800.3    3808.4    3699.8    3702.4
```

`phase-c-h16` (h=16), ms per step, step 1 onward:

```
  14706.3   13178.3   13975.6   13463.4   13647.4   15024.7   14351.2   12741.2   14494.7   14845.8
  14506.1   15750.6   17379.7   14362.1   13288.8   13150.5   16773.0   14979.9   13782.2   12030.6
  13932.4   14554.5   14775.2   14774.0   13120.9   14973.6   12697.3   13586.6   13510.7
```

`phase-c-rollback-int8` (h=0), ms per step, step 1 onward:

```
   2848.4    2855.6    2856.1    2848.8    2852.4    2847.9    2840.8    2816.9    2855.3    2941.1
   2965.6    3095.7    3177.1    3043.5    3036.6    3040.7    3046.4    3035.9    3024.9    3028.2
   3030.8    3032.8    3012.3    3023.6    3026.4    3021.5    3025.5    3031.5    3013.7
```


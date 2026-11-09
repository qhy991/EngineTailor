# Per-step times (ms), all six arms — 512² composition-en seed 42, 40 steps, step-cache 0.25

run.log 不入 git（.gitignore:45），本表为每步序列的可再算副本。

| step | a1 | b1 | base1 | b2 | a2 | base2 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3.7 | 1.1 | 2.3 | 1.1 | 1.5 | 1.6 |
| 1 | 2866.3 | 2872.1 | 2847.8 | 2909.4 | 2864.7 | 2857.7 |
| 2 | 2848.5 | 2844.2 | 2841.6 | 2905.7 | 2875.4 | 2835.1 |
| 3 | 2872.1 | 2870.9 | 2832.8 | 2917.3 | 2862.7 | 2858.9 |
| 4 | 2918.2 | 2848.0 | 2833.3 | 2867.5 | 2875.4 | 2855.3 |
| 5 | 2963.0 | 2864.6 | 2840.7 | 2903.6 | 2873.3 | 2851.6 |
| 6 | 3011.8 | 2865.1 | 2842.8 | 2889.8 | 2878.1 | 2851.6 |
| 7 | 3025.9 | 2875.5 | 2852.5 | 2860.5 | 2889.4 | 2847.7 |
| 8 | skip | skip | skip | skip | skip | skip |
| 9 | skip | skip | skip | skip | skip | skip |
| 10 | 3048.8 | 2853.6 | 2876.4 | 2917.4 | 2897.6 | 2867.8 |
| 11 | 3043.1 | 2857.7 | 2917.0 | 2921.9 | 2964.6 | 2901.5 |
| 12 | 3029.8 | 2847.0 | 2960.6 | 2916.0 | 3005.0 | 2940.2 |
| 13 | 3032.2 | 2871.4 | 2984.2 | 2927.3 | 3041.9 | 2991.5 |
| 14 | 3014.9 | 2912.6 | 3018.8 | 2961.1 | 3047.5 | 3022.2 |
| 15 | skip | skip | skip | skip | skip | skip |
| 16 | skip | skip | skip | skip | skip | skip |
| 17 | skip | skip | skip | skip | skip | skip |
| 18 | skip | skip | skip | skip | skip | skip |
| 19 | 3031.7 | 2949.4 | 3033.6 | 2982.6 | 3057.4 | 3036.4 |
| 20 | skip | skip | skip | skip | skip | skip |
| 21 | skip | skip | skip | skip | skip | skip |
| 22 | skip | skip | skip | skip | skip | skip |
| 23 | 3032.2 | 2963.2 | 3034.1 | 3006.4 | 3054.7 | 3045.6 |
| 24 | 3032.5 | 2993.4 | 3029.7 | 3010.1 | 3066.6 | 3049.0 |
| 25 | 3040.9 | 2998.7 | 3030.0 | 3028.2 | 3038.4 | 3019.4 |
| 26 | 3034.6 | 3010.6 | 3036.4 | 2999.4 | 3026.5 | 3028.7 |
| 27 | skip | skip | skip | skip | skip | skip |
| 28 | 3017.7 | 3024.3 | 3035.5 | 3021.5 | 3059.4 | 3049.0 |
| 29 | 3030.3 | 3033.8 | 3031.0 | 3022.2 | 3052.5 | 3049.1 |
| 30 | 3035.3 | 3044.6 | 3033.0 | 3030.4 | 3056.6 | 3049.9 |
| 31 | 3010.0 | 3052.5 | 3024.5 | 3040.8 | 3057.6 | 3042.0 |
| 32 | 3021.0 | 3076.2 | 3027.7 | 3032.3 | 3055.9 | 3016.4 |
| 33 | 3028.4 | 3057.3 | 3042.0 | 3050.0 | 3060.5 | 3020.8 |
| 34 | 3035.2 | 3059.1 | 3042.0 | 3033.9 | 3057.6 | 3038.8 |
| 35 | 3027.2 | 3292.1 | 3034.7 | 3015.8 | 3014.2 | 3044.1 |
| 36 | 3026.7 | 3505.1 | 3026.7 | 3030.4 | 3020.5 | 3041.4 |
| 37 | 3025.6 | 3211.7 | 3018.0 | 3007.1 | 3014.1 | 3037.3 |
| 38 | 3030.9 | 3211.5 | 3007.1 | 2989.2 | 3013.0 | 3038.4 |
| 39 | 3044.5 | 3127.6 | 3022.6 | 2992.7 | 3020.1 | 3046.0 |

# ane_block timing legs (seconds, totals over 960 calls) and generate

| arm | wait | attn_wait | convert | predict | attn_predict | per_call | generate | swapouts Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 | 61.199 | 0.000 | 0.573 | 25.586 | 0.000 | 91.00 | 93.78 | 65180 |
| b1 | 39.689 | 11.055 | 0.664 | 27.679 | 5.370 | 70.87 | 95.00 | 92612 |
| base1 | 59.897 | 0 | 0.580 | 25.808 | 0 | 89.88 | 92.66 | 33788 |
| b2 | 39.303 | 12.308 | 0.640 | 26.547 | 4.982 | 69.26 | 93.48 | 70728 |
| a2 | 60.694 | 0.000 | 0.577 | 25.680 | 0.000 | 90.57 | 92.49 | 27164 |
| base2 | 60.054 | 0 | 0.595 | 25.796 | 0 | 90.05 | 91.89 | 24036 |

# ane-install receipts

- a1: install=20.291s source=cache programs=32 v_programs=0 hits=32
- b1: install=6.634s source=compile programs=32 v_programs=32 hits=32; share line: 2048 of 4096 contraction columns, a second program and a second predict per block, and not the shipped default
- base1: install=1.447s source=cache programs=32 v_programs=— hits=32
- b2: install=1.943s source=cache programs=32 v_programs=32 hits=64; share line: 2048 of 4096 contraction columns, a second program and a second predict per block, and not the shipped default
- a2: install=1.415s source=cache programs=32 v_programs=0 hits=32
- base2: install=1.564s source=cache programs=32 v_programs=— hits=32

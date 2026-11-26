---
slug: native-s4-attainable-roofline-a
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 304.05
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
recipe_outcomes: none
direction_id: native-s4-attainable-roofline
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Attainable roofline at dd4cfdf3 is 13.817 ms/cycle at e1k (16.846 ms at e100k) and 268.738 s Variant (i) / 254.188 s Variant (ii) per suite, placing tip dd4cfdf3 (15.779 ms e1k, 304.046 s R0 suite) at 1.142x (87.6%) of attainable per e1k cycle and 1.131x (88.4%) Variant (i) / 1.196x (83.6%) Variant (ii) per suite.
direction_evidence: RESULT.md,runs/native-s4-attainable-roofline-a/attainable.json
summary: Read-only attainable-roofline calibration on dd4cfdf3 (trial 70 ADMITTED, 304.05 s): e1k attainable 13.817 ms (tip 1.142x / 87.6%), suite Variant (i) 268.74 s (1.131x / 88.4%) and Variant (ii) 254.19 s (1.196x / 83.6%).
---

# native-s4-attainable-roofline-a — Attainable Roofline Calibration at `dd4cfdf3`

**Role / Scope:** Read-only Stage-4 calibration (`change_class: measurement`, `integration_policy: archive_only`) on exact Stage-4 tip `dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d` (MTP on, DSpark depth 2, exact verify; tree identical to judged trial 69 `072318293743f155726823078138723060c5c94f`) on 1× Apple M5 Ultra (80 GPU cores, 96 GB unified memory, Metal 4, MLX 0.32.4). Zero tracked files edited; zero commits made.

**Primary Deliverables:**
- Structured JSON: `runs/native-s4-attainable-roofline-a/attainable.json` (keys: `anchors`, `floor_by_anchor`, `fit`, `classes`, `cycle`, `suite`, `distance`)
- One-page Chinese summary: `runs/native-s4-attainable-roofline-a/attainable.md`
- Chinese headroom reports (corrected work model): `runs/native-s4-attainable-roofline-a/r6/headroom-e1k.html`, `runs/native-s4-attainable-roofline-a/r6/headroom-e100k.html`

---

## Executive Summary (Owner Questions Answered)

1. **Anchor & Byte Floor (`dd4cfdf3` corrected e1k = 7.924 GB, e10k = 8.238 GB, e100k = 11.244 GB):**
   - Keeping the anchor undecided across read-only `sum` (1088.7 med / 1110.0 max GB/s), `rowsum` (1069.0 med / 1089.6 max), read+write `copy_neg` (1033.1 med / 1075.8 max; copy/sum = 0.949–0.969), production BF16 `multirow_gemv` 925 MB ladder (1090.3 best), and same-capture anchors (`copy_neg` 1043.5–1048.3, `sum` 1069.6–1084.6 GB/s), the pure byte floor for e1k spans **7.139–7.670 ms** (`7.278 ms` at R2 `sum` med, `7.670 ms` at R2 `copy_neg` med, `7.268 ms` at R2 production GEMV 925 MB).
   - AGX P-state droop root cause confirmed: isolated 4 ms memory-only dispatches (`sum`/`rowsum`) without preceding GPU compute can drop AGX P-state between host syncs (seen both in R2 unheated runs at 350–550 GB/s and in capture `e1k-2` where `sum` dropped to 700.7 GB/s); adding `keepwarm(2)` (`4096×4096` BF16 matmul) stabilized all 10 interleaved R2 rounds to match the warm captures.
2. **Attainable Roofline (dispatch-aware `t0 + S/BW_eff` + parallelism-limited R2.3 experts + R2.4 min dependent dispatch `2.81 µs`):**
   - **Per verify cycle:** e1k **`13.817 ms`** (concurrency-adjusted glue sensitivity `13.429 ms`, byte-formula-experts sensitivity `12.970 ms`, T1 fit `11.891 ms`); e10k **`14.113 ms`**; e100k **`16.846 ms`**.
   - **Per 6-cell suite (self-consistent per-cell cycles from R0 `tpot_ms` + R1 linear `cycle_ms(ctx)`):**
     - **Variant (i) decode-only attainable (measured R0 TTFT 53.498 s):** **`268.738 s`** (conc-adj glue `263.184 s`; byte-experts `256.600 s`).
     - **Variant (ii) FLOP+byte prefill (coarser, 38.948 s at 114.61 TFLOP/s) + decode attainable:** **`254.188 s`** (conc-adj glue `248.634 s`).
3. **Tip `dd4cfdf3` Distance to Attainable:**
   - **e1k verify cycle (`15.779 ms` untraced = owner/manager `15.78 ms`, `14.800 ms` GPU busy):** **`1.142×` (`87.6%`, +1.962 ms)** of primary attainable (`1.071×` / `93.4%` on GPU busy alone; `1.175×` / `85.1%` with concurrency-adjusted glue).
   - **e100k verify cycle (`20.075 ms` untraced, `19.228 ms` GPU busy):** **`1.192×` (`83.9%`, +3.229 ms)** (`1.141×` / `87.6%` on GPU busy; `+0.840 ms` sits in `xattn` full attention).
   - **Suite R0 trial 70 (`304.046 s`):** Variant (i) **`1.131×` (`88.4%`, +35.308 s)**; decode portion alone `250.548` vs `215.240 s` (`1.164×`, `85.9%`); Variant (ii) **`1.196×` (`83.6%`, +49.859 s)**.
   - **Owner-quoted trial 69 (`304.458 s`):** Variant (i) `269.095 s` (**`1.131×` / `88.4%`**), Variant (ii) `254.541 s` (**`1.196×` / `83.6%`**) — identical ratio to R0 trial 70. (Using a constant `1.8321` tok/cycle across all 6 cells gives Variant (i) `280.264 s` / `1.086×` / `92.1%`, because constant `1.832` overcounts cycles on `e10k/o8192` and `e100k/o8192` whose actual `o8192` acceptance is `1.93–2.06` tok/cycle.)
   - **Structural finding:** All 4 routed-expert classes sit at **0.97–1.00×** of their R2.3 parallelism-limited attainable bound (`5.009 ms` measured vs `5.082 ms` attainable), and verify `lm_head` q8 screen sits at **0.97×** (`0.453` vs `0.468 ms`, `1118 GB/s`). Remaining headroom is dominated by CB-to-CB idle / host sync (`+0.98 ms` e1k), long-context `xattn` (`+0.84 ms` e100k), `wide in_proj` (`+0.13 ms`), `attn_res`/`argmax`/`draft sdpa` (`+0.21 ms`), and coarser prefill (`+14.55 s`).

---

## R0 — Trusted Full-Tier Native Judge Trial & Gate Check

- **Request:** `native-s4-attainable-roofline-a-full-1` on `dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`
- **Verdict:** Trial **70**, **ADMITTED**, `suite_request_latency_s`: **304.046 s** (`-56.80%` vs `703.78 s` oMLX MTP-off baseline), `semantic: PASS`, `garbled: 0`, `max_rss_gb: 43.48` (ceiling 84 GB).
- **Gate (`gate_native_judge.py --runtime-worktree .`):**
  ```
  native judge gate: commit dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d; ledger rows 70; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
  GATE PASS: native judge trial 70 ADMITTED dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d at full tier: suite 304.05 s (-56.80% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
  ```
- **Smoke check:** `python -m enginetailor.smoke` ran on the immutable MLX-only Mac venv (`enginetailor.headroom`, `enginetailor.backends.mlx_affine_qmm`, `enginetailor.models.inkling2.*` import OK; CUDA-only `torch` modules fail as expected on Mac without `torch`).

| Cell | R0 TTFT (s) | R0 TPOT (ms) | R0 Decode (s) | R0 Req Latency (s) | Trial 69 Req (s) | Peak Mem (GB, rep0) | Inferred TPC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e1k/o1024` | 0.248 | 8.793 | 8.995 | 9.243 | 9.242 | 21.03 | 1.796 |
| `e10k/o1024` | 1.931 | 9.075 | 9.284 | 11.215 | 11.239 | 22.84 | 1.784 |
| `e100k/o1024` | 24.523 | 11.345 | 11.606 | 36.129 | 36.322 | 41.32 | 1.771 |
| `e1k/o8192` | 0.267 | 8.507 | 69.684 | 69.951 | 69.727 | 22.46 | 1.875 |
| `e10k/o8192` | 1.950 | 7.937 | 65.008 | 66.958 | 67.344 | 24.48 | 2.059 |
| `e100k/o8192` | 24.579 | 10.496 | 85.971 | 110.550 | 110.584 | 43.48 | 1.929 |
| **Suite Total** | **53.498** | — | **250.548** | **304.046** | **304.458** | **43.48 max RSS** | — |

---

## R1 + R2 — Anchors, Fits, and Floor-by-Anchor

### Same-Capture Anchors (R1) vs In-Session Interleaved Suite (R2.1)

| Process / Capture | `copy_neg` 4 GiB (GB/s) | `sum` 4 GiB (GB/s) | `rowsum` 4 GiB (GB/s) | `copy/sum` (max / med) | Notes |
|---|---:|---:|---:|---:|---|
| R2.1 interleaved (10 rounds, lock) | 886.7 / **1033.1** / 1075.8 | 999.0 / **1088.7** / 1110.0 | 1020.4 / **1069.0** / 1089.6 | 0.969 / 0.949 | min / med / max; `keepwarm(2)` prevents AGX P-state droop |
| R2.1 `multirow_gemv` 25 MB (24-wt chain) | — | — | 759.7 / **911.0** / 955.0 | — | production BF16 R=3, cold weight pool |
| R2.1 `multirow_gemv` 926 MB single | — | — | 811.6 / **868.4** / 909.7 | — | single dispatch incl. host submit/wait |
| R2.2 `multirow_gemv` 925 MB ladder | — | — | **1066.8** med / **1090.3** best | — | 7-weight cold pool `(T(7)-T(1))/6` |
| R2.1 `matmul` BF16 8192³ | — | — | **114.61 TFLOP/s** | — | `achievable_rates_driver` (prefill compute anchor) |
| R1 `e1k-1` (`native-s4-...-e1k-1`) | 966.3 med / **1047.5** max | 1064.1 med / **1078.9** max | 1075.9 max | 0.971 | 0 shader rows; untraced `15.788 ms`, busy `14.803 ms` |
| R1 `e1k-2` (`native-s4-...-e1k-2`) | 949.0 med / **1045.5** max | 603.5 med / 700.7 max* | 1054.1 max | 1.492* | 0 shader rows; *AGX P-state droop on `sum` |
| R1 `mgr-e1k-2` (`manager-s4-tip-...`) | 952.7 med / **1043.5** max | 1032.8 med / **1069.6** max | 1073.4 max | 0.976 | exact `dd4cfdf3`, `tokens_sha 4fc07771b6869e8f`; **204,224** shader rows, untraced `15.779 ms`, busy `14.800 ms` |
| R1 `e100k-1` (`native-s4-...-e100k-1`) | 935.6 med / **1048.3** max | 1064.7 med / **1084.6** max | 1076.9 max | 0.967 | **218,714** shader rows; untraced `20.075 ms`, busy `19.228 ms` |

### Floor as a Function of Anchor (R2.5)

| Anchor | Rate (GB/s) | e1k (7.924 GB) | e10k (8.238 GB) | e100k (11.244 GB) | Source |
|---|---:|---:|---:|---:|---|
| `r2_copy_min_time_max_GBps` | 1075.8 | **7.366 ms** | 7.658 ms | 10.452 ms | R2.1 `copy_neg` max GB/s (min time) |
| `r2_copy_median` | 1033.1 | **7.670 ms** | 7.975 ms | 10.884 ms | R2.1 `copy_neg` median GB/s |
| `r2_sum_max_GBps` | 1110.0 | **7.139 ms** | 7.422 ms | 10.130 ms | R2.1 `sum` max GB/s |
| `r2_sum_median` | 1088.7 | **7.278 ms** | 7.567 ms | 10.328 ms | R2.1 `sum` median GB/s |
| `r2_rowsum_median` | 1069.0 | 7.412 ms | 7.706 ms | 10.518 ms | R2.1 `rowsum` median GB/s |
| `r2_prod_gemv_926MB_ladder_best` | 1090.3 | **7.268 ms** | 7.556 ms | 10.312 ms | R2.2 `multirow_gemv` 925 MB ladder best |
| `r2_prod_gemv_25MB_max` | 955.0 | 8.297 ms | 8.627 ms | 11.774 ms | R2.1 `multirow_gemv` 25 MB chain max |
| `r2_prod_gemv_926MB_single_max` | 909.7 | 8.710 ms | 9.056 ms | 12.360 ms | R2.1 `multirow_gemv` 926 MB single (incl. sync) |
| `mgr_e1k_2_capture_copy_max` / `sum_max` | 1043.5 / 1069.6 | 7.594 / 7.408 ms | 7.895 / 7.703 ms | 10.775 / 10.512 ms | same-capture anchors (`mgr-e1k-2`) |
| `r1_e100k_1_capture_copy_max` / `sum_max` | 1048.3 / 1084.6 | 7.559 / 7.306 ms | 7.859 / 7.596 ms | 10.726 / 10.367 ms | same-capture anchors (`e100k-1`) |

### R2.2 / R2.3 / R2.4 Fits (Next to T1 Reference)

- **BF16 dependent size ladder (R2.2, 9 points `0.99–925 MB`):**
  - **Primary small (`S ≤ 25 MB`):** `fit_small_median` **`t0 = 6.25 µs, BW = 1070.4 GB/s`** (max residual 1.45 µs; selected over `fit_small_best` `5.81 µs, 899.1 GB/s` because `S = 24.78 MB` had an independent-min artifact `best = 34.12 µs > median = 28.53 µs`). T1 reference: `6.31 µs, 1146 GB/s`.
  - **Primary large (`S > 25 MB`):** `fit_all_best` **`t0 = 7.62 µs, BW = 1099.7 GB/s`** (max residual 4.81 µs). T1 reference: `3.71 µs, 1097 GB/s`.
- **q4 affine ladder (R2.2):** `fit_small_best` **`t0 = 8.84 µs, BW = 957.1 GB/s`** (`S ≤ 25 MB`); `fit_all_best` **`t0 = 10.68 µs, BW = 937.2 GB/s`** (`S > 25 MB`).
- **Gathered experts parallelism-limited linear fits in distinct experts `d` (R2.3, measured at `d = 8 / 17 / 24`, evaluated at `d = 24 × 0.698 = 16.75`):**
  - NVFP4 `w13_swiglu`: `31.56 + 1.684 × d` µs (best; 45.99 / 57.99 / 73.20 µs) → `59.77 µs/visit` × 44 = **2.630 ms**
  - NVFP4 `w2`: `31.34 + 0.637 × d` µs (best; 36.30 / 42.47 / 46.44 µs) → `42.00 µs/visit` × 44 = **1.848 ms**
  - MXFP8 `w13_swiglu`: `44.84 + 3.173 × d` µs (best; 72.53 / 93.49 / 123.95 µs) → `97.99 µs/visit` × 4 = **0.392 ms**
  - MXFP8 `w2`: `31.51 + 1.285 × d` µs (best; 42.41 / 51.96 / 63.14 µs) → `53.04 µs/visit` × 4 = **0.212 ms**
- **Minimum dispatch cost (R2.4, 512 vs 128 tiny chain):** dependent **`2.810 µs`** best (`3.043 µs` med; T1 `2.34 µs`); independent **`0.958 µs`** best (`0.983 µs` med).

---

## R3 — Corrected Work Model Rule Diff (`dd4cfdf3` vs T1 `3b7c0bc2`)

| Rule / Integration | T1 `3b7c0bc2` Bytes | Tip `dd4cfdf3` Bytes | Delta | Code Line & Rationale |
|---|---:|---:|---:|---|
| Verify `lm_head` (`a1c8e7af`, `RUNTIME_V_HEAD_SCREEN=True`) | 926.319 MB (BF16) | **506.580 MB** (q8 screen) | **−419.738 MB** | `model_impl.py:2574, 2641-2707`; `kernels.py:4616-4856`: `wq` (463.16 MB) + `sc/bi/err` (3×14.47 MB); exact gather recheck `|C|` median 1 row (4.6 KB) omitted |
| Dense `router_weight` (`6ae0af7a`, `RUNTIME_V_ROUTER_W16=True`) | 56.623 MB (FP32) | **28.312 MB** (BF16 `_RW16`) | **−28.312 MB** | `model_impl.py:428-451, 1628`; `kernels.py:851-881`: `fraction: 0.5` across 12 once + 36 core visits |
| `loop_down` perm (`6ae0af7a`), `xattn` XR (`8b5661da`), `attn_res` regs (`6ae0af7a`), prefill glue (`dd4cfdf3`) | unchanged | unchanged | 0.000 MB | Layout/reduction/prefill-only changes; verify cycle bytes unchanged (`model_impl.py:487-491, 1127, 2208-2213`) |
| **Verify-cycle total (e1k ctx 1152 / e10k ctx 10752 / e100k ctx 102464)** | 8.372 / — / — GB | **7.924 / 8.238 / 11.244 GB** | **−448.050 MB** | Full-attn KV adds `+314.57 MB` at e10k (ctx 10752) and `+3,319.79 MB` at e100k (ctx 102464) |

---

## R4 — Per-Class Attainable Table & Cycle Waterfall

> **Barrier Accounting (Zero Double-Counting):** R2.2 `t0` (`6.25–7.62 µs`) and R2.4 `tiny_dep` (`2.81 µs`) are measured on dependent chains and **already include** inter-kernel dependent barriers (`r5_gaps.py` e1k: 932 gaps/cycle × `1.54 µs` median = `2.787 ms`; with lead `0.196` + trail `0.349` + unnamed share = `in_buffer_non_kernel = 3.442 ms`). Individual xctrace class times are **shader-exclusive** (`11.357 ms` reconciled shader sum), so short kernels naturally sit below their barrier-inclusive attainable time; the cycle sum (`13.817 ms`) compares directly to **`gpu_busy_mean = 14.800 ms`** and **`untraced_cycle = 15.779 ms`**.

### e1k Verify Cycle (`mgr-e1k-2`, 136 cycles, ctx 1152, recon 1.0341)

| Class | Measured (ms) | Disp (named/code) | Bytes (MB) | Floor@sum_med | Attainable (ms) | Byte-Exp (ms) | Meas−Att | Meas/Att | Basis / Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `experts w13+swiglu NVFP4` | 2.623 | 44.0/44 | 2200.9 | 2.022 | **2.630** | 2.337 | −0.007 | **1.00×** | **PRIMARY: R2.3 parallel-limited** (a: byte+disp 2.337) |
| `experts w2 NVFP4` | 1.798* | 33.7/44 | 1100.5 | 1.011 | **1.848** | 1.336 | −0.050 | **0.97×** | *under-sampled (`est 1.357`); reconciled `med×44×recon`; **R2.3 PRIMARY** |
| `experts w13+swiglu MXFP8` | 0.383 | 4.0/4 | 366.8 | 0.337 | **0.392** | 0.364 | −0.008 | **0.98×** | **PRIMARY: R2.3 parallel-limited** |
| `experts w2 MXFP8` | 0.205* | 3.1/4 | 183.4 | 0.168 | **0.212** | 0.197 | −0.007 | **0.97×** | *under-sampled (`est 0.158`); reconciled `med×4×recon`; **R2.3 PRIMARY** |
| `wide in_proj` (9×2304×8600) | 1.005 | 20.0/20 | 792.6 | 0.728 | **0.873** | — | +0.132 | **1.15×** | R2 BF16 all-S (39.6 MB/disp) |
| `dense in_proj` (3×2304×8600) | 0.738 | 20.0/20 | 792.6 | 0.728 | **0.873** | — | −0.135 | 0.85× | R2 BF16 all-S (shader-only vs barrier-incl.) |
| `dense q_proj` full | 0.214 | 8.0/8 | 241.5 | 0.222 | **0.281** | — | −0.067 | 0.76× | R2 BF16 all-S (30.2 MB/disp) |
| `dense k/v_proj` full | 0.095 | 6.2/16† | 77.9 | 0.072 | **0.173** | — | −0.077 | 0.55× | †under-sampled (`call-w×16 = 0.521 ms`, noisy short calls) |
| `dense o_proj` (3×3072×2304) | 0.778 | 48.0/48 | 679.5 | 0.624 | **0.935** | — | −0.156 | 0.83× | R2 BF16 S≤25MB (`6.25µs, 1070 GB/s`); 15.5 µs shader |
| `dense router BF16` (w16) | 0.139 | 47.9/48 | 28.3 | 0.026 | **0.326** | — | −0.188 | 0.43× | R2 BF16 S≤25MB (0.59 MB/disp; barrier in `in_buf`) |
| `loop-mix down perm` (BF16) | 0.113 | 24.0/48† | 56.6 | 0.052 | **0.353** | — | −0.240 | 0.32× | †under-sampled e1k (`call-w×48 = 0.223 ms`); 48 code disps |
| `loop-mix gates_mix` (BF16) | 0.078 | 24.0/48† | 56.6 | 0.052 | **0.353** | — | −0.275 | 0.22× | †under-sampled e1k (`call-w×48 = 0.157 ms`; e100k 48.0/48) |
| `verify lm_head q8 screen` | 0.453 | 1.0/1 | 506.6 | 0.465 | **0.468** | — | −0.015 | **0.97×** | R2 BF16 all-S; achieved **1118 GB/s** |
| `verify lm_head screen tail` | 0.032 | 4.0/4 | 0.0 | 0.000 | **0.011** | — | +0.021 | 2.87× | 4 × `2.81 µs` (`screen_gather` 24 µs) |
| `draft layers` (q8, 8-row) | 0.144 | 7.0/27† | 278.3 | 0.256 | **0.429** | — | −0.285 | 0.34× | †under-sampled (`call-w×27 = 0.310 ms`) |
| `draft q4 head` (2 rows) | 0.243 | 1.0/1 | 260.5 | 0.239 | **0.289** | — | −0.046 | 0.84× | R2 q4 all-S (`937 GB/s`); wide M=2 hits **1072 GB/s** |
| `draft q4 Markov fold` (2 steps) | 0.075 | 2.0/2 | 57.9 | 0.053 | **0.083** | — | −0.008 | 0.91× | R2 q4 all-S (`28.95 MB/disp`) |
| `draft rnn_proj` (2 steps) | 0.037 | 2.0/2 | 15.7 | 0.014 | **0.027** | — | +0.010 | 1.35× | R2 BF16 S≤25MB (`7.86 MB/disp`) |
| `draft attention` (`sdpa_vector`) | 0.096 | 6.0/6 | 12.8 | 0.012 | **0.049** | — | +0.047 | **1.94×** | R2 BF16 S≤25MB (read-only ring bound) |
| `target attention xattn` (e1k) | 0.716 | 96.0/96 | 205.5 | 0.189 | **0.627** | — | +0.090 | **1.14×** | 40 sl (0.407) + 8 fu (0.085) + 48 p2 (0.135) |
| `attn_res` (`regs=True`) | 0.423 | 87.9/120† | 0.0 | 0.000 | **0.337** | — | +0.086 | **1.26×** | 120 × `2.81 µs` (†`call-w×120 = 0.601 ms`) |
| `argmax` (2 draft Markov steps) | 0.086 | 2.0/2 | 0.0 | 0.000 | **0.006** | — | +0.080 | **15.2×** | 2 × `2.81 µs`; stock `argmax_float32` 41.7 µs/call |
| `glue_other` (rms/conv/topk/rel_proj) | 1.369 | 771.8/— | 0.0 | 0.000 | **2.243** | — | −0.873 | 0.61× | 798.1 × `2.81 µs` serial upper; conc-adj (73.8% serial) `1.855 ms` |
| **e1k Total** | **11.357** est (`11.845` rec) | 1501.6 named | **7914.5** (`7923.9` wm) | **7.278** | **13.817** | **12.970** | — | — | 9.3 MB diff = tiny norms/convs/rel_proj/biases in work model |

- **Why R2.3 parallelism-limited is the PRIMARY bound for experts:** Per-visit routed experts touch `d ≈ 16.75` distinct experts across `24` `(row, expert)` pairs with tiny `1152`-wide rows; R2.3 directly measures the exact production `gather_qmv_tile_swiglu` / `gather_qmv_tile` kernels on M5 Ultra and proves a `31–45 µs` fixed per-visit launch/parallelism floor (`w13`: `31.6 + 1.68d`, `w2`: `31.3 + 0.64d`), making the byte+dispatch formula (a) (`4.234 ms` vs `5.082 ms`, `−0.848 ms`) physically unachievable without changing the MoE kernel/batching architecture.
- **e1k Cycle Waterfall (`15.779 ms` untraced = `14.800 ms` GPU busy + `0.980 ms` untraced idle):**
  - Attainable (primary): **`13.817 ms`** (87.6% of untraced; 93.4% of GPU busy) — sensitivity: conc-adj glue `13.429 ms`, indep glue `12.339 ms`, all-S fit `14.181 ms`, small-best fit `13.942 ms`, median fit `14.457 ms`, T1 fit `11.891 ms`.
  - GPU above attainable (`gpu_busy − attainable`): **`+0.982 ms`** (`+1.371 ms` conc-adj); within GPU busy, `shader_est = 11.357 ms` + `in_buffer_non_kernel = 3.442 ms` (`2.787` inter-kernel + `0.196` lead + `0.349` trail + unnamed share).
  - Idle / host-visible (`untraced − gpu_busy`): **`+0.980 ms`** (`0.794 ms` between-CB idle across 118.1 gaps/cycle in traced capture; untraced `cycle_log` median breakdown: `build 12.661 ms` + `encode 1.114 ms` + `wait 1.688 ms` + `host 0.321 ms` = `15.779 ms`).
- **e100k Capture Highlight (`e100k-1`, 60 cycles, ctx 102464, `untraced 20.075 ms`, `gpu_busy 19.228 ms`):**
  - `target_attention_xattn` grows to **`4.496 ms`** measured (52.1/96 named, `3525.3 MB`) vs **`3.656 ms`** attainable (`+0.840 ms`, **1.23×**), explaining the higher e100k distance (`1.192×` untraced, `1.141×` GPU busy). Note: `e100k-1` suffers heavy xctrace shader-row dropping on dense projections (`in_proj 0.3/20`, `q_proj 0.1/8`, `o_proj 25.6/48`) across 48,428 CBs, so `cycle.e100k` (`16.846 ms`) cleanly combines `e1k`'s well-sampled non-attention baseline (`13.190 ms`) with `e100k`'s full-attention KV model (`3.656 ms`).

---

## R5 — Attainable Suite & Tip Distance (`dd4cfdf3`)

| Metric | Measured | Attainable | Distance (×) | Share (%) | Gap | Source |
|---|---:|---:|---:|---:|---:|---|
| e1k verify cycle (R1 untraced = manager `15.78 ms`) | 15.779 ms | **13.817 ms** | **1.142×** | **87.6%** | +1.962 ms | `mgr-e1k-2` vs R4+R2 primary |
| e1k verify cycle (R1 GPU busy mean) | 14.800 ms | **13.817 ms** | **1.071×** | **93.4%** | +0.982 ms | `mgr-e1k-2` GPU busy |
| e1k verify cycle (conc-adj glue sensitivity) | 15.779 ms | 13.429 ms | 1.175× | 85.1% | +2.350 ms | 73.8% serial / 26.2% overlapped `glue_other` |
| e1k verify cycle (byte-formula experts sensitivity) | 15.779 ms | 12.970 ms | 1.217× | 82.2% | +2.810 ms | Formula (a) experts |
| e100k verify cycle (R1 untraced / GPU busy) | 20.075 / 19.228 ms | **16.846 ms** | **1.192× / 1.141×** | **83.9% / 87.6%** | +3.229 / +2.382 ms | `e100k-1` vs R4+R2 primary |
| **Suite R0 trial 70 — Variant (i) decode-only** | **304.046 s** | **268.738 s** | **1.131×** | **88.4%** | **+35.308 s** | R0 TTFT 53.50 s + attainable decode 215.24 s |
| Suite R0 — decode portion only | 250.548 s | 215.240 s | 1.164× | 85.9% | +35.308 s | Sum of 6 cells `(o-1)/tpc × att_cycle(ctx_mid)` |
| Suite R0 — Variant (i) conc-adj glue | 304.046 s | 263.184 s | 1.155× | 86.6% | +40.862 s | 73.8% serial `glue_other` |
| **Suite R0 trial 70 — Variant (ii) prefill+decode** | **304.046 s** | **254.188 s** | **1.196×** | **83.6%** | **+49.859 s** | Coarser prefill FLOP+byte (38.95 s at 114.6 TFLOP/s) |
| **Suite Trial 69 (owner 304.46 s) — Variant (i) / (ii)** | **304.458 s** | **269.095 / 254.541 s** | **1.131× / 1.196×** | **88.4% / 83.6%** | +35.36 / +49.92 s | Exact agreement with R0 trial 70 |
| Suite Trial 69 at constant `1.8321` tok/cycle — Variant (i) | 304.458 s | 280.264 s | 1.086× | 92.1% | +24.194 s | Overcounts cycles on `e10k/o8192` & `e100k/o8192` |

- **Coarser prefill model (Variant ii):** e1k `10.33 TFLOP` → `0.090 s` (vs `0.25–0.27 s` TTFT); e10k `117.20 TFLOP` → `1.023 s` (vs `1.93–1.95 s`); e100k `2104.36 TFLOP` (`971` matmul + `1133` causal attn) → `18.361 s` (vs `24.52–24.58 s`). Compute-bound at `114.61 TFLOP/s` (`memory_s` is `0.031 / 0.159 / 1.657 s`). Ignores MoE sort/unsort, dequant ALU, and per-chunk attention/glue launch overhead.

---

## Knowledge Sources Consulted

- **Repository skills:** `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md` (+ `references/headroom-report.md`), `skills/enginetailor-profiling/SKILL.md`.
- **Memory & prior evidence:** `recipes/INDEX.md`, `EXPERIENCE.md`, T1 `runs/native-s4-floor-reanchor-a/RESULT.md` and `evidence/scripts/r3_anchor_suite.py`.
- **Metal KernelWiki (`/Users/infini-studio/src/metal-kernelwiki/mwiki`):** `gemm-moe` (expert gather bandwidth/parallelism limits), `msl-gemv` (BF16/quantized GEMV dispatch overhead & bandwidth), `mlx-execution` (command-buffer batching, lazy graph sync, inter-kernel barriers), `metal-memory-threadgroups` (Apple Silicon SLC/DRAM streaming & occupancy).

---

## Measured Facts vs Model Inferences vs Unknowns

- **Measured facts:** R0 trial 70 full-tier judge receipt (`304.046 s`, ADMITTED, semantic PASS, 0 garbled, `GATE PASS`); R1 captures (`e1k-1`, `e1k-2`, `mgr-e1k-2`, `e100k-1`) untraced cycles, GPU busy, shader timelines, same-capture anchors, and `r5_gaps.py` inter-kernel/between-CB gaps; R2 in-session interleaved anchors, BF16/q4 ladders, gathered NVFP4/MXFP8 expert latencies at `d=8/17/24`, tiny dependent/independent dispatch costs, and 8192³ BF16 matmul rate (`114.61 TFLOP/s`).
- **Model inferences:** (1) Per-cell suite cycle counts inferred from `R0 tpot_ms` paired with linear interpolation of R1 `e1k`/`e100k` untraced `cycle_ms(ctx)` (`+0.0424 ms/1k ctx`), because `r0/e2e.json` records `mtp: None` (validated to 1.1–1.5% against `native-mtp-depth-resweep-a` on all 4 cells resweep measured); (2) Variant (ii) prefill attainable (`38.95 s`) is a coarser FLOP+byte bound; (3) `glue_other` serial-vs-overlapped sensitivity (`2.243` vs `1.855 ms`) inferred from `r5_gaps.py` empirical gap fraction (`73.8%`).
- **Unknowns & Reopen Trigger:** (1) Optional `e10k` Metal capture was skipped to reserve time for clean verification and reporting (`e10k` cycle attainable is interpolated from `e1k` + exact `ctx=10752` KV bytes); (2) `e1k-1`/`e1k-2` produced 0 shader rows due to xctrace Metal System Trace sampling dropout (cross-checked via `mgr-e1k-2` on identical `dd4cfdf3` tree/tokens and `e1k-1` CB-only busy `14.803` vs `14.800 ms`); (3) Non-expert short kernels (`k/v_proj`, `loop_mix`, `draft_layers_q8`, and `e100k` dense projections) are under-sampled by xctrace and flagged explicitly without silent extrapolation. **Reopen trigger:** Re-calibrate if a future candidate changes verify-cycle weight bytes, MoE gather batching/parallelism (breaking R2.3's `31 µs` floor), or MTP depth/acceptance mechanics.

---

## Artifact Paths & SHA256 Provenance

| Artifact | SHA256 |
|---|---|
| `runs/native-s4-attainable-roofline-a/r0/receipt.json` (trial 70) | `330a4aa03aa47c11647cca4a0f622d2d72718de72031b5cb77a0bce388f1aca3` |
| `runs/native-s4-attainable-roofline-a/r0/e2e.json` | `3033b0d9aabbb000451be21e054b215ce4b3e7df6056834200170d0d2958bb34` |
| `/tmp/enginetailor-inkling2-native-judge-501/receipts/native-prefill-glue-r2-d-full-1.json` (trial 69) | `8da4790662b8b5ccd7af1d1223939cb31a375a13d3371445c6912cca62d50591` |
| `runs/native-s4-attainable-roofline-a/r1/e1k-1/driver.json` | `04752a62086fdd715f5bbabe29902b9720e5c758e5d99b8ead5c91c433f8c634` |
| `runs/native-s4-attainable-roofline-a/r1/e1k-2/driver.json` | `c4af833c3659d1aa17cc217e6998c5ba88a1b14445263501b49cd70984a3e0d5` |
| `runs/native-s4-attainable-roofline-a/r1/mgr-e1k-2/driver.json` | `854744398cabaee19c91369aa461e458295e9a2d504b301cb92511a4f5628e4f` |
| `runs/native-s4-attainable-roofline-a/r1/e100k-1/driver.json` | `b1f6c286a8041f9c1b7169d4ae125c91daa1e25ad45a204c3fec259dc6af7899` |
| `runs/native-s4-attainable-roofline-a/r2/r2.json` | `9b4fa8575ac73d3eb06979ac46b24f3e47f7789e09c70962057edb1b0a4602d9` |
| `runs/native-s4-attainable-roofline-a/r3/rules-e1k.json` | `d4bb945e22db09c5e45f0f46ffb25979a76e7983897b85a223b88a321cacd9cf` |
| `runs/native-s4-attainable-roofline-a/r3/work-e1k.json` | `560545051cfd8003a62218c993050e0aa979d67506a707fdf23ebe1804bf0f26` |
| `runs/native-s4-attainable-roofline-a/r3/work-e10k.json` | `693ae8f0dc377a483a38ae88ec347ea7a1d377e113f90501a2b7599d98bf29e7` |
| `runs/native-s4-attainable-roofline-a/r3/work-e100k.json` | `0daa38a5b92ce6b5517da830a54807ba0a2e53d8040b70b3df34249d2a338cf4` |
| `runs/native-s4-attainable-roofline-a/r4/report-e1k.json` | `4242afb664d62db736c8a62b652e83c80fbdea4e28dd091a0b76d135c4231da7` |
| `runs/native-s4-attainable-roofline-a/r4/report-e100k.json` | `6d79eb1592a9ea819e352ed8102611a6835d6cef2eba5973171fcde309f07edc` |
| `runs/native-s4-attainable-roofline-a/r6/headroom-e1k.html` | `dcd8379991988f6e8b1f63d741b4b180fd5d1a2e4fe68bfa2616250263a1a61d` |
| `runs/native-s4-attainable-roofline-a/r6/headroom-e100k.html` | `129735a2208d5f7ef53201cfa22feceac4b98c8dcae965f6694a5270067ac31a` |
| `runs/native-s4-attainable-roofline-a/attainable.json` | `71331389b3978c38c94a3d093e0ac0e545d1c03a4c07ab184b98e4277e6dc978` |

TASK-DONE native-s4-attainable-roofline-a

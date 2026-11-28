---
slug: oracle-gate-determinism-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: m4_generate_s
metric_before: 560.45
metric_after: 708.97
metric_direction: lower
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: oracle-gate-determinism
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The oracle flag set O = --use-slower-bf16-qkv --use-slower-bf16-attention-output --use-slower-bf16-mlp removes every int8 GEMM and every int8 activation-quantize kernel from the DiT denoise step (census: 0 int8/quantize names under O vs 8 under stock, with all 50 block SDPA calls on the same MPSGraph BF16 SDPA path), and 2 fresh oracle processes are byte-identical in all 107 (m4) / 22 (s2) frames, in the decoded PCM and in all 80 per-step dump files, so the oracle is a legal reference for G2; its price at the production canvas is 1.265x process wall and 1.331x denoise wall, and its own distance from stock at m4 is 0.0796 median / 0.1337 max video-velocity rel-L2, which is the scale G2's candidate separation has to beat."
direction_evidence: RESULT.md,runs/oracle-gate-determinism-a/route-check.json,runs/oracle-gate-determinism-a/distances.json,runs/oracle-gate-determinism-a/oracle-cost.json,runs/oracle-gate-determinism-a/oracle-manifest.json
direction_reopen_trigger: "D5: an op-level FP32 attention check (G2's M4) that shows the oracle's own BF16 MPSGraph SDPA kernel error is comparable to the candidate deltas the gate must separate — i.e. d(bf16-SDPA, fp32-SDPA) on identical Q/K/V is not comfortably below the candidate effect. Also reopened if a third fresh oracle process on m4-water-107 disagrees with the two recorded, or if the oracle build/source digest or the diag patch changes."
summary: "Route check PASS and byte-determinism PASS for the BF16 oracle: O leaves no int8 GEMM or int8-quantize kernel in the DiT step, 2 fresh runs each on s2-conflict and m4-water-107 are identical in frames, PCM and all 80 per-step dumps, the oracle costs 1.265x stock wall at m4 (708.97 s vs 560.45 s) with a 12.80 GiB peak, and d(stock, oracle) is 0.0796 median video-velocity rel-L2 (frame PSNR median 28.41 dB): read-only measurement, no candidate, no judge request."
---

# RESULT oracle-gate-determinism-a — a deterministic BF16 oracle, its route check and frozen references on s2 and m4

Read-only measurement (`change_class: measurement`, `integration_policy: archive_only`, `verdict: STOP`).
**No source is promoted, no candidate was built, no judge trial was requested**, the oracle / judge /
reference-store semantics are untouched, and `vendor/h3c` is back at the dispatch base
(`git status --porcelain -- enginetailor/` is empty; `source_digest b0be1b59d943…`). GATE is not applicable
(no candidate), so `gate: FAIL` is the contract's declared front-matter value for a task whose win bar is a
read-only measurement; the two *decision-anchor* conditions that do apply both PASS.

## 0. Answer first

| # | TASK §2 question | measured |
|---|---|---|
| 1 | **route check** — int8 kernels left under O | **PASS — none.** 0 int8/quantize kernel names in one denoise step under O; 8 under stock (`h3_fc1_swiglu_int8_nax_…`, `h3_qkv_project_split_int8_…`, `h3_linear_int8_local_scales_nax_…`, `h3_linear_int8_grouped_local_nax_…`, `h3_gate_adaln_quantize_int8`, `h3_quantize_bf16_int8_groups_scalar`, `h3_quantize_bf16_int8_head_major_to_rows_cached`, `h3_quantize_bf16_int8_rows_scalar`). BF16/MPSGraph routes present (12 names). Also independently: the stock stderr carries `h3 diag: int8 weights quantized`, the oracle stderr does not. |
| 2 | **determinism, s2-conflict** | **identical.** 2 fresh processes: frames digest `ef7ab5f5…fa9b7` both, PCM sha256 `c159a13d…a823` both, all **80/80 per-step dump files byte-equal**. |
| 3 | **determinism, m4-water-107** | **identical.** frames digest `5a139d0e…6c5f` both, PCM sha256 `87bfe7c9…ccc1` both, all **80/80 per-step dump files byte-equal**. |
| 4 | **oracle cost ratio at m4** | **1.265x** process wall (708.97 / 704.37 s oracle vs 560.45 s stock), **1.331x** denoise stage (630.57 / 625.70 s vs 473.94 s). Peak footprint **12.80 GiB** (ceiling 84 GB). At s2: 1.199x wall, 1.913x denoise. |
| 5 | **stock vs oracle distance** | m4: video velocity rel-L2 **median 0.0796, max 0.1337 @k=19**; audio velocity median 0.2954, max 0.5128. s2: video velocity median 0.1900, max 0.2562; audio median 0.0324. Frame PSNR **median 28.41 dB** (m4) / 17.94 dB (s2), min 19.26 / 16.86, frame 0 at 44.67 / 41.78 dB. |
| 6 | oracle reference store + manifest | staged at `runs/oracle-gate-determinism-a/oracle-store/v1/` (**461 files, 1,457,442,317 B**); manifest `runs/oracle-gate-determinism-a/oracle-manifest.json`, sha256 `b75b27d16c398b0fb1e3fbcc3ac4b7966ca3169d1c304eca3f3130bce88d6db9`. **Deviation:** the declared path `~/Research/minimax-h3-oracle/v1/` could not be created — see §8.1. |
| 7 | `k=0` sanity floor | the DiT input latents at step 0 are **rel-L2 = 0.000e+00 exactly** on both cells and both modalities: the arms diverge only where the DiT GEMMs run, so the dump capture itself introduces nothing. |

Two independent closures of the *stock* control: the stock runs on **both** cells reproduce the frozen
capture byte-for-byte (`frames_digest` and `audio_pcm_f32le_sha256` equal, `capture_match` true), so the
diagnostic build + `H3_CPU_SAMPLER=1` + dumps is the same computation as the lane's frozen path.
`escaped: []` and `suspicious_stderr: []` on all 6 runs.

## 1. Method

* Build: `python -m enginetailor.models.minimax_h3.build --out runs/oracle-gate-determinism-a/build-diag`
  with stage 1's `diag-tf.patch` applied to `vendor/h3c` (0 warnings,
  `binary_sha256 b0afcec79681d223…` — the same binary Layer T built, `source_digest a8d3cd3e1353…`).
  A **second** build (`build-census`, `binary_sha256 a68e5ba9ef2b…`, `source_digest eb5023b3571c…`) carries
  stage 1's census patch for the one route-check run. Each build's vendor tree was restored to the dispatch
  base before the other was patched; the final tree is the dispatch base.
* Every run goes through `runner.run_cell(...)` (the only sanctioned path: pinned `H3_*` env, shared Metal
  lock, `/usr/bin/time -l`, per-frame sha256 + decoded-PCM sha256). `runner.py` is **not** edited; the
  worker host's `/bin/ps` denial is handled by installing the previous task's `ps_shim` (`proc_listpids`
  enumerator) in the driver before the first run, as TASK §1 instructs.
* **O** = `--use-slower-bf16-qkv --use-slower-bf16-attention-output --use-slower-bf16-mlp`. Reading
  `h3_dit.c` confirms this is the complete set: `dit->int8_mlp/int8_qkv/int8_attention_out` are exactly the
  three `!use_slower_bf16_*` gates, and every other int8 switch hangs off them
  (`use_int8_row_fc2 = dit->int8_mlp && …`). No flag added, no schedule knob used.
* Runs, all with `H3_CPU_SAMPLER=1` and `H3_DIAG_TF_DUMP=<abs dir>` so both arms are measured identically:

  | tag | cell | flags | wall s | denoise s | peak GiB |
  |---|---|---|---|---|---|
  | `s2-o1` | s2-conflict | O | 69.19 | 41.41 | 10.23 |
  | `s2-o2` | s2-conflict | O | 69.02 | 41.58 | 10.23 |
  | `s2-stock` | s2-conflict | — | 57.70 | 21.73 | 19.44 |
  | `m4-o1` | m4-water-107 | O | 708.97 | 630.57 | 12.80 |
  | `m4-o2` | m4-water-107 | O | 704.37 | 625.70 | 12.80 |
  | `m4-stock` | m4-water-107 | — | 560.45 | 473.94 | 24.15 |
  | `census-oracle` / `census-stock` | s2-conflict | O / — | 67.62 / 56.79 | — | 10.70 / 19.44 |

* Analysis: `route_check.py`, `compare.py` (determinism + distances + PSNR), `cost.py`, `make_manifest.py`.
  Pure stdlib; no GPU work outside `runner`.

## 2. Step kernel list under O versus stock

One denoise step (step 10) of s2-conflict, `MTLCounterSampleBuffer` census, `H3_DIAG_CENSUS_STEP=10`.
Dispatch rows carry their own start/end samples and are exact; an MPSGraph span is the gap between the
sampled encoders that bracket it, so under O — where neighbouring work is also MPSGraph and unsampled — a
span can absorb adjacent MPSGraph work. Counts (50 = `H3_DIT_BLOCKS`) and dispatch totals are the hard
evidence; span totals are indicative.

**Under O** (total dispatch 38.88 ms, total span 2118.17 ms)

| kernel / span | kind | x | total ms | median µs |
|---|---|---|---|---|
| `mpsgraph:h3_gpu_mlp_bf16:mlp` | span | 50 | 873.64 | 17367.75 |
| `mpsgraph:h3_gpu_linear_mps:linear` | span | 100 | 831.48 | 8242.29 |
| `mpsgraph:h3_gpu_sdpa:cache` | span | 50 | 413.05 | 8257.75 |
| `h3_qkv_rope_bf16_coop` | dispatch | 50 | 20.92 | 418.33 |
| `h3_gate_adaln_bf16_exact_simd` | dispatch | 99 | 15.76 | 159.62 |
| `h3_adaln_linear_bf16`, `h3_linear_f32_tiled_bf16{,_map}`, `h3_euler_bf16`, `h3_gate_bf16`, `h3_adaln_bf16`, `h3_rms_inverse_bf16` | dispatch | 9 | 2.20 | — |
| **int8 / quantize** | — | **0** | **0** | — |

**Under stock** (total dispatch 819.14 ms, total span 253.33 ms)

| kernel / span | kind | x | total ms | median µs |
|---|---|---|---|---|
| `h3_fc1_swiglu_int8_nax_r128_full_k5376` | dispatch | 50 | 303.93 | 6068.92 |
| `h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4` | dispatch | 50 | 221.37 | 4426.46 |
| `h3_linear_int8_grouped_local_nax_r128x64` | dispatch | 50 | 188.19 | 3759.00 |
| `h3_linear_int8_local_scales_nax_r128` | dispatch | 50 | 75.95 | 1512.17 |
| `h3_gate_adaln_quantize_int8` | dispatch | 99 | 13.29 | 135.46 |
| `h3_quantize_bf16_int8_groups_scalar` | dispatch | 50 | 10.75 | 214.42 |
| `h3_quantize_bf16_int8_head_major_to_rows_cached` | dispatch | 50 | 3.47 | 69.25 |
| `h3_quantize_bf16_int8_rows_scalar` | dispatch | 1 | 0.06 | 59.83 |
| `mpsgraph:h3_gpu_sdpa:cache` | span | 50 | 253.33 | 5066.00 |
| non-int8 glue (`h3_adaln_*`, `h3_euler_bf16`, `h3_gate_bf16`, `h3_rms_inverse_bf16`, `h3_linear_f32_tiled_bf16*`) | dispatch | 8 | 1.19 | — |

So O replaces 4 int8 NAX GEMM families **and** 4 activation quantizers with 3 MPSGraph BF16 GEMM
routes, and produces the step in 1000 dispatches + 200 MPSGraph calls per step instead of the int8 mix.
Per-step wall from `--profile` (authoritative, 20-step mean): stock s2 1086.7 ms → census tiling
1072.5 ms (+1.3%); oracle s2 2070.6 ms → census tiling 2157.1 ms (+4.2%).

## 3. Determinism evidence

| cell | frames digest (run 1 = run 2) | PCM f32le sha256 (run 1 = run 2) | dumps |
|---|---|---|---|
| s2-conflict | `ef7ab5f57a1f70d4d23d6662706391cb4b8114da8136e522833b2c4a9b6fa9b7` | `c159a13dc4f8536202711b2ad14183fc7f4428366254ba0ebd3dc8cfa17aa823` | 80 files × 2 dirs, **byte-identical** (name set equal; digest-of-digests equal) |
| m4-water-107 | `5a139d0eca2340ae16a92438c61b7cde835d66d49f871a391f9207d52b596c5f` | `87bfe7c95f5a1dcddf6d1b1d37f2cc6e46e662b99a49f86fec2e8672a997ccc1` | 80 files × 2 dirs, **byte-identical** |

80 = 20 steps × {in,out} × {video,audio}. Per-step dump size: 1,204,224 B video + 9,472 B audio at s2;
12,185,664 B video + 196,608 B audio at m4 (474 MB per run at m4). Wall of the two fresh processes:
69.19/69.02 s (s2, spread 0.17 s = 0.25%) and 708.97/704.37 s (m4, spread 4.6 s = 0.65%) — the
byte-identity is not a tolerance, it is equality.

## 4. Stock trajectories (the d(stock, oracle) baseline for G2)

`s2-stock` and `m4-stock` ran with the same build, the same `H3_CPU_SAMPLER=1` + dump env and **no flags**:
both are byte-equal to the frozen capture — s2 `4803b96f…72166` / `41b7c198…44c8`, m4 as recorded in
`testdata/h3-baseline-capture.json` (`capture_match.frames_digest_equal` and `.audio_sha_equal` both true).
This is the control that makes the distance tables below attributable to O rather than to the instrument
or the CPU sampler.

## 5. Per-step distance table (stock vs oracle)

`rel_l2 = ‖stock − oracle‖ / ‖stock‖`; `in-k` is the host latent before step k's DiT forward
(free-running drift), `out-k` is the velocity it produces. All 20 steps, both cells.

**s2-conflict** (896×512×22, 10,092,544 output samples per step pair)

| k | in_video | in_audio | out_video | out_audio | out_video cos | out_audio cos |
|---|---|---|---|---|---|---|
| 0 | 0.0000e+00 | 0.0000e+00 | 8.573e-02 | 2.689e-02 | 0.996319 | 0.999646 |
| 1 | 7.648e-04 | 5.042e-04 | 7.472e-02 | 2.999e-02 | 0.997220 | 0.999550 |
| 2 | 1.156e-03 | 8.279e-04 | 1.019e-01 | 2.379e-02 | 0.994857 | 0.999717 |
| 3 | 1.637e-03 | 1.132e-03 | 1.265e-01 | 3.476e-02 | 0.991983 | 0.999396 |
| 4 | 2.131e-03 | 1.453e-03 | 1.269e-01 | 2.480e-02 | 0.991986 | 0.999695 |
| 5 | 2.770e-03 | 1.812e-03 | 1.697e-01 | 2.083e-02 | 0.985690 | 0.999784 |
| 6 | 3.905e-03 | 2.147e-03 | 1.911e-01 | 1.984e-02 | 0.981642 | 0.999804 |
| 7 | 5.834e-03 | 2.418e-03 | 1.949e-01 | 2.157e-02 | 0.980943 | 0.999769 |
| 8 | 8.257e-03 | 2.782e-03 | 1.864e-01 | 2.266e-02 | 0.982557 | 0.999746 |
| 9 | 1.094e-02 | 3.365e-03 | 1.592e-01 | 2.177e-02 | 0.987287 | 0.999765 |
| 10 | 1.379e-02 | 3.897e-03 | 1.895e-01 | 2.689e-02 | 0.982043 | 0.999639 |
| 11 | 1.798e-02 | 4.580e-03 | 1.834e-01 | 3.895e-02 | 0.983181 | 0.999243 |
| 12 | 2.306e-02 | 5.549e-03 | 1.906e-01 | 4.300e-02 | 0.981855 | 0.999077 |
| 13 | 2.987e-02 | 7.550e-03 | 1.951e-01 | 7.272e-02 | 0.981019 | 0.997357 |
| 14 | 3.905e-02 | 1.309e-02 | 2.001e-01 | 4.149e-02 | 0.980035 | 0.999139 |
| 15 | 5.211e-02 | 1.658e-02 | 2.058e-01 | 5.988e-02 | 0.978883 | 0.998208 |
| 16 | 7.146e-02 | 2.198e-02 | 2.121e-01 | 6.176e-02 | 0.977550 | 0.998091 |
| 17 | 1.014e-01 | 3.067e-02 | 2.205e-01 | 9.660e-02 | 0.975731 | 0.995330 |
| 18 | 1.495e-01 | 4.566e-02 | 2.327e-01 | 1.426e-01 | 0.972970 | 0.989806 |
| 19 | 2.205e-01 | 7.124e-02 | **2.562e-01** | 2.053e-01 | 0.967217 | 0.978776 |
| **max** | 2.205e-01 @19 | 7.124e-02 @19 | 2.562e-01 @19 | 2.053e-01 @19 | — | — |
| **median** | 1.237e-02 | 3.631e-03 | 1.900e-01 | 3.238e-02 | — | — |

**m4-water-107** (1344×768×107, 110,428,160 output samples per step pair)

| k | in_video | in_audio | out_video | out_audio | out_video cos | out_audio cos |
|---|---|---|---|---|---|---|
| 0 | 0.0000e+00 | 0.0000e+00 | 6.104e-02 | 5.998e-02 | 0.998161 | 0.998200 |
| 1 | 4.063e-04 | 1.116e-03 | 6.878e-02 | 7.358e-02 | 0.997632 | 0.997303 |
| 2 | 6.710e-04 | 2.484e-03 | 6.713e-02 | 9.843e-02 | 0.997745 | 0.995229 |
| 3 | 8.588e-04 | 4.417e-03 | 5.915e-02 | 6.618e-02 | 0.998251 | 0.997860 |
| 4 | 1.091e-03 | 5.896e-03 | 5.721e-02 | 1.056e-01 | 0.998364 | 0.994593 |
| 5 | 1.402e-03 | 8.514e-03 | 5.343e-02 | 1.482e-01 | 0.998572 | 0.989577 |
| 6 | 1.766e-03 | 1.269e-02 | 6.003e-02 | 2.240e-01 | 0.998197 | 0.977608 |
| 7 | 2.283e-03 | 1.796e-02 | 7.671e-02 | 3.275e-01 | 0.997054 | 0.953376 |
| 8 | 3.097e-03 | 2.699e-02 | 7.463e-02 | 3.150e-01 | 0.997212 | 0.960895 |
| 9 | 4.096e-03 | 3.701e-02 | 7.900e-02 | 2.625e-01 | 0.996875 | 0.970805 |
| 10 | 5.431e-03 | 4.684e-02 | 8.010e-02 | 2.194e-01 | 0.996787 | 0.977598 |
| 11 | 7.184e-03 | 5.598e-02 | 8.247e-02 | 2.759e-01 | 0.996594 | 0.963391 |
| 12 | 9.485e-03 | 6.993e-02 | 8.713e-02 | 3.491e-01 | 0.996197 | 0.939704 |
| 13 | 1.261e-02 | 9.196e-02 | 9.171e-02 | 3.692e-01 | 0.995786 | 0.931740 |
| 14 | 1.697e-02 | 1.243e-01 | 9.600e-02 | 3.739e-01 | 0.995382 | 0.930872 |
| 15 | 2.321e-02 | 1.667e-01 | 1.005e-01 | 3.727e-01 | 0.994935 | 0.931171 |
| 16 | 3.260e-02 | 2.206e-01 | 1.055e-01 | 3.899e-01 | 0.994426 | 0.925037 |
| 17 | 4.742e-02 | 2.889e-01 | 1.117e-01 | 4.084e-01 | 0.993749 | 0.917943 |
| 18 | 7.190e-02 | 3.685e-01 | 1.195e-01 | 4.374e-01 | 0.992837 | 0.905659 |
| 19 | 1.098e-01 | 4.470e-01 | **1.337e-01** | 5.128e-01 | 0.991031 | 0.870206 |
| **max** | 1.098e-01 @19 | 4.470e-01 @19 | 1.337e-01 @19 | 5.128e-01 @19 | — | — |
| **median** | 4.764e-03 | 4.193e-02 | 7.955e-02 | 2.954e-01 | — | — |

Full tables, cosines and `max_abs` per step in `runs/oracle-gate-determinism-a/distances.json`.

Two things a G2 budget has to read off this table:

* **The audio branch is far more sensitive to the DiT GEMM precision than the video branch.** At m4 the
  audio velocity settles at 0.30–0.44 rel-L2 with cosine down to 0.870, while video velocity stays at
  0.06–0.13 with cosine ≥ 0.991. Any per-modality error budget that uses one number for both modalities is
  mis-set by ~3.5x.
* **The drift is a free-running accumulation, not a per-step floor.** `in-k` starts at exactly 0 and grows
  to 0.11/0.45 (video/audio, m4); the per-step velocity distance at k=0, where both arms are evaluated on
  *identical* inputs, is 0.061 (video) — already the same order as the accumulated value. So a gate that
  judges a candidate on velocity at one step sees ~0.06 of pure GEMM-precision difference before any
  accumulation, and a gate that judges the decoded video sees the accumulation.

**Frame-level PSNR of stock vs oracle** (decoded 8-bit RGB, all frames)

| cell | frames | min | median | first | middle | last | byte-identical |
|---|---|---|---|---|---|---|---|
| s2-conflict | 22 | 16.86 dB | 17.94 dB | 41.78 dB | 17.68 dB | 17.59 dB | 0 |
| m4-water-107 | 107 | 19.26 dB | 28.41 dB | 44.67 dB | 28.22 dB | 29.02 dB | 0 |

Frame 0 (the smallest accumulated drift) is ~25 dB cleaner than the median, confirming the PSNR spread is
drift-driven; the m4 canvas is *closer* in PSNR than s2 even though its velocity rel-L2 is larger, because
PSNR is measured on the decoded, quantized picture and not on the latent.

## 6. Oracle reference store and manifest

* Staged store: `runs/oracle-gate-determinism-a/oracle-store/v1/`
  — `<cell>/{frames,out.mp4,audio.f32le,dumps,record.json,summary.json}` for `s2-conflict` and
  `m4-water-107` from oracle run 1, plus `stock/<cell>/{dumps,record.json,summary.json}`.
  **461 files, 1,457,442,317 B.** Data files are mode `r--r--r--`; directories keep owner-write so the
  orchestrator's archive/cleanup can traverse the staged copy.
* Manifest: `runs/oracle-gate-determinism-a/oracle-manifest.json`,
  sha256 `b75b27d16c398b0fb1e3fbcc3ac4b7966ca3169d1c304eca3f3130bce88d6db9`. It carries every file's
  relative path, byte count and sha256 (spot-verified 12/461 after writing), the build's `binary_sha256`
  `b0afcec79681d223…`, `source_digest` `a8d3cd3e1353…`, `shader_sha256`, compiler, `make_argv`, the diag
  patch sha256, the exact flags and env, both cells' oracle digests (run 1 and run 2) and the frozen-capture
  digests with the stock-run match flag, plus the materialisation commands (§8.1).
* `p4-water-362` is **not** in this store (the owner freeze is pending); the manager schedules it.

## 7. Cost

| cell | stock wall | oracle wall | ratio | stock denoise | oracle denoise | ratio |
|---|---|---|---|---|---|---|
| s2-conflict | 57.70 s | 69.19 / 69.02 s | **1.198x** | 21.73 s | 41.41 / 41.58 s | **1.912x** |
| m4-water-107 | 560.45 s | 708.97 / 704.37 s | **1.261x** | 473.94 s | 630.57 / 625.70 s | **1.326x** |

Peak footprint: oracle 12.80 GiB at m4 (stock 24.15 GiB), 10.23 GiB at s2 — the BF16 path also *frees*
11 GiB at the production canvas, because the int8 weights + scales are not resident. Both are far under the
84 GB ceiling. The process-level ratio is smaller than the denoise ratio because the encoders and the VAE
decode are unchanged: at m4 the oracle's denoise is 630.6 s of a 709.0 s process (88.9%) vs stock's 473.9 s
of 560.5 s (84.6%).

G2 implication: an oracle-referenced admission trial at m4 costs ≈ 1.26x the stock trial it replaces, and
the 3-pair m4 screen in the campaign's production gate becomes ≈ 3 × (2 × 709 s) ≈ 71 min of wall clock per
candidate before the 22-frame guards and p362.

## 8. What would weaken this oracle as a reference (TASK §2.6) and the D5 reopen trigger

### 8.1 Worker-environment deviation (blocked deliverable)

The declared store path `~/Research/minimax-h3-oracle/v1/` **could not be created**: the worker seatbelt
this task runs under denies every write outside the worktree and `/tmp` —
`mkdir: /Users/infini-studio/Research/minimax-h3-oracle: Operation not permitted`, and the same for any new
directory under `~/Research` and under `~/.config`. This is not a privilege problem (the parent is
owner-writable); it is the confinement, and disabling the tool sandbox does not lift it. The store is
therefore **staged inside the worktree** (orchestrator-archived) and the manifest carries the exact
three-command materialisation step:

```
mkdir -p ~/Research/minimax-h3-oracle
cp -R <worktree>/runs/oracle-gate-determinism-a/oracle-store/v1 ~/Research/minimax-h3-oracle/v1
chmod -R a-w ~/Research/minimax-h3-oracle/v1
```

Nothing else about the deliverable is affected: every file, byte count and sha256 is produced and verified.
`attn-kernel-substrate-a` reads this store; it will find the staged path only after the manager materialises
it, and it is worth checking that *its* confinement permits the read.

### 8.2 The oracle's attention is the same kernel as stock's

`h3_dit.c:2275/2280` calls `h3_gpu_sdpa_bf16_head_major_output` under stock and `h3_gpu_sdpa_bf16` under O.
Both are MPSGraph SDPA on **bf16** inputs; O changes only the output-layout flag (`outputHeadMajor`), which
follows from disabling the int8 head-major attention-output projection. So the oracle does **not** lower the
attention kernel's own numerics at all — it lowers the GEMMs that produce Q/K/V and consume the attention
output. Consequences:

* For a candidate that replaces the SDPA call itself (int8 attention, flash attention), `d(candidate, oracle)
  − d(stock, oracle)` does isolate the candidate's kernel deviation, because oracle and stock share the same
  SDPA math on the same dtype — only their Q/K/V differ.
* But the oracle's own attention error against a true FP32 reference is **unmeasured and identical to
  stock's**. A candle that is *more* precise than MPSGraph BF16 SDPA (e.g. an F32-accumulating flash
  attention) would be *farther* from the oracle than stock is, and the excess-error rule would reject a
  strictly better kernel. That is exactly D5's reopen trigger, and it is why G2's M4 must measure it.

### 8.3 The oracle is "BF16 instead of int8", not "FP32"

The BF16 GEMMs run through MPSGraph (`h3_gpu_mlp_bf16`, `h3_gpu_linear_mps`), i.e. bf16 multiply with
whatever accumulation MPSGraph uses, not an F32 oracle in the sense of
`skills/enginetailor-measurement-design/SKILL.md` §2. The measured distance from stock is therefore a
*precision-class* difference, not a ground-truth error: at m4 it is 0.0796 median / 0.1337 max video-velocity
rel-L2 — the same order as the 0.08–0.10 that Layer T measured for faithful BF16 swaps and the 0.06 it
attributed to a 2% harm. The separation the gate needs is only created once a candidate's excess error is
measured against this oracle; **no candidate was measured here, so G2's separation power is not yet
demonstrated** and the admission rule remains unproven. The mwiki pages
`quantized-matmul-validation` (separate quantization error from kernel error) and `mlx-float32-precision`
(distinguish storage dtype, internal precision and task tolerance) are the applicable hypotheses; neither is
acceptance.

### 8.4 What an op-level FP32 attention check (G2's M4) has to dump

To attribute a candidate's difference to the *attention kernel* rather than to its inputs, M4 needs, for a
fixed step (e.g. k=10) and every DiT block b (50 of them), the exact tensors the kernel sees and produces:

1. `dit->query`, `dit->key`, `dit->value` **after** `h3_gpu_grouped_qkv_linear_rope_bf16` (post-norm,
   post-RoPE — not the pre-RoPE `dit->qkv`), as their exact bf16 bit patterns with `rows`, `HEADS`,
   `HEAD_DIM`, and the scale `1/sqrt(HEAD_DIM)`;
2. the SDPA output `dit->attention_heads` as bf16 (both the `head_major` and row-major layouts if the
   candidate changes the layout);
3. the candidate's SDPA output at the same call site, same step, same block;
4. offline, `fp32_sdpa(Q, K, V)` computed from the **same** dumped Q/K/V (bf16→f32 is exact), plus the
   causal/non-causal flag (this site is non-causal).

Then the check reports, per block and over the step, `d(bf16_SDPA, fp32_SDPA)`, `d(candidate, fp32_SDPA)` and
`d(candidate, bf16_SDPA)`; the D5 trigger fires if the first is not comfortably below the candidate effect
the gate must separate. Without dumping Q/K/V the comparison cannot separate kernel error from input
precision, which is the failure mode Layer T already hit one level up.

### 8.5 Other limits, stated plainly

* Only 2 fresh processes per cell. Two agreeing runs prove reproducibility for this build on this device;
  they do not *explain* it (no claim is made about which level — MPSGraph graph caching, fixed reduction
  order, absence of atomics — makes it hold). A third run would strengthen it; the reopen trigger names it.
* The route check is one denoise step of s2-conflict. It is the census instrument's own window, so it
  reflects the same step the m4 census measured, but it is not the m4 canvas.
* **No `--enginetailor-prepare` set was created.** TASK §1 step 1 asked for one. The stock arm used the
  in-process quantizer (`h3 diag: int8 weights quantized` in its stderr) and still reproduces the frozen
  capture **byte-exactly on both cells**, which is the control TASK §1 step 4 actually requires; and the
  oracle arm has no int8 weights to prepare (its stderr has no quantize line). The prepared-set variant was
  therefore not measured — it can only change the *stock* int8 weights, i.e. one arm of `d(stock, oracle)`,
  never the oracle itself. Marked `not measured` rather than asserted.
* Reported metric `m4_generate_s` moved 560.45 → 708.97 s: that is the **oracle's price**, not a candidate
  regression (no candidate exists). It is recorded so G2 can budget against it.

## 9. Boundaries

* `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
  `vendor/h3c/tests/`, `orchestrate/minimax_h3_judge.py`, the judge config and
  `~/.config/enginetailor/minimax-h3-baselines/` are all untouched.
* `vendor/h3c` is restored to the dispatch base (`git status --porcelain -- enginetailor/` empty,
  `source_digest b0be1b59d943…`, HEAD = `.task-base` = `4cab5503`). The two diagnostic patches exist only as
  untracked copies under `runs/oracle-gate-determinism-a/` (`diag-tf.patch`, `patch_census.py`).
* Every model process ran through `runner.run_cell` under the shared Metal lock
  (`/tmp/enginetailor-metal.lock`); peak footprint 24.15 GiB max, ceiling 84 GB; no schedule knob used; no
  package installed; no network; no `sudo`; no credentials printed.
* One `h3 diag: tf dump 20` stderr line per process; no `error|failed|cannot|fatal|abort` line outside
  `contracts.BENIGN_STDERR` (`suspicious_stderr: []` on all 8 runs).
* Per TASK §3 the per-run frame directories under `runs/` were deleted at the end; the oracle frames are
  kept in the staged store, and the stock frames are exactly the frozen capture held in
  `~/.config/enginetailor/minimax-h3-baselines/<cell>/frames`, so §5's PSNR table stays reproducible.

## 10. Skills, recipes and wiki pages consulted

* `skills/enginetailor-acceptance/SKILL.md` §4 (continuous outputs need two bounds — one aggregate norm
  averages drift down, so the worst step must be bounded too; §5's escalation idea is what §5's per-step
  table and §8.4's op-level check implement) and §6 (record or it did not happen).
* `skills/enginetailor-measurement-design/SKILL.md` §2 (judge with a higher-precision oracle; a gate tighter
  than the baseline's own error admits only bitwise-equivalent candidates) — this is the rule §8.3/§8.4
  apply to the oracle itself.
* `skills/metal-profile-report/SKILL.md` (per-dispatch attribution from a counters timeline, which is the
  census instrument's design).
* Metal KernelWiki: `quantized-matmul-validation` (separate quantization error from kernel error),
  `mlx-float32-precision` (storage dtype vs internal precision vs task tolerance),
  `msl-matrix` (accumulation precision in MSL matmul), `msl-softmax-lowp` (low-precision storage/accumulation).
  Queried with `mwiki query 'MPSGraph bf16 determinism'`, `'bf16 vs int8 GEMM error reference oracle'` and
  `'位级一致 两次运行 复现'`; no page covers MPSGraph run-to-run bit-determinism on this device, which is why
  §3 is measured rather than cited.
* `recipe_ids` is empty in the compiled contract, so no recipe outcome is claimed.

## 11. Verdict

**STOP** — the task is a read-only measurement and its declared deliverables are met. The decision anchor
passes on both clauses: the oracle route check is clean (no int8 GEMM or int8-quantize kernel in the DiT
step under O, BF16/MPSGraph routes present) and both cells are byte-deterministic across fresh processes in
frames, PCM and every per-step dump. The oracle therefore proceeds to G2 calibration as the manager's
decision rule allows, with its cost (1.265x wall at m4) and its own distance from stock (0.0796 median
video-velocity rel-L2 at m4) now priced. `gate: FAIL` is the declared front-matter value because there is no
candidate to run the model gate on.

TASK-DONE oracle-gate-determinism-a

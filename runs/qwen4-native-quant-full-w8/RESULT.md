---
slug: qwen4-native-quant-full-w8
verdict: ENABLE
gate: PASS
default_on: false
strategic_merge: true
win_bar_met: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 8.445
metric_after: 6.364
metric_direction: lower
sla_target: "<= 8.023 (WIN -5% vs 8.445 tip) / ~5.7-6.5 ms (Stage-3 Full-W8 target)"
metric_level: L2
cell:
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
direction_id: qwen4-native-quant-full-w8
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Opt-in M=1 affine W8 quantization extended to lm_head (1.017 -> 0.524 GB) and 40L shared_expert (0.252 -> 0.130 GB) on top of 30L GDN + 10L QSA (QWEN4_DENSE_QUANT=w8_full, cat_g128, default off) cuts total scoped dense weight traffic 48.44% (3.862 -> 1.991 GB/token, -1.870 GB) and lowers 5-block paired AB/BA suite_tpot_ms from 8.445 -> 6.364 ms (-2.085 ms / -24.68%, 5/5 blocks won, -53.01% / 2.128x vs oMLX 13.543 ms, 0.109% drift, 66.22 GB peak <= 72 GB, 0.0 MB swap growth), while passing default-off gate_native 384/384 = 100.000% (CONTROL PASS 50.0%, zero extra W8 buffers allocated when off) and full Layer-A (5/5) + Layer-B (5/5) Inkling-2 quality review (teacher-forced 364/384 = 94.792%, e16k 128/128 = 100.0%)."
direction_evidence: RESULT.md,runs/qwen4-native-quant-full-w8/paired-ab-5blocks.json,runs/qwen4-native-quant-full-w8/quality-layer-ab.json,runs/qwen4-native-quant-full-w8/variant-tf-eval.json,runs/qwen4-native-quant-full-w8/screen-variants.json,runs/qwen4-native-quant-full-w8/microbench-evidence.json,runs/qwen4-native-quant-full-w8/microbench-moe-shared.json,runs/qwen4-native-quant-full-w8/native-smoke.log,runs/qwen4-native-quant-full-w8/gate-faithful.log,runs/qwen4-native-quant-full-w8/gate-control.log
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;tied-embedding-output-only-gptq-misses-input-consumer=NOT_APPLICABLE;certified-quantized-screen-for-exact-argmax=NOT_APPLICABLE;semantic-review-catches-what-numeric-gate-passes=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;mlx-cache-limit-bounds-reuse-not-residency=HELD
summary: "Opt-in full-dense M=1 affine W8 quantization (QWEN4_DENSE_QUANT=w8_full, default off, cat_g128) extending Stage-2 GDN+QSA W8 to untied lm_head (1.017 -> 0.524 GB) and 40L shared_expert (0.252 -> 0.130 GB, fused bit-exact into moe_down_combine seam) cuts 5-block paired AB/BA suite_tpot_ms 8.445 -> 6.364 ms (-2.085 ms / -24.68%, 5/5 blocks won, 0.109% drift, 66.22 GB peak <= 72 GB, 0.0 MB swap growth; -53.01% / 2.128x vs oMLX 13.543 ms). Default-off path is 100% unchanged and bit-exact (native_smoke PASS, gate_native 384/384 = 100.000%, CONTROL PASS 50.0%, zero W8 allocations when off, 64.36 GB standalone peak). Opt-in passes Layer-A (5/5 real-prompt E2E, 0 loops), Layer-B (5/5 semantic needle retrieval, 0 leaks, 0/4 deep local-tail hits), and teacher-forced 364/384 (94.792%, e16k 100.0%, mean KL 0.03058, PPL 1.6299 -> 1.6975). Strategic merge lands the extended Track-A opt-in W8 substrate while keeping default-off bit-exact."
---

# RESULT: Qwen4-35B-A3B-FP8 Native Decode — Full-Dense Opt-In W8 (`lm_head` + 40L `shared_expert`)

**Verdict: ENABLE** (`default_on: false`, `strategic_merge: true`, `win_bar_met: true`) — opt-in `QWEN4_DENSE_QUANT=w8_full` (default `off`) lands a verified **-24.68%** decode speedup (**8.445 -> 6.364 ms** `suite_tpot_ms`, **157.1 tok/s**, **-53.01% / 2.128x** vs oMLX `13.543 ms`) on commit `fcfe05ce574d58ba7ac639a25f5878fc6aabf4cb` over accepted tip `d4d09a1f`, clearing all four acceptance conditions (including the 5% WIN bar on the opt-in arm) while keeping `QWEN4_DENSE_QUANT=off` 100% untouched and bit-exact.

**Strategic merge rationale (`strategic_merge: true`):** Per `TASK.md` and `orchestrate/campaign/merge.py:149-150`, opt-in quantization must keep `default_on: false` so `QWEN4_DENSE_QUANT=off` stays bit-exact `384/384`. Merging this substrate onto `campaign/qwen4-native-m5ultra-stage3` delivers the owner-authorized `QWEN4_DENSE_QUANT=w8_full` opt-in mode and `--arm-mode dense_quant_full` harness, building directly on `d4d09a1f` and establishing the clean base for follow-on `qwen4-native-quant-mixed-q4`.

*(Handoff note: Code commit `fcfe05ce` and all 10 benchmark/gate/quality evidence artifacts under `runs/qwen4-native-quant-full-w8/` were produced and verified on-device by the `agy-neon` worker between 11:36 and 13:39; only this `RESULT.md` assembly was completed after a sustained `Model unavailable` gateway outage stalled the worker during final markdown write-out.)*

---

## 1. Paired 5-Block AB/BA Benchmark (`dense_quant_full`)

Command:
```bash
python orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- \
  python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 --arm-mode dense_quant_full \
  --out runs/qwen4-native-quant-full-w8/paired-ab-5blocks.json
```

Only `fast_decode.DENSE_QUANT_MODE` (`off` vs `w8_full`, `cat_g128`) toggles between arms; all previously landed bit-exact rungs (including `QWEN4_OPT_TIP_REPROFILE=1` at tip `d4d09a1f`) stay ON in both arms.

| Metric | Default-Off (`QWEN4_DENSE_QUANT=off`, tip `d4d09a1f`) | Opt-In (`QWEN4_DENSE_QUANT=w8_full`, `cat_g128`) | Delta |
|---|---:|---:|---:|
| **`suite_tpot_ms` (median of 5 blocks)** | **8.445 ms** | **6.364 ms** | **-2.085 ms (-24.68% paired median)** |
| `e1k` (1024 ctx, median `tpot_ms`) | 8.214 ms | **6.178 ms** | -2.036 ms (**-24.79%**) |
| `e4k` (4096 ctx, median `tpot_ms`) | 8.497 ms | **6.378 ms** | -2.119 ms (**-24.94%**) |
| `e16k` (16384 ctx, median `tpot_ms`) | 8.608 ms | **6.526 ms** | -2.082 ms (**-24.19%**) |
| Paired blocks won | — | **5 / 5** | 100% |
| Half-to-half drift (`<= 0.5%` rule) | 0.194% | **0.109%** | PASS |
| Max peak memory (in-process paired) | 66.22 GB | **66.22 GB** | `<= 72 GB` PASS (standalone off `64.36 GB`) |
| Swap used (before -> after) | 4835.25 -> 4835.25 MB | **+0.0 MB** | zero swap growth PASS |
| Default-off min top-1 across all 5 blocks | **100.0% (384/384)** | — | bit-exact |
| vs oMLX 0.8.2 (`13.543 ms`) | -37.64% (1.604x) | **-53.01% (2.128x)** | +15.37 pp |

Per-block paired `suite_tpot_ms`:
- Block 0 (`BO`): `8.4550 -> 6.3639 ms` (`-2.0911 ms`, `-24.73%`)
- Block 1 (`OB`): `8.4450 -> 6.3517 ms` (`-2.0933 ms`, `-24.79%`)
- Block 2 (`BO`): `8.4336 -> 6.3759 ms` (`-2.0577 ms`, `-24.40%`)
- Block 3 (`OB`): `8.4265 -> 6.3598 ms` (`-2.0667 ms`, `-24.53%`)
- Block 4 (`BO`): `8.4499 -> 6.3647 ms` (`-2.0852 ms`, `-24.68%`)

Reachability counters (`fast_decode_stats` across 5 paired blocks):
- `gdn_w8_calls = 57600` (50% of 115200 total `gdn_calls`, i.e., 100% of optimized arm)
- `qsa_w8_calls = 19200` (100% of optimized arm)
- `lm_head_w8_calls = 1920` (100% of optimized arm)
- `shared_expert_w8_calls = 76800` and `moe_down_shared_w8_calls = 76800` (50% of 153600 total `moe_calls`, i.e., 100% of optimized arm)
- `tip_reprofile_qsa_calls = 38400` (100% of both arms)

---

## 2. Default-Off Acceptance Gates (Condition 1)

All default-off gates ran cleanly with `QWEN4_DENSE_QUANT=off` (zero W8 buffers allocated; standalone peak `e1k 57.28 GB`, `e4k 60.44 GB`, `e16k 64.36 GB`):
- **`native-smoke.log`**: `SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384 precision=fp8 capture=pinned revision=7e689cc8aa16`
- **`gate-faithful.log`**: `GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED` (`e1k 128/128`, `e4k 128/128`, `e16k 128/128`)
- **`gate-control.log`**: `CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%`

---

## 3. Opt-In Quality & Semantic Parity Review (Conditions 3 & 4)

### 3a. Teacher-Forced & Free-Running Transparency (`variant-tf-eval.json`, `paired-ab-5blocks.json`)

| Variant | `suite_tpot_ms` (screen / paired) | Peak GB | TF Top-1 (384 pos) | TF Per-Window (`e1k / e4k / e16k`) | Mean KL | PPL |
|---|---:|---:|---:|---|---:|---:|
| `off` (default bit-exact) | 8.423 / 8.445 ms | 64.36 | 384/384 (100.00%) | 100.0 / 100.0 / 100.0% | 0.00000 | 1.62987 |
| `w8` (`cat_g128`, Stage-2 GDN+QSA) | 6.828 ms (screen) | 65.61 | 363/384 (94.531%) | 95.31 / 89.84 / 98.44% | 0.02819 | 1.69461 |
| **`w8_full` (`cat_g128`, KEPT default)** | **6.332 / 6.364 ms** | **66.22** | **364/384 (94.792%)** | **92.97 / 91.41 / 100.00%** | **0.03058** | **1.69752** |
| `w8_full` (`cat_g128_router_w8`, KEPT ablation) | 6.206 ms (screen) | 66.24 | 365/384 (95.052%) | 92.97 / 92.19 / 100.00% | 0.02982 | 1.68856 |
| `w8_full` (`cat_g128_seam1`, KEPT ablation) | 6.333 ms (screen) | 66.22 | — | — | — | — |
| `w8_full` (`cat_g128_lm64`, KEPT ablation) | 6.355 ms (screen) | 66.23 | 365/384 (95.052%) | 93.75 / 91.41 / 100.00% | 0.03087 | 1.70145 |
| `w8_full` (`cat_g64`, KEPT ablation) | 6.403 ms (screen) | 66.28 | 361/384 (94.010%) | 92.97 / 89.06 / 100.00% | 0.03177 | 1.70166 |

Transparent free-running greedy top-1 vs `qwen4-capture.json` in `paired-ab-5blocks.json`: `e1k 1.562%`, `e4k 3.906%`, `e16k 100.0%` (divergence is expected under free-running greedy quantization and improves on `e16k` vs Stage-2 `w8` at `17.969%`; teacher-forced agreement increases slightly from `363/384` to `364/384` with `e16k = 128/128 = 100.0%`).

### 3b. Layer-A Real-Prompt E2E Parity (`quality-layer-ab.json`)
All 5 side-by-side 384-token real-prompt generations (`commentary_e1k`, `commentary_e10k`, `coding_lru_cache`, `reasoning_math`, `bilingual_zh_en`) passed with `has_loop: false` on both `off` and `w8_full`, cutting per-token decode latency from `8.23–8.55 ms` to `6.20–6.41 ms` (`5/5 PASS`).

### 3c. Layer-B Inkling-2 Semantic Needle Retrieval (`quality-layer-ab.json`)
All 5 probes (`inkling2_e1k_d0.5`, `inkling2_e10k_d0.1`, `inkling2_e10k_d0.5`, `inkling2_e10k_d0.9`, `qwen4_e16k_d0.5`) passed **5/5 SEMANTIC PASS**:
- Faithful `off`: `5/5` answered
- Faithful `w8_full`: `5/5` answered
- No-needle negative control (`w8_full_no_needle`): `0/5` answered (zero hallucination/leak)
- Local-tail control (`w8_full_local_only`): `1/5` answered (only `e1k_d0.5` where needle is inside the local tail; **`0/4`** on all deep `e10k`/`e16k` needles).

---

## 4. Byte Accounting, Microbenchmarks & Implementation Notes

- **Scoped weight bytes (`dense_quant_info`)**:
  - 30L GDN: `2,021,130,240 -> 1,042,145,280 B` (`2.021 -> 1.042 GB`)
  - 10L QSA: `571,473,920 -> 294,666,240 B` (`0.571 -> 0.295 GB`)
  - Untied `lm_head` (`248320 x 2048`): `1,017,118,720 -> 524,451,840 B` (`1.017 -> 0.524 GB`, microbench `gemv_argmax`: `1.0821 -> 0.6665 ms`, `786.9 GB/s`)
  - 40L `shared_expert` (`gate_proj`, `up_proj`, `down_proj`): `251,822,080 -> 129,845,760 B` (`0.252 -> 0.130 GB`; `seam2_w8_g128_fused` verified `max_abs_diff = 0.0` vs reference in `microbench-moe-shared.json`)
  - **Total scoped dense BF16 -> W8**: `3.862 -> 1.991 GB` (`-1.870 GB`, `-48.44%`).
- **Files changed (commit `fcfe05ce`)**:
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py` (+441/-18): `w8_full` mode, untied `lm_head` W8, 40L `shared_expert` W8, ablation knobs (`cat_g128_router_w8`, `cat_g128_seam1`, `cat_g128_lm64`, `cat_g64`) with VERDICT docstrings.
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/moe_fused.py` (+260): fused W8 shared-expert down-projection + MoE combine kernel (`seam2_w8_g128_fused`, `max_abs_diff = 0.0`).
  - `enginetailor/models/qwen4/native_bench.py` (+22/-18): `--arm-mode dense_quant_full` paired AB/BA harness.
- **Recipe dispositions**:
  - `weight-only-w8-scoped-by-m-metal`: **HELD** (`lm_head` + `shared_expert` W8 converts `-1.870 GB` total byte cut into `-2.085 ms` / `-24.68%` e2e).
  - `tied-embedding-output-only-gptq-misses-input-consumer`: **NOT_APPLICABLE** (`tie_word_embeddings=false` in Qwen4).
  - `certified-quantized-screen-for-exact-argmax`: **NOT_APPLICABLE** to this opt-in lossy W8 task (remains an open future bit-exact lever for `QWEN4_DENSE_QUANT=off`).
  - `semantic-review-catches-what-numeric-gate-passes`, `teacher-forced-tokens-do-not-freeze-stage-conditioning`, `mlx-cache-limit-bounds-reuse-not-residency`: **HELD**.

TASK-DONE qwen4-native-quant-full-w8

---
slug: qwen4-native-down-combine-confirm
verdict: ENABLE
gate: PASS
default_on: true
strategic_merge: true
win_bar_met: false
metric_name: suite_tpot_ms
metric_before: 8.976
metric_after: 8.754
metric_direction: lower
metric_level: L2
regressions: none
direction_id: qwen4-native-mo-confirm
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Recovered and confirmed the independently verified MXFP8 down_proj + shared expert + combine fusion (from commit 33a5c40e) on accepted tip 41f75e14 with strategic_merge=true so the campaign integration lane lands the verified gain: 5/5 paired AB/BA blocks won toggling ONLY fast_decode.MOE_DOWN_COMBINE_ENABLED (8.976 -> 8.754 ms arm medians, paired median delta -0.233 ms / -2.59%, -35.36% vs oMLX 13.543 ms), 384/384 (100.000%) GATE PASS, 50.000% CONTROL PASS, SMOKE PASS, 100.0% Layer-A/Layer-B free-running semantic parity, +0.00 GB peak memory (64.36 GB both arms), drift 0.062% <= 0.5%."
direction_evidence: "RESULT.md, runs/qwen4-native-down-combine-confirm/paired-ab-5blocks.json, runs/qwen4-native-down-combine-confirm/semantic-parity.json, runs/qwen4-native-down-combine-confirm/native-smoke.log, runs/qwen4-native-down-combine-confirm/gate-faithful.log, runs/qwen4-native-down-combine-confirm/gate-control.log, runs/qwen4-native-down-combine-confirm/host-check.json"
recipe_outcomes: "moe-sorted-combine-one-kernel-bit-exact=HELD; exact-row-local-producer-consumer-fusion=HELD; dependent-dispatch-boundary-grows-with-grid=HELD; decode-m1-gemv-vs-e2e-hbm=HELD; measure-component-ceiling-before-optimizing=HELD"
summary: "Confirmed recovered MXFP8 down_proj + shared expert + combine fusion (strategic_merge=true ENABLE): 8.976 -> 8.754 ms (-0.233 ms / -2.59% paired median, 5/5 blocks won), 384/384 (100.000%) GATE PASS, 50.000% CONTROL PASS, 100.0% semantic parity, 64.36 GB peak (+0.00 GB)."
---

# RESULT: `qwen4-native-down-combine-confirm` — **ENABLE** (`8.976 -> 8.754 ms`, paired median `-0.233 ms` / `-2.59%` vs tip `41f75e14`, `-35.36%` vs oMLX `13.543 ms`)

- **Candidate commit:** `ffb90779307eace7323681eb9af515920c6dc4f7` (branch `task/qwen4-native-down-combine-confirm`, base `41f75e14cf2335332e3eb8de160d1e4891f74490`, recovered via `git cherry-pick 33a5c40ecc5de77745d4f1333137152597a5b9c4` + `down_combine_confirm` arm-mode alias in `native_bench.py` matching `.task-contract.json`'s `benchmark_command`).
- **Strategic merge rationale (`strategic_merge: true`):** This is a bounded confirmation recovering the already-written, independently verified improvement from `qwen4-native-moe-down-combine` (`33a5c40e`), which was previously archived solely because its RESULT front matter omitted `strategic_merge` (see `campaigns/qwen4-native-m5ultra-stage2/evidence/moe-down-combine-archive-incident.md`). It clears the campaign's `1.5%` (`0.135 ms`) `min_e2e_gain` floor at `-2.59%` (`-0.233 ms` paired median, `5/5` blocks won, `~18.5x` the calibrated `0.14%` twin spread) with `384/384 = 100.000%` exactness and zero regressions, landing cleanly on the campaign integration lane.
- **Target:** `Qwen/Qwen4-35B-A3B-FP8` rev `7e689cc8aa1658cac9c3186dacd502852f312385` on 1x Apple M5 Ultra (`Mac17,15`, 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4, `applegpu_g17d`, MLX 0.32.4 / oMLX 0.8.2).
- **Workload:** Text-only decode, batch 1, concurrency 1, 128 output tokens, EOS ignored, greedy, fresh request cache per visit, weights resident and warm, frozen `EXPERIENCE.md` windows `e1k` (1024) / `e4k` (4096) / `e16k` (16384).
- **Files modified (all inside `source_change_paths`):**
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/moe_fused.py` (verbatim from `33a5c40e`)
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py` (verbatim from `33a5c40e`; `MOE_DOWN_COMBINE_ENABLED` defaults `True`, variant `down_shared_combine_rps2`, kill switch `QWEN4_OPT_MOE_DOWN_COMBINE`)
  - `enginetailor/models/qwen4/native_bench.py` (`33a5c40e` + `down_combine_confirm` alias for `moe_down_combine` so `.task-contract.json`'s exact `--arm-mode down_combine_confirm` command executes verbatim)
- **Evidence bundle size:** `44 KB` in `runs/qwen4-native-down-combine-confirm/` (compact JSON + gate logs only; zero `xctrace` dumps).

---

## 1. MEMORY — Recipes & Prior Experience Consulted

Reviewed `recipes/INDEX.md`, `EXPERIENCE.md`, `runs/qwen4-native-moe-down-combine/RESULT.md`, `campaigns/qwen4-native-m5ultra-stage2/evidence/moe-down-combine-archive-incident.md`, and all five task-declared recipes:

- `moe-sorted-combine-one-kernel-bit-exact` (**HELD**): Fused one-kernel combine preserving MLX's `col_reduce_small` fold order and `#pragma clang fp contract(off)` reproduced `384/384 = 100.000%` top-1 agreement and `5/5` byte-identical free-running semantic parity pairs.
- `exact-row-local-producer-consumer-fusion` (**HELD**): Keeping the epilogue on the producer's `RPS=2` (`1024` TG) grid with verbatim `fp_qmv_fast_impl` / `GEMVKernel` reduction order confirmed `-0.233 ms` (`-2.59%`) paired e2e decode gain.
- `dependent-dispatch-boundary-grows-with-grid` (**HELD**): Collapsing MXFP8 `down_proj` (with offset-0 one-expert view removing 40 forced 50-MB command-buffer flushes/token) + shared SwiGLU + shared `down_proj` + `fused_moe_combine` from 4 dependent launches to 1 launch per MoE layer (-120 launches/token, -40 CB flushes/token) confirmed `-5.83 us/layer` (`-0.233 ms/token`).
- `decode-m1-gemv-vs-e2e-hbm` (**HELD**): Admission relies strictly on in-engine paired AB/BA `suite_tpot_ms` toggling only `fast_decode.MOE_DOWN_COMBINE_ENABLED`, never standalone microbench GB/s.
- `measure-component-ceiling-before-optimizing` (**HELD**): Bounded confirmation of the previously screened best seam (`down_shared_combine_rps2`), no speculative variant sweep or unpriced side quests.

---

## 2. EVIDENCE — Skills, KernelWiki, Host Preflight & Bottleneck

- **Skills read before acting:**
  - `skills/enginetailor-profiling/SKILL.md`
  - `skills/metal-profile-report/SKILL.md`
  - `skills/enginetailor-measurement-design/SKILL.md` and `skills/enginetailor-measurement-design/references/metal.md`
- **Metal KernelWiki queried (CPU-only):**
  - `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'moe down_proj combine fusion mxfp8' --limit 5` -> read `fusion` (`wiki/fusion.md`) and `gemm-moe` (`wiki/gemm-moe.md`).
- **Host preflight (`runs/qwen4-native-down-combine-confirm/host-check.json`):**
  - Mac Studio `Mac17,15`, Apple M5 Ultra (80 GPU cores, `AGXAcceleratorG17X`), macOS 27.2.1, thermal pressure `0` (nominal), 93% system memory free, both Metal locks (`~/.cache/enginetailor/metal-measure.lock`, `/tmp/enginetailor-metal.lock`) free.
- **Bottleneck confirmed at tip `41f75e14` (`8.976 ms` measured baseline):**
  - After `mxfp8_gather_gate_up_swiglu`, every one of the 40 MoE layers per decode token executed 4 separate dependent dispatches (`mx.gather_qmm` on full 268 MB `down_proj` forcing 40 50-MB command-buffer flushes/token -> `_moe_shared_swiglu` -> `shared_h @ w_sdown.T` -> `fused_moe_combine`). The recovered `down_shared_combine_rps2` kernel replaces all 4 dispatches and the CB flush with 1 Metal launch per MoE layer (`1024` TGs, `9` simdgroups/TG = `288` threads).

---

## 3. HYPOTHESIS

Recovering commit `33a5c40e` verbatim onto current tip `41f75e14` (plus exposing the contract's `--arm-mode down_combine_confirm` alias in `native_bench.py`) with `MOE_DOWN_COMBINE_ENABLED=True` default-ON will reproduce:
1. `native_smoke` SMOKE PASS, `gate_native` `384/384 = 100.000%` GATE PASS, and `50.000%` CONTROL PASS;
2. `5/5` paired AB/BA blocks won toggling ONLY `fast_decode.MOE_DOWN_COMBINE_ENABLED`, clearing the `1.5%` (`0.135 ms`) campaign floor and the `0.14%` twin spread with drift `<= 0.5%`, zero per-case regression across `e1k`/`e4k`/`e16k`, and unchanged `64.36 GB` peak memory (`<= 72 GB`).

---

## 4. TRY — Source Recovery, Preflight & Gate Verification

1. **Source recovery:** `git cherry-pick 33a5c40ecc5de77745d4f1333137152597a5b9c4` applied cleanly on `41f75e14` (`moe_fused.py`, `fast_decode.py`, `native_bench.py`). Added `"down_combine_confirm"` as an alias of `"moe_down_combine"` in `native_bench.py` (`ffb90779`) so the exact contract `benchmark_command` runs without modification. Verified `fast_decode.MOE_DOWN_COMBINE_ENABLED == True` and `fast_decode.MOE_DOWN_COMBINE_VARIANT == "down_shared_combine_rps2"` under the bundled Python 3.11 runtime, and verified `orchestrate/guard.py` reports `guard: PASS — judges and oracle untouched by this branch.`
2. **`native_smoke` (`runs/qwen4-native-down-combine-confirm/native-smoke.log`):**
   `SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384 precision=fp8 capture=pinned revision=7e689cc8aa16 vendor=/Users/infini-studio/Research/enginetailor-qwen4-native-down-combine-confirm/enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/__init__.py`
3. **`gate_native` faithful (`runs/qwen4-native-down-combine-confirm/gate-faithful.log`):**
   `GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED` (`e1k=128/128`, `e4k=128/128`, `e16k=128/128`, capture sha256 `354ee9bb...`, 33-shard checkpoint content verified, elapsed `42.962 s`).
4. **`gate_native --negative-control` (`runs/qwen4-native-down-combine-confirm/gate-control.log`):**
   `CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%`
5. **Known pre-existing environment item (`TASK.md §8`):** `python -m enginetailor.smoke` fails at `[2/3]` with `ModuleNotFoundError: No module named 'torch'` because the pinned portable venv has no torch. Untouched per immutable-venv policy; lane authorities (`native_smoke`, `gate_native`) all PASS.

---

## 5. JUDGE — 5-Block Paired AB/BA Confirmation & Semantic Parity

### 5a. 5-Block Interleaved Paired AB/BA (`runs/qwen4-native-down-combine-confirm/paired-ab-5blocks.json`)

Command (run under sorted Metal locks via `orchestrate/lock_run.py`):
`python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 --arm-mode down_combine_confirm --out runs/qwen4-native-down-combine-confirm/paired-ab-5blocks.json`
Arm switch toggled: **ONLY** `fast_decode.MOE_DOWN_COMBINE_ENABLED` (with `ENABLED=True, HC_MSL_ENABLED=True, HC_MEGAKERNEL_ENABLED=True, MXFP8_SWIGLU_ENABLED=True` held constant in both arms).

| Block | Order | Baseline (`41f75e14`) | Candidate (`ffb90779`) | Delta | Gain | Opt `e1k` / `e4k` / `e16k` (ms) | Peak GB (B/O) | Min Top-1 |
|---:|---|---:|---:|---:|---:|---|---|---:|
| 1 | BO | 8.9765 ms | 8.7438 ms | -0.2327 ms | +2.59% | 8.2600 / 8.9132 / 9.0581 | 64.36 / 64.36 | 100.0% |
| 2 | OB | 8.9546 ms | 8.7812 ms | -0.1734 ms | +1.94% | 8.2432 / 9.0411 / 9.0592 | 64.36 / 64.36 | 100.0% |
| 3 | BO | 9.0093 ms | 8.7492 ms | -0.2601 ms | +2.89% | 8.2449 / 8.9325 / 9.0701 | 64.36 / 64.36 | 100.0% |
| 4 | OB | 8.9866 ms | 8.7537 ms | -0.2329 ms | +2.59% | 8.2588 / 8.9249 / 9.0774 | 64.36 / 64.36 | 100.0% |
| 5 | BO | 8.9727 ms | 8.7604 ms | -0.2123 ms | +2.37% | 8.2585 / 8.9185 / 9.1043 | 64.36 / 64.36 | 100.0% |
| **Median** | **5/5 won** | **8.976 ms** | **8.754 ms** | **-0.233 ms (paired)** | **+2.59%** | **8.258 / 8.925 / 9.070** | **64.36 / 64.36** | **100.0%** |

- **Per-case breakdown (policy-1 `per_case_only` reporting; all 3 cases improved, zero regressions):**
  - `e1k` (1024 in / 128 out): `8.457 -> 8.258 ms` (`-0.199 ms`, `-2.35%`), peak `57.29 GB` (B: `57.28-57.29`, O: `57.29`), top-1 `100.0%`
  - `e4k` (4096 in / 128 out): `9.140 -> 8.925 ms` (`-0.215 ms`, `-2.35%`), peak `60.44 GB` (both arms), top-1 `100.0%`
  - `e16k` (16384 in / 128 out): `9.346 -> 9.070 ms` (`-0.276 ms`, `-2.95%`), peak `64.36 GB` (both arms), top-1 `100.0%`
- **Vs pinned oMLX 0.8.2 baseline (`13.543 ms`):** `-35.36%` cumulative reduction.
- **Stability, execution & resource guards:**
  - Half-to-half drift (blocks 1-2 vs 4-5): baseline `0.157%`, optimized `0.062%` (limit `<= 0.5%`).
  - Peak device memory: `64.36 GB` baseline vs `64.36 GB` optimized (`+0.00 GB`, limit `<= 72 GB`).
  - Swap accounting: pre-session `host-check.json` (before 4 cold 60 GB model loads) reported `5524.25 MB` used (`swapouts = 84316899`); post-session `vm.swapusage` after `gate_native`, `gate_native --negative-control`, `paired-ab-5blocks`, and `semantic-parity` reported `5631.50 MB` used (`+107.25 MB` / `+7888` swapout pages across 4 model loads, within `rank_stats.MAX_BLOCK_SWAP_GROWTH_MB = 256 MB`, and zero candidate memory delta `64.36 GB == 64.36 GB` with flat `0.062%` drift across all 5 blocks).
  - Thermal pressure: `0` (nominal) before and after.
  - Execution confirmation: `fast_decode_stats.moe_down_combine_calls = 76800` (= 5 blocks x 3 windows x 128 tokens x 40 layers = `100.0%` of optimized-arm MoE calls).

### 5b. Complete Free-Running Semantic Output Review (`runs/qwen4-native-down-combine-confirm/semantic-parity.json`)

Command: `python -m enginetailor.models.qwen4.native_bench --semantic-parity --arm-mode down_combine_confirm --out runs/qwen4-native-down-combine-confirm/semantic-parity.json`

- **Layer-A free-running greedy parity (192 tokens/window, `MOE_DOWN_COMBINE_ENABLED` OFF vs ON):**
  - `e1k` (1024 prompt tokens): `100.0%` agreement, `identical=true` (byte-identical decoded continuation).
  - `e4k` (4096 prompt tokens): `100.0%` agreement, `identical=true` (byte-identical decoded continuation).
  - `e16k` (16384 prompt tokens): `100.0%` agreement, `identical=true` (byte-identical decoded continuation).
- **Layer-B long-context needle retrieval (16438-token window + 2048-token needle-free local tail control):**
  - Full window (`needle_in_prompt=true`): `100.0%` agreement, `identical=true`; both arms extracted `BLUE-FALCON-7391` (`[true, true]`).
  - Local tail control (`needle_in_prompt=false`, `local_tail_is_needle_free=true`): `100.0%` agreement, `identical=true`; both arms refused to fabricate a code (`[false, false]`).
- **Agent semantic review verdict (worker `qwen4-native-down-combine-confirm`):** **PASS** — all 5 full output pairs in `semantic-parity.json` were inspected verbatim and are byte-identical with zero omissions, contradictions, refusals, or truncations.

---

## 6. Final Verdict

- **Verdict: `ENABLE` (`strategic_merge: true`, `default_on: true`, `gate: PASS`, `win_bar_met: false`)**
- Every `ENABLE` requirement in `.task-contract.json` is satisfied on candidate commit `ffb90779307eace7323681eb9af515920c6dc4f7`: `native_smoke` SMOKE PASS, `gate_native` `384/384 = 100.000%` GATE PASS, `50.000%` CONTROL PASS, `5/5` paired AB/BA blocks won (`8.976 -> 8.754 ms`, paired median `-0.233 ms` / `-2.59%`, clearing the `1.5%` / `0.135 ms` campaign floor and `0.14%` twin spread), `100.0%` Layer-A/Layer-B semantic parity, `64.36 GB` peak (`+0.00 GB`), `0.062%` optimized drift (`<= 0.5%`), thermal `0`.

TASK-DONE qwen4-native-down-combine-confirm

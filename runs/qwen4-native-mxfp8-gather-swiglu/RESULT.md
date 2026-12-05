---
slug: qwen4-native-mxfp8-gather-swiglu
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 9.416
metric_after: 8.982
metric_direction: lower
sla_target: "<= 8.961 (WIN, -5% of accepted tip 9.433); ENABLE = 5/5 paired AB/BA + 384/384 exact + <=0.5% drift + 0 swap"
metric_level: L2
cell: null
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
recipe_outcomes: exact-fp32-gemv-from-bf16-weight-copy=NOT_APPLICABLE;exact-gemv-wide-multivector-one-pass=NOT_APPLICABLE;moe-sorted-combine-one-kernel-bit-exact=NOT_APPLICABLE;exact-row-local-producer-consumer-fusion=HELD;dependent-dispatch-boundary-grows-with-grid=HELD;g17d-cross-die-handoff-needs-coherent-device=NOT_APPLICABLE;decode-m1-gemv-vs-e2e-hbm=HELD;measure-component-ceiling-before-optimizing=HELD
direction_id: qwen4-native-mxfp8-gather-swiglu
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Bit-exact MXFP8 gate_up gather + SwiGLU epilogue fusion (nsg2_rps1, commit 3963a8c2) wins 5/5 interleaved AB/BA blocks against accepted tip c32b13eb with only QWEN4_OPT_MXFP8_SWIGLU toggled: 9.416 -> 8.982 ms suite_tpot_ms (-0.437 ms, -4.64% paired; -4.78% vs 9.433 ms anchor; -33.68% vs oMLX 13.543 ms), all 3 cases strictly faster (e1k -0.476, e4k -0.429, e16k -0.404 ms), 384/384 = 100.000% top-1, 5/5 free-running Layer-A/B semantic parity identical, 0.08% candidate half-to-half drift, 64.36 GB peak (+0.00 GB), zero swapouts; qualifies as ENABLE (3.1x above the 1.5% campaign min_e2e_gain; 0.021 ms shy of the 5.0% WIN threshold 8.961 ms)."
direction_evidence: RESULT.md,runs/qwen4-native-mxfp8-gather-swiglu/exactness.json,runs/qwen4-native-mxfp8-gather-swiglu/screen-1block-nsg2_rps2.json,runs/qwen4-native-mxfp8-gather-swiglu/screen-1block-nsg2_rps1.json,runs/qwen4-native-mxfp8-gather-swiglu/screen-1block-nsg4_rps2.json,runs/qwen4-native-mxfp8-gather-swiglu/semantic-parity.json,runs/qwen4-native-mxfp8-gather-swiglu/paired-ab-5blocks.json
direction_reopen_trigger: "Downstream MoE down_proj gather + fused_moe_combine epilogue fusion (separate deferred seam; currently 40 MXFP8 down gathers + 40 combine launches/token remain)."
summary: "Exact MLX v0.32.4 transcription of MXFP8 fp_qmv_fast_impl with fused BF16 SwiGLU epilogue (nsg2_rps1, 2048 TGs, 2 rows/SG, zero-copy offset-0 expert view) reduces suite_tpot_ms from 9.416 to 8.982 ms (-0.437 ms, -4.64%, 5/5 paired AB/BA blocks won) against accepted tip c32b13eb with 384/384 = 100.000% top-1, 5/5 identical free-running Layer-A/B semantic parity, +0.00 GB peak memory, and zero swap growth. Verdict: ENABLE (strategic_merge: true)."
---

# RESULT: Qwen4-35B-A3B-FP8 Native Decode — MXFP8 `gate_up` Gather + SwiGLU Epilogue Fusion (M5 Ultra)

**Status: ENABLE (`strategic_merge: true`, `default_on: true`, candidate commit `3963a8c2`).**
Every acceptance bar for **ENABLE** is met cleanly:
- `native_smoke`: **SMOKE PASS**
- `gate_native`: **GATE PASS (`384/384 = 100.000%` top-1, floor `98.0%`, capture=VERIFIED, checkpoint=VERIFIED)**
- `gate_native --negative-control`: **CONTROL PASS (`50.000%` convicted vs `100.000%` faithful)**
- Layer-A/B free-running semantic parity (`--semantic-parity --arm-mode mxfp8_swiglu`): **5/5 identical token streams** (`e1k`, `e4k`, `e16k`, 16K needle retrieval `BLUE-FALCON-7391` answered on full window and unanswered on needle-free local tail)
- Contract 5-block interleaved AB/BA (`--paired-ab --blocks 5 --arm-mode mxfp8_swiglu`, toggling **only** `fast_decode.MXFP8_SWIGLU_ENABLED` against tip `c32b13eb`): **9.416 → 8.982 ms (`-0.437 ms`, `-4.64%` paired; `-4.78%` vs 9.433 ms anchor; `-33.68%` vs oMLX 13.543 ms)**, **5/5 blocks won**, every case strictly faster (`e1k`, `e4k`, `e16k`), candidate half-to-half drift **0.08%** (<= 0.5% rule), peak memory **64.36 GB (+0.00 GB)**, **0 swapout pages** (`vm.swapusage` 6115.00M → 6099.00M).
- Optional major-WIN bar (`>= 5%` reduction below 9.433 ms = `<= 8.961 ms`) is missed by `0.021 ms`, so `verdict: ENABLE` and `win_bar_met: false` (`3.1x` above the campaign's `1.5% / 0.141 ms` `min_e2e_gain`).

---

## 1. Headline — Contract 5-Block Interleaved AB/BA (`c32b13eb` vs `3963a8c2`)

Command (exact contract argv, under `/tmp/enginetailor-metal.lock`):
```bash
python -m enginetailor.models.qwen4.native_bench \
  --paired-ab --blocks 5 --arm-mode mxfp8_swiglu \
  --out runs/qwen4-native-mxfp8-gather-swiglu/paired-ab-5blocks.json
```

Both arms run in one model load (`load_s = 9.941 s`), sharing resident weights, with `ENABLED=True`, `HC_MSL_ENABLED=True`, and `HC_MEGAKERNEL_ENABLED=True` held constant across both arms. Only `fast_decode.MXFP8_SWIGLU_ENABLED` toggles (`False` = accepted tip `c32b13eb`, `True` = fused `nsg2_rps1` default).

| Metric | Baseline arm (tip `c32b13eb`, OFF) | Candidate arm (`nsg2_rps1`, ON) | Delta |
|---|---:|---:|---:|
| `suite_tpot_ms` (median of 5 blocks) | 9.416 ms | **8.982 ms** | **-0.437 ms (-4.64% paired)** |
| `e1k` median TPOT (1024 → +128) | 8.947 ms | **8.471 ms** | **-0.476 ms (-5.32%)** |
| `e4k` median TPOT (4096 → +128) | 9.583 ms | **9.154 ms** | **-0.429 ms (-4.48%)** |
| `e16k` median TPOT (16384 → +128) | 9.736 ms | **9.332 ms** | **-0.404 ms (-4.15%)** |
| `e1k` / `e4k` / `e16k` peak memory | 57.29 / 60.44 / 64.36 GB | 57.29 / 60.44 / 64.36 GB | +0.00 / +0.00 / +0.00 GB |
| Blocks won | — | **5 / 5** | BO/OB: -0.445, -0.494, -0.393, -0.434, -0.437 ms |
| Half-to-half drift | 0.48% (9.459 vs 9.413) | **0.08%** (8.989 vs 8.982) | <= 0.5% rule met |
| Total block spread | 0.83% (9.387–9.466) | **0.38%** (8.972–9.006) | tight stability |
| Min top-1 across all blocks & cases | 100.0% (384/384) | **100.0% (384/384)** | bit-exact |
| Max peak memory (guard <= 72 GB) | 64.36 GB | **64.36 GB** | +0.00 GB |
| Swap usage / `vm_stat` swapouts | pre: 6115.00M / 84312711 | post: 6099.00M / 84312711 | **-16.00M / Δ = 0 pages** |
| Thermal pressure | 0 (nominal) | 0 (nominal) | nominal throughout |
| vs oMLX 0.8.2 (`13.543 ms`) | -30.47% | **-33.68%** | +3.21 pp additional |
| `moe_mxfp8_swiglu_calls` / `moe_calls` | 0 / 76,800 | **76,800 / 76,800** | 100% of decode MoE layers engaged |

Per-block paired samples (`runs/qwen4-native-mxfp8-gather-swiglu/paired-ab-5blocks.json`):
- Block 0 (`BO`): base `9.4511` vs opt `9.0057` ms (`-0.4454 ms`, `+4.71%`)
- Block 1 (`OB`): base `9.4656` vs opt `8.9715` ms (`-0.4941 ms`, `+5.22%`)
- Block 2 (`BO`): base `9.3874` vs opt `8.9947` ms (`-0.3927 ms`, `+4.18%`)
- Block 3 (`OB`): base `9.4157` vs opt `8.9820` ms (`-0.4337 ms`, `+4.61%`)
- Block 4 (`BO`): base `9.4129` vs opt `8.9761` ms (`-0.4368 ms`, `+4.64%`)

Per-case TTFT medians (guard only, prefill untouched): `e1k` 0.200 vs 0.201 s, `e4k` 1.113 vs 1.096 s, `e16k` 6.499 vs 6.466 s (non-regressed).

---

## 2. Decision Protocol Trace (Memory -> Evidence -> Hypothesis -> Try -> Judge)

### 2.1 MEMORY
Reviewed `recipes/INDEX.md`, `EXPERIENCE.md`, `runs/qwen4-native-moe-expert-gather/RESULT.md`, and the task-declared recipes:
- `exact-row-local-producer-consumer-fusion` (WIN): fold row-local activation into the producer's own grid; preserve producer reduction order under default FP contraction and apply `#pragma clang fp contract(off)` in the epilogue only; never shrink the producer's grid.
- `dependent-dispatch-boundary-grows-with-grid` (CONDITIONAL): dependent boundaries after large-grid expert gathers are expensive (~4.6–8.5 us/layer on M5 Ultra).
- `decode-m1-gemv-vs-e2e-hbm` & `measure-component-ceiling-before-optimizing`: standalone harness timings are sort keys only; only bit-exact in-engine paired AB/BA deltas price real speedups.
- ANTI/REJECTED skips respected: no grid-shrinking prologue fold (HC V0 counterexample), no contiguous expert copy (+1.83 ms loss), no command-buffer cap sweep (neutral + broke 72 GB guard), no non-exact ablations as cost proxies.

### 2.2 EVIDENCE
- Top target kernel cited from pinned timeline (`runs/qwen4-native-moe-expert-gather/RESULT.md` §3.1–3.3, `headroom_citation`): `mxfp8_gather_qmv_fast_bfloat16_t_gs_32_b_8` = **1.380 ms/token** (**14.6%** of the 9.433 ms tip step), 80 gather launches/token (40 `gate_up` + 40 `down`) over 1.038 GB/token routed MXFP8 weight traffic.
- Inspected the actual running MLX v0.32.4 Metal source shipped in the oMLX wheel:
  - `mlx/include/mlx/backend/metal/kernels/fp_quantized.h:333-420` (`fp_qmv_fast_impl<bfloat16_t, 32, 8, false, false>`) and `:1667-1725` (`fp_gather_qmv_fast`).
  - `mlx/include/mlx/backend/metal/kernels/fp8.h:3-80` (`fp8_e4m3`, `fp8_e8m0`).
  - `mlx/include/mlx/backend/metal/kernels/unary_ops.h:308-314` (`Sigmoid`) and `bf16_math.h` + `mlx_vlm.models.switch_layers.swiglu`.
  - oMLX affine precedents: `omlx/patches/qwen35_moe_gate_up.py` (`_unsorted_switch`), `omlx/patches/qwen35_moe_routed_decode.py` (offset-0 `_expert_view` and paired gate/up row layout), `omlx/patches/moe_verify_gather.py`.
- Queried Metal KernelWiki (CPU-only, `/Users/infini-studio/src/metal-kernelwiki/mwiki`):
  - `mlx-swiglu`: library `swiglu` is already `mx.compile(shapeless=True)`; BF16 custom kernels must preserve exact BF16 intermediate rounding and MLX's `Sigmoid` formula.
  - `gemm-moe`: verify indexing, grouping, reduction order, and tail/boundary experts across the full 256-expert stack.
  - `fusion`: separate expression, kernel, and command-buffer commit costs (`ensure_row_contiguous` and 50 MB buffer-cap splits).
- No `xctrace` or `headroom capture` was run (TASK.md §8 evidence-size cap); total `runs/qwen4-native-mxfp8-gather-swiglu/` size is **36 KB** (6 compact JSON files).

### 2.3 HYPOTHESIS
> **Falsifiable claim:** Transcribing MLX v0.32.4's `fp_qmv_fast_impl<bfloat16_t, 32, 8>` verbatim so each simdgroup computes `RPS` gate rows and their matching `RPS` up rows of one selected expert, then applies exact BF16 `swiglu(gate, up)` in lane 0 under `#pragma clang fp contract(off)` while binding a verified offset-0 one-expert view of `gate_up_proj`, will be 100% bit-exact (`uint16 array_equal` on 50 random + 280 hard-magnitude trials, 384/384 top-1 in engine) and recover `> 0.15 ms` (`> 1.5%`) on `suite_tpot_ms` by eliminating 40 dependent compiled SwiGLU dispatches, their `[1,1,8,1,1024]` BF16 write/read, and the 50 MB command-buffer flush between `gate_up` and `down_proj`. Finer threadgroup granularity (`RPS=1`, 2048 TGs, half accumulator registers) should improve dual-die load balance and DRAM latency hiding on `applegpu_g17d` relative to the stock 1024-TG geometry (`RPS=2`).

### 2.4 TRY — Exactness Validation & 3 Geometry Variants

#### A. Offline Bit-Exactness Verification (`runs/qwen4-native-mxfp8-gather-swiglu/exactness.json`)
Compared `moe_fused.mxfp8_gather_gate_up_swiglu` against stock `mx.gather_qmm(..., mode="mxfp8", group_size=32, bits=8)` + `mlx_vlm.models.switch_layers.swiglu(gate, up)` using `mx.array_equal` on raw `uint16` BF16 bit patterns (0 ULP tolerance). Hard-magnitude set tested `40` trials each at magnitudes `{1e2, 1e3, 1e-2, 1e-3, 1e-4, 50.0, 0.05}` (normal, negated, uniform outlier mix, and constant/extreme), plus full `E=256` boundary expert indices `[0, 1, 63, 127, 128, 200, 254, 255]` across the 512 MiB weight tensor:

| Variant | Geometry (`NSG`, `RPS`, threads/TG, rows/SG, TGs) | Random trials | Hard-magnitude trials | E=256 boundary | 40x chained sort-key |
|---|---|---:|---:|---|---:|
| Stock ref | MLX `fp_gather_qmv_fast` + compiled `swiglu` | — | — | — | 1.177 ms (29.42 us) |
| V1 `nsg2_rps2` | NSG=2, RPS=2 (64 thr/TG, 4 rows/SG, 1024 TGs) | **50/50** | **280/280** (40/40 each) | **bit-exact** | 0.838 ms (20.96 us) |
| V2 `nsg2_rps1` | NSG=2, RPS=1 (64 thr/TG, 2 rows/SG, 2048 TGs) | **50/50** | **280/280** (40/40 each) | **bit-exact** | **0.819 ms (20.48 us)** |
| V3 `nsg4_rps2` | NSG=4, RPS=2 (128 thr/TG, 4 rows/SG, 512 TGs) | **50/50** | **280/280** (40/40 each) | **bit-exact** | 0.842 ms (21.05 us) |

Standalone sort-key diagnostics also confirmed: (1) byte-wise `w[i]` loads matched MLX's compiler coalescing and beat explicit `uint2` shift/mask unpacking (`0.980` vs `1.076 ms`), (2) 3D grid `(32, n_y * NSG, TOPK)` beat 2D flattened grid (`0.819` vs `0.853 ms`), and (3) offset-0 `_expert_view` cut 40x chained time from `1.005` to `0.838 ms`.

#### B. In-Engine 1-Block Paired Screen (3 Geometry Variants vs Tip `c32b13eb`)

| Variant | Kill-switch / selector | Exact (`e1k/e4k/e16k` top-1) | Base `suite_tpot_ms` | Opt `suite_tpot_ms` | Paired delta | Peak GB | VERDICT |
|---|---|---|---:|---:|---:|---:|---|
| **V2 `nsg2_rps1`** | `QWEN4_OPT_MXFP8_SWIGLU=1` (DEFAULT) | **100.0 / 100.0 / 100.0%** | 9.480 ms | **8.996 ms** | **-0.485 ms (+5.11%)** | 64.36 | **KEPT (DEFAULT)** — best dual-die granularity & occupancy |
| **V1 `nsg2_rps2`** | `QWEN4_OPT_MXFP8_SWIGLU_VARIANT=nsg2_rps2` | **100.0 / 100.0 / 100.0%** | 9.445 ms | 9.093 ms | -0.352 ms (+3.72%) | 64.36 | **KEPT (non-default)** — superseded by `nsg2_rps1` |
| **V3 `nsg4_rps2`** | `QWEN4_OPT_MXFP8_SWIGLU_VARIANT=nsg4_rps2` | **100.0 / 100.0 / 100.0%** | 9.466 ms | 9.134 ms | -0.333 ms (+3.51%) | 64.36 | **KEPT (non-default)** — superseded by `nsg2_rps1` |

Monotone geometry effect on `applegpu_g17d` (80 dual-die cores): 512 TGs (`-0.333 ms`) < 1024 TGs (`-0.352 ms`) < 2048 TGs at half register pressure (`-0.485 ms` screen / `-0.437 ms` 5-block median).

### 2.5 JUDGE
All 3 variants were bit-exact; `nsg2_rps1` dominated on both the 1-block screen and the 5-block paired AB/BA confirmation (`9.416 -> 8.982 ms`, `-0.437 ms / -4.64%`, `5/5` blocks won, `0.08%` candidate drift, `+0.00 GB` peak, `0` swapouts) and passed all gates and free-running semantic parity. Decision: **ENABLE** (`default_on: true`, `strategic_merge: true`), commit worker-owned changes only, do not self-extend into out-of-scope `down`+combine fusion.

---

## 3. Acceptance Gates & Semantic Parity

```text
python -m enginetailor.models.qwen4.native_smoke
  SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384
  precision=fp8 capture=pinned revision=7e689cc8aa16 vendor=<repo>/.../qwen4_exp/__init__.py

python -m enginetailor.models.qwen4.native_bench --semantic-parity --arm-mode mxfp8_swiglu \
  --out runs/qwen4-native-mxfp8-gather-swiglu/semantic-parity.json
  all_arms_identical: true
  local_tail_is_needle_free: true
  layer_a_identical: {e1k: true, e4k: true, e16k: true} (192 free-running tokens each)
  needle_full_answered: [true, true]  (BLUE-FALCON-7391 retrieved identically by both arms)
  needle_tail_answered: [false, false]

ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8
  GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED

ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native \
  --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8 --negative-control
  CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%
```

Pre-existing environment note (TASK.md §9): `python -m enginetailor.smoke` fails at step `[2/3]` with `ModuleNotFoundError: No module named 'torch'` in `enginetailor/harness.py` (confirmed pre-edit on this frozen portable venv; not mutated).

---

## 4. Skills, Recipes, and KernelWiki Citations

- **Skills read & applied:** `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` (`host_check.py` run before GPU work; single-process interleaved AB/BA with `vm.swapusage`, `vm_stat`, thermal pressure, and per-case peak memory).
- **Recipes consulted:** `exact-row-local-producer-consumer-fusion` (HELD), `dependent-dispatch-boundary-grows-with-grid` (HELD), `decode-m1-gemv-vs-e2e-hbm` (HELD), `measure-component-ceiling-before-optimizing` (HELD); `exact-fp32-gemv-from-bf16-weight-copy`, `exact-gemv-wide-multivector-one-pass`, `moe-sorted-combine-one-kernel-bit-exact`, `g17d-cross-die-handoff-needs-coherent-device` (NOT_APPLICABLE to this seam).
- **Metal KernelWiki pages used:** `mlx-swiglu`, `gemm-moe`, `fusion`.
- **Source files changed (commit `3963a8c2`, exact `source_change_paths`):**
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/moe_fused.py` (new)
  - `enginetailor/models/qwen4/vendor/mlx_vlm/models/qwen4_exp/fast_decode.py`
  - `enginetailor/models/qwen4/native_bench.py`
- **No contract warnings:** `.task-contract.json` had `warnings: []`; all target, benchmark, metric, repeat, and gate settings were followed verbatim.

TASK-DONE qwen4-native-mxfp8-gather-swiglu

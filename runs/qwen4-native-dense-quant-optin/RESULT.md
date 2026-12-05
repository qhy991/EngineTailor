---
slug: qwen4-native-dense-quant-optin
verdict: ENABLE
gate: PASS
default_on: false
strategic_merge: true
win_bar_met: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 8.755
metric_after: 7.107
metric_direction: lower
sla_target: "<= 8.316 (WIN -5% vs 8.754 tip) / ~6.0-7.5 ms (Stage-2 target)"
metric_level: L2
cell:
gate_module: enginetailor.models.qwen4.gate_native
precision: fp8
fp8_baseline_attr: omlx_qwen4_checkpoint_native_blockwise_fp8
direction_id: qwen4-native-dense-quant-optin
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Opt-in M=1 scoped affine W8 quantization (QWEN4_DENSE_QUANT=w8, cat_g128) on the 30L GDN + 10L QSA projections cuts scoped weight traffic 48.44% (2.593 -> 1.337 GB/token, 898.6 GB/s realized) and lowers 5-block paired AB/BA suite_tpot_ms from 8.755 -> 7.107 ms (-1.656 ms, -18.91%, 5/5 blocks won, -47.52% / 1.906x vs oMLX 13.543 ms), while passing default-off gate_native 384/384 = 100.000% (CONTROL PASS 50.0%, zero peak/latency regression) and full Layer-A (5/5) + Layer-B (5/5) Inkling-2 quality review."
direction_evidence: RESULT.md,runs/qwen4-native-dense-quant-optin/paired-ab-5blocks.json,runs/qwen4-native-dense-quant-optin/quality-layer-ab.json,runs/qwen4-native-dense-quant-optin/variant-tf-eval.json,runs/qwen4-native-dense-quant-optin/semantic-parity-dense-quant.json,runs/qwen4-native-dense-quant-optin/native-smoke.log,runs/qwen4-native-dense-quant-optin/gate-faithful.log,runs/qwen4-native-dense-quant-optin/gate-control.log
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;tied-embedding-output-only-gptq-misses-input-consumer=NOT_APPLICABLE;semantic-review-catches-what-numeric-gate-passes=HELD;teacher-forced-tokens-do-not-freeze-stage-conditioning=HELD;measure-component-ceiling-before-optimizing=HELD
summary: "Owner-authorized opt-in M=1 affine W8 quantization (QWEN4_DENSE_QUANT=off|w8, default off, cat_g128) over the 30L GDN + 10L QSA projections cuts suite_tpot_ms 8.755 -> 7.107 ms (-1.656 ms / -18.91%, 5/5 paired blocks, 0.171% drift, 65.61 GB peak <= 72 GB, 0.0 MB swap growth; -47.52% / 1.906x vs oMLX 13.543 ms). Default-off is bit-exact (native_smoke PASS, gate_native 384/384 = 100.000%, CONTROL PASS 50.0%, 64.36 GB peak). Opt-in passes Layer-A (5/5 real-prompt E2E parity, 0 loops) and Layer-B (5/5 semantic needle retrieval, 0 leaks, 0/4 deep local-tail hits). Strategic merge enables the owner-authorized Track-2 opt-in quant substrate on the campaign tip while preserving bit-exact default-off."
---

# RESULT: Qwen4-35B-A3B-FP8 Native Decode — Owner-Authorized Opt-In Dense-Weight W8 Quantization (M5 Ultra)

**Verdict: ENABLE** (`default_on: false`, `strategic_merge: true`, `win_bar_met: true`) — opt-in `QWEN4_DENSE_QUANT=w8` (default `off`) lands a verified **-18.91%** decode speedup (**8.755 -> 7.107 ms** `suite_tpot_ms`, **-47.52% / 1.906x** vs oMLX `13.543 ms`) on commit `842a08711563122aaa346935e5bfe796263bbdcf` over accepted tip `f5ec41d5`, clearing all four acceptance conditions (including the 5% WIN bar on the opt-in arm) and keeping the default-off path 100% untouched and bit-exact.

**Strategic merge rationale (`strategic_merge: true`):** Per `TASK.md` and `orchestrate/campaign/merge.py:149-150`, opt-in quantization must keep `default_on: false` so `QWEN4_DENSE_QUANT=off` remains bit-exact 384/384. Merging this substrate onto the campaign tip delivers the owner-authorized Track-2 W8 opt-in path (`QWEN4_DENSE_QUANT=w8`) and `native_bench --arm-mode dense_quant` harness without altering default-off behavior, enabling immediate deployment opt-in or follow-on expansion (shared expert / `lm_head` / W4) if later authorized.

---

## 1. Headline 5-block interleaved paired AB/BA (`BO/OB/BO/OB/BO`)

Command (under `/tmp/enginetailor-metal.lock`, exact contract command):
```bash
python orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- \
  python -m enginetailor.models.qwen4.native_bench --paired-ab --blocks 5 --arm-mode dense_quant \
  --out runs/qwen4-native-dense-quant-optin/paired-ab-5blocks.json
```

Only `fast_decode.DENSE_QUANT_MODE` (`off` vs `w8`, `cat_g128`) toggles between arms; all previously landed rungs (`ENABLED`, `HC_MSL_ENABLED`, `HC_MEGAKERNEL_ENABLED`, `MXFP8_SWIGLU_ENABLED`, `MOE_DOWN_COMBINE_ENABLED`) remain ON in both arms.

| Metric | Default-Off (`QWEN4_DENSE_QUANT=off`, tip `f5ec41d5`) | Opt-In (`QWEN4_DENSE_QUANT=w8`, `cat_g128`) | Delta |
|---|---:|---:|---:|
| **`suite_tpot_ms` (median of 5 blocks)** | **8.755 ms** | **7.107 ms** | **-1.656 ms (-18.91% paired median)** |
| `e1k` (1024 ctx, median `tpot_ms`) | 8.255 ms | **6.692 ms** | -1.563 ms (**-18.93%**) |
| `e4k` (4096 ctx, median `tpot_ms`) | 8.923 ms | **7.218 ms** | -1.705 ms (**-19.11%**) |
| `e16k` (16384 ctx, median `tpot_ms`) | 9.089 ms | **7.408 ms** | -1.681 ms (**-18.49%**) |
| `e1k` / `e4k` / `e16k` median TTFT (guard) | 0.202 / 1.106 / 6.454 s | 0.205 / 1.112 / 6.524 s | prefill kept in BF16 (within noise) |
| Paired blocks won | — | **5 / 5** | 100% |
| Half-to-half drift (<= 0.5% rule) | 0.169% | **0.171%** | PASS |
| Max peak memory (in-process paired) | 65.61 GB | **65.61 GB** | <= 72 GB PASS (+1.25 GB vs 64.36 GB standalone off) |
| Swap used (before -> after) | 5031.5 MB -> 5031.5 MB | **+0.0 MB** | zero swap growth PASS |
| Default-off min top-1 across all 5 blocks | **100.0% (384/384)** | — | bit-exact |
| vs oMLX 0.8.2 (`13.543 ms`) | -35.35% (1.547x) | **-47.52% (1.906x)** | +12.17 pp |

Per-block paired `suite_tpot_ms`:
- Block 0 (`BO`): `8.7582 -> 7.0970 ms` (`-1.6612 ms`, `+18.97%`)
- Block 1 (`OB`): `8.7799 -> 7.1069 ms` (`-1.6730 ms`, `+19.05%`)
- Block 2 (`BO`): `8.7542 -> 7.0984 ms` (`-1.6558 ms`, `+18.91%`)
- Block 3 (`OB`): `8.7473 -> 7.1546 ms` (`-1.5927 ms`, `+18.21%`)
- Block 4 (`BO`): `8.7555 -> 7.1141 ms` (`-1.6414 ms`, `+18.75%`)

Per-case peak memory in standalone default-off (`gate-faithful.log`, zero W8 buffers allocated): `e1k 57.28 GB`, `e4k 60.44 GB`, `e16k 64.36 GB` (unchanged vs tip `f5ec41d5`). Per-case peak memory with W8 buffers materialized (`paired-ab-5blocks.json`): `e1k 58.54 GB`, `e4k 61.69 GB`, `e16k 65.61 GB` (+1.25 GB for the 1.337 GB W8 tables).

---

## 2. Condition (1): Default-off acceptance gates (`QWEN4_DENSE_QUANT=off`)

All three logs saved under `runs/qwen4-native-dense-quant-optin/` on commit `842a0871`:

1. **`native-smoke.log`**:
   ```
   SMOKE PASS: qwen4 native lane windows=e1k,e4k,e16k tokens=1024,4096,16384 precision=fp8 capture=pinned revision=7e689cc8aa16 vendor=.../qwen4_exp/__init__.py
   ```
2. **`gate-faithful.log`** (`QWEN4_DENSE_QUANT=off ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen4.gate_native --fp8-baseline-attr=omlx_qwen4_checkpoint_native_blockwise_fp8`):
   ```
   GATE PASS: top1=100.000% over 384 positions, floor 98.0%, capture=VERIFIED checkpoint=VERIFIED
   ```
   Per window: `e1k` 128/128 (100.0%, peak 57.28 GB), `e4k` 128/128 (100.0%, peak 60.44 GB), `e16k` 128/128 (100.0%, peak 64.36 GB).
3. **`gate-control.log`** (`--negative-control`):
   ```
   CONTROL PASS: corrupted outputs convicted at 50.000% top-1 (ceiling 50.0%), faithful run at 100.000%
   ```

Default-off baseline latency is `8.755 ms` vs accepted tip anchor `8.754 ms` (`+0.01%`, inside the `0.14%` calibrated twin spread), and zero W8 buffers are allocated when `QWEN4_DENSE_QUANT=off`.

---

## 3. Condition (3): Inkling-2 quality standard on the OPT-IN arm (`QWEN4_DENSE_QUANT=w8`)

Run **before** the 5-block benchmark; saved in `runs/qwen4-native-dense-quant-optin/quality-layer-ab.json` and `runs/qwen4-native-dense-quant-optin/semantic-parity-dense-quant.json`.

### 3.1 Layer A — Real-prompt E2E complete side-by-side review (`off` vs `w8`, 384 tokens each)

Every complete `(off, w8)` pair was read in full (reviewer: worker agent, commit `842a0871`):

| Case | Prompt | Tokens (off / w8) | Loops (off / w8) | Semantic review verdict & notes |
|---|---:|---:|---|---|
| `commentary_e1k` (`inkling2-e2e-prompts.json` `e1k`) | 927 | 384 / 384 | False / False | **PASS.** Formal academic English close reading of Adam Smith's *Wealth of Nations*; W8 accurately identifies Book I, Chapter I (whereas `off` mislabeled it Chapter II/III), cites Watt (1769) and Arkwright (1771), and enumerates all three circumstances cleanly. |
| `commentary_e10k` (`inkling2-e2e-prompts.json` `e10k`) | 9,216 | 384 / 384 | False / False | **PASS.** Coherent academic commentary accurately spanning the end of Ch. I, Ch. II–III, and opening of Ch. IV, citing passage orthography ("daylabourer", "woollen", "sea-coast") and causal structure. Zero degeneration over 9.2k context. |
| `coding_lru_cache` (O(1) thread-safe LRU+TTL) | 66 | 384 / 384 | False / False | **PASS.** Both arms identify the O(1)+TTL lazy-expiration tradeoff and emit clean Python `Node`/`LRUCache` code with `__slots__`, type hints, and capacity/TTL validation. |
| `reasoning_math` (two-train meeting problem) | 93 | 384 / 384 | False / False | **PASS.** Both arms derive the exact multi-step solution: 1.5 h head start = 135 km, 315 km / 200 km/h = 1.575 h = 1 h 34 min 30 s, meeting at **11:04:30, 276.75 km from City A**, verified `173.25 + 276.75 = 450 km`. |
| `bilingual_zh_en` (prefill vs decode technical explanation) | 66 | 384 / 384 | False / False | **PASS.** Both arms produce fluent, technically accurate Chinese explanations of GEMM compute-bound prefill vs GEMV memory-bound decode and KV-cache bandwidth utilization, with matching structure and zero artifacts. |

Zero loops, zero refusals, zero factual regressions, zero degeneration across all 5 Layer-A cases.

### 3.2 Layer B — Long-context semantic needle retrieval (`SEMANTIC PASS`)

Reused the exact `enginetailor/models/inkling2/semantic.py` probes and `answered()` matcher (`e1k`, `e10k` at depths 0.1/0.5/0.9, `LOCAL_TOKENS=1024`) plus `native_bench`'s `e16k` `BLUE-FALCON-7391` needle (`LOCAL_TOKENS=2048`):

| Probe | Context (tok) | Needle in tail? | `off` faithful | `w8` faithful | `w8` no-needle | `w8` local-only | Verdict |
|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Inkling-2 `e1k` d=0.5 (Andrew Callender, `3,170` pins) | 957 | yes | PASS (`3,170 pins.`) | **PASS** (`3,170 pins.`) | PASS (0 leak) | expected hit (window < 1024) | **PASS** |
| Inkling-2 `e10k` d=0.1 (Margaret Lindsay, `417` hogsheads) | 9,242 | no (deep) | PASS (`417 hogsheads.`) | **PASS** (`417 hogsheads...`) | PASS (0 leak) | **PASS** (0 hit, 1088 tok) | **PASS** |
| Inkling-2 `e10k` d=0.5 (Dunbarney ploughman, `23` shillings) | 9,257 | no (deep) | PASS (`23 shillings.`) | **PASS** (`23 shillings.`) | PASS (0 leak) | **PASS** (0 hit, 1098 tok) | **PASS** |
| Inkling-2 `e10k` d=0.9 (Robert `Wishart`) | 9,243 | no (deep) | PASS (`Robert Wishart.`) | **PASS** (`Robert Wishart.`) | PASS (0 leak) | **PASS** (0 hit, 1090 tok) | **PASS** |
| Qwen4 `e16k` d=0.5 (`BLUE-FALCON-7391`) | 16,438 | no (deep) | PASS (`BLUE-FALCON-7391`) | **PASS** (`BLUE-FALCON-7391`) | PASS (0 leak) | **PASS** (0 hit, 2048 tok) | **PASS** |

- Summary (`quality-layer-ab.json`): **5/5 faithful answered on `w8`** (matching 5/5 on `off`), **0/5 no-needle leaks**, **0/4 local-only hits on deep probes** -> **SEMANTIC PASS**.
- Extended `native_bench --semantic-parity --arm-mode dense_quant` (`semantic-parity-dense-quant.json`): `needle_full_answered: [true, true]`, `needle_tail_answered: [false, false]`, `local_tail_is_needle_free: true`.

---

## 4. Condition (4): Transparent numerical quality report (`qwen4-capture.json` / BF16 reference)

Evaluated in FP32 logits across all **384 teacher-forced positions** (`e1k`, `e4k`, `e16k`, 128 steps each; saved in `runs/qwen4-native-dense-quant-optin/variant-tf-eval.json`):

| Variant | Bytes (GB) | Byte cut | `suite_tpot_ms` | TF Top-1 (384 pos) | `e1k` / `e4k` / `e16k` TF Top-1 | Mean KL (`off \|\| w8`) | `e1k` / `e4k` / `e16k` Mean KL | TF PPL (`off` -> `w8`) |
|---|---:|---:|---:|---:|---|---:|---|---:|
| `off` (BF16 default) | 2.593 | 0.00% | 8.755 ms | 384/384 (100.00%) | 100.0 / 100.0 / 100.0% | 0.00000 | 0 / 0 / 0 | 1.6299 |
| **`cat_g128` (KEPT default)** | **1.337** | **-48.44%** | **7.107 ms** | **363/384 (94.53%)** | **95.31 / 89.84 / 98.44%** | **0.02819** | **0.05533 / 0.02369 / 0.00554** | **1.6299 -> 1.6946 (+0.0647)** |
| `cat_g64` (KEPT alt) | 1.377 | -46.88% | 7.140 ms | 363/384 (94.53%) | 93.75 / 89.84 / 100.00% | 0.02967 | 0.06026 / 0.02630 / 0.00244 | 1.6299 -> 1.7115 (+0.0816) |
| `cat_g32` (KEPT alt) | 1.458 | -43.75% | 7.213 ms | 365/384 (95.05%) | 92.97 / 92.19 / 100.00% | 0.03378 | 0.07057 / 0.02667 / 0.00411 | 1.6299 -> 1.6979 (+0.0680) |
| `sep_g128` (KEPT ablation) | 1.337 | -48.44% | 7.115 ms | 363/384 (94.53%) | 95.31 / 89.84 / 98.44% | 0.02819 | 0.05533 / 0.02369 / 0.00554 | 1.6299 -> 1.6946 (+0.0647) |

Notes reported transparently:
- Per-window TF PPL (`cat_g128`): `e1k` `1.8077 -> 1.9849` (`+0.1772`), `e4k` `2.2981 -> 2.3336` (`+0.0355`), `e16k` `1.0422 -> 1.0506` (`+0.0084`).
- The single high-KL outlier on `e1k` (`pos=11`, `KL=3.8888`) occurs where the BF16 baseline itself echoes the user prompt instruction twice (`"Continue the following passage..."`), while W8 starts a ledger entry (`"2026-11-10 — ..."`). Every other position on `e1k` has `KL <= 0.49`, and `e16k` prose continuation reaches **98.44% TF top-1 / 0.00554 mean KL** on `cat_g128` (**100.00% / 0.00244** on `cat_g64`).
- Free-running positional token identity against the frozen BF16 capture (`paired-ab-5blocks.json`) is `e1k` 2.344%, `e4k` 3.906%, `e16k` 17.969% — expected under non-bit-exact W8 greedy decode once an early wording token diverges, which is why Layer-A/Layer-B semantic review and teacher-forced KL/PPL are the governing quality measures.
- `cat_g128` and `sep_g128` match to 6 decimal places on every teacher-forced metric (`363/384`, `KL 0.02819`, `PPL 1.6946`), confirming zero slicing/alignment bugs in the concatenated layout.

---

## 5. EVIDENCE — Byte accounting, realized GB/s, and microbenchmark ceiling

Scoped dense BF16 projections converted (30L GDN + 10L QSA only; HC, routers, 40L shared experts, `lm_head`, and MXFP8 routed experts kept untouched):
- **30L GDN** (`in_proj_qkv` 8192×2048, `in_proj_z` 4096×2048, `in_proj_b` 32×2048, `in_proj_a` 32×2048, `out_proj` 2048×4096): `2,021,130,240 B` (2.021 GB) BF16 -> `1,042,145,280 B` (1.042 GB) W8 g128 (`-48.44%`).
- **10L QSA** (`q_proj` 8192×2048, `k_proj` 512×2048, `v_proj` 512×2048, `indexer.index_qk_proj` 640×2048, `o_proj` 2048×4096): `571,473,920 B` (0.571 GB) BF16 -> `294,666,240 B` (0.295 GB) W8 g128 (`-48.44%`).
- **Total scoped**: **`2,592,604,160 B` (`2.593 GB`) -> `1,336,811,520 B` (`1.337 GB`)** — realized byte cut = **`1,255,792,640 B` (`1.256 GB/token`, `-48.44%`)**, `200 -> 80` M=1 GEMV launches/token.

Full-scale 2.593 GB M=1 streaming microbenchmark on Apple M5 Ultra (MLX 0.32.4, 9 interleaved rounds, warm GPU):

| Arm | Bytes (GB) | Median time (ms) | Delta vs stock | Achieved GB/s | Speedup | Byte-cut realization |
|---|---:|---:|---:|---:|---:|---:|
| `bf16_sep` (stock 200 launches) | 2.593 | 3.038 | +0.000 | 853.4 | 1.00x | 100.0% |
| `bf16_cat` (80 launches) | 2.593 | 2.535 | -0.503 | 1022.7 | 1.20x | 119.8% |
| `w8_aff_g64_sep` | 1.377 | 1.936 | -1.102 | 711.5 | 1.57x | 83.4% |
| `w8_aff_g128_sep` | 1.337 | 1.844 | -1.194 | 724.8 | 1.65x | 84.9% |
| `w8_aff_g32_cat` | 1.458 | 1.637 | -1.400 | 890.6 | 1.86x | 104.4% |
| `w8_aff_g64_cat` | 1.377 | 1.690 | -1.348 | 815.0 | 1.80x | 95.5% |
| **`w8_aff_g128_cat` (selected)** | **1.337** | **1.488** | **-1.550** | **898.6** | **2.04x** | **105.3% (88.0% vs `bf16_cat`)** |
| `w8_mxfp8_g32_cat` (rejected: 4x higher RMSE 0.0268 vs 0.0070) | 1.337 | 1.539 | -1.498 | 868.4 | 1.97x | 101.8% |

**Key answer to the TASK.md byte-floor caveat:** W8 affine `quantized_matmul` on M5 Ultra does **not** get eaten by dequantization overhead when sibling input projections are concatenated — it sustains **898.6 GB/s** (**82.5%** of the `1088.7 GB/s` warm streaming anchor, **88.0%** pure byte-cut realization vs `bf16_cat` at 1022.7 GB/s), converting `-1.550 ms` microbench headroom into **`-1.656 ms/token` (`-18.91%`) end-to-end**.

---

## 6. Candidate variants (all kept with `VERDICT` docstrings in `fast_decode.py`)

| Variant | Switch (`QWEN4_DENSE_QUANT_VARIANT`) | Bytes | Microbench | In-engine `suite_tpot_ms` | TF Top-1 / KL | Verdict |
|---|---|---:|---:|---:|---:|---|
| **`cat_g128`** | `cat_g128` (default when `w8`) | 1.337 GB | 1.488 ms (898.6 GB/s) | **7.107 ms** (5-block paired) | 363/384 (94.53%) / 0.02819 | **KEPT (default opt-in)** |
| `cat_g64` | `cat_g64` | 1.377 GB | 1.690 ms (815.0 GB/s) | 7.140 ms (screen) | 363/384 (94.53%, e16k 100%) / 0.02967 | KEPT non-default |
| `cat_g32` | `cat_g32` | 1.458 GB | 1.637 ms (890.6 GB/s) | 7.213 ms (screen) | 365/384 (95.05%, e16k 100%) / 0.03378 | KEPT non-default |
| `sep_g128` | `sep_g128` | 1.337 GB | 1.844 ms (724.8 GB/s) | 7.115 ms (screen) | 363/384 (94.53%) / 0.02819 | KEPT ablation |

---

## 7. Skills, recipes, and Metal KernelWiki pages consulted

- **Skills:** `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/enginetailor-acceptance/SKILL.md`.
- **Recipes:** `weight-only-w8-scoped-by-m-metal` (HELD), `tied-embedding-output-only-gptq-misses-input-consumer` (NOT_APPLICABLE), `semantic-review-catches-what-numeric-gate-passes` (HELD), `teacher-forced-tokens-do-not-freeze-stage-conditioning` (HELD), `measure-component-ceiling-before-optimizing` (HELD), `memory-only-bandwidth-anchor-reads-low-after-pstate-droop` (applied keep-warm in microbench).
- **Metal KernelWiki** (`/Users/infini-studio/src/metal-kernelwiki/mwiki query "quantized_matmul int8 w8 gemv decode bandwidth" --limit 5`, CPU-only): `msl-quantized-gemv` (affine packed group format, byte accounting, quantization vs accumulation error), `mlx-deployment` (separate prefill/decode/memory/quality evaluation), `msl-gemv`.

---

## 8. Environment notes & follow-on headroom

1. `python -m enginetailor.smoke` remains pre-existing RED at `[2/3]` (`ModuleNotFoundError: No module named 'torch'` in `enginetailor/harness.py`, as documented in `TASK.md` §9). Both lane authorities (`native_smoke` and `gate_native` faithful + negative-control) are GREEN.
2. Evidence tree size: `runs/qwen4-native-dense-quant-optin/` is ~58 KB total (compact JSON and gate logs only; no `xctrace` or `headroom capture`).
3. **Remaining opt-in dense-quant headroom** (explicitly excluded from this time-boxed task): `lm_head` (~1.017 GB BF16 -> ~0.525 GB W8, ~-0.45 ms) + 40L shared expert (~0.252 GB) + optional W4 on GDN/QSA could push opt-in decode into the ~5.5–6.5 ms range (>2.0x vs oMLX 13.543 ms) in a follow-on task under the same Inkling-2 quality standard.

TASK-DONE qwen4-native-dense-quant-optin

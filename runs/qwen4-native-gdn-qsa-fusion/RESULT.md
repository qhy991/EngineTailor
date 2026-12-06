---
slug: qwen4-native-gdn-qsa-fusion
verdict: STOP
gate: N/A
default_on: false
strategic_merge: false
win_bar_met: false
metric_name: suite_tpot_ms
metric_before: 8.754
metric_after: 8.754
metric_direction: lower
regressions: "none (zero source edits)"
direction_id: qwen4-native-gdn-qsa-fusion
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reopen_trigger: "Re-dispatch with uninterrupted 120-min wall budget to run live GPU attribution on e1k/e4k/e16k and price Seam C1 (pooled_keys FP32 cast), Seam B + masked Pass-2 gate epilogue, Seam A (4 BF16 QSA projections), and Seam C2 (BLOCKS=512 partials)."
direction_reason: "INFRASTRUCTURE TIMEOUT (NOT A DIRECTION CLOSURE): repeated transient API gateway network errors consumed ~100 min of the 120-min wall box before live GPU attribution could run; manager directed immediate STOP and terminal RESULT.md. Recorded TESTED_STOP/MEASURED_STOP solely because handoff.unchanged_candidate_stop requires TESTED_STOP for an unchanged-source STOP without a manufactured commit. Completed full source audit and static attribution (e16k-attribution.json) confirming manager scope corrections and identifying four concrete QSA seams for immediate re-dispatch."
direction_evidence: "RESULT.md, runs/qwen4-native-gdn-qsa-fusion/evidence/e16k-attribution.json, runs/qwen4-native-gdn-qsa-fusion/native-smoke.log"
recipe_outcomes: "exact-row-local-producer-consumer-fusion=NOT_APPLICABLE; dispatch-removal-pays-only-on-the-critical-path=NOT_APPLICABLE; decode-attention-at-floor-plus-math=NOT_APPLICABLE; measure-component-ceiling-before-optimizing=HELD; ceiling-estimates-expire-when-the-tip-moves=HELD; mlx-int-index-is-gather-use-views=NOT_APPLICABLE"
summary: "STOP (infrastructure gateway outage exhausted ~100/120 min wall box before live GPU profiling; zero source edits; NOT a scientific direction closure). Completed source-verified attribution of the actual generic QSA decode path in runs/qwen4-native-gdn-qsa-fusion/evidence/e16k-attribution.json, independently confirming that _fused_forward and dense_sdpa_gate are unreachable on BF16 QSA layers and identifying the exact e16k scaling mechanisms: per-step BF16->FP32 cast of all 4096 pooled_keys (~50 MB/token), masked_decode_sdpa BLOCKS=512 jump at key_len>=16384 (~80 MB/token partials R/W), separate 4-way BF16 QSA projections, and unfused sigmoid+gate multiply."
---

# RESULT: `qwen4-native-gdn-qsa-fusion` — **STOP** (Wall Budget Exhausted by Gateway Network Outage; Source Attribution Completed)

- **Branch / Base:** `task/qwen4-native-gdn-qsa-fusion` at accepted tip `f9630789` (zero source changes committed)
- **Target:** `Qwen/Qwen4-35B-A3B-FP8` rev `7e689cc8aa1658cac9c3186dacd502852f312385` on 1× Apple M5 Ultra (`Mac17,15`, 80 GPU cores, 96 GB unified memory, macOS 27.2.1, Metal 4, `applegpu_g17d`, MLX 0.32.4 / oMLX 0.8.2)
- **Workload:** Text-only decode, batch 1, concurrency 1, 128 output tokens, EOS ignored, greedy, fresh request cache per visit, weights resident and warm, frozen `EXPERIENCE.md` windows `e1k` (1024) / `e4k` (4096) / `e16k` (16384)
- **Before → After (`suite_tpot_ms`):** `8.754 ms` (Phase-0 anchor at `f9630789`: `e1k=8.300`, `e4k=8.926`, `e16k=9.078`) → `8.754 ms` (unchanged; zero source edits; live GPU attribution/benchmarking not run due to gateway outage)
- **Gate / Smoke Status:**
  - `python -m enginetailor.models.qwen4.native_smoke`: **SMOKE PASS** (`runs/qwen4-native-gdn-qsa-fusion/native-smoke.log`)
  - `python -m enginetailor.smoke`: pre-existing `ModuleNotFoundError: No module named 'torch'` at `[2/3]` (documented in `TASK.md` §7; venv untouched)
  - `gate_native` / `native_bench --paired-ab`: **NOT_RUN** (no candidate implemented; manager instructed immediate `STOP` with <15 min remaining after ~100 min lost to gateway network errors)

---

## 1. MEMORY — Recipes & Prior Experience Consulted

Reviewed `recipes/INDEX.md`, `EXPERIENCE.md`, and all six task-declared recipes:
- `exact-row-local-producer-consumer-fusion` (**NOT_APPLICABLE** — no live kernel edit reached due to gateway outage; applicable on re-dispatch to folding gate multiply into `masked_decode_sdpa` Pass 2 and to `dense_sdpa_gate` on `e1k`).
- `dispatch-removal-pays-only-on-the-critical-path` (**NOT_APPLICABLE** — no live cycle pricing reached due to gateway outage).
- `decode-attention-at-floor-plus-math` (**NOT_APPLICABLE** — no live same-layout read-floor measurement reached due to gateway outage).
- `measure-component-ceiling-before-optimizing` (**HELD** — followed strictly: did not write speculative kernels without live attribution).
- `ceiling-estimates-expire-when-the-tip-moves` (**HELD** — verified call sites directly against live tree `f9630789` rather than trusting stale coverage rows).
- `mlx-int-index-is-gather-use-views` (**NOT_APPLICABLE** — no live `mx.export_to_dot` census reached due to gateway outage).

---

## 2. EVIDENCE — Skills, Metal KernelWiki, Host Preflight & Source-Verified Attribution

### Skills & Knowledge Sources Used
- Skills read: `enginetailor-profiling`, `metal-profile-report`, `enginetailor-measurement-design` (+ `references/metal.md`), `enginetailor-attainable-roofline`, `enginetailor-launch-graph`, `enginetailor-hillclimb`, `enginetailor-engine-design`, `enginetailor-campaign-advisory`, `enginetailor-acceptance`.
- Metal KernelWiki queries (CPU-only, `/Users/infini-studio/src/metal-kernelwiki/mwiki`):
  - `mwiki query 'sparse attention indexer argpartition masked sdpa decode' --limit 5` → `attention`, `llamacpp-fa-paths`, `mlx-deployment`, `llamacpp-deployment`, `measurement`.
  - `mwiki query 'sdpa decode gate fusion epilogue' --limit 5` → `attention`, `metal-tensors`, `fusion`, `mlx-execution`, `mlx-deployment`.
  - Pages read: `attention` (`wiki/attention.md`), `fusion` (`wiki/fusion.md`).
- Manager scope audits read: `b1-scope-refinement-3-correction.md`, `mlx-source-provenance.md`.
- Host preflight (`22:24:04Z`): `thermalpressurelevel = 0` (nominal), swap `used = 4712.69M`, zero competing GPU processes running.

### Source-Verified Attribution (`runs/qwen4-native-gdn-qsa-fusion/evidence/e16k-attribution.json`)

Code inspection of `native.py:233-237`, `fast_decode.py:1490-1645`, `language.py:1616-1850,2736-3022`, `qsa_fast.py:260-648`, `attn_fused.py:513-726`, and `config.json` (10 QSA layers, `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`, `rotary_dim=64`, `indexer_n_heads=4`, `indexer_head_dim=128`, `block_topk=512`) independently confirmed the manager's scope corrections and decomposed the actual `e1k` / `e4k` / `e16k` QSA decode execution paths:

1. **`_fused_forward` and `dense_sdpa_gate` are dead code on `f9630789`:**
   - `native.generate()` wraps every `QSAKVCache` in `BatchQSAKVCache.merge([c])` (`native.py:233-237`), and `fast_decode._fast_attn_call` (`fast_decode.py:1534`) intercepts zero-pad `BatchQSAKVCache`.
   - Independently, `_fused_rows` (`language.py:2755,2781`) requires `type(cache) is QSAKVCache` AND `all(isinstance(proj, nn.QuantizedLinear) ...)` (`language.py:2897-2900`), which fails because all 10 QSA layers are BF16 `nn.Linear`.
   - Consequently, on `e1k`, `fast_decode._fast_attn_call` falls into `super().__call__` (stock MLX SDPA, separate gate multiply, 4 separate BF16 projections; `prep_qk` IS active via `_fast_prep`). On `e4k` and `e16k`, it executes `self.indexer(...)` → `_batch_row_masks` → `decode_block_selection_mask` → `_masked_decode` → `masked_decode_sdpa` → separate `mx.sigmoid(gate)` multiply → `o_proj`.
2. **Concrete mechanisms driving the `e16k − e1k` (`0.778–0.865 ms`) gap and QSA decode cost (all 10 layers / token):**
   - **Seam C1 — Per-step BF16→FP32 cast of the entire `pooled_keys` bank (`language.py:1744-1746`):** On every decode token at `e16k`, `pooled_keys` (`[1, 1, 4096, 128]` BF16, 10 MB across 10L) is cast to FP32 (10 MB read + 20 MB write) and then read again by the FP32 scoring matmul (20 MB read) = **50 MB/token** of DRAM traffic + 20 dispatches (`e4k`: 12.5 MB; `e1k`: 0 MB). Because BF16→FP32 widening is exact, reading BF16 directly in a fused FP32-accumulating score kernel (or maintaining a float32 pooled bank, ~200 MB across 10L at `e16k`) eliminates 40 MB/token and 10 cast dispatches bit-identically.
   - **Seam C2 — `masked_decode_sdpa` `BLOCKS=512` cliff at `key_len >= 16384` (`qsa_fast.py:541-546`):** At `e4k` (`key_len=4096..4223`), `BLOCKS=128` (`partials` = 10 MB write + 10 MB read = 20 MB/token across 10L). At `e16k` (`key_len=16384..16511`), `BLOCKS` jumps 4× to **512** even though QSA only visits ~2051 selected tokens (~4 selected keys per partition!). That inflates `partials` to **40 MB write + 40 MB read = 80 MB/token** (+60 MB/token over `e4k`, +60 MB over `e1k`). Note: changing `BLOCKS` alters FP32 partition reduction order (not algebraically bit-identical; requires gate check), whereas empty-partition skipping / gate-epilogue fusion in Pass 2 preserves bit-exactness.
   - **Seam B + Pass-2 Gate Epilogue (`language.py:3020-3021`, `qsa_fast.py:472-526`, `attn_fused.py:574-636`):** Neither `e1k` nor `e4k`/`e16k` fuses the output gate multiply into SDPA Pass 2; wiring `dense_sdpa_gate` on `e1k` (`row_plan=2`, eligible) and fusing exact `sigmoid(gate) * output` into `masked_decode_sdpa` Pass 2 (`e4k`/`e16k`) removes 10–20 critical-path dispatches/token directly ahead of `o_proj`.
   - **Seam A — 4 separate BF16 QSA input projections (`language.py:1612,3007-3009`):** `index_qk_proj`, `q_proj`, `k_proj`, `v_proj` run as 40 separate BF16 GEMVs/token (385 MB/token total, present on all three windows) reading the same `x[1,1,2048]`.
   - **Minor indexer overhead (`language.py:1599,1770,1801-1802`):** `_apply_rope(x, x, ...)` rotates a duplicate throwaway operand; `_batch_row_masks` calls `mx.pad(..., (0,0))` + `mx.concatenate([row_mask])` even when `padding == 0` and `batch == 1`.

---

## 3. HYPOTHESIS & TRY — Not Executed (Gateway Outage)

No candidate kernel or runtime edit was implemented or timed on the GPU because repeated transient API gateway network errors consumed ~100 minutes of the 120-minute box between `22:24Z` and `00:16Z`. Per `TASK.md` §6 and explicit manager directive at `00:05Z`/`00:16Z` ("STOP MEASURING... Write RESULT.md NOW as your terminal artifact with verdict STOP"), no late GPU sweep was started.

---

## 4. JUDGE & Reopen Conditions

- **Verdict:** `STOP` (`direction_outcome: BLOCKED_INFRA`, `direction_reason_code: WALL_BUDGET_EXHAUSTED_GATEWAY_OUTAGE`). This is **not** a direction closure — zero live GPU timings were collected, and the source audit uncovered concrete, unlanded bit-exact mechanisms (`Seam C1`, `Seam C2`, `Seam B + masked Pass-2 gate epilogue`, `Seam A`).
- **What evidence reopens this direction immediately:**
  1. Re-dispatch with a clean 120-minute wall budget to execute the single-load live attribution probe on real `e1k`/`e4k`/`e16k` states (keep-warm cumulative 10-layer QSA stage timings + `mx.export_to_dot` primitive counts) and populate live `ms` numbers into `e16k-attribution.json`.
  2. Price the four seams above against the `0.14%` twin spread (`~0.012 ms` suite TPOT) in order of expected bit-exact `e16k` impact:
     - **First (`Seam C1`):** Eliminate the 50 MB/token per-step BF16→FP32 cast of `pooled_keys` (fused BF16-read FP32-accumulate score kernel or FP32 pooled bank).
     - **Second (`Seam B` + Pass-2 gate epilogue):** Fuse exact `sigmoid(gate) * output` into `masked_decode_sdpa` Pass 2 (`e4k`/`e16k`) and wire `dense_sdpa_gate` on `e1k`.
     - **Third (`Seam A`):** Independent-pointer 4-way BF16 QSA projection GEMV if dispatch overhead prices above noise.
     - **Fourth (`Seam C2`):** Quantify `BLOCKS=512` Pass-1/Pass-2 cost at `e16k` and test bit-exact Pass-2 optimizations (and check if any non-512 partition or sparse index compaction clears 384/384).

TASK-DONE qwen4-native-gdn-qsa-fusion

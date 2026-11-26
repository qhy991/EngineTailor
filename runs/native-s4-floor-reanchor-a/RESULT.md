---
slug: native-s4-floor-reanchor-a
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 320.42
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-s4-floor-reanchor
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The corrected e1k verify-cycle byte floor is 7.652 ms at the in-capture read-only sum anchor (1094.1 GB/s) and 7.894 ms at the in-capture copy anchor (1060.6 GB/s), i.e. 48.5 % / 50.1 % of the 15.765 ms GPU busy (was 8.49 ms), and the kernel class with the largest measured − attainable gap is the NVFP4 w2 expert path (+0.553 ms/cycle, a per-pair fixed cost), with the whole expert path at +1.02 ms/cycle and the in-buffer non-kernel time (3.50 ms/cycle) the largest non-kernel bucket.
direction_evidence: RESULT.md,runs/native-s4-floor-reanchor-a/class-table.json
summary: Read-only Stage-4 re-anchor of seed 3b7c0bc2: judge trial 59 ADMITTED 320.42 s (A/A with trials 54/58 within 0.15 %); the corrected rule table lowers the e1k floor from 8.49 to 7.65 ms (draft −0.70 GB, dense −0.23 GB); class table, gap decomposition and priced levers written.
---

# native-s4-floor-reanchor-a — Stage 4, item 1: in-session floor re-anchor and per-class gap pricing

Read-only calibration (`change_class: measurement`, `archive_only`). No tracked file changed and nothing was
committed: HEAD = dispatch base `3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5`. Scripts and outputs are untracked under
`runs/native-s4-floor-reanchor-a/`. Times are UTC, 2026-11-26.

## Conclusions (numbers first)

1. **R0 / gate.** Judge trial **59** on `3b7c0bc2`, full tier: **ADMITTED, 320.42 s** (−54.47 % vs the oMLX MTP-off
   baseline of 703.78 s), semantic PASS, 0 garbled, max RSS 42.91 GB. `gate_native_judge` → **GATE PASS**. Trials 54,
   58 and 59 run the same runtime and give **320.57 / 320.91 / 320.42 s**: a three-sample A/A spread of **0.15 %**. No
   single cell spreads more than **0.32 %**.
2. **Corrected floor (R2).** Corrected bytes per e1k verify cycle: **8.372 GB (was 9.288 GB)**.
   - draft class: 1.317 → 0.615 GB;
   - dense class: 2.988 → 2.761 GB;
   - draft attention: +0.013 GB (it was missing).

   Priced at this capture's own anchors, the floor is **7.652 ms** (sum, read-only, 1094.1 GB/s) and **7.894 ms**
   (copy, read+write, 1060.6 GB/s). The unchanged table gives 8.489 ms at the same anchor; the old 8.558 ms came from
   the same 9.288 GB priced at 1085 GB/s.
3. **Waterfall.** Untraced cycle 16.710 ms = floor **7.652** (45.8 %) + GPU above floor **8.113** (48.6 %) + idle
   **0.945** (5.6 %).
   - Floor / GPU busy = **48.5 %** at the sum anchor and **50.1 %** at the copy anchor. This replaces the "55–65 %"
     range; it is lower because the floor fell, not because the GPU got slower.
   - The cycle moves **531 GB/s** averaged over GPU busy.
4. **The anchors are not the roof.** Three production kernels read above the 4 GiB `sum` anchor in this same capture:
   - verify lm_head `multirow_gemv` 3×2304×201024: **1148 GB/s**;
   - `q_proj` 6552: 1158 GB/s;
   - `in_proj` multirow: 1092 GB/s.

   R3's best dependent BF16 streaming fit is t0 = 3.71 µs + S / 1097 GB/s; dispatches ≤ 25 MB fit t0 = 6.31 µs +
   S / 1146 GB/s.

   The copy anchor is unstable across processes: 937 (manager capture), 950.6 (R3) and 1060.6 GB/s (this capture).
   The sum anchor holds within 1 %: 1092.8 / 1083.2 / 1094.1 GB/s.
5. **Largest measured − attainable gaps** (R4, dispatch-aware attainable from R3, ms per e1k cycle):

   | rank | class | gap (ms/cycle) | note |
   |---:|---|---:|---|
   | 1 | experts w2 NVFP4 | **+0.553** | 615 GB/s, 56 % of roof |
   | 2 | glue | +0.460 | |
   | 3 | experts w13 NVFP4 | +0.418 | 851 GB/s, 78 % |
   | 4 | attn_res | +0.412 | |
   | 5 | wide in_proj | +0.213 | 785 GB/s, while the 3-row multirow on the same weight reaches 1092 GB/s |
   | 6 | argmax | +0.129 | 3 × 43 µs for a [V] float32 argmax |

   Every other dense family, the verify lm_head and the q4 draft head sit at or above the in-session attainable.
6. **In-buffer non-kernel time (R5): 3.50 ms/cycle.** It splits into:
   - gaps between kernels inside a command buffer: 936 per cycle, median 1.54 µs, 2.91 ms;
   - lead 0.16 ms and trail 0.35 ms per command buffer.

   **0.96 ms/cycle of it sits right before the three in_proj gemv families**, with median gaps of 11–31 µs, not the
   ~1.5 µs dependent-dispatch barrier. The cause is not visible in the trace (an unknown; see R5). Pure dispatch
   barriers are the rest, and one removed dependent dispatch saves ~2.7 µs (≥ 1.5 µs bar).
7. **Priced levers (R6, upper bound at attainable / at 60 % of roof, suite seconds).** 1 ms/cycle ≈ 14.96 suite s.

   | lever | at attainable | at 60 % | today |
   |---|---|---|---|
   | (a) lm_head q4 screen | 0.539 ms (8.1 s) | 0.372 ms (5.6 s) | the MLX-composed screen is **slower** than BF16, falsifier listed |
   | (b) expert path | 1.021 ms (15.3 s) | 0 | already above 60 % of roof |
   | (c) dense / wide in_proj | 0.213 ms (3.2 s) | 0 | |
   | (d) glue | 0.27 ms (4.1 s) per 100 removed dependent dispatches | | |
   | pre-in_proj stall | 0.96 ms (14.4 s, 4.5 %) | | not a registered direction |
   | (e) e100k attention | 1.87 ms/cycle e100k (15.6 s) | 0 (4.5 s) | Stage-3 evidence |
   | (g) MTP depth 3 | ≈ null | | |

## R0 — reference trial and the three-trial A/A

Receipt `/tmp/enginetailor-inkling2-native-judge-501/receipts/native-s4-floor-reanchor-a-full-1.json` (copy:
`runs/native-s4-floor-reanchor-a/r0/receipt.json`, sha256 `1a736cd2…a037775`), trial 59, finished 01:38:30Z.
Evidence: `/Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-s4-floor-reanchor-a-full-1`. Submitted at
01:17:5xZ without the client's `--wait`. The request, id and candidate are exactly those in the contract; only the
client's blocking flag differed. The receipt was polled to `done`, as TASK §1 allows.

Cells (median of 3; the judge does not record tokens per cycle, `mtp: null`):

| cell | TTFT s | TPOT ms | request latency s | t54 latency | t58 latency | 3-trial spread |
|---|---:|---:|---:|---:|---:|---:|
| e1k/o1024 | 0.2521 | 9.292 | 9.744 | 9.743 | 9.749 | 0.06 % |
| e1k/o8192 | 0.2713 | 9.001 | 74.001 | 73.963 | 74.056 | 0.13 % |
| e10k/o1024 | 1.9627 | 9.605 | 11.792 | 11.781 | 11.796 | 0.13 % |
| e10k/o8192 | 1.9783 | 8.379 | 70.611 | 70.568 | 70.683 | 0.16 % |
| e100k/o1024 | 24.6670 | 12.214 | 37.142 | 37.135 | 37.124 | 0.05 % |
| e100k/o8192 | 24.6504 | 11.290 | 117.131 | 117.377 | 117.505 | 0.32 % |
| **suite** | | | **320.42** | 320.57 | 320.91 | **0.15 %** |

Tokens per cycle: e1k **1.832** comes from this task's capture driver (tip, accept histogram 59/42/36). e10k 1.731 and
e100k 2.000 come from `runs/native-s3-kernel-attribution-a` (seed `0d6d3c06`, older; used only for cycle counts in R6).

## R2 — corrected tip work model (code-audited at the base)

Unchanged copy: `r2/rules-unchanged.json`. Corrected copy: `r2/rules-corrected.json`, built by
`scripts/build_rules.py`, with every changed rule citing its code line in its note. Work models:
`r2/work-e1k-{unchanged,corrected}.json`; the corrected one is also `work-e1k-corrected.json`. Inventory: this
capture's `inventory.json` (sha256 `869b5847…`), byte-identical to the manager's `74875921` capture. That confirms the
same runtime.

| class | old GB | new GB | old floor ms @sum | new floor ms @sum | new floor ms @copy |
|---|---:|---:|---:|---:|---:|
| experts | 3.8516 | 3.8516 | 3.520 | 3.520 | 3.632 |
| dense | 2.9877 | 2.7608 | 2.731 | 2.523 | 2.603 |
| lm_head (verify) | 0.9263 | 0.9263 | 0.847 | 0.847 | 0.873 |
| attention | 0.2055 | 0.2055 | 0.188 | 0.188 | 0.194 |
| draft | 1.3166 | 0.6149 | 1.203 | 0.562 | 0.580 |
| draft_attention (new) | 0 | 0.0128 | 0 | 0.012 | 0.012 |
| **total** | **9.2878** | **8.3719** | **8.489** | **7.652** | **7.894** |

Anchors: sum 1094.1 GB/s and copy 1060.6 GB/s, both from this capture's driver `roofline`. The unchanged table
reproduces the README's 9.288 GB exactly. At this capture's anchor it gives 8.489 ms, and on the manager's capture
(1092.8 GB/s) 8.499 ms. The README's 8.558 ms is the same bytes at 1085 GB/s. The difference is the anchor, not the
model.

Changed rules, each with old bytes → new bytes and its justification:

- **Draft head:** `^lm_head\.` 926.3 MB → **260.5 MB**. The draft reads the q4 g64 draft-only copy
  (`mtp_draft.py:307-315 prepare_draft_head`, `:317-323 draft_logits`, `:352 RUNTIME_D_HEAD_BITS = 4`,
  `:353 _D_HEAD_GROUP = 64`) on the k = 2 used rows in one call (`propose :550-553`).
  - Size = V·H/2 codes + V·H/64·2·2 B of BF16 scales and biases.
  - The capture confirms one `affine_qmv_wide…b_4_nv_2` call per cycle at 240.8 µs, i.e. 1067 GB/s.
- **Markov fold:** `draft.markov_head.markov_w1` 102.9 MB → **1 KB** (2 rows × 256 × bf16). It is an `nn.Embedding`
  (`mtp_draft.py:181`) gathered one row per step (`:248`). Added in its place: the q4 g64 copy of `_fold_weight`
  [V, 256] read once per step (`fold_matvec :222-232`), 2 × 28.9 MB = **57.9 MB**.
  - `_fold_weight`, `_fold_q` and `_head_q` are underscore attributes, which MLX `Module.parameters()` skips. That is
    why the inventory never saw the q4 copies (TASK §0 item 1).
  - `hidden_out` (1.2 MB) is folded at bind (`fold :196-219`) and is no longer read per cycle: dropped.
- **Draft RNN projection:** `draft.markov_head.rnn_proj` 7.9 MB × 1 → × **2**. It is BF16, because the quantize
  predicate is `p.startswith("layers.")` (`:376`), and it runs once per Markov step on one row (`:254`, loop
  `:563-566`).
- **Draft biases (added):** per-step `_fold_bias` (bf16 [V]) and `_vocab_bias` (f32 [V]) reads, 2.4 MB (`:261`, `:266`).
- **Draft attention (added, missing before):** the draft SDPA reads its K/V ring: 1031 slots × 8 kv heads × 128 dim ×
  bf16 × (K + V), plus the 8 block rows, in each of 3 layers = **12.8 MB** (`:409-415`, `:518-535`).
  - This is a read-only lower bound.
  - The ring scatter on a `stop_gradient` copy (`:518-521`) and the `concatenate` (`:530-531`) may each rewrite the ring.
    That would add ≈ 4 × 4.2 MB per layer, an inference not included in the floor.
  - The capture shows `sdpa_vector_2pass` 6 calls/cycle at 0.096 ms (133 GB/s on the read-only bytes).
- **Dense (TASK §0 item 2): only the BF16 copies are counted now.** `loop_down` / `loop_gain_forget` drop from
  339.7 MB (FP32, 3 visits) → **113.2 MB**: fraction 0.5 (BF16 copies) × repeat 2.
  - The exact verify reads BF16 copies `_LM16` (`model_impl.py:1184-1199` `RUNTIME_V_MIX_BF16 = True`; `_lm_prepare`
    `:1617-1645`; `_lm16 :1647-1653`). All 96 tensors are BF16-exact per T2.
  - It reads them only on loop passes 1–2: `bank` is passed only when `loop_pass > 0` (`:2305-2306`), and
    `_mix_messages` runs only when messages is not None (`:1718-1726`, `:1795-1801`).
  - The inventory counted the FP32 originals (4.72 MB each per layer); the BF16 copies are not module parameters.
  - `loop_message.query` likewise drops from 3 visits to 2 (`:2218`).
  - The capture agrees: `loopmix_down` and `loopmix_gates` run 23.8 calls/cycle each (12 layers × 2 passes).
- **Unchanged and kept as is:**
  - The expert `fraction` 0.130875 (distinct-expert share **0.698**, measured at `e02a1307`; TASK §0 item 3). Neither
    the capture nor any in-process count exposes the distinct count at the tip, so it is kept.
  - The attention KV bytes at context 1152 (item 4). The capture saw context 1024 → 1280 (prompt 1024 + 256 tokens),
    whose midpoint is 1152, consistent with the rule.
  - The router stays FP32: the kernel template is `multirow_gemv__float_3_2304_128`.

Effect: the draft class falls from 1.317 GB to 0.615 GB, inside the manager's expected 0.5–0.6 GB plus the added
fold/RNN reads. The floor falls by 0.641 ms (draft) + 0.208 ms (dense) − 0.012 ms (draft attention added) = **0.837 ms**
at the sum anchor.

## R1 — capture, coverage and overhead

- **e1k capture (in-session):** `native-s4-floor-reanchor-a-e1k-1`, `capture_status: ok`, reserved 01:41:45Z, finished
  01:43:08Z.
  - Results: `/tmp/enginetailor-metal-capture-501/results/native-s4-floor-reanchor-a-e1k-1/`, `SHA256SUMS` with
    `metal-shader-profiler-intervals.xml` sha256 `4886a6c3…`, `metal-gpu-intervals.xml` `c4f737f4…` and `driver.json`
    `0aa596d0…`.
  - Small results are copied to `runs/native-s4-floor-reanchor-a/r1/`. The 98 MB shader XML and the `.trace` were not
    copied.
  - Memory: traced min free 26.97 GB, untraced 30.16 GB; swap growth 0.0 GB in both runs.
- **Rows and sampling:**
  - 204,319 shader rows in total, 171,935 of them inside the 136 correlated cycles (skip 1).
  - Coverage: 97.8 % of GPU-busy time lies in command buffers with ≥ 1 named row; by count, 93.1 % of command buffers
    are named.
  - Named rows fill 77.8 % of covered buffer time; the rest is in-buffer bubbles.
  - **Reconcile factor:** class ms = named exclusive ms × **1.0227**. That scales the named time up to GPU busy minus
    in-buffer bubbles.
  - The shader rows plus the in-buffer bubbles (3.504 ms) equal GPU busy (15.765 ms/cycle), so nothing is extrapolated
    beyond that factor.
- **Under-sampled rows:**
  - w2 NVFP4: 36.6 named calls/cycle against 44 visits in code (`model_impl.py:316-367`, every exact-verify visit runs
    both kernels). The class table therefore uses call-weighted median × 44 × reconcile for it, and for w2 MXFP8
    (3.4 vs 4).
  - The draft q8 layer rows: 7 named calls/cycle against 27 linears in code, an impossible 1939 GB/s. Their named time
    is not trustworthy; they are probably in the 6.9 % of unnamed buffers.
  - k/v_proj full: 6.3 named vs 16 in code (unknown).
- **Trace overhead:** median cycle untraced 16.702 ms vs traced 16.907 ms in the driver (+1.2 %). In the report, the
  untraced reference cycle is 16.710 ms vs 17.082 ms traced: overhead 0.373 ms (2.2 %), which is removed from host-late
  idle.
- **Correction to TASK §0:** the 8-row `gather_qmv_tile*` rows the TASK calls "draft-block experts" are not draft rows.
  - The template is `T, BITS, GS, IN, OUT, LR, TOPK, …` (`kernels.py:2156`, `:2272`).
  - `…_8_32_2304_2304_3_8_…` is BITS = 8, GS = 32, LR = 3 verify rows: the **target's MXFP8 layers 20–23**, 4 calls
    per cycle.
  - The draft has no MoE (`DraftMLP`, `mtp_draft.py:146-155`).
- **e100k capture (optional):** see R6 (e).

## R3 — in-session anchor suite (one process, under `/tmp/enginetailor-metal.lock`)

`scripts/r3_anchor_suite.py` via `scripts/run_r3.sh`, engine interpreter (oMLX CPython 3.11, MLX 0.32.4),
`MLX_MAX_OPS_PER_BUFFER=4096`, `MLX_MAX_MB_PER_BUFFER=1000000` so that a chain is one command buffer. It ran
01:38:51–01:39:00Z, 9 s of GPU, swap unchanged. Output `r3/r3.json` (sha256 `9abe308f…`), log `logs/r3.log`.

1. **Anchors** (`achievable_rates()` exactly):
   - sum (read-only) **1083.2 GB/s** (best 3.965 ms / median 4.067 ms);
   - copy_neg (read+write ×2) **950.6 GB/s**, so copy/sum = **0.878**;
   - row-sum 511 GB/s;
   - matmul 117.8 TFLOP/s.

   The capture's own driver in the same window measured sum 1094.1 and copy 1060.6 GB/s (copy/sum 0.969); the
   manager's capture had 1092.8 and 937.2. The class table uses the capture's anchors (same capture, as the owner
   asked), and R3's values are the second sample.
2. **Per-dispatch size ladder.** Square W, so the output feeds the next input with no copy. Distinct weights rotate
   from a ≥ 512 MB pool. Per-dispatch time = (T(48) − T(12)) / 36, best of 7.

   | S MB | BF16 dep µs (best/med) | BF16 indep µs | q4 dep µs (best/med) | q4 indep µs |
   |---:|---:|---:|---:|---:|
   | 1 | 7.10 / 6.25 | 3.09 | 9.47 / 10.21 | 3.87 |
   | 2.4 | 8.19 / 8.54 | 3.68 | 12.23 / 13.76 | 5.75 |
   | 5 | 10.75 / 12.61 | 6.61 | 15.04 / 15.81 | 8.08 |
   | 14 | 18.90 / 21.41 | 14.49 | 24.37 / 25.23 | 16.53 |
   | 25 | 27.65 / 31.32 | 25.49 | 34.72 / 34.19 | 26.52 |
   | 40 | 51.52 / 65.59 | 37.03 | 56.05 / 56.96 | 38.97 |
   | 50 | 42.24 / 149.38 | 139.86 | 72.21 / 72.35 | 50.05 |
   | 100 | 76.95 / 89.86 | 127.91 | 118.81 / 119.45 | 91.86 |
   | 925 | 848.3 / 852.7 | 984.6 | 996.2 / 999.8 | 941.9 |

   - BF16 is the production `kernels.multirow_gemv` at R = 3. Its dependent best fit is **t0 = 3.71 µs, BW_eff =
     1097 GB/s**; for S ≤ 25 MB it is t0 = 6.31 µs, 1146 GB/s.
   - q4 is MLX's affine qmv at R = 3, g64: t0 = 11.25 µs, 940 GB/s, so MLX's q4 qmv is a weaker streaming kernel than
     the production BF16 gemv or the custom expert kernels.
   - The 40–100 MB BF16 points are noisy: medians run far above bests, and at 50/100 MB the independent runs are slower
     than the dependent ones. The fit uses bests.
   - Independent dispatches overlap: their t0 is ≈ 0 for q4.
3. **Gathered read**, run on the production `kernels.gather_qmv_dedup` ('tile', the w13 body without the swiglu
   epilogue). Synthetic NVFP4 packs of the inventory sizes are used: w13 2.986 MB and w2 1.493 MB per expert. Each visit
   is 3 rows × top-8 from 8 rotating layer pools of 128 experts; w2 is timed by difference.

   | distinct d | w13 µs | w13 GB/s (distinct) | w2 µs |
   |---:|---:|---:|---:|
   | 8 | 41.55 | 575 | 37.44 |
   | 17 | 56.57 | 897 | 41.61 |
   | 24 | 71.61 | 1001 | 48.39 |

   - Linear in d: **w13 ≈ 26.1 µs + 1.87 µs per distinct expert** and **w2 ≈ 31.5 µs + 0.67 µs per distinct expert**.
     Most of each visit's time is a fixed per-dispatch, per-pair cost, not the bytes of distinct experts.
   - In-cycle medians (w13 57.4 µs, w2 39.9 µs) equal the isolated kernel at d = 17. The expert kernels lose nothing to
     their surroundings in the cycle.
4. **Minimum dispatch cost.** One-threadgroup kernels, (T(512) − T(128)) / 384:
   - dependent: **1.70 µs** (median-based) / 2.86 µs (best-based);
   - independent: **0.94 µs**.

   Stage 3 measured ≈ 2.5 µs host-bound and ≈ 1.05 µs GPU-bound. In the cycle, a glue kernel's own row is ~1.2 µs
   (median of the copy / l2_clip / rms rows) and the median gap between kernels is 1.54 µs. A removed dependent glue
   dispatch therefore saves ≈ 2.7 µs, above the owner's ≥ 1.5 µs bar; an independent one (0.94 µs) does not clear it.
5. **Which anchor for which class.**
   - All weight-streaming classes are read-only, writes are ≤ 0.1 % of the bytes, so they are priced at the read-only
     sum anchor (floor) and at R3's BF16 dependent streaming fit (attainable).
   - The copy anchor is reported but not used for pricing. It counts writes twice, and it is unstable (937–1061 GB/s
     across three processes).
   - The production lm_head gemv (1148 GB/s) beats both anchors. The attainable column is therefore the honest one; the
     floor column is a lower bound computed at the conventional anchor.
   - Activation-only classes (glue, attn_res, argmax) are priced at dispatches × the 1.2 µs empty-kernel row.

## R4 — the class table (e1k, per verify cycle, this capture)

`class-table.json` (sha256 `d821c03d…`), built by `scripts/r4_table.py`; markdown in `r4/class-table.md`. Report:
`e1k.html` / `e1k.json` (zh), from `python -m enginetailor headroom report --work-model work-e1k-corrected.json`; the
unchanged-rules report is `r4/e1k-unchanged.{html,json}`.

Column sources:
- **named ms:** shader exclusive ms inside cycles.
- **measured ms:** named × 1.0227 reconcile. For the two under-sampled expert rows it is the call-weighted median × the
  code count × reconcile.
- **bytes:** from the R2 corrected work model, split by shader family.
- **floor:** bytes / 1094.1 GB/s.
- **attainable:** Σ over dispatches of (t0 + bytes / BW_eff(size)), from R3.2 (BF16 dependent fits).
- **GB/s:** bytes / measured.
- **roof %:** at sum / copy.

| row | named ms | measured ms | disp named / code | bytes MB | floor ms | attainable ms | meas − att ms | GB/s | roof sum / copy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| experts w13 NVFP4 (L0-19) | 2.530 | 2.587 | 44.0 / 44 | 2200.9 | 2.012 | 2.169 | **+0.418** | 851 | 78% / 80% |
| experts w2 NVFP4 (L0-19) | 1.444 | 1.791 | 36.6 / 44 | 1100.5 | 1.006 | 1.238 | **+0.553** | 615 | 56% / 58% |
| experts w13 MXFP8 (L20-23) | 0.371 | 0.380 | 4.0 / 4 | 366.8 | 0.335 | 0.349 | +0.031 | 966 | 88% / 91% |
| experts w2 MXFP8 (L20-23) | 0.168 | 0.202 | 3.4 / 4 | 183.4 | 0.168 | 0.182 | +0.020 | 906 | 83% / 85% |
| wide in_proj 9×2304×8600 (core sliding, passes 1–2) | 0.987 | 1.009 | 20.0 / 20 | 792.6 | 0.724 | 0.797 | **+0.213** | 785 | 72% / 74% |
| dense in_proj 3×2304×8600 (multirow) | 0.709 | 0.726 | 20.0 / 20 | 792.6 | 0.724 | 0.797 | −0.071 | 1092 | 100% / 103% |
| dense q_proj full 3×2304×6552 | 0.204 | 0.209 | 8.0 / 8 | 241.5 | 0.221 | 0.250 | −0.041 | 1158 | 106% / 109% |
| dense k/v_proj full 3×2304×1056 | 0.093 | 0.095 | 6.3 / 16 | 77.9 | 0.071 | 0.169 | −0.073 | 816 | 75% / 77% |
| dense o_proj 3×3072×2304 | 0.747 | 0.764 | 48.0 / 48 | 679.5 | 0.621 | 0.896 | −0.132 | 890 | 81% / 84% |
| dense router FP32 3×2304×128 | 0.293 | 0.300 | 48.0 / 48 | 56.6 | 0.052 | 0.352 | −0.053 | 189 | 17% / 18% |
| loop-controller mix (BF16 copies) | 0.354 | 0.362 | 48.1 / 48 | 113.2 | 0.104 | 0.402 | −0.040 | 313 | 29% / 29% |
| verify lm_head 3×2304×201024 | 0.789 | 0.807 | 1.0 / 1 | 926.3 | 0.847 | 0.848 | −0.041 | 1148 | 105% / 108% |
| draft layers (q8 affine) ⚠ under-sampled | 0.140 | 0.144 | 7.0 / 27 | 278.3 | 0.254 | 0.280 | (n/a) | (1939) | — |
| draft q4 head (2 rows) | 0.239 | 0.244 | 1.0 / 1 | 260.5 | 0.238 | 0.241 | +0.003 | 1067 | 98% / 101% |
| draft q4 Markov fold (2 steps) | 0.073 | 0.074 | 2.0 / 2 | 57.9 | 0.053 | 0.060 | +0.014 | 780 | 71% / 74% |
| draft rnn_proj (2 steps) | 0.036 | 0.037 | 2.0 / 2 | 15.7 | 0.014 | 0.026 | +0.011 | 427 | 39% / 40% |
| draft attention (sdpa_vector) | 0.094 | 0.096 | 6.0 / 6 | 12.8 | 0.012 | 0.049 | +0.047 | 133 | 12% / 13% |
| target attention (xattn) | 0.703 | 0.719 | 96.0 / – | 205.5 | 0.188 | 0.799 | −0.080 | 286 | 26% / 27% |
| attn_res | 0.509 | 0.520 | 88.0 / – | act. | 0 | 0.108 | **+0.412** | – | – |
| argmax (verify + 2 Markov steps) | 0.129 | 0.132 | 3.0 / 3 | act. | 0 | 0.004 | +0.129 | – | – |
| glue (everything else) | 1.376 | 1.407 | 771.9 / – | act. | 0 | 0.947 | **+0.460** | – | – |
| **Σ kernel rows** | 12.0 | 12.605 | 1259 | 8371.9 (work model) | 7.652 | | | | |
| in-buffer non-kernel (R5) | – | 3.504 | 936 gaps + 110 CBs | – | 0 | – | see R5 | – | – |
| GPU idle (untraced) | – | 0.945 | 117 CB gaps | – | 0 | 0 | 0.945 | – | – |

- Σ measured kernel rows is 12.605 ms against 12.261 ms of shader estimate. The +0.344 ms is the code-count scaling of
  the two under-sampled w2 rows.
- Restated waterfall, one number per anchor:

  | anchor | floor | above floor | floor / busy | floor / cycle |
  |---|---:|---:|---:|---:|
  | sum 1094.1 GB/s | 7.652 ms | 8.113 ms | **48.5 %** | 45.8 % |
  | copy 1060.6 GB/s | 7.894 ms | 7.871 ms | **50.1 %** | 47.2 % |

  The idle is 0.945 ms untraced in both cases.
- Rows at roof today: the verify lm_head, `q_proj` full, in_proj multirow and the q4 draft head reach 98–108 % of the
  sum anchor.

## R5 — the in-buffer non-kernel time (3.50 ms per cycle)

`scripts/r5_gaps.py` and `scripts/r5_pred.py` read the capture's three tables. Output `r4/r5.json`, `r4/r5-pred.json`.
MLX uses **one encoder per command buffer** (16,079 of 16,079 buffers in cycles), so encoder boundaries coincide with
command-buffer boundaries.

| bucket (named CBs, 93.1 % of CBs) | count / cycle | median | ms / cycle |
|---|---:|---:|---:|
| between consecutive kernels inside a CB | 935.9 | 1.54 µs (p10 0.71, p90 4.63) | 2.913 |
| CB start → first kernel (lead) | 110.1 | 0.50 µs | 0.159 |
| last kernel → CB end (trail) | 110.1 | 3.21 µs | 0.353 |
| (GPU idle between CBs, for reference) | 117.1 | 0.79 µs | 0.425 traced |

Scaled to all buffers (÷ 0.931) the in-buffer total is ≈ 3.66 ms; the report's bubble estimate is 3.504 ms.

**The gaps are not uniform.** By the kernel that follows the gap:

| next kernel | count / cycle | median gap | ms / cycle |
|---|---:|---:|---:|
| wide_gemv 9×2304×8600 | 19.8 | 30.7 µs | 0.627 |
| convf_static_0 | 39.1 | 4.96 µs | 0.215 |
| multirow 3×2304×8600 | 18.8 | 10.9 µs | 0.186 |
| multirow 3×2304×6552 (q_proj) | 7.9 | 29.1 µs | 0.148 |

- **0.96 ms/cycle sits right before the three in_proj families.** Their predecessors:
  - for the wide_gemv, the ~30 µs gaps follow a 1.3 µs `gg1_copyfloat32float32` (2055 cases) or `attn_res_1_4`
    (1070 cases);
  - for `q_proj`, they follow `gg2_copyfloat32float32` (30.6 µs);
  - for the multirow in_proj, they follow `rms_fused` (11 µs).
- The `convf_static_0` gaps (~5 µs) follow the in_proj gemvs: a tail effect.
- All other kernels' gaps are 1.2–2.1 µs, the dependent-dispatch barrier that R3.4 prices.
- No such pre-gap appears before the expert, o_proj or lm_head kernels.

**Interpretation.**
- Measured fact: a ~30 µs window with no shader row, inside one encoder, before a 30–40 MB BF16 weight gemv.
- Inference (unverified): a stall on something the shader timeline does not show. Candidates are weight-page
  residency, since `RUNTIME_W_WIRED_LIMIT` is False in this runtime, or a profiler start-attribution artefact for these
  kernels.
- R3's ladder may show a hint of the same effect: dependent BF16 dispatches at 40–100 MB have noisy medians far above
  their bests. That is suggestive only.
- **Against a further dispatch-count unit:** the 936 barrier-sized gaps (median 1.54 µs) are ~1.4 ms of the 3.5 ms. A
  unit that removes N dependent dispatches saves ≈ 2.7 µs each (row 1.2 + gap 1.5), which clears the 1.5 µs bar, but
  only as a whole chain.
- **For a targeted unit:** the in_proj pre-gap is worth up to 0.96 ms/cycle (14.4 s suite, 4.5 %) if its cause is
  removable.

## R6 — lever pricing for the Stage-4 units

`scripts/r6_price.py` → `r6/price.json` (sha256 `09f9927b…`). Cycles per cell = (completion − 1) / tokens per cycle:

| cell | cycles | decode ms / cycle |
|---|---:|---:|
| e1k/o1024 | 558 | 17.0 |
| e1k/o8192 | 4471 | 16.5 |
| e10k/o1024 | 591 | 16.6 |
| e10k/o8192 | 4732 | 14.5 |
| e100k/o1024 | 512 | 24.4 |
| e100k/o8192 | 4096 | 22.6 |

That is 14,959 cycles, so **1 ms per e1k cycle ≈ 14.96 suite s (4.67 %)**. Upper bound: the e1k per-cycle lever is
assumed for e10k/e100k (weights are context-independent).

"60 %" means each dispatch at t0 + bytes / (0.6 · BW_eff).

- **(a) Verify lm_head certified screen** (`native-verify-lmhead-screen`). Today the BF16 multirow costs 0.807 ms/cycle
  (1148 GB/s, at roof). The ideal screen reads 275.9 MB: q4 head 260.5 MB + error matrix [V, 36] bf16 14.5 MB + a
  3 × 64-row recheck.
  - Price: **0.539 ms/cycle (8.1 s, 2.5 %) at attainable; 0.372 ms (5.6 s) at 60 %**.
  - Measured today with MLX primitives on the real `lm_head.weight`, after removing the 154.6 µs host round trip:

    | piece | µs |
    |---|---:|
    | BF16 3-row gemv | 868 |
    | q4 3-row `quantized_matmul` | 465 |
    | bound gemv over [V, 36] | 51 |
    | `argpartition` top-K | 383 |
    | whole screen, K = 16 / 64 / 256 | 1087 / 1090 / 1184 |

  - So the composed screen is **slower than BF16**.
  - **Falsifiers, in order.**
    1. Certification on **real** verify hidden states. With random unit-norm rows the per-row bound has median width
       0.139 logits (max 0.187) and leaves **all 201,024** tokens as candidates. The unit must first show ≥ 95 % of real
       rows certified with ≤ K candidates.
    2. A single-pass 3-row q4 kernel ≤ 0.30 ms. MLX's 3-row qmm (465 µs) costs ~2× the in-cycle 2-row call (241 µs).
    3. A threshold select instead of `argpartition`.
- **(b) Expert path** (`native-verify-expert-bandwidth`). measured − attainable:

  | row | ms/cycle |
  |---|---:|
  | w13 NVFP4 | +0.418 |
  | w2 NVFP4 | +0.553 |
  | MXFP8 w13 | +0.031 |
  | MXFP8 w2 | +0.020 |
  | **total** | **1.021 (15.3 s, 4.8 %)** |

  - At 60 %: **0**. w13 is at 78 % and w2 at 56 % of the sum anchor, and both lie above the dispatch-aware 60 % target.
  - R3.3 puts the w2 cost in a ~31.5 µs fixed part, not in bytes.
  - An exact merge of w13 + w2 into one dispatch per visit saves at most one t0 (3.7–6.3 µs) × 44 = 0.16–0.28 ms/cycle.
    It also needs a grid-wide dependency, because w2 reads every pair's activation.
  - **Falsifier:** a bit-exact w2 variant whose isolated d = 17 time falls from 41.6 µs toward its 23.2 µs byte floor.
    The rejected "owner" dedup variant (VERDICT REJECTED, `kernels.py` docstring) shows that fewer, longer threadgroups
    lose.
- **(c) Dense multirow and wide in_proj.**
  - The only positive kernel gap is the wide_gemv: **+0.213 ms (3.2 s)** at attainable, 0 at 60 %. It runs at
    785 GB/s, while the 3-row multirow on the same 39.6 MB weight reaches 1092 GB/s.
  - The 0.627 ms pre-gap before it belongs to R5, not to this row.
  - Every other family is at or above attainable: o_proj −0.13, router −0.05 (dispatch-bound at 6.3 µs t0),
    q_proj −0.04, in_proj multirow −0.07.
  - **Falsifier:** a 9-vector gemv that reads the weight once at ≥ 1050 GB/s.
- **(d) Residual dispatch / glue.** Each removed dependent dispatch ≈ 2.74 µs, so **0.274 ms (4.1 s) per 100 removed
  per cycle**, or 0.10 ms at 60 %. It clears the owner's 1.5 µs bar; R3.4's dependent chain gives 1.70–2.86 µs.
  - Activation-only rows above their empty-kernel cost: glue 0.460, attn_res 0.412 (88 calls, 8.8 µs median for
    `attn_res_1_4`) and **argmax 0.129 ms** (3 × 43 µs for a [V] float32 argmax).
  - The argmax is the cheapest exact item: a two-pass parallel argmax with a first-index tie rule saves ≈ 0.12 ms ≈ 1.8 s.
  - **Falsifier:** count, in the trace, the dependent dispatches the unit removes; each must save ≥ 1.5 µs.
  - Separate from these: the **in_proj pre-gap (R5) 0.96 ms (14.4 s, 4.5 %)**. Its falsifier: a model-free chain
    `gg1_copy f32 → wide_gemv` under the lock, with and without wired residency, either reproduces a ~30 µs gap or does
    not. Then, in-model, a capture with the in_proj weights wired (or their input made contiguous upstream) must remove
    it.
- **(e) e100k verify attention** (`native-verify-attention-e100k`). This tip's e100k capture had not returned when this
  section was written; see the addendum. The price below is restated from `runs/native-s3-kernel-attribution-a`
  (seed `0d6d3c06`, older):
  - the full-attention `xattn_pass1_rows…_0` reads 419.7 MB at 547 µs × 8.2 calls/cycle (767 GB/s, 72 % of roof);
  - in-chain attention is 5.20 ms/cycle;
  - lever **1.87 ms/cycle at 100 %, 0 at 60 %**, i.e. suite **15.6 s / 4.5 s**.
- **(f) Prefill** (`native-prefill-sliding-attention-nax`, `native-prefill-glue-r2`). No new capture; restated from
  `planning-drafts/prefill-price-e100k-from-T1.txt` against R0's TTFT.
  - Total TTFT in the suite is 53.78 s (16.8 %), of which the two e100k cells are 49.32 s (15.4 %).
  - T1's e100k prefill window (25.55 s, named 21.06 s) splits into experts 7.05 s (33.5 %), attention 6.53 s (31.0 %:
    `full_nax` 3.97 + `flash_banded` sliding 2.54), dense GEMM 4.22 s (20.0 %) and glue 3.27 s (15.5 %).
  - Scaled to R0's 24.66 s e100k TTFT:

    | piece | per e100k prefill | suite, removed entirely | suite, halved |
    |---|---:|---:|---:|
    | sliding attention | 2.45 s | 4.9 s | 2.5 s (0.8 %) |
    | glue | 3.16 s | 6.3 s | 3.2 s (1.0 %) |

  - e1k/e10k prefill is not priced (no named prefill capture).
- **(g) MTP depth** (`native-mtp-depth-resweep`). The Stage-3 forecast for depth 3 is −1.1 s suite (≈ null): tokens per
  cycle 1.846 → 1.993 at e1k, Δcycle +1.93 ms. R4/R3 change the per-row costs as follows:
  - experts at 4 rows: +4.3 distinct experts × (1.87 + 0.67) µs × 44 ≈ +0.48 ms;
  - one more Markov step: fold 37 + rnn 18 + argmax 43 µs ≈ +0.10 ms;
  - the q4 draft head at 3 rows, where MLX's 3-row qmm costs ~2× the 2-row call: ≈ +0.22 ms.

  So depth 3 adds ≳ 0.8 ms plus attention/glue against a break-even of ≈ 1.47 ms (16.71 ms × 8.8 %). The forecast stays
  null; no unit.

## Measured facts vs inference vs unknowns

**Measured.**
- R0 cells and the three-trial A/A.
- This capture's anchors, rows, coverage and overhead.
- R3 anchors, ladder, gathered read, tiny chain and the lm_head screen pieces.
- The R5 gap decomposition and its predecessors.
- The code-audited byte counts. They are arithmetic from the inventory and code; no in-process byte counter was used.

**Inferred.**
- That the pre-in_proj gaps are a residency or start-attribution effect.
- That the under-sampled draft q8 rows sit in unnamed buffers.
- That e10k/e100k take the e1k per-cycle levers.
- The prefill numbers, transferred from T1's shares.
- The depth-3 forecast.

**Unknown.**
- The distinct-expert share at the tip (kept at 0.698).
- Why k/v_proj show 6.3 named calls against 16 in code.
- Whether the draft ring scatter/concat really rewrites the ring.
- How many real verify rows the lm_head bound would certify.

## Skills, wiki, recipes

- **Skills read:** `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` (one owner and locks,
  one-eval timed units, warm-up, weight-streaming attribution); `skills/metal-profile-report/SKILL.md` +
  `references/headroom-report.md` (class times, reconcile, waterfall, work-model rules); `skills/enginetailor-profiling/SKILL.md`.
  - The skill-summary subagent failed with an API authentication error, so I read the skills myself.
- **Metal KernelWiki (CPU-only queries):** `fusion` (small kernels and command-buffer overhead), `msl-gemv`,
  `msl-quantized-gemv`, `metal-memory-threadgroups`, `runtime-measurement`, `metal-profiling`. None carries a speed number
  for this host, so they shaped the method only.
- **Recipe ids in the TASK:** none (`recipe_outcomes: none`). Transferable notes are in
  `runs/native-s4-floor-reanchor-a/recipes/`.

## Environment, smoke, boundary

- **Smoke:** `python -m enginetailor.smoke` fails on its import step with `No module named 'torch'`. That is the shared
  venv, the same as every earlier unit; nothing was installed (`logs/smoke.log`). The lane smoke
  `python -m enginetailor.models.inkling2.smoke` → **SMOKE PASS** (`logs/smoke-lane.log`).
- **No model process of my own.** Every full-model load went through the judge or the capture service. No `xctrace`
  was run by me. Every micro-benchmark held `/tmp/enginetailor-metal.lock`; the judge and capture requests were not
  wrapped.
- **Tree:** `git status --porcelain --untracked-files=no` is empty and HEAD = `3b7c0bc2`. No `.trace` and no file
  > 50 MiB is under `runs/native-s4-floor-reanchor-a/`.

## Variants

All scripts carry a `VERDICT measurement-only` docstring. Nothing is a runtime variant: `build_rules.py`,
`r3_anchor_suite.py`, `run_r3.sh`, `r4_table.py`, `r5_gaps.py`, `r5_pred.py`, `r6_price.py`.

## What would reopen this direction

This calibration is done for seed `3b7c0bc2`. Any of the following would justify a re-anchor:
- a runtime change that moves more than ~0.3 ms/cycle of bytes, for example an lm_head screen, a change to the expert
  packing or a wired-memory change;
- a new OS/MLX version;
- a measured distinct-expert share at the tip that differs from 0.698 by > 0.02.

TASK-DONE native-s4-floor-reanchor-a

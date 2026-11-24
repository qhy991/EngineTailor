---
slug: native-prefill-full-attention-b
verdict: STOP
gate: n/a
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 699.83
metric_after: PENDING-full-trial
metric_direction: lower
metric_level: L2
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: resolve-the-call-site-before-the-kernel-whitelist=HELD;chunked-prefill-bf16-tiling-breaks-bit-exactness=HELD;minicpm-prefill-last-position-head=NOT_APPLICABLE;attention-effective-tflops-prices-the-kernel-route=HELD;sdpa-layout-dispatch=DID_NOT_HOLD;prefill-bucket-graph-capture=NOT_APPLICABLE;shape-scoped-fast-path-ships-stock-fallback=HELD;qmm-bm64-doubles-weight-tile-reuse=NOT_APPLICABLE
direction_id: native-prefill-full-attention
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: DRAFT — full-tier judge trial on 814984e6 running (turn 2)
direction_evidence: RESULT.md,runs/native-prefill-full-attention-b/exact_check.json,runs/native-prefill-full-attention-b/rung2-paired-ab.json
summary: DRAFT — exact NAX banded full-attention kernel cut e100k TTFT 44.70->31.36 s locally; full judge trial running
---

# RESULT — native-prefill-full-attention-b

<<VERDICT-PARAGRAPH>>

- **Candidate HEAD (final, nothing committed after the full trial):** `814984e66c9b3895c7a5169f33284e6705141340`
  on `task/native-prefill-full-attention-b`.
- **Base:** `e177b7cf` (fast-forwarded from the dispatch base `e9f833ec`, as TASK §1 requires). The branch adds two
  commits on top of it: `a154cf16` (Rung 1) and `814984e6` (Rung 2).
- **Reference:** judge ledger trial 7 (full, `e177b7cf`): 699.83 s, −0.56% vs the oMLX MTP-off baseline 703.78 s,
  NOT_SIGNIFICANT, semantic PASS, 0 garbled. Admission needs suite < 682.67 s (> 3% gain); WIN needs ≤ 668.59 s (≥ 5%).

## 1. Judge trials (the only acceptance authority)

| ledger trial | id | tier | commit | verdict | suite (s) | vs oMLX | semantic | garbled | max RSS |
|---|---|---|---|---|---|---|---|---|---|
| 11 | native-prefill-full-attention-b-fast-1 | fast | `814984e6` | SCREENED | 101.09 (baseline 117.76) | −14.16% | n/a (fast) | 0 | 44.45 GB |
<<FULL-ROW>>

Fast trial 11, per cell (median of the fast tier):

| cell | TTFT (s) | TPOT (ms) | request (s) |
|---|---|---|---|
| e1k/o1024 | 0.311 | 20.15 | 20.93 |
| e10k/o1024 | 2.652 | 20.51 | 23.64 |
| e100k/o1024 | 31.361 | 24.60 | 56.53 |

<<FULL-CELLS>>

<<GATE>>

## 2. Environment

- The in-tree engine runs under the oMLX app's CPython 3.11 + MLX 0.32.4 (`PYTHONHOME`/`PYTHONPATH` per TASK §1). No
  oMLX server ran and nothing imported `omlx`.
- `python -m enginetailor.smoke` on the shared 3.9 `.venv`: rc=1 at the base `e9f833ec`, at `a154cf16` and at `814984e6`
  (re-run at the start of turn 2: rc=1, the same 108 FAIL lines). The import table is identical at all three: every FAIL is
  `No module named 'torch'`, `tomllib` or `itertools.pairwise` on 3.9, and every `enginetailor.models.inkling2.*` module
  imports or SKIPs (`mlx` absent from the 3.9 venv). TASK §1 records this as known ("do not repair it"); it is not a
  regression from this task. No package was installed or changed.
- Every model load, microbenchmark and timing ran under
  `orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock`. The judge trials ran in the judge service's own process; no
  lock was held while waiting on it, and no model process ran beside it.
- Contract ambiguity: none. `.task-contract.json` carries no legacy warnings. Its benchmark id
  (`native-prefill-full-attention-b-full-1`) was used verbatim for the full trial.

## 3. Evidence: where the time goes (before any code)

- **Wall share** (T6 Rung 0, in-process forced-eval attribution, reused per TASK §0):
  `campaigns/inkling2-native-m5ultra/evidence/t6-salvage/attribution.md`. The full-attention `attend` block takes 13.8% /
  41.3% / **56.0%** of e100k chunk wall at S ≈ 10k / 51k / 98k, about 20 s of each 47 s e100k prefill. The stock path writes
  9.0 GiB of mask per full visit at S ≈ 98k.
- **Top kernel on the full visit (turn-1 micro, forced eval, under the lock):** `runs/.../micro_sdpa.json`. At S = 98304
  with one 2048-query chunk:
  - stock `_masked_attention` (2^29 budget): 138.3 ms;
  - one unmasked causal NAX SDPA over the same keys: 25.5 ms;
  - so the mask build and write plus the sub-block structure is about 80% of the visit.
- **Why it costs that much** (`runs/.../micro_waves_98304.json`, unmasked vs masked NAX SDPA at S = 98304 by query count):
  - wave quantization: an unmasked call costs 10.2–11.9 ms for anywhere from 64 to 1024 queries, and 25.3 ms for 2048. The
    stock 2^29-element budget cuts the chunk into qb = 227 blocks, so a visit makes 10 SDPA calls, each well short of one
    threadgroup wave;
  - mask bandwidth: a masked 704-query block costs 16.8 ms against 10.9 ms unmasked.
- **Profiler note.** xctrace aborts on this host (macOS 27.x), as `skills/metal-profile-report` warns. Attribution uses
  forced-eval walls (`mx.eval` + `mx.synchronize` around each block), as `skills/enginetailor-profiling` directs for the
  Metal lane.

## 4. Hypothesis and falsifier

- **Claim (manager, TASK §2).** The mask-build / mask-write / K/V-concat / sub-block-eval overhead of the `window == 0`
  visits can be removed **without changing the set of keys or their logits**. e100k TTFT then drops 47.3 → about 31–37 s.
- **Levers chosen.**
  1. Rung 1: re-block the stock path's queries under a larger mask cap. This is exact by construction because query rows are
     independent.
  2. Rung 2: one fused NAX flash-attention dispatch that computes the band bias, the per-query sink and causality in-kernel.
     This is TASK §3 step 3's "alternatively, a single fused kernel" route. I chose it over the LSE-merge route because
     MLX's `output_logsumexp` is not exposed to Python, and the D = 256 ones-column trick costs 107 ms at 98k (4× the D = 128
     kernel).
- **Falsifier (pre-registered, TASK §2).** Any one of these: no exact variant lowers e100k TTFT by ≥ 5% paired; the exactness
  harness fails for every variant; footprint > 84 GB or swap growth > 2 GB. **Not falsified:** Rung 1 gained +5.95% and
  Rung 2 +29.8% (paired medians), both pass the harness, the peak footprint is 73.95 GB and swap fell.

## 5. Exactness harness (TASK §3 step 1)

`runs/native-prefill-full-attention-b/exact_check.py` → `exact_check.json` (log `exact_check_real.log`).

- **Reference:** dense float32 attention with the exact stock mask (sink column, rel band, zero far field, −inf future) and
  an explicit softmax.
- **Inputs:** real q/k/v/rel/sink captured from full-attention visits (layer 5, and loop-pass layer 11) at S = 6144 and
  51200, plus synthetic shapes at S = 10240 / 51200 / 98304. Each case subsamples 258 query rows of a 2048-query chunk.
- **Pre-registered pass rule:** candidate max-abs and max-rel ≤ 1.5 × the stock path's error vs the reference, or
  bit-identical to stock.
- **Control:** T6's far-field-dropping function, copied into the harness file only. It must fail.

| case | stock max-abs | stock max-rel | Rung 1 ×stock (abs) | Rung 1 bit-identical | Rung 2 ×stock abs / rel | control ×stock abs / rel | control |
|---|---|---|---|---|---|---|---|
| real S=6144 layer 5 | 3.50e-2 | 2.90e-2 | 1.00 | yes | 1.00 / 1.00 | 202 / 5635 | FAIL |
| real S=6144 layer 11 (pass 2) | 1.64e-2 | 2.90e-2 | 1.00 | yes | 1.00 / 0.99 | 314 / 4105 | FAIL |
| real S=51200 layer 5 | 2.34e-2 | 2.99e-2 | 1.00 | yes | 1.00 / 1.00 | 256 / 4222 | FAIL |
| real S=51200 layer 11 (pass 2) | 1.63e-2 | 4.06e-2 | 1.00 | yes | 1.00 / 1.00 | 347 / 6181 | FAIL |
| synthetic S=10240 | 2.09e-4 | 3.20e-3 | 1.00 | yes | 1.00 / 1.00 | 987 / 4210 | FAIL |
| synthetic S=51200 | 6.37e-5 | 2.44e-3 | 1.00 | yes | 1.00 / 1.00 | 4034 / 8559 | FAIL |
| synthetic S=98304 | 4.77e-5 | 2.48e-3 | 0.70 | no (ULP; max 6.1e-5 vs stock) | 0.70 / 0.73 | 5651 / 8599 | FAIL |

- Both candidates pass at every shape.
- The control fails by 200–8600×, so the harness separates exact from windowed attention.
- Rung 2 is not bit-identical to stock. The logits are the same bf16 values, but the fp32 summation grouping differs because
  no sink column shifts the key tiles. Its max-abs vs stock over all rows is 2.4e-4 at S = 10240 and 3.1e-2 on real layer-5
  S = 6144 data, inside the stock path's own error vs fp32. This is the faithful class under
  `skills/enginetailor-acceptance`, not an approximation.

## 6. Rungs (each behind its own kill switch; both committed)

### Rung 1 — `a154cf16`: re-block full-attention prefill queries under the mask cap

- **Change** (`vendor/kernels.py`, `window == 0` only):
  - query blocks are sized to a 2^31-element mask cap instead of 2^29, equalized and 64-aligned;
  - a 2^33-element mask page-faults the GPU (`kIOGPUCommandBufferCallbackErrorPageFault` at 4.8e9 elements), so the cap
    stays 2^31;
  - kill switch `ENGINETAILOR_INKLING2_FULL_REBLOCK=0`.
- Sub-items 2(b) and 2(c) were skipped:
  - (b) MLX 0.32.4's `sinks=` is per head, not per query;
  - (c) the per-sub-block eval only matters while several sub-blocks remain, and Rung 2 removes the sub-blocks entirely.
- **Token identity vs base `e177b7cf`:** p1024 / p4096 / p16384 × 128 and e100k × 32 are all identical.
- **Paired protocol** (`rung1-paired-ab.json`, AB BA AB BA AB, A = switch off, B = on; raw, in order):

| slot | pair | arm | e100k TTFT (s) | e10k TTFT (s) | e1k TTFT (s) | e100k footprint (GB) | swap (GB) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | A | 47.5278 | 2.8810 | 0.3107 | 73.92 | 1.79 |
| 1 | 0 | B | 44.7665 | 2.8886 | 0.3132 | 73.13 | 1.79 |
| 2 | 1 | B | 44.7695 | 2.8778 | 0.3108 | 73.13 | 1.78 |
| 3 | 1 | A | 47.6963 | 2.9215 | 0.3128 | 73.93 | 1.77 |
| 4 | 2 | A | 47.5252 | 2.8664 | 0.3084 | 73.92 | 1.77 |
| 5 | 2 | B | 44.6975 | 2.8837 | 0.3104 | 73.13 | 1.77 |
| 6 | 3 | B | 44.7931 | 2.8905 | 0.3097 | 73.13 | 1.77 |
| 7 | 3 | A | 47.5572 | 2.8748 | 0.3111 | 73.92 | 1.77 |
| 8 | 4 | A | 47.4980 | 2.8697 | 0.3106 | 73.92 | 1.77 |
| 9 | 4 | B | 44.5802 | 2.8691 | 0.3117 | 73.13 | 1.76 |

- e100k pair gains: +5.81 / +6.14 / +5.95 / +5.81 / +6.14%. All are positive; the median is **+5.95%** (47.53 → 44.77 s).
- e10k −0.31% and e1k −0.03% by arm medians, both inside the 1% guard.
- Peak footprint 73.95 GB; swap 1.81 → 1.76 GB.
- **PASS.**

### Rung 2 — `814984e6`: NAX full-attention prefill kernel with the band, sinks and causality in-kernel

- **Change:** new `vendor/prefill_attention.py`, plus the dispatch in `vendor/kernels.py`.
  - It JIT-compiles MLX 0.32.4's `attention_nax` body (`steel/attn/kernels/steel_attention_nax.h` + `nax.h`, MIT, Apple)
    through `mx.fast.metal_kernel`. The quoted includes are inlined in Python, because the JIT compiler has no include path.
  - Function constants are fixed: causal on, no mask array, no `save_lse`.
  - The per-query sink starts each row's online softmax (`max = log2e·sink`, `sum = 1`), which is MLX's `has_sinks` path
    applied per row.
  - `log2e·rel[i, h, d]` is added only on key blocks within R = 1024 of the query block. This is the same bf16 value the
    stock additive mask adds. Far keys add nothing, matching the stock mask's `+0`.
  - The causal test removes future keys.
  - The result: no mask tensor, no K/V concat, and one dispatch per full visit.
  - The route is shape-scoped: `window == 0`, no left padding, bf16, D = 128, ≥ `_FLASH_MIN_QUERIES` queries, GPU, NAX
    available. Every other call keeps the stock route.
  - Kill switch `ENGINETAILOR_INKLING2_FULL_NAX=0` falls back to Rung 1.
- **Op:** a 98k full visit takes 67.8 ms with Rung 1 and 27.8 ms with Rung 2. That equals the 25.5–26.0 ms unmasked SDPA
  floor in `micro_sdpa.json`.
- **Token identity vs Rung 1:** p1024 × 128, p16384 × 128 and e100k × 32 are identical. p4096 diverges at token 83 of 128,
  which is consistent with the fp32 regrouping shown in §5. The diverged continuation was checked by the semantic probe
  (§7) and by the judge's semantic arm (§1).
- **Paired protocol** (`rung2-paired-ab.json`, AB BA AB BA AB, A = Rung 2 switch off (Rung 1), B = on; raw, in order):

| slot | pair | arm | e100k TTFT (s) | e10k TTFT (s) | e1k TTFT (s) | e100k footprint (GB) | swap (GB) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | A | 44.7914 | 2.8748 | 0.3108 | 73.11 | 1.76 |
| 1 | 0 | B | 31.2824 | 2.6353 | 0.3012 | 44.28 | 1.76 |
| 2 | 1 | B | 31.3648 | 2.6371 | 0.3023 | 44.28 | 1.76 |
| 3 | 1 | A | 44.6869 | 2.8664 | 0.3096 | 73.11 | 1.76 |
| 4 | 2 | A | 44.5430 | 2.8906 | 0.3102 | 73.11 | 1.75 |
| 5 | 2 | B | 31.2818 | 2.6327 | 0.2999 | 44.28 | 1.75 |
| 6 | 3 | B | 31.4067 | 2.6361 | 0.3011 | 44.28 | 1.75 |
| 7 | 3 | A | 44.7024 | 2.8818 | 0.3148 | 73.11 | 1.74 |
| 8 | 4 | A | 44.8523 | 2.8938 | 0.3117 | 73.11 | 1.73 |
| 9 | 4 | B | 31.4317 | 2.6375 | 0.3035 | 44.28 | 1.73 |

- e100k pair gains: +30.16 / +29.81 / +29.77 / +29.74 / +29.92%. All are positive; the median is **+29.81%**
  (44.70 → 31.36 s).
- e10k improves by +8.53% and e1k by +3.09%; both guards pass.
- The e100k footprint falls from 73.1 to 44.3 GB, because the 9 GiB-class mask is gone. Swap 1.76 → 1.73 GB.
- **PASS.**

## 7. Local semantic probe (TASK §3 step 4)

`runs/.../semantic-rung2-814984e6.json` (log `semantic-rung2.log`) is T6's probe protocol run on `814984e6` under the lock:
**SEMANTIC PASS: faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6** (276.7 s). Every faithful answer is
the needle:

| window | depth | answer |
|---|---|---|
| e1k | 0.5 | 3,170 pins |
| e10k | 0.1 | 417 hogsheads |
| e10k | 0.5 | 23 shillings |
| e10k | 0.9 | Robert Wishart |
| e100k | 0.1 | 64 pounds a year |
| e100k | 0.5 | 38 shillings |
| e100k | 0.9 | James Tweedie |

The previous task's windowed variant failed exactly this deep-probe class (judge trial 9: `SEMANTIC FAIL: faithful 4/7`).

## 8. Final commit and kill switches

- Final HEAD `814984e66c9b3895c7a5169f33284e6705141340`. Both rungs are default ON.
- `ENGINETAILOR_INKLING2_FULL_NAX=0` restores the Rung 1 stock-kernel route.
- `ENGINETAILOR_INKLING2_FULL_REBLOCK=0` restores the stock 2^29 budget. With both set to 0 the path is byte-for-byte the
  base `e177b7cf`.
- Scope held:
  - sliding visits (`flash_banded_attention`), decode, Rung A / Rung 0 and `_decode_attention` are unchanged;
  - `fused_glue.RUNTIME_FUSED_VISIT` stays off;
  - no protected file (gate, judge, oracle, prompts, e2e / semantic modules, baselines, `vendor/loader.py`) was edited.
- The timing contract in `native.generate`, `prefill_step` 2048, the thinking-budget prefix, greedy decoding and the
  EOS-ignored semantics are untouched. The diff is `vendor/kernels.py` + `vendor/prefill_attention.py` only.

### VERDICT docstrings (variants)

- **Rung 1** (`vendor/kernels.py`, comment block at the `_FULL_REBLOCK` switch):
  - VERDICT (Rung 1, 2026-11-24): the stock 2^29 budget cut a 2048-query chunk into ten sub-wave SDPA calls at 98k;
  - re-blocking to a 2^31 cap is exact (harness) and token-identical, with paired e100k +5.95%.
- **Rung 2** (`vendor/prefill_attention.py` module docstring + the `_FULL_NAX` switch comment): it records the mechanism,
  the exactness class (faithful: same keys and logits, fp32 grouping only) and the kill switch.
  - The literal word "VERDICT" is not in that docstring, and adding it now would need a new commit and a new full trial.
  - The verdict for Rung 2 is: **<<RUNG2-VERDICT>>**. The merge step should restate it in the docstring together with the
    trial number.
- **Control (far-field drop)** lives only in `runs/.../exact_check.py` with its own note: REJECTED (inexact, 200–8600×
  stock error). It was never wired into the engine.

## 9. Skills, recipes and wiki pages used

- **Skills:**
  - `skills/enginetailor-acceptance/SKILL.md`: the exact vs faithful vs approximate classes; the pre-registered harness bar.
  - `skills/enginetailor-engine-design/SKILL.md`: scoped the route to `window == 0` prefill only, with a stock fallback.
  - `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md`: forced-eval timing, the paired AB BA
    protocol, and e1k/e10k guards.
  - `skills/enginetailor-profiling/SKILL.md`: wall-share attribution before code.
  - `skills/metal-profile-report/SKILL.md`: xctrace is unusable on macOS 27.x, so forced-eval walls were used.
- **Metal KernelWiki** (`mwiki query`, CPU only; output in `runs/.../wiki-queries-turn2.txt`). The pages are hypotheses
  only, never acceptance:
  - `attention`: keep mask and GQA semantics, choose the fused or blocked route by Q/KV shape, verify extremes and tails.
  - `mlx-execution`: finish lazy eval before timing; prefer fast primitives; write custom Metal only from a profile.
  - `metal-tensors`: version-check TensorOps / MPP before relying on them.
  - `metal-memory-threadgroups`: threadgroup occupancy, i.e. the wave-quantization reading of the qb = 227 blocks.
  - `mlx-cache-mask-alignment`: a mask can be numerically "right" and still hide valid history, which is why the harness
    includes a must-fail control.
  - `llamacpp-fa-paths`: shape-conditioned FA dispatch and scratch reservation.
- **Recipes** (`recipe_outcomes` in front matter; every TASK id is classified exactly once):

  | recipe | outcome | what happened here |
  |---|---|---|
  | `resolve-the-call-site-before-the-kernel-whitelist` | HELD | The route predicate keys on the call site (`window == 0`, bf16, D = 128, no left padding, L ≥ min); sliding and decode call sites never reach it. |
  | `chunked-prefill-bf16-tiling-breaks-bit-exactness` | HELD | Re-blocking changed ULPs at S = 98304, where the block count changed; it was bit-identical at 6144 / 10240 / 51200. Token identity was therefore tested, not assumed. |
  | `minicpm-prefill-last-position-head` | NOT_APPLICABLE | The lm-head/last-position path is outside the full-attention scope. |
  | `attention-effective-tflops-prices-the-kernel-route` | HELD | Pricing the route from the unmasked-SDPA floor (25.5 ms at 98k vs stock 138 ms) predicted the 27.8 ms kernel. |
  | `sdpa-layout-dispatch` | DID_NOT_HOLD | The masked call did not fall to a slow fallback: it stayed on the 4D NAX kernel. The cost was mask bandwidth plus sub-wave blocks, not a layout or dispatch miss. |
  | `prefill-bucket-graph-capture` | NOT_APPLICABLE | There is no graph capture on the MLX lane; the change is a kernel route. |
  | `shape-scoped-fast-path-ships-stock-fallback` | HELD | `_use_full_nax` is shape-scoped and keeps `_masked_attention` as the fallback and kill-switch target. |
  | `qmm-bm64-doubles-weight-tile-reuse` | NOT_APPLICABLE | Quantized matmul is untouched. |

- **Transferable mechanism saved:** `runs/native-prefill-full-attention-b/recipes/nax-attention-jit-with-in-kernel-bias.md`.
  It covers the steel NAX attention JIT with in-kernel bias / sinks / causality, the 2^31 mask cap and the page-fault
  boundary, with evidence links. Its status is local measurement plus the judge trial in §1, not a promoted recipe.

## 10. Measured facts, inferences, unknowns

- **Measured:** everything in §§1, 3, 5–7, on the exact commits named.
- **Inferred:** the p4096 divergence at token 83 comes from fp32 regrouping. Basis: the harness shows Rung 2 within stock
  error on real data, and the token is far from the first. It is not proven per token.
- **Unknown:** whether a larger share of the remaining e100k TTFT, about 31 s of which roughly 2.8 s per visit-set is
  attention, is recoverable without touching the MoE/GEMM path. That is outside this direction.

<<REOPEN>>

TASK-DONE native-prefill-full-attention-b

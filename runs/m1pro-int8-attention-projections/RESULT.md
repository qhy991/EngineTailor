---
slug: m1pro-int8-attention-projections
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 45.567174
metric_after: 42.131592
metric_direction: lower
metric_level: L2
benchmark_repeats: 10
cell: m1pro-decode-bw
campaign_phase: path_bringup
backlog_id: m1pro-int8-attention-projections
backlog_status: ELIGIBLE
campaign_cell_status: OPEN
floor_item: "1.1"
lifecycle_policy_version: 1
target_id: qwen3-06b-m1pro-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions_precision
precision: int8_g64
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-attention-at-floor-plus-math=HELD
direction_id: m1pro-int8-attention-projections
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Extending the M-scoped int8_g64 weight lane to the attention q/k/v/o projections of all 28 layers admits a stable -7.54% paired suite TPOT (HL gain +8.12%, one-sided exact Wilcoxon p=9.77e-4, 10/10 valid blocks, both A/A twins usable) with TTFT at noise, precision-gate PASS 193/193 confident and 216/218 unconditional, both controls convicted, and 16/16 frozen originals semantically preserved.
direction_evidence: RESULT.md,runs/m1pro-int8-attention-projections/bench-context/bench-context.json,runs/m1pro-int8-attention-projections/prebench/prebench.json,runs/m1pro-int8-attention-projections/gate/main.log,runs/m1pro-int8-attention-projections/gate/negative.log,runs/m1pro-int8-attention-projections/gate/degraded.log,runs/m1pro-int8-attention-projections/semantic/receipt.json,runs/m1pro-int8-attention-projections/semantic/review.json
summary: Attention-projection int8_g64 on top of the merged MLP+table lane cuts suite decode TPOT 7.54% (HL +8.12%, p=9.8e-4) at neutral TTFT with the precision gate green and every frozen original preserved.
---

# m1pro-int8-attention-projections — int8 q/k/v/o composing on the merged int8 lane

Candidate commit: **454ae002** (`task/m1pro-int8-attention-projections`). Baseline arm:
**10b7856f** (`.task-base`, the merged int8 MLP+table lane). Declared precision:
**int8_g64** — the composed engine. No file outside `source_change_paths` was touched
(`candidate_fusion.py`, `test_mlx_candidate_fusion.py`; `fusion_kernels.py` needed no
change). The oracle, gate, benchmark, runner and all orchestration files are untouched.

## Decision trail (per the mandated loop)

1. **MEMORY** — `recipes/weight-only-w8-scoped-by-m-metal` (WIN on this exact M1 Pro:
   W8 at M=1 / BF16 at M>1) is the lever; `recipes/decode-attention-at-floor-plus-math`
   is an **ANTI on attention kernels** whose actionable clause is that the remaining
   budget is *bytes/token*, not more attention math. Consistent with that ANTI, this
   task does not touch the attention kernel or the SDPA path at all — it removes bytes
   from the attention *projection weights*, which the merged lane's RESULT left open
   ("Attention q/k/v/o stay BF16 (the owner's staged second step)").
2. **EVIDENCE** — `runs/m1pro-int8-weights-r1/RESULT.md` reconciles 1192 MB of BF16
   weights/token into 839 MB quantized + **352.3 MB attention projections still BF16**
   + norms, and attributes 24-39% of the unrealised byte cut to exactly those
   projections. `runs/m1pro-kv-fp8-or-int8/RESULT.md` is the priced risk: a
   quantized-decomposition path can be dequant-bound (KV8: decode −11%, prefill 2×).
   The weight-GEMV path already realised 61-76% of its cut through the same
   `quantized_matmul`, so the falsifiable expectation is a similar fraction — **not**
   the full 20.7% attention byte cut, and a near-zero result would mean the attention
   GEMVs are dequant-bound like KV.
3. **HYPOTHESIS** — *If* the 28 layers' q/k/v/o weights are packed MLX affine int8 g64
   and dispatched through `quantized_matmul` only at M<=1, *then* decode TPOT falls at
   1K/4K and by less at 16K where KV dominates, prefill/TTFT stays bit-identical, and the
   confident-token precision guard stays >= 97%.
4. **TRY / JUDGE** — the registered bench admits the gain and every authority is green;
   **ENABLE** with `strategic_merge: true, default_on: true` per the owner's 10:00Z rule
   1 (no effect-size floor), rollback `ENGINETAILOR_FUSION_INT8_ATTN=0`.

## S1 — what the install does (candidate source 454ae002)

- **Roles added**: `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` in all 28 layers, on
  top of the merged lane's `mlp.gate_proj/up_proj/down_proj` and tied
  `embed_tokens`/`lm_head`.
- **Spec**: MLX affine, `bits=8`, `group_size=64` — the *same* pinned
  `INT8_BITS`/`INT8_GROUP_SIZE`/`INT8_QUANT_MODE` and the *same* `_attach_packed` +
  `_make_int8_linear_call` as the merged MLP lane; no new packing or dispatch code.
- **M scope**: `INT8_MAX_TOKENS_PER_FORWARD = 1`. Decode (M=1) takes the packed GEMV;
  every M>1 forward keeps `x @ w.T` bit for bit, so prefill/TTFT pays no dequant.
- **KV cache untouched and BF16** — only projection weights quantize (8-bit KV was
  measured STOP and is not revisited).
- **Install-time proofs** (raise rather than drift): on `q_proj` (in 1024) and `o_proj`
  (in 2048, the two distinct attention input widths) — packed spec equals
  `dequantize`-then-matmul; the M=512 arm is bit-identical to BF16; the M=1 arm equals
  `quantized_matmul` and *differs* from BF16 (proof the quantization landed). The MLP and
  tied-table proofs of the merged lane are unchanged and still run.
- **Kill switch**: `ENGINETAILOR_FUSION_INT8_ATTN=0` packs nothing for attention,
  installs no private call on any q/k/v/o, and leaves the provenance block exactly the
  merged lane's (`bf16_roles` lists q/k/v/o again, no attention keys). The master
  `ENGINETAILOR_FUSION_INT8=0` still skips the whole lane. Cleanup is symmetric (the
  attention packed twins are dropped with the MLP ones; the BF16 source is never mutated).
- **Provenance**: `quantized_roles` = MLP + q/k/v/o + tied table; `bf16_roles` =
  `rmsnorm weights`; `resident_attention_packed_bytes` recorded; the post-install
  parameter tree stays pure BF16 (`runtime_weight_dtypes {"bfloat16": 310}`).

## S2 — unit tests

`python -m pytest tests/test_mlx_candidate_fusion.py -q` → **71 passed** (3.5 s) on
454ae002 (69 before this change; +2: attention packing/M-scope/cleanup and the
kill-switch restore). Added assertions: all four roles packed and their M=1 arm equals
`quantized_matmul` while differing from BF16, M>1 bit-identical; the merged-lane
provenance restored under `ENGINETAILOR_FUSION_INT8_ATTN=0`. The two int8 install
tests' tiny geometry moved to `head_dim=32` so `o_proj`'s in-dim (64) is divisible by
the pinned group size, as the real 128-dim head is. `python -m enginetailor.smoke` →
**SMOKE PASS** before and after the edit.

## S3 — same-process prebench (fast filter, not acceptance)

Two real `fusion` runners in one process differing only in
`ENGINETAILOR_FUSION_INT8_ATTN`; 3 alternating reps per tier, one untimed 1K warm-up
per arm visit, 128 greedy tokens, MLX cache cleared between requests, both Metal locks
(`runs/m1pro-int8-attention-projections/prebench/prebench.json`):

| tier | TPOT merged-lane (ms) | TPOT +attn int8 (ms) | Δ TPOT | TTFT off | TTFT on | Δ TTFT |
|---|---|---|---|---|---|---|
| 1024 | 9.092 | 7.983 | −12.20% | 402.7 | 400.8 | −0.47% |
| 4096 | 11.818 | 10.557 | −10.67% | 2091.1 | 2084.5 | −0.32% |
| 16384 | 24.804 | 23.740 | −4.29% | 1818.9 | 18161.7 | −0.31% |
| **suite** | **45.713** | **42.280** | **−7.51%** | — | — | — |

Positive at all three tiers (the TASK's stop condition was *no* positive signal at any
tier), so the full bench was started. Token streams are identical at 1K and diverge at
4K/16K — expected for greedy decoding under changed numerics; the precision gate, not
token identity, is the numerical authority.

## S4 — registered bench (one run, front-matter command)

`python -m enginetailor.models.mlx.bench_context run --out
runs/m1pro-int8-attention-projections/bench-context --twin --blocks 10 --max-blocks 14
--baseline-variant fusion --candidate-variant fusion` — **BENCH ADMIT**, exit 0.
14 blocks ran; blocks 1, 4, 9 and 11 were contaminated (swap growth inside the block)
and labelled, leaving **10 valid blocks = 10 required**. Thermal pressure 0 at both
ends; swap_used 1058 → 1422 MB (growth < 4 GiB); free disk 28.4 GB; `contended: true`
is labelled, not voided. Candidate `source_commit 454ae002, dirty: false`; baseline arm
`10b7856f`.

| tier | TPOT baseline | TPOT candidate | Δ | TTFT baseline | TTFT candidate | Δ |
|---|---|---|---|---|---|---|
| 1024 | 9.083 | 7.983 | −12.11% | 400.74 | 399.76 | −0.24% |
| 4096 | 11.794 | 10.534 | −10.68% | 2077.31 | 2077.60 | +0.01% |
| 16384 | 24.690 | 23.614 | −4.36% | 18139.03 | 18139.69 | +0.00% |
| **suite** | **45.567** | **42.132** | **−7.54%** | — | — | — |

Verdict fields (`bench-context.json`):

- TPOT — 10 pairs, workload gain **+8.115%** (Hodges-Lehmann paired), one-sided exact
  Wilcoxon `p_faster = 9.77e-4` (the smallest attainable with 10 pairs),
  `p_slower = 1.0`, `admitted: true`, `no_cell_regression: true`.
- TTFT (guard) — gain +0.031%, `p_faster = 0.423` → at noise, `no_cell_regression: true`;
  no tier significantly slower by >1%.
- A/A twin — TPOT workload gain −0.016% (`usable: true`, inside the registered
  ~0.3-0.5% calibration), TTFT twin −0.024% (`usable: true`). Both twins usable.
- Candidate-vs-MLX TPOT ratio: **0.712 / 0.726 / 0.858** at 1K / 4K / 16K (baseline arm
  0.809 / 0.813 / 0.898 — the baseline sits on MLX as expected). No tier slower than MLX.
- `tokens_ok: true`; 128 output tokens per request, stable across visits.
- Peak memory: candidate `peak_mlx` 1.829 GB vs baseline 1.642 GB (**+187.2 MB** — the
  attention packed twin, exactly the resident bytes the install reports); peak RSS
  1.791 GB vs 1.789 GB. Both weight sets resident is the cost of keeping the BF16 arm
  bit-identical; far inside the 12 GiB cap.

## S5 — precision gate + both controls (on 454ae002)

`python -m enginetailor.models.mlx.gate_questions_precision --candidate-variant=fusion
--declared-precision=int8_g64` → **GATE PASS**.

| language | confident agree/total | confident % | unconditional agree/total | unconditional % |
|---|---|---|---|---|
| zh | 95/95 | 100.000 | 104/105 | 99.048 |
| en | 98/98 | 100.000 | 112/113 | 99.115 |
| **aggregate** | **193/193** | **100.000** | **216/218** | **99.083** |

Threshold 97% confident, margin threshold 1.0 logit, confident fraction 0.8853 of
positions, 16 independent requests, `declared_precision: int8_g64`, workload
`max_context 2048 / 512 prompt tokens / 128 steps`; post-install parameter tree pure
BF16 (`bfloat16: 310`). Timing-side figure: 8.759 ms/token median (timing-only lane,
not the acceptance metric). The correctness counts are identical to the merged lane's
193/193 and 216/218 — the attention projections add no confident-token disagreement at
this scope.

Controls, both convicted:

- `--negative-control`: 0/193 confident (0.000%) → `CONTROL PASS: corrupted
  real-question predictions convicted in Chinese and English`.
- `--degraded-control`: 165/193 confident (85.492%; zh 81/95, en 84/98), below the 97%
  bar → `CONTROL PASS: degraded confident-token agreement convicted`.

Receipts: `runs/m1pro-int8-attention-projections/gate/{main,negative,degraded}.log`.

## S6 — semantic review of the frozen originals

Collected by the trusted `orchestrate/semantic_compare.py` against the campaign's frozen
original output (`--baseline 8b9ab94f…`, reference
`campaigns/qwen3-m1pro-decode-bw-20261027-glmh/original-output`, candidate variant
`fusion`, runtime `mlx-m1pro`) into `runs/m1pro-int8-attention-projections/semantic/`;
`--check-review` printed `SEMANTIC REVIEW ACCEPTED`.

**16/16 accepted: 13 identical, 3 equivalent, 0 uncertain, 0 rejected.** Every answer
finishes at eos with 0 replacement and 0 control characters; no truncation anywhere.
The three changed pairs, read in full and quoted in `review.json`:

- `house` (zh) — original `霍格沃茨的**魔法部**。` → candidate
  `霍格沃茨的哈利·波特被分到**魔法部**。` Neither names a house; both answer with the
  same wrong institution, the candidate merely names the subject of the question. Same
  error class, no required element lost → equivalent.
- `platform` (zh) — original `…从伦敦的**伦敦站**出发，终点站是**霍格沃茨**。` →
  candidate `…出发，终点站是**霍格沃茨站**。` Same wrong departure station (neither is
  King's Cross) and neither names a platform, so neither satisfies the two-point rubric;
  the changed trailing clause was an unasked extra → equivalent.
- `voldemort-en` — `Voldemort's original full name is **Harry James Potter**.` →
  `Voldemort's full name is **Harry James Potter**.` Same wrong claim, wording only →
  equivalent.

Five frozen originals are themselves wrong (`house`, `platform`, `voldemort`,
`voldemort-en`, `false-premise*`); those errors pre-date the optimization and, where the
answer changed, remain errors of the same class. None is an optimization regression.

## Byte reconciliation (measured, not assumed)

- Attention projections per token: 28 × 6,291,456 params = 176.2 M params,
  **352.3 MB BF16 → 187.2 MB int8_g64** (packed 1 byte/param + fp16 group scales/biases,
  6,684,672 B/layer). The contract's ~394 → ~210 MB estimate is ~12% high; the measured
  residency delta (+187.2 MB `peak_mlx`) matches the computed packed bytes exactly.
- Weight bytes/token: **798.5 → 633.4 MB (−20.7%)**, composing with the merged lane's
  1192 → 798.5 MB.
- Including BF16 KV (0.117 / 0.470 / 1.880 GB at 1K/4K/16K): bytes/token
  **915 → 750 MB (−18.0%) / 1268 → 1103 MB (−13.0%) / 2678 → 2513 MB (−6.2%)**.
- Measured TPOT cuts against those composed byte cuts realise **67% / 82% / 70%** —
  inside/above the merged lane's 61-76% band, and above what the KV8 falsification
  predicted for a dequant-bound path. The attention GEMVs are byte-bound, not
  dequant-bound, at M=1. The shortfall from 100% is the remaining BF16 norms, sampling
  and host-side step, plus the per-group scale/bias reads.

## Recipe outcomes

- **`weight-only-w8-scoped-by-m-metal` = HELD.** The W8 win reproduces when the same
  M-scoped int8 g64 spec is extended to roles that feed RoPE/norms/KV-append rather than
  a fused consumer: decode falls, prefill does not pay (M>1 arm proven bit-identical at
  install time; TTFT medians within 0.24%), and a kill switch restores the prior state.
  Central claim held at a second, numerically more sensitive scope.
- **`decode-attention-at-floor-plus-math` = HELD.** Its ANTI clause (do not chase
  attention kernel speed; the budget is bytes/token) is what this lane exploits, and its
  dilution forecast is confirmed: −12.1% at 1K, −10.7% at 4K, −4.4% at 16K against a
  composed byte cut shrinking 18% → 13% → 6%. No attention kernel, SDPA path or KV cache
  was modified, so the anti arm is not reopened.

## VERDICT docstrings

- `candidate_fusion.install / _install_int8` — **VERDICT: ENABLE (admit, default ON).**
  The composed int8_g64 lane is admitted by the registered paired bench (10/10 valid
  blocks, p=9.8e-4, twins usable) with TTFT neutral and the precision gate green;
  `ENGINETAILOR_FUSION_INT8_ATTN=0` rolls the attention extension back to the merged
  lane and `ENGINETAILOR_FUSION_INT8=0` to BF16.
- `INT8_ATTENTION_ROLES` / the attention loop in `_install_int8` — **VERDICT: ENABLE.**
  Reuses the merged lane's packing and M-scoped dispatch verbatim; install-time proofs on
  q_proj and o_proj cover both attention input widths.
- KV cache quantization — **VERDICT: NOT TRIED (still STOP).** Unchanged from the
  archived KV8 measurement; this task deliberately quantizes projection weights only.

## Evidence map

- `runs/m1pro-int8-attention-projections/bench-context/bench-context.json` — registered
  bench (verdict, blocks, medians, arms, memory, host envelope).
- `runs/m1pro-int8-attention-projections/prebench/prebench.json` — same-process prebench.
- `runs/m1pro-int8-attention-projections/gate/{main,negative,degraded}.log` — precision
  gate and both controls.
- `runs/m1pro-int8-attention-projections/semantic/{receipt,review,pairs}.json|md` —
  semantic review.
- `runs/m1pro-int8-attention-projections/bench.log`, `semantic.log` — raw command logs.

TASK-DONE m1pro-int8-attention-projections

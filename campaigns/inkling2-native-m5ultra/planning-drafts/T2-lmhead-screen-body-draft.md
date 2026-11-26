
# TASK native-verify-lmhead-screen-a: Stage 4, unit 2 — the verify lm_head as a certified screen (token-identical by construction)

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is the Stage-3 one, recorded in the
campaign PLAN: the kimi reviewer ended 2 of 7 rlar tasks after actor turn 1 with no judge trial). Section 5 is your
mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-lmhead-screen-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-lmhead-screen-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`<BASE>`**. MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to
  the 1-row decode step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial <R_TRIAL>** (`native-s4-floor-reanchor-a`, tree == base runtime, same host, today):
  **ADMITTED <R_SUITE> s**. `metric_before: <R_SUITE>`. Cells (TTFT s / TPOT ms):

<R_TABLE>

- **Integration rule (pre-registered; governs `regressions`).** For each prompt length, the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (<R_TTFT_SUMS>), and **every cell TPOT** ≤ R. `WIN` needs the rule and suite ≤ <WIN_BAR> s
  (−5% vs R); `ENABLE` needs the rule and suite < <R_SUITE> s. Write `regressions: none` **only** when the rule holds.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-verify-lmhead-screen-a-<fast|full>-<n>`.
- **Time (hard).** Wall 270 min. If R0 has not passed by dispatch + 60 min, STOP with the price. If nothing is committed by
  dispatch + 180 min, STOP without a trial. **Start the full trial no later than dispatch + 215 min.** Commit nothing
  after the full trial.

## 1. Hypothesis (manager)

- **The lever.** In the exact verify, `Model.logits_from_hidden(h, verify="exact")` (`vendor/model_impl.py`) computes
  every vocab row: `kernels.multirow_gemv(self.lm_head.weight, h)` (BF16 [201024, 2304], 3 rows, **BF16 output**), then
  `astype(float32)`, `_softcap` (`tanh(x / cap) * cap`) and the padded-vocab `-inf` bias. That one kernel is **0.80 ms per
  e1k cycle** (795.5 µs for 926 MB, at the read roof; `evidence/roofline-ladder-20261126/README.md`). Its only consumer in
  production is `target = mx.argmax(res.logits[0], axis=-1)` in `native.py` (top-2 is read only when `mtp_trace` is on).
  Since the work is at roof, the only lever is bytes: **decide the argmax without reading all 926 MB, exactly.**
- **The certificate.** Let T be the production map from a row's FP32 accumulation to the compared value: round to BF16
  (the kernel's output store), widen to FP32, softcap. T is monotone non-decreasing **if** `_softcap` is monotone over BF16
  inputs (check it exhaustively: the domain is the 65,536 BF16 values). For verify row j and vocab row r:
  1. approximate logit ℓ̃ from the **q4 copy of the lm_head** that the draft already holds (`vendor/mtp_draft.py`,
     `_D_HEAD_GROUP = 64`, built once from the BF16 weight; reuse it, do not add a second copy);
  2. a **rigorous** bound B with |ℓ_kernel − ℓ̃| ≤ B, e.g. B = Σ_g E[r, g] · ‖x_j,g‖₁ + accumulation allowance for both
     kernels, where E[r, g] = max over the group of |W − dequant(Q)| **as the q4 kernel dequantizes** (precomputed once in
     FP32 at prepare time);
  3. L*_j = max over valid rows of (ℓ̃ − B); candidates C_j = {r : T(ℓ̃ + B) ≥ T(L*_j)}. Every row outside C_j has a
     compared value strictly below the row attaining L*_j, so it cannot be the first maximum;
  4. recompute the candidates with the **production kernel's per-row reduction** (a gathered variant of
     `et_inkling2_multirow_gemv` with the same template parameters, `array_equal` to the full kernel's rows), apply the
     same T and bias, and take the first maximum in vocab order.
  Fixed shapes: a candidate budget K; certificate = |C_j| ≤ K for all j, checked on the GPU and read with `target`. On a
  failed certificate the cycle falls back to the full BF16 pass (exact, slower). No host sync is added on the fast path.
- **Expected.** q4 screen ≈ 0.25 ms + bound/threshold/selection/recheck ≈ 0.05–0.15 ms vs 0.80 ms: **−0.40..−0.50 ms per
  e1k cycle**, about **−1.8..−2.5% of the suite**, token-identical.
- **What Stage-4 T1 measured** (`runs/native-s4-floor-reanchor-a/RESULT.md` R6a, `evidence/r6/price.json`, real
  `lm_head.weight`, production packing, host round trip removed): BF16 3-row gemv 868 µs (in-cycle 807 µs, 1148 GB/s);
  MLX q4 3-row `quantized_matmul` **465 µs** (≈ 2× the in-cycle 2-row draft call, 241 µs; MLX's q4 qmv streams at ≈ 940 GB/s
  with t0 ≈ 11 µs); bound gemv over [V, 36] 51 µs; `argpartition` top-K **383 µs**; composed screen 1087–1184 µs, i.e.
  **slower than BF16 today**. Ideal (275.9 MB read): 0.539 ms/cycle saved at attainable, 0.372 ms at 60%. The verify argmax
  is **3 × 43 µs** for a [V] FP32 reduction (+0.129 ms above its empty-kernel cost).
- So the unit only pays with (i) **one custom pass** that reads the q4 copy once for all 3 rows and emits ℓ̃, B and the
  per-threadgroup max of the lower bound (≤ 0.30 ms), (ii) a **threshold select** (count + compaction against T(L*)) instead
  of `argpartition`, and (iii) a recheck of ≤ K rows.
- **The main risk is bound width.** On random unit-norm rows the per-row bound has median width 0.139 logits (max 0.187),
  but it scales with ‖x‖₁, and real final-norm rows are far from unit norm; a worst-case q4 bound may then be several logits
  wide. If C_j is large, K (and the recheck) grows or the certificate fails often. R0 measures it on real rows first; the
  ladder in R1 tightens the bound rigorously.

**Falsifiers (pre-registered).**
- **R0 (STOP for the screen rungs; rung 0 may still commit on its own):** on real verify rows, the median |C_j| at the cheapest rung exceeds 4,096 **and** no rung in the
  R1 ladder brings the certificate failure rate ≤ 2% at K ≤ 4,096; or the priced fast path (screen + bound + selection +
  recheck, production packing, one command buffer) saves < 0.20 ms per e1k cycle.
- **Per rung:** not `array_equal` on the selected token for every verify row of the identity set, or the paired e1k TPOT
  gain not positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 — census and price (≤ 60 min).**
   - Exhaustive monotonicity check of T over all BF16 values (CPU or GPU, seconds).
   - Run the base under the lock on e1k and e100k prompts (judge prompt file windows) for ≥ 200 verify cycles each with a
     hook that keeps the final-norm verify rows (no behaviour change; this is evidence, not a commit). Offline, for each
     row: ℓ̃, B, |C_j| for each bound rung, and whether the true BF16 argmax ∈ C_j (must be 100%).
   - Price in production packing (one command buffer, best of ≥ 5, real weights): the current BF16 pass; the q4 3-row
     screen (`mx.quantized_matmul` or a custom kernel that also emits B and T(ℓ̃ ± B)); the threshold/selection at
     K ∈ {64, 512, 4096}; the gathered recheck.
   - Write `runs/native-verify-lmhead-screen-a/r0/price.json` and apply the R0 falsifier.
2. **Rung 0 — exact parallel verify argmax** (independent of the screen; commit on its own paired pass). Replace the
   3 × 43 µs MLX argmax over [V] FP32 with a two-pass parallel argmax (per-threadgroup max + index, then a final pass) whose
   result equals `mx.argmax` including its tie rule (first index among equal maxima; check how MLX orders NaN and
   ±inf and match it). `array_equal` on ≥ 10,000 real rows plus constructed ties. Kill switch `RUNTIME_V_ARGMAX_PAR`.
   Expected ≈ −0.12 ms per cycle.
3. **R1 — the bound ladder** (pre-registered order; take the first rung that meets the R0 bar):
   (a) q4 g64 copy, B from per-group max error × ‖x_g‖₁;
   (b) as (a), but the m largest-|x| channels of each row are taken exactly from the BF16 weight columns (their q4
       contribution and error are removed from ℓ̃ and B), m ∈ {8, 16, 32};
   (c) a q8 g64 screen copy (more bytes, ~17× tighter B) — only if (a)–(b) fail; account for its memory (≈ 0.49 GB).
4. **R2 — implementation.** Kill switch `RUNTIME_V_HEAD_SCREEN` (default on when committed; 0 = the current full pass).
   Only the exact verify's `logits_from_hidden(..., verify="exact")` path changes; decode (1 row), prefill and the draft are
   byte-for-byte unchanged. `res.logits` consumers: keep a full-logits path for `mtp_trace` and any other caller that reads
   more than the argmax (find them all; a caller that needs logits keeps the full pass).
5. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the 3
   gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off; and the selected token `array_equal` to the BF16 argmax on
   every verify row of those runs plus ≥ 2,000 constructed near-tie rows (top-2 BF16 logits equal or one ulp apart).
   Report certificate failures (fallbacks) per cell.
6. **Paired protocol** (section 6), then **judge** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`,
   RESULT.md and `worker_handoff`.

Load and cite: `skills/enginetailor-acceptance/SKILL.md` (exactness argument), `skills/enginetailor-measurement-design/SKILL.md`,
`skills/metal-profile-report/SKILL.md`, `skills/enginetailor-profiling/SKILL.md`. KernelWiki:
`… mwiki query 'quantized gemv 4-bit bandwidth apple' --limit 5`, `… 'top-k selection gpu argpartition' --limit 5`; cite
page ids.

## 3. Boundaries

- **Scope:** `vendor/model_impl.py`, `vendor/kernels.py`, `vendor/mtp_draft.py` (sharing the q4 copy), `native.py`.
  Prefill, 1-row decode and the draft proposal are byte-for-byte unchanged. Outputs stay token-identical to the base. No
  EOS, position, prompt or cell special-casing. No arithmetic narrowing of any value that reaches the token decision.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md / 5. Self-check / 6. Paired protocol

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–6, with this slug, direction
`native-verify-lmhead-screen`, `metric_before: <R_SUITE>`, `direction_evidence:
RESULT.md,runs/native-verify-lmhead-screen-a/r0/price.json`, the rule vs trial <R_TRIAL>, and the identity items of
section 2.4 (selected token `array_equal` counts, near-tie set, fallback counts per cell).

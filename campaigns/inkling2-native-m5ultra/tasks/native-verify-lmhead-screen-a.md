---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-lmhead-screen-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-lmhead-screen-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: "none"
direction_id: "native-verify-lmhead-screen"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 59, tree == base 3b7c0bc2, 320.42 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 304.40 s (-5% vs R); ENABLE = integration rule holds and suite < 320.42 s"
headroom_citation: "runs/native-s4-floor-reanchor-a/RESULT.md R4/R6a (capture native-s4-floor-reanchor-a-e1k-1 of 3b7c0bc2): verify lm_head multirow_gemv 3x2304x201024 = 0.807 ms per e1k cycle at 1148 GB/s (at roof, so only bytes can move it); ideal certified q4 screen reads 275.9 MB = 0.539 ms/cycle saved at attainable, 0.372 ms at 60%; MLX-composed screen today 1087-1184 us (slower than BF16: 3-row q4 qmm 465 us, argpartition 383 us); verify + 2 Markov argmax 3 x 43 us = +0.129 ms above empty-kernel cost; 1 ms/cycle = 14.96 suite s"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 270
---

# TASK native-verify-lmhead-screen-a: Stage 4, unit 3 — the verify lm_head as a certified screen (token-identical by construction)

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is the Stage-3 one, recorded in the
campaign PLAN: the kimi reviewer ended 2 of 7 rlar tasks after actor turn 1 with no judge trial). Section 5 is your
mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-lmhead-screen-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-lmhead-screen-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`3b7c0bc2`** (`3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5`, the qualified Stage-3 runtime of `74875921`). MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to
  the 1-row decode step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial 59** (`native-s4-floor-reanchor-a`, this exact commit, same host, today):
  **ADMITTED 320.42 s**. `metric_before: 320.42`. Cells (TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.25213 | 9.2918 |
  | e1k/o8192 | 0.27133 | 9.0013 |
  | e10k/o1024 | 1.96267 | 9.6049 |
  | e10k/o8192 | 1.97829 | 8.3791 |
  | e100k/o1024 | 24.66701 | 12.2141 |
  | e100k/o8192 | 24.65042 | 11.2899 |

  Same runtime, two earlier trials: 54 (320.57 s) and 58 (320.91 s); three-trial spread 0.15% suite, ≤ 0.32% per cell.

- **Integration rule (pre-registered; governs `regressions`).** For each prompt length, the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (R: e1k 0.52346 s, e10k 3.94096 s, e100k 49.31743 s), and **every cell TPOT** ≤ R. `WIN` needs the rule and suite ≤ 304.40 s
  (−5% vs R); `ENABLE` needs the rule and suite < 320.42 s. Write `regressions: none` **only** when the rule holds.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-verify-lmhead-screen-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request
  stays queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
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
- **Expected.** Rung 0 (exact epilogue + parallel argmax) ≈ −0.12 ms per e1k cycle with high confidence; the screen, if
  real rows certify, −0.20..−0.45 ms more. Total **−0.12..−0.55 ms per e1k cycle ≈ −0.6..−2.6% of the suite**,
  token-identical.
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
2. **Rung 0 — exact fused epilogue + parallel argmax** (independent of the screen; commit on its own paired pass). The
   verify's `astype(float32)` → `_softcap` → `+ _vocab_bias` → `mx.argmax` over [3, V] (and the draft's two Markov-step
   argmaxes over [V], `vendor/mtp_draft.py`) become one or two exact kernels: the same FP32 expressions in the same order
   (match MLX's `tanh`; `array_equal` decides), then a two-pass parallel argmax (per-threadgroup max + index, then a final
   pass) whose result equals `mx.argmax` including its tie rule (first index among equal maxima; check how MLX orders NaN
   and ±inf and match it). `res.logits` is still produced where a caller reads it (`mtp_trace`, any non-argmax consumer).
   `array_equal` of the selected index on ≥ 10,000 real rows plus constructed ties; draft proposals `array_equal`. Kill
   switch `RUNTIME_V_ARGMAX_PAR`. Expected ≈ −0.12 ms per cycle (T1: 3 × 43 µs argmax, +0.129 ms above its empty-kernel cost).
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
  Prefill and 1-row decode are byte-for-byte unchanged; the draft's code changes only for rung 0's exact argmax and
  its proposals stay `array_equal`. Outputs stay token-identical to the base. No
  EOS, position, prompt or cell special-casing. No arithmetic narrowing of any value that reaches the token decision.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md / 5. Self-check / 6. Paired protocol

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–6, with this slug, direction
`native-verify-lmhead-screen`, `metric_before: 320.42`, `direction_evidence:
RESULT.md,runs/native-verify-lmhead-screen-a/r0/price.json`, the rule vs trial 59, and the identity items of
section 2.5 (selected token `array_equal` counts, near-tie set, fallback counts per cell).

<!-- WORKER_ADDENDUM -->

<!-- Appended to every campaign TASK.md by dispatch.py. Worker-facing. -->
## Campaign addendum — verdict contract, vendor rights, RESULT front-matter

You are a worker in a bounded campaign. A deterministic supervisor collects
your `RESULT.md` and performs the task's independent verification. The compiled
contract's `integration_policy` controls source admission: an `archive_only`
task cannot promote source, and `owner_review` does not grant automatic merging.
An eligible automated result enters the campaign integration lane; final
qualification and promotion to `main` are separate. Make your RESULT
machine-collectable.

Read `.task-contract.json` before this prose. Its exact target, benchmark,
metric direction/repeats, budget, and gate are the dispatch-time authority.
When it contains `optimization_intake`, its `selected_candidate_ids` are the
only pre-reviewed third-party candidates granted to this task. Admission means
"measure this bounded trial," not "use by default." Do not silently add a new
network-discovered dependency; report it for the manager's next focused
snapshot/intake revision.

### Current evidence and handoff

At each turn, reconcile the task's pinned inputs and dated amendments with the
latest trusted request/terminal receipts before acting on a prior handoff.
Follow `docs/AGENT-OPTIMIZATION.md#current-state-and-handoff` from the repository root:
keep measured facts, inferred causes, conditional forecasts and unknowns
distinct. Report coverage by exact candidate commit and workload case; do not
combine another commit's best size or shape result into this candidate's record.
Record the next decision and missing evidence without authorizing a new request
or overwriting historical outcomes. A handoff summary is a reading aid, not
the authority for request completion, remaining budget or source qualification.

### Skills and knowledge libraries

Before choosing a lever, open the repository skills that fit this task, and
query the knowledge library for this task's backend. `AGENTS.md` lists both
under "Knowledge sources every optimization agent uses". Use only the rows for
the backend this task targets, which its contract's `execution_platform` or
the `hardware` in `TASK.md` names. A skill name in your session listing is not
a reading. Wiki pages and recipes are hypotheses for this target, never
acceptance. List the skills, recipe ids and wiki page ids you used in
RESULT.md. Report a missing skill or library checkout as a missing capability.

### Machine-enforced delivery boundary

- Commit worker-owned source, tests, recipes, and reproducible vendored code.
- Keep root `RESULT.md` and all `runs/**` evidence present but
  **untracked/ignored**. Never use `git add -f` on them. The orchestrator
  archives both after independent verification.
- For a local CUDA allocator, use only the dispatch-owned `CUDA_VISIBLE_DEVICES`
  recorded in `.gpu-lease`. Do not probe for a “better” GPU or override it.
- On a broker-managed campaign, the worker shell is CPU-shielded at `-1`.
  Use `python -m orchestrate.campaign.broker --mode shared|exclusive
  --label <slug>-<phase> -- <exact command>` for every model load, CUDA gate,
  benchmark or profiler. Use `exclusive` for timing/profile; record each
  `gpuq-*` job id and terminal state. Only `gpu-run` grants device visibility.
  The `.gpu-lease` value `-1` is the CPU shield, not a GPU allocation.
  The broker wrapper forwards the pinned model path and the activated Python
  `PATH` explicitly. For task-local candidate flags, put `env KEY=VALUE`
  after the wrapper's `--`, inside the broker child command.
- After preparing the contract's required source/evidence state and final RESULT
  marker, run
  `python -m orchestrate.campaign.worker_handoff --slug <this-slug>`. Do not
  print completion in the TUI until it reports `HANDOFF READY`. Candidate tasks
  commit their source; read-only measurement tasks retain their dispatch HEAD.

### Verdict classes (put one in RESULT front-matter)

When `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`, every terminal candidate must
also retain an original-versus-candidate output review. After committing the
candidate, run the trusted semantic comparison entry documented in
`docs/reproduction/MAC-SEMANTIC-COMPARE.md`, using
`ENGINETAILOR_SEMANTIC_BASELINE` as the frozen original,
`ENGINETAILOR_SEMANTIC_BASELINE_VARIANT` (default `public`) as its variant,
and `ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT` as the candidate variant. Store
evidence under `runs/<slug>/semantic/`. Read every answer pair and complete the
generated `review.json`: unchanged factual mistakes in the original are not
optimization regressions; changes in meaning, dropped material, new nonsense
or truncation require explanation and fail unless resolved. An uncertain pair
blocks acceptance. Quote differences and your reasoning in RESULT.md. Rerun
after any further source commit; stale evidence is rejected. The supervisor
checks the evidence binding and review completion before the unchanged numeric
gate; the review is the agent's judgment, not an independent semantic oracle.

- **WIN** — measured e2e clears the win bar on the default path. Requires a
  same-session paired A/B and `GATE PASS`. Set `default_on: true`,
  `win_bar_met: true`.
- **ENABLE** — either (a) a task-qualified stable paired positive E2E gain that
  misses the optional major-WIN bar, or (b) durable substrate (op-fusion
  scaffolding, an env-gated fuse, a vendor hook that unblocks a later role).
  Both require `GATE PASS`, smoke PASS, no oracle edits, no regression beyond
  noise, `strategic_merge: true`, and one sentence explaining the integration
  value. For (a), preserve every paired sample and apply the TASK's prospective
  stability rule; the path may be default-ON with explicit rollback. For (b),
  prefer a default-OFF kill switch and name its concrete consumer.
- **STOP** — the bounded task did not meet its acceptance rule. Distinguish a
  falsified mechanism from an inconclusive measurement or implementation block,
  and say what evidence would reopen it. Preserve the exact diff and evidence
  for archival. Routine rejects do not become permanent runtime variants.
- **FAIL** — gate/smoke/guard red. Do not claim a merge.

### Vendor / dependency source edits are ALLOWED and encouraged

If measurement shows the installed binary/API leaves headroom or blocks a
correct fuse, a task may allow patches to **DeepGEMM / FlashInfer / sgl-kernel /
Triton** and similar tip-path libraries. This addendum does not expand the
compiled `source_change_paths` allowlist. Report a needed out-of-scope edit for
a subsequent bounded task. Within the allowed paths, prefer a vendored/editable
pin under repo control so the merge is reproducible.
**Record the exact package + commit/hash in RESULT.** Upstream PR is optional.
The enginetailor **oracle / gate / harness** semantics remain protected, together
with every other path and input frozen by the task.

**Do not** `pip install` / upgrade tip packages in-session — the shared env is
pinned in Phase 0 (`python scripts/probe_vendor_env.py --require`). Missing
imports → STOP and escalate. Never mutate stock `site-packages`; deepen under
`vendor/` (see `docs/library-source-fusion.md`).

This also applies to a shared portable `ENGINETAILOR_VENV`: no worker may install,
uninstall, or upgrade even a small runtime dependency. Environment repair is a
single-owner Phase-0 action performed before parallel dispatch; after that the
manager re-freezes the package inventory and workers only consume it.

### Required RESULT.md front-matter (collected by the supervisor)

```
---
slug: <this-slug>
verdict: WIN | ENABLE | STOP | FAIL
gate: PASS | FAIL | n/a
default_on: true | false          # did you change the tip default path?
win_bar_met: true | false         # WIN only: measured bar cleared?
strategic_merge: true | false     # ENABLE only: durable substrate?
regressions: none                 # or a short description if any guardrail moved
metric_name: pp8k_ms              # the one headline metric you moved (optional)
metric_before: 52.95
metric_after: 51.40
metric_direction: lower            # lower latency | higher throughput
sla_target:                         # numeric absolute target, if TASK uses an SLA
metric_level: L2                    # default-ON WIN requires L2 or L3
cell: 2
gate_module: enginetailor.models.qwen3.gate              # copy the model-specific TASK authority
precision: bf16                     # fp8 requires fp8_baseline_attr below
fp8_baseline_attr:
recipe_outcomes: recipe-a=HELD;recipe-b=DID_NOT_HOLD
direction_id: native-gqa-attention
direction_outcome: TESTED_WIN | TESTED_STOP | TESTED_FAIL | PARKED | BLOCKED
direction_reason_code: MEASURED_WIN | MEASURED_STOP | CORRECTNESS_FAIL | IMPLEMENTATION_BLOCKED
direction_reason: one falsifiable, target-specific conclusion
direction_evidence: RESULT.md,runs/<slug>/paired-ab.json
direction_reopen_trigger:                 # required for PARKED/BLOCKED
summary: one-line observed outcome (no next-candidate recommendation)
---
```

Then the usual body: evidence (top kernels / wall share), hypothesis, the
paired A/B numbers, the concrete recommendation each consulted recipe changed,
and the `VERDICT` docstring for every variant. `recipe_outcomes` must classify
every id in TASK `recipe_ids` exactly once as `HELD`, `DID_NOT_HOLD`, or
`NOT_APPLICABLE`; worker handoff and the supervisor both enforce this before
verification. Finish with `TASK-DONE <slug>` as the exact final non-empty line
in `RESULT.md`.

The direction fields are mandatory when `.task-contract.json` declares
`direction_policy_version: 1`. They bind your conclusion to the exact
dispatch-time direction snapshot. A worker may report newly discovered ideas
in the body, but must not self-dispatch them; the manager decides whether to
register them as new autonomous directions.

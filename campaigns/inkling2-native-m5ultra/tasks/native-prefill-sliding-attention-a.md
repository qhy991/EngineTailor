---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/prefill_attention.py,enginetailor/models/inkling2/vendor/model_impl.py,runs/native-prefill-sliding-attention-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-prefill-sliding-attention-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.7"
recipe_ids: "none"
direction_id: "native-prefill-sliding-attention-nax"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 64, tree == base 8b5661da, 310.83 s): exact rung: per prompt length TTFT sum <= 1.02 x R and e10k/e100k sums <= R, every cell TPOT <= R; faithful rung: per prompt length TTFT sum <= 1.02 x R and e100k sum <= 0.97 x R, every cell TPOT <= 1.01 x R, semantic PASS, 0 garbled. WIN = rule + suite <= 295.29 s (-5% vs R); ENABLE = rule + suite < 310.83 s"
headroom_citation: "planning-drafts/prefill-price-e100k-from-T1.txt and capture native-s4-floor-reanchor-a-e100k-1 of 3b7c0bc2 (prefill window): sliding-window flash_banded 2,141 calls x 1,292 us = 2.55 s per e100k request at ~22 TFLOP/s vs the exact NAX full-attention kernel ~125 TFLOP/s and the 117.8 TFLOP/s matmul anchor; e100k TTFT sums are 15.9% of the suite"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 240
---

# TASK native-prefill-sliding-attention-a: Stage 4 — sliding-window prefill attention (exact re-tile first, faithful NAX band second)

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-prefill-sliding-attention-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-prefill-sliding-attention-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`8b5661da`** (`8b5661da7734727ee849b15e41ea3af41ca36002`; tree == `6af2659d`, the Stage-4 tip after the lm_head screen and the e100k verify attention). MTP on, DSpark depth 2, exact verify. Merge nothing.
- **Reference R:** **judge ledger trial 64** (`6af2659d`, tree == base, same host, today): **ADMITTED 310.83 s**.
  `metric_before: 310.83`. Cells (ledger values; TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.25369 | 9.0535 |
  | e1k/o8192 | 0.27690 | 8.7787 |
  | e10k/o1024 | 1.96864 | 9.3937 |
  | e10k/o8192 | 1.97938 | 8.1538 |
  | e100k/o1024 | 24.61576 | 11.6010 |
  | e100k/o8192 | 24.62628 | 10.7039 |

- **Integration rule (pre-registered; governs `regressions`).** Decided by the rung that is committed:
  - **Exact rung only** (every chunk's attention output `array_equal` to the base, so tokens are identical): for each
    prompt length the TTFT sum ≤ 1.02 × R's sum (R: e1k 0.53059 s, e10k 3.94802 s, e100k 49.24204 s) **and** the e10k and e100k sums ≤ R's sums; every cell
    TPOT ≤ R.
  - **Faithful rung** (outputs may differ from the base): per prompt length the TTFT sum ≤ 1.02 × R's sum and the e100k
    sum ≤ 0.97 × R's; **every cell TPOT ≤ 1.01 × R** (pre-registered content allowance: the change is prefill-only, and a
    different greedy text moves MTP acceptance and per-cell decode content); semantic PASS and 0 garbled (judge); the
    recorded teacher-forced gate score reported next to 98.438%.
  - `WIN` = rule + suite ≤ 295.29 s (−5% vs R); `ENABLE` = rule + suite < 310.83 s. Write `regressions: none`
    **only** when the rule holds.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids
  `native-prefill-sliding-attention-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request
  stays queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **Time (hard).** Wall 240 min. R0 decides by dispatch + 45 min. If nothing is committed by dispatch + 160 min, STOP
  without a trial. **Start the full trial no later than dispatch + 190 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- **Where the time is.** `kernels.banded_sink_attention` sends every BF16 sliding-window prefill chunk (40 of the 48
  visits per chunk; window = R = 1024) to `flash_banded_attention` (`vendor/kernels.py`, `_FLASH_SOURCE`). Stage-3 T1's
  e100k capture (`campaigns/inkling2-native-m5ultra/planning-drafts/prefill-price-e100k-from-T1.txt`) and the Stage-4
  capture of `3b7c0bc2` (`native-s4-floor-reanchor-a-e100k-1`; prefill code unchanged since): **≈ 2.55 s per e100k
  request** (Stage 4: 2,141 calls × 1,292 µs median), ≈ **22 TFLOP/s**, while the exact NAX
  full-attention kernel (`vendor/prefill_attention.py nax_full_attention`) runs ≈ 125 TFLOP/s and the box's BF16 matmul
  anchor is 117.8 TFLOP/s (Stage-4 T1 R3). Restated against R: ≈ 2.45 s per e100k request; ≈ 4.9 s of the suite for the
  two e100k cells, ≈ 0.5 s more at e10k. 1 s of suite ≈ 0.31%.
- **Why it is slow (from the source).** One threadgroup = 32 queries (4 simdgroups × 8 rows) × D = 128. Per 16-key block
  it stages K and V into threadgroup memory (BF16 → half), then does 2 × 16 small `simdgroup_multiply_accumulate`s per
  simdgroup between **two `threadgroup_barrier`s**; ≈ 66 blocks per tile. The work per barrier is tiny and nothing
  overlaps the next block's loads.
- **Rung A (exact; first).** Re-tile without changing any query row's arithmetic. The per-row sequence is: Q fragments
  in half; per absolute 16-aligned key block k0 = 16j, S = Q·Kᵀ by `simdgroup_multiply_accumulate` over D/8 in order;
  scale, mask, rel bias; row max across the 4 lane pairs; `m_new`, `factor = exp2(m − m_new)`, P in half, `rsum`;
  O ← O·factor + P·V over D/8 × BK/8 in order; final `1 / l`. Mappings that keep that sequence for every row:
  - **more queries per threadgroup** (BQ 64 or 128: 8 or 16 simdgroups sharing each staged K/V block). Blocks stay
    16-aligned in absolute key index, so a row's visible blocks are the same; the extra leading/trailing blocks a larger
    tile adds are **fully masked for that row**, and a fully masked block is an exact no-op (rmax = −∞ → m_new = m,
    factor = exp2(0) = 1, p = 0, rsum = 0, O·1 + 0·V = O). Check the −0.0 corner (`array_equal` treats ±0 as equal; say so);
  - **double-buffered staging** (load block j+1 while computing block j; one barrier per block);
  - **larger staging blocks** (BK 32/64) processed as consecutive 16-key sub-steps with the same per-sub-step online
    softmax update.
  Expected 1.5–2.5× on this kernel: −0.8..−1.5 s per e100k request, ≈ −0.5..−1.0% of the suite.
- **Rung B (faithful; only if rung A misses its bar).** The NAX full-attention kernel restricted to the KV tiles that
  intersect each query tile's 1024-key band (sinks, rel band and causality in-kernel as in `nax_full_attention`).
  Expected ≥ 60 TFLOP/s: −1.6..−2.0 s per e100k request (≈ −1.1..−1.3% of the suite incl. e10k).
- Never both as defaults without a paired comparison between them.

**Falsifiers (pre-registered).**
- **Rung A:** standalone at the production shapes (real e100k and e10k chunks: 2048 queries, window 1024, HQ 24, HKV 8,
  D 128) < 1.5× `flash_banded`, or any per-call `array_equal` failure → not committed.
- **Rung B:** standalone < 2× `flash_banded`, or max / mean abs error vs an FP32 reference > 1.5× `flash_banded`'s on the
  same real chunks → not committed.
- **Task-level STOP:** neither rung passes its standalone bar by dispatch + 120 min.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 (≤ 45 min).** One instrumented e100k and one e10k prefill under the lock: dump real Q/K/V/rel/sink for ≥ 4 chunks
   (first, middle, last of e100k; one of e10k). Time `flash_banded` (best of ≥ 5, one command buffer, dependent chain) and
   compute its FP32-reference error. Write `runs/native-prefill-sliding-attention-a/r0/price.json`.
2. **R1 rung A** (`ENGINETAILOR_INKLING2_SLIDING_RETILE`, default on when committed): sweep BQ ∈ {32, 64, 128} ×
   double-buffer on/off × BK ∈ {16, 32, 64}; `array_equal` per variant on every dumped chunk **before** timing it; pick
   the fastest exact one. Shape-scoped like `_use_full_nax`; decode, verify and full-attention visits byte-for-byte
   unchanged.
3. **R2 rung B** (`ENGINETAILOR_INKLING2_SLIDING_NAX`), only if R1 fails its bar.
4. **Paired protocol (prefill).** One process under the lock, model + draft loaded once, MTP on. Five pairs
   **AB BA AB BA AB** of e100k TTFT and e10k TTFT (one request each per arm, `mx.clear_cache()` between); every e100k
   pair positive, median > 0; e1k TTFT within 2%; e1k TPOT/256 not worse by > 0.5%.
5. **Identity / fidelity.** Rung A: chunk outputs `array_equal` (every sliding visit of the dumped chunks), then tokens
   identical to the base on all six judge cells at full length and the gate prompts × 128, MTP-on == MTP-off. Rung B: the
   error table, the six cells' texts vs the base (first divergence position per cell), and the semantic arm.
6. Judge `fast`, then `full`, on the final HEAD; `gate_native_judge` + negative control; RESULT; `worker_handoff`.

Load and cite: `skills/enginetailor-engine-design/SKILL.md` (prefill specialization), `skills/enginetailor-acceptance/SKILL.md`
(exact vs faithful), `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`),
`skills/metal-profile-report/SKILL.md`. KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'flash attention
metal simdgroup matrix threadgroup tile' --limit 5` and `… 'sliding window attention banded kernel' --limit 5`; cite page ids.

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/prefill_attention.py`, `vendor/model_impl.py` (routing only).
- Decode, verify and the draft are byte-for-byte unchanged. No EOS, position, prompt or cell special-casing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–6. RESULT / self-check / paired protocol

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–6, with this slug, direction
`native-prefill-sliding-attention-nax`, `metric_before: 310.83`, `direction_evidence:
RESULT.md,runs/native-prefill-sliding-attention-a/r0/price.json`, the rule above vs trial 64, and the prefill
paired protocol of section 2.4 in place of section 6's decode protocol.

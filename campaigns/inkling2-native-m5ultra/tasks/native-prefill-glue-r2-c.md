---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/fused_glue.py,runs/native-prefill-glue-r2-c/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-prefill-glue-r2-c-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.5"
recipe_ids: "none"
direction_id: "native-prefill-glue-r2"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 66, tree == base 6ae0af7a, 305.91 s; exact prefill-only change): per prompt length TTFT sum <= 1.02 x R and the e100k sum <= R, every cell TPOT <= 1.005 x R. WIN = rule + suite <= 290.61 s (-5% vs R); ENABLE = rule + suite < 305.91 s"
headroom_citation: "campaigns/inkling2-native-m5ultra/planning-drafts/prefill-glue-e100k-3b7c0bc2.txt (prefill window of capture native-s4-floor-reanchor-a-e100k-1; prefill code unchanged since): e100k prefill 25.7 s = experts 7.01 + attention 6.51 + dense 4.31 + glue 3.55 s; largest glue rows prefill_mix_tail 0.45, large vs_Multiplyfloat32 calls 0.40, compiled softcapped swiglu 0.33, prefill_mix_head 0.29, attn_res_* 0.51, y*s13 bf16 multiply 0.19 s per e100k request"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 240
---

# TASK native-prefill-glue-r2-c: Stage 4 — exact fusion of the remaining e100k prefill glue (re-dispatch)

> Third dispatch of this contract. The first two agy workers never did any work (controller hook defect, fixed in
> `00d6fcd6`; gateway WAF refusing the worker directive, fixed in `e66ef1ed`). No evidence exists from them. The contract
> is unchanged apart from the slug.

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-prefill-glue-r2-c`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-prefill-glue-r2-c` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`6ae0af7a`** (`6ae0af7aa5b272b2ca75f5f40be99db060fac8fe`; tree == `50ddec91`, the Stage-4 tip after the small-kernel rungs). MTP on, DSpark depth 2, exact verify. Merge nothing.
- **Reference R:** **judge ledger trial 66** (`50ddec91`, tree == base, integrated through the pre-registered same-host rule vs trial 67): **ADMITTED 305.91 s**. `metric_before: 305.91`.
  Cells (ledger values; TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.25579 | 8.8041 |
  | e1k/o8192 | 0.27598 | 8.5224 |
  | e10k/o1024 | 1.99269 | 9.1012 |
  | e10k/o8192 | 2.01215 | 7.9562 |
  | e100k/o1024 | 25.13913 | 11.3670 |
  | e100k/o8192 | 25.15764 | 10.5181 |

- **Integration rule (pre-registered; governs `regressions`).** Exact change only (prefill chunk outputs `array_equal` to
  the base, so tokens are identical): for each prompt length the TTFT sum ≤ 1.02 × R's sum (R: e1k 0.53177 s, e10k 4.00484 s, e100k 50.29677 s) **and** the
  e100k sum ≤ R's e100k sum; every cell TPOT ≤ 1.005 × R (decode is untouched; the allowance is the host's same-tree
  TPOT spread today, trials 59/62: +0.40..+0.81%). `WIN` = rule + suite ≤ 290.61 s (−5% vs R); `ENABLE` = rule + suite
  < 305.91 s. Write `regressions: none` **only** when the rule holds.
  - **Host note (read before the full trial).** On an unchanged tree today the e100k TTFT level moved ≈ +2% within an hour
    (`campaigns/inkling2-native-m5ultra/evidence/PREREG-small-kernel-reference-20261126T0850Z.md`); R = trial 66 was itself
    measured in that slow window (e100k sum 50.297 s; the same tree's neighbours read 49.24–49.42 s). Your lever *is* TTFT,
    so your own same-session interleaved prefill A/B (base vs HEAD, A B B A A B, one process each) is the evidence the
    manager reads next to the judge; run it before the full trial and record thermal level per process.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids
  `native-prefill-glue-r2-c-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request stays queued:
  poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **No-commit outcome.** If you end without a candidate commit, the independent verifier shows RED (the gate binds the
  exact commit); that is expected, report the STOP normally.
- **Time (hard).** Wall 240 min. R0 decides by dispatch + 45 min. If nothing is committed by dispatch + 150 min, STOP
  without a trial. **Start the full trial no later than dispatch + 185 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- **Where the time is** (manager attribution of the prefill window of capture `native-s4-floor-reanchor-a-e100k-1`,
  prefill code unchanged since: `campaigns/inkling2-native-m5ultra/planning-drafts/prefill-glue-e100k-3b7c0bc2.txt`). The
  e100k prefill is 25.7 s: experts 7.01, attention 6.51, dense 4.31, **glue 3.55 s** named. The largest glue rows per
  e100k request:

  | kernel (source) | s | calls | median |
  |---|---:|---:|---:|
  | `et_inkling2_prefill_mix_tail` (`kernels.prefill_mix_tail`) | 0.453 | 2457 | 89.0 µs |
  | `vs_Multiplyfloat32` (bimodal: median 1.2 µs, mean 120 µs — find the large calls) | 0.402 | 3346 | 1.2 µs |
  | compiled softcapped swiglu (`model_impl._softcapped_swiglu`, prefill MoE) | 0.331 | 2446 | 139.5 µs |
  | `et_inkling2_prefill_mix_head` | 0.287 | 2832 | 44.9 µs |
  | `g2_Multiplybfloat16` (prefill `y * s13` post-scale before the swiglu) | 0.189 | 2243 | 86.0 µs |
  | `omlx_inkling2_attn_res_{3_1,1_4,2_1,4_1}` | 0.513 | 6081 | 76–125 µs |
  | `et_inkling2_moe_combine_sorted` | 0.152 | 2246 | 68.3 µs |
  | `gather_front` | 0.134 | 2460 | 55.6 µs |

- Most of it is **bandwidth-bound elementwise traffic on [2048 × …] FP32/BF16 tensors** (e.g. the swiglu reads the
  strided gate/up halves of `y` and writes `act`; `y * s13` is a full read + write of `y` just before it). The exact
  lever is **removing round trips**, not faster arithmetic:
  1. `y * s13` + `_softcapped_swiglu` as one kernel (same per-element expressions: the BF16 multiply rounded to BF16, then
     the FP32 chain of `_softcapped_swiglu`, same `tanh`/`sigmoid` as MLX's compiled kernel — `array_equal` decides);
     ≈ −0.2..−0.3 s;
  2. the large `vs_Multiplyfloat32` calls folded into their producer or consumer;
  3. `attn_res` for prefill rows: one threadgroup per token row is fine at 2048 rows, but check whether its sources are
     re-read across the Q queries; same arithmetic sequence per output.
- **Expected.** −0.5..−1.0 s per e100k request (e10k ≈ a tenth): suite **−0.35..−0.7%**. Decode untouched.

**Falsifiers (pre-registered).**
- **Task-level STOP (R0):** R0 prices < 0.4 s per e100k request of fusible glue, or no fused variant is `array_equal`.
- **Per rung:** not `array_equal` per call on real prefill chunks (e1k, e10k, e100k first/middle/last), or the paired e100k
  TTFT gain not positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 (≤ 45 min).** Under the lock, one e100k and one e10k prefill with a hook that keeps the inputs of the candidate
   glue calls for ≥ 3 chunks (first / middle / last; no behaviour change). Identify the large `vs_Multiplyfloat32` calls by
   shape. Model-free per candidate: dependent chain, best of ≥ 5, one command buffer; `array_equal` **before** timing.
   Write `runs/native-prefill-glue-r2-c/r0/price.json`; apply the STOP.
2. **Rungs** by price, one kill switch each (`RUNTIME_P_*`, default on when committed), prefill-only (decode and the exact
   verify byte-for-byte unchanged).
3. **Paired protocol (prefill):** one process under the lock, model + draft loaded once, MTP on; five pairs
   **AB BA AB BA AB** of e100k TTFT and e10k TTFT (one request each per arm, `mx.clear_cache()` between); every e100k pair
   positive and the median > 0; e1k TTFT within 2%; e1k TPOT/256 not worse by > 0.5%.
4. **Identity:** chunk outputs `array_equal`; tokens identical to the base on all six judge cells at full length and the
   gate prompts × 128; MTP-on == MTP-off.
5. **Same-session prefill A/B** (section 0 host note), then judge `fast`, then `full`; `gate_native_judge` + negative
   control; RESULT; `worker_handoff`.

Load and cite: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-acceptance/SKILL.md`, `skills/enginetailor-profiling/SKILL.md`. Prior art: `runs/native-prefill-glue-b/RESULT.md`
(Stage 2, the first prefill glue round and its exactness method).

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/model_impl.py`, `vendor/fused_glue.py`.
- Decode, exact verify and the draft byte-for-byte unchanged. No EOS, position, prompt or cell special-casing. No
  arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–5. RESULT / self-check

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–5, with this slug, direction
`native-prefill-glue-r2`, `metric_before: 305.91`, `direction_evidence:
RESULT.md,runs/native-prefill-glue-r2-c/r0/price.json`, the rule above vs trial 66, and the prefill paired protocol of
section 2.3 in place of the decode protocol.

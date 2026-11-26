---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/mtp_draft.py,enginetailor/models/inkling2/vendor/model_impl.py,runs/native-mtp-depth-resweep-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-mtp-depth-resweep-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: "none"
direction_id: "native-mtp-depth-resweep"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 69, tree == base dd4cfdf3, 304.46 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 289.24 s (-5% vs R); ENABLE = integration rule holds and suite < 304.46 s"
headroom_citation: "manager capture manager-s4-tip-dd4cfdf3-e1k-2 (tip dd4cfdf3, 204,487 named rows): e1k verify cycle 15.78 ms untraced (seed 16.70 ms), tokens per cycle 1.832 (e1k) / 2.033 (e100k) at depth 2; runs/native-s4-floor-reanchor-a/RESULT.md R6g per-row costs (experts +4.3 distinct per visit x 2.54 us x 44 = +0.48 ms, Markov step +0.10 ms) vs a ~1.26 ms (e1k) / ~1.74 ms (e100k) break-even at +8% tokens per cycle"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 180
---

# TASK native-mtp-depth-resweep-a: Stage 4 — re-sweep the DSpark draft depth on the much cheaper verify (exact)

**Flow:** `ralph_loop`. Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-mtp-depth-resweep-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-mtp-depth-resweep-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`dd4cfdf3`** (`dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`; tree == judged `07231829`). MTP on, DSpark depth 2
  (`native.RUNTIME_MTP_DEPTH = 2`; `draft.depth = block_size − 1 = 7` is the maximum). The verify is exact: every verify
  row is bit-equal to the 1-row decode step, so the generated tokens are **identical at every depth** and MTP-on == MTP-off.
  Merge nothing.
- **Reference R:** **judge ledger trial 69** (`07231829`, tree == base, today): **ADMITTED 304.46 s**.
  `metric_before: 304.46`. Cells (ledger values; TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.24922 | 8.7948 |
  | e1k/o8192 | 0.26904 | 8.5232 |
  | e10k/o1024 | 1.93452 | 9.0882 |
  | e10k/o8192 | 1.95189 | 7.9502 |
  | e100k/o1024 | 24.54314 | 11.3756 |
  | e100k/o8192 | 24.55320 | 10.5106 |

- **Integration rule (pre-registered; governs `regressions`).** For each prompt length the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (R: e1k 0.51826 s, e10k 3.88640 s, e100k 49.09635 s), and
  **every cell TPOT** ≤ R. `WIN` needs the rule and suite ≤ 289.24 s (−5% vs R); `ENABLE` needs the rule and suite
  < 304.46 s. Write `regressions: none` **only** when the rule holds.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-mtp-depth-resweep-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request stays queued:
  poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **No-commit outcome.** If you end without a candidate commit, the independent verifier shows RED (the gate binds the
  exact commit); that is expected, report the STOP normally.
- **Time (hard).** Wall 180 min. R0 decides by dispatch + 60 min. If nothing is committed by dispatch + 110 min, STOP
  without a trial. **Start the full trial no later than dispatch + 125 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- Since depth 2 was chosen (Stage 2), the verify cycle got much cheaper: e1k **15.78 ms** untraced at this tip (manager
  capture `manager-s4-tip-dd4cfdf3-e1k-2`), and several per-row costs dropped (lm_head now a q8 certified screen; verify
  attention, loop-mix, attn_res, router cut). Tokens per cycle at depth 2: e1k 1.832, e100k 2.033.
- **Cost of one more verify row + draft step (forecasts disagree, which is why this is measured):** Stage-3 forecast
  +2.4 ms per e1k cycle (+30% unique experts); Stage-4 T1's per-row fit (`runs/native-s4-floor-reanchor-a/RESULT.md` R6g:
  experts ≈ 26.1 + 1.87 µs per distinct expert (w13) and 31.5 + 0.67 µs (w2) per visit, i.e. +4.3 distinct experts per
  visit ≈ +0.48 ms; one more Markov step ≈ +0.10 ms; dense/lm_head weight-bound so ≈ flat) gives ≈ +0.8 ms plus attention.
- **Break-even:** with +8% tokens per cycle (Stage-3's depth-3 estimate), ≈ 1.26 ms at e1k and ≈ 1.74 ms at e100k (cycle
  21.8 ms, where verify attention streams each KV block once for all rows). So depth 3 plausibly wins at e100k and may win at
  e1k. **Expected −1..−3% suite**, token-identical.

**Falsifiers (pre-registered).**
- **R0 STOP:** no depth in {3, 4} (uniformly, or under the one-threshold policy of section 2.2) predicts a suite gain
  ≥ 0.5% over depth 2 from the R0 measurements.
- **Per rung:** tokens differ from depth 2 on any measured run, or the paired TPOT gain (section 2.3) is not positive in
  every pair where the new depth applies → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 — price (≤ 60 min), one process under the lock, model + draft loaded once, MTP on, judge call shape
   (`prefill_step=2048`, judge warm-up).** For d ∈ {2, 3, 4} on each judge prompt (e1k, e10k, e100k at o1024, full length):
   steady-state cycle ms (median, skip the first 3 cycles), tokens per cycle, TPOT, and the token sequence (must be
   identical across d). Order the 9 runs per repeat as d = 2 3 4 4 3 2 (two repeats). Additionally e1k/o8192 at d = 2 and
   d* (the best uniform depth), one run each, to check that o1024 acceptance carries to full length. Predict each judge
   cell's TPOT at d from (cycle ms ÷ tokens per cycle), using the same prompt's o1024 numbers for its o8192 cell (and the
   e1k/o8192 check as the bias estimate). Write `runs/native-mtp-depth-resweep-a/r0/price.json`; apply the R0 STOP.
2. **Policy.** Prefer one uniform depth d*. A **single** KV-length threshold (depth d_short below it, d_long at or above
   it) is allowed only if the best uniform depth loses ≥ 0.5% of decode time at some prompt length; the threshold is then
   fixed in R0 at the geometric midpoint between the two measured context lengths it separates, written down before R1,
   and justified by the measured per-row cost (not by acceptance on a single prompt). No other per-prompt or per-cell
   special-casing. Implement as `native.RUNTIME_MTP_DEPTH` (and, if used, `RUNTIME_MTP_DEPTH_LONG` +
   `RUNTIME_MTP_DEPTH_KV_THRESHOLD`), default on; depth 2 everywhere = rollback.
3. **Paired protocol (pre-registered):** one process under the lock; five pairs **AB BA AB BA AB**, A = depth 2, B = the
   committed policy; full-length **e1k/o1024** and **e100k/o1024** TPOT (plus e10k/o1024 if the policy differs there).
   Pass: every pair positive at every length where B's depth differs from 2, median > 0, TTFT within 1%, tokens identical.
   No dropped pairs, no re-runs, no optional stopping.
4. **Identity:** six judge cells at full length + 3 gate prompts × 128, tokens identical to the base; MTP-on == MTP-off.
5. Judge `fast`, then `full`, on HEAD; `gate_native_judge` + negative control; RESULT; `worker_handoff`.

Load and cite: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/enginetailor-acceptance/SKILL.md`,
`skills/enginetailor-profiling/SKILL.md`. Prior art: Stage-2 depth runs (`runs/native-mtp-verify-envelope-a/RESULT.md`),
Stage-3 draft-cost units (`runs/native-mtp-draft-cost-a/RESULT.md`, `runs/native-mtp-draft-cost-b/RESULT.md`: 256-token
acceptance gains did not carry to full length — hence full-length runs here).

## 3. Boundaries

- **Scope:** `native.py` (depth policy), `vendor/mtp_draft.py` and `vendor/model_impl.py` only if a depth > 2 needs a
  shape the code does not yet handle. Prefill and the verify arithmetic unchanged. Outputs token-identical to the base.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–5. RESULT / self-check

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–5, with this slug, direction
`native-mtp-depth-resweep`, `metric_before: 304.46`, `direction_evidence:
RESULT.md,runs/native-mtp-depth-resweep-a/r0/price.json`, the rule vs trial 69, and the paired protocol of section 2.3.

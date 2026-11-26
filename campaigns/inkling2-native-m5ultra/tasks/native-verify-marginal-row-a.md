---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-marginal-row-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-marginal-row-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.5"
recipe_ids: "none"
direction_id: "native-verify-marginal-row"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 69, tree == base dd4cfdf3, 304.46 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 289.24 s (-5% vs R); ENABLE = integration rule holds and suite < 304.46 s"
headroom_citation: "runs/native-mtp-depth-resweep-a/RESULT.md per-row price at full length on dd4cfdf3: d2->d3 delta cycle +1.922 / +2.091 / +2.576 ms (e1k / e10k / e100k), of which build+encode +1.715 / +1.847 / +2.323 ms and GPU tail +0.17..+0.20 ms; every verify row runs its own copy of the 1-row decode work; ~12% of the cycle per row; 1 ms per e1k cycle = 14.96 suite s"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 270
---

# TASK native-verify-marginal-row-a: Stage 4 — why one more verify row costs ~2 ms, and cut it (exact)

**Flow:** `ralph_loop`. Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-marginal-row-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-marginal-row-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`dd4cfdf3`** (`dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`; tree == judged `07231829`). MTP on, DSpark depth 2. The verify is exact: every verify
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
  `native-verify-marginal-row-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request stays queued:
  poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **No-commit outcome.** If you end without a candidate commit, the independent verifier shows RED (the gate binds the
  exact commit); that is expected, report the STOP normally.
- **Time (hard).** Wall 270 min. R0 decides by dispatch + 60 min. If nothing is committed by dispatch + 170 min, STOP
  without a trial. **Start the full trial no later than dispatch + 210 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager, from `runs/native-mtp-depth-resweep-a/RESULT.md`)

- Measured at full length on this base (two repeats within 0.4%): going from depth 2 (L = 3 verify rows) to depth 3
  (L = 4) adds **+1.92 / +2.09 / +2.58 ms per cycle** at e1k / e10k / e100k — about 12% of the cycle per row. Of that,
  build+encode grows +1.72 / +1.85 / +2.32 ms and the GPU tail after the last submit only +0.17..+0.20 ms. The cycle is
  GPU-busy ≈ 94% during build (Stage-3 unit 5, Stage-4 T1), so host build and GPU work grow together.
- The GPU-side per-row costs T1 priced (experts +4.3 distinct per visit ≈ 0.48 ms, Markov step ≈ 0.10 ms, draft head)
  explain well under half of it. **What else scales with L is unknown** — that is R0's job. Candidates in the exact verify
  path: per-row Python loops building per-row primitives (slices, `mx.contiguous` copies, concatenations around the
  multi-row kernels), per-row calls kept for bit-equality where a multi-row bit-equal kernel exists or can be written (as
  `multirow_gemv`, `xattn` rows-in-threadgroup and `wide_gemv` already did), per-row draft-state queue/rollback work, and
  the per-row parts of the lm_head screen.
- **Lever:** replace the largest per-row sets with multi-row forms whose every row stays bit-equal to the 1-row step
  (same per-row arithmetic sequence, same reduction order). Removing them for rows 2..L also makes the depth-2 cycle
  cheaper. **Expected −0.5..−1.5 ms per depth-2 cycle, suite −2.5..−7%**, token-identical. A cheaper marginal row may also
  move depth 3 across break-even (reopen trigger of `native-mtp-depth-resweep`) — handled in rung D.

**Falsifiers (pre-registered).**
- **R0 STOP:** the census + capture attributes < 0.5 ms per depth-2 cycle to removable per-row work, or no multi-row
  replacement of a top item is `array_equal`.
- **Per rung:** not `array_equal` per call (decode + verify, every visit type), logits / taps / KV / conv state not bit-equal
  for full verify cycles, or the paired full-length TPOT gain not positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 — what scales with L (≤ 60 min).**
   - **Census (host-only, `mx.export_to_dot` before eval):** one exact verify forward at L = 2, 3, 4 (and the 1-row decode
     step), primitives by type **and by source site** (Stage-3 unit 3's tool
     `runs/native-verify-glue-fusion-exact-a/evidence/r0/census.py` is prior art). Report Δprimitives per added row by
     site, and host build time per site if you can (e.g. `time.perf_counter` around the per-row loops).
   - **GPU comparison:** commit a probe with `RUNTIME_MTP_DEPTH = 3` on a scratch branch (never the candidate) and request
     one e1k capture of it and of the base through the capture service (`orchestrate/metal_capture_service.py request …
     --cells e1k --tokens 256 --time-limit 240 --wait --timeout 1500`; re-request once if `metal-shader-profiler-intervals`
     has 0 rows). Per kernel family: dispatches and GPU ms per cycle at depth 2 vs 3. Remember Stage-4 T2's lesson: some
     dispatches go unrecorded by the shader table — reconcile per family against the census counts.
   - Write `runs/native-verify-marginal-row-a/r0/price.json`: the marginal row split into (host build, GPU by family,
     unattributed), the removable part, and the rung plan; apply the R0 STOP.
2. **Rungs** in price order, one `RUNTIME_*` kill switch each (default on when committed), exact by construction, the same
   change on the 1-row decode only if it is the same code path (the decode must stay bit-equal to itself), prefill
   byte-for-byte unchanged. Each: `array_equal` per call, full-cycle state bit-equal, then the paired protocol
   (section 2.4); **commit on pass**.
3. **Rung D — depth re-decision on the final kernels.** Re-measure depths 1, 2, 3 at full length on e1k / e10k / e100k
   o1024 exactly as `native-mtp-depth-resweep-a` R0 did (order 2 3 1 1 3 2 per repeat, two repeats, tokens identical).
   Switch the default only if a uniform depth predicts ≥ 0.3% suite gain **and** no prompt length's predicted TPOT is
   worse than depth 2's; then it is a rung with the paired protocol. Otherwise depth 2 stays.
4. **Paired protocol (per rung, pre-registered):** one process under the lock, model + draft loaded once, MTP on; five
   pairs **AB BA AB BA AB** of full-length **e1k/o1024** and **e100k/o1024** TPOT (A = this rung off, earlier rungs on).
   Pass: every pair positive at both lengths, median > 0, TTFT within 1%, tokens identical. No dropped pairs, no re-runs,
   no optional stopping.
5. **Identity:** six judge cells at full length + 3 gate prompts × 128, tokens identical to the base; MTP-on == MTP-off.
6. Judge `fast`, then `full`, on HEAD; `gate_native_judge` + negative control; RESULT; `worker_handoff`.

Load and cite: `skills/enginetailor-launch-graph/SKILL.md` (host build vs GPU), `skills/enginetailor-measurement-design/SKILL.md`
(+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`,
`skills/enginetailor-engine-design/SKILL.md`. Prior art: `runs/native-mtp-exact-verify-a/RESULT.md` (why each row is a 1-row
copy), `runs/native-verify-glue-fusion-exact-{a,b}/RESULT.md` (exact multi-row merges and their census),
`runs/native-verify-attention-exact-a/RESULT.md` (rows in one threadgroup), `runs/native-mtp-depth-resweep-a/RESULT.md`.

## 3. Boundaries

- **Scope:** `native.py`, `vendor/model_impl.py`, `vendor/kernels.py`, `vendor/fused_glue.py`, `vendor/mtp_draft.py`.
  Prefill byte-for-byte unchanged. Outputs token-identical to the base; MTP-on identical to MTP-off. No EOS, position,
  prompt or cell special-casing. No arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–5. RESULT / self-check

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–5, with this slug, direction
`native-verify-marginal-row`, `metric_before: 304.46`, `direction_evidence:
RESULT.md,runs/native-verify-marginal-row-a/r0/price.json`, the rule vs trial 69, and the paired protocol of section 2.4.

---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 40
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/prefill_attention.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-attention-exact-confirm/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-attention-exact-confirm-none --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.7"
recipe_ids: "decode-attention-at-floor-plus-math,attention-effective-tflops-prices-the-kernel-route"
direction_id: "native-verify-attention-exact"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "ENABLE = an ADMITTED full-tier native judge trial on the exact candidate commit: semantic PASS, 0 garbled, no cell TTFT regression > 2% vs the oMLX MTP-off baseline, suite gain > 3% vs the oMLX MTP-off baseline; cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "native judge ledger trial 36 (full, 9207350d74f9137e953ec6af167d450171de0728, task native-verify-attention-exact-a): ADMITTED 431.88 s; same-host reference trial 38 (full, af5b9d2a, native-final-qualification-s2b) ADMITTED 461.67 s; pre-registered drift rule result campaigns/inkling2-native-m5ultra/evidence/prereg-verify-attention-result-trial38.json = INTEGRATE"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 30
---

# TASK native-verify-attention-exact-confirm: integrate the judge-admitted commit 9207350d (no new trial)

A **confirmation task**. You write no source, load no model and **submit no judge request**. You apply a pre-registered rule
mechanically to existing trusted evidence and hand off.

## 0. Why

Read, in `/Users/infini-studio/Research/EngineTailor-internal/campaigns/inkling2-native-m5ultra/evidence/`:
- `PREREG-verify-attention-drift-20261125T0410Z.md`: the rule, its erratum, amendment 2 and its **Result** section;
- `PREREG-verify-attention-drift-reading-20261125T0428Z.md`: how the rule is read.

In short:
- Task `native-verify-attention-exact-a` produced commit `9207350d74f9137e953ec6af167d450171de0728`. The native judge's full
  trial **36** ADMITTED it at 431.88 s, and independent verification was ALL GREEN.
- It was archived because its regression reading against trial 34 was a cross-time comparison.
- The pre-registered same-host test uses R = trial **38**: `af5b9d2a`, the unchanged tip, ADMITTED 461.67 s. Its result is
  INTEGRATE.

## 1. Steps

1. `git merge --ff-only 9207350d74f9137e953ec6af167d450171de0728`. The commit descends from your base `af5b9d2a`. Then
   `git rev-parse HEAD` must print exactly that commit. **Commit nothing.**
2. Copy the ledger rows of trials **34, 36 and 38** from `~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl` (by
   the `trial` field) to `runs/native-verify-attention-exact-confirm/judge-rows.json`. Check:
   - trial 34's `candidate_commit` starts with `9adf985b`, a tree equal to `af5b9d2a`;
   - trial 36's is `9207350d…`, with `verdict: ADMITTED`;
   - trial 38's is `af5b9d2a…`, with `verdict: ADMITTED` and status `measured`.
3. **Apply the pre-registered rule** with your own short script, and save its output to `runs/native-verify-attention-exact-confirm/regression-check.txt`.
   - Inputs: `~/Research/inkling2-native-judge-evidence/trials/<id>/e2e.json`, field `summary[cell]`. Use C =
     `native-verify-attention-exact-a-full-1` and R = `native-final-qualification-s2b-1`.
   - Usability: R must be measured and ADMITTED, and R's suite must be within 3% of 453.10 s.
   - Per cell, with medians of `ttft_s_samples` and `tpot_ms_samples`:
     - T: TTFT(C) ≤ 1.02 × TTFT(R);
     - P: TPOT(C) ≤ TPOT(R).
   - Also print each cell's TTFT change of C vs the oMLX MTP-off baseline, from trial 36's comparison or `cell_changes`.
     Every change must be ≤ +2%.
   - Cross-check your numbers against
     `/Users/infini-studio/Research/EngineTailor-internal/campaigns/inkling2-native-m5ultra/evidence/prereg-verify-attention-result-trial38.json`.
     They must agree to 0.01%.
   - `regressions: none` **iff** R is usable, T and P hold in all 6 cells, and every TTFT change vs oMLX is ≤ +2%. Otherwise
     list the failing cells in the body; the verdict is STOP.
4. Run the registered gate and its control, and save the output to `runs/native-verify-attention-exact-confirm/gate.txt`:

```bash
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control
```

5. Write RESULT.md (section 2), check the front matter, and hand off.

## 2. RESULT.md

| condition | verdict | gate | default_on | win_bar_met | strategic_merge |
|---|---|---|---|---|---|
| gate PASS, control PASS, `regressions: none`, trial 36 suite ≤ 430.45 s | `WIN` | PASS | true | true | false |
| gate PASS, control PASS, `regressions: none`, otherwise | `ENABLE` | PASS | true | false | true |
| anything else | `STOP` | FAIL | false | false | false |

The WIN bar is unit 8's own: 0.95 × trial 34. It is unchanged.

- `metric_name: suite_request_latency_s`, `metric_before: 453.10` (trial 34), `metric_after: 431.88` (trial 36),
  `metric_direction: lower`, `metric_level: L2`.
- `recipe_outcomes: decode-attention-at-floor-plus-math=NOT_APPLICABLE;attention-effective-tflops-prices-the-kernel-route=NOT_APPLICABLE`
- `direction_id: native-verify-attention-exact`:
  - on WIN or ENABLE: `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`;
  - otherwise: `TESTED_STOP`, `MEASURED_STOP`.
- `direction_evidence: RESULT.md,runs/native-verify-attention-exact-confirm/judge-rows.json,runs/native-verify-attention-exact-confirm/regression-check.txt,runs/native-verify-attention-exact-confirm/gate.txt`
- The `regressions:` value is exactly `none` when the rule passes. Never put free text in that field; explanations go in the
  body.
- The ENABLE sentence: integrates the exact L-rows-per-threadgroup verify attention, with outputs text-equal to trial 34. It
  is judged at 6.45% below the same-host reference.
- Body:
  - the per-cell table;
  - the gate and control output;
  - the evidence paths;
  - the skills used (`skills/enginetailor-acceptance/SKILL.md`).

Front-matter check, then the marker, then the handoff:

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','regressions','recipe_outcomes','direction_id','direction_outcome')]; assert all(d.get(k) for k in ('slug','verdict','recipe_outcomes','direction_outcome')), 'FRONT MATTER BROKEN'"
```

Then append `TASK-DONE native-verify-attention-exact-confirm` as the last line and run `python -m orchestrate.campaign.worker_handoff --slug native-verify-attention-exact-confirm`. Leave
RESULT.md and `runs/**` untracked.

## 3. Boundaries

- No source edits, no commits, no model loads and **no judge requests**.
- Never start `omlx-server`. No installs, no remote pushes, no sudo. Never print credentials.
- Never edit protected files.

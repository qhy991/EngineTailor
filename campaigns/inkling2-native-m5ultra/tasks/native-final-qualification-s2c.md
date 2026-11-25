---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 60
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-final-qualification-s2c-1 --candidate e02a1307ba8f5c3a05f3eb4457152f2e6608d42a --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-final-qualification-s2"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Final qualification (read-only, archive_only): GATE PASS = an ADMITTED full-tier native judge trial on the exact integration tip e02a1307ba8f5c3a05f3eb4457152f2e6608d42a (judge admission: semantic PASS, 0 garbled, every cell TTFT <= 2% above the oMLX MTP-off baseline, suite gain > 3%, i.e. suite < 682.67 s) restated by gate_native_judge; verdict STOP (no source change), gate PASS"
headroom_citation: "judge ledger trial 36 (full, 9207350d, tree == new Stage-2 integration tip e02a1307) ADMITTED 431.88 s (-38.63% vs oMLX MTP-off); trial 38 (full, af5b9d2a, previous tip, same host) ADMITTED 461.67 s; integration by the pre-registered drift rule evidence/prereg-verify-attention-result-trial38.json; owner continuation OWNER-AUTHORIZATION-20261124-continuation-24h-stage2.md (final reserve)"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 75
---

# TASK native-final-qualification-s2c: read-only exact-tip final qualification of the Stage-2 tip e02a1307

This is a **read-only measurement task** (`change_class: measurement`, `integration_policy: archive_only`).
- You write no source, make no commit and load no model.
- You request **one** full native-judge trial on the exact Stage-2 integration tip and report it.
- Flow: `ralph_loop`.

**Hard time box:** 75 min wall.
- Submit the judge request **within 10 minutes of dispatch**. A full trial takes ≈ 30-35 min.
- Write RESULT and hand off as soon as it returns.

## 0. Why

The owner's continuation authorization (`campaigns/inkling2-native-m5ultra/OWNER-AUTHORIZATION-20261124-continuation-24h-stage2.md`)
reserves the end of Stage 2 for an exact-tip final qualification. `promote-target` needs this task to be:
- read-only;
- archive-only;
- full coverage;
- started from the exact tip;
- independently verified and archived.

The tip is **`e02a1307ba8f5c3a05f3eb4457152f2e6608d42a`** (`integrate native-verify-attention-exact-confirm [ENABLE]`). Its tree is
byte-identical to `9207350d`, which ledger trial 36 ADMITTED at **431.88 s**. The previous tip `af5b9d2a` was
ADMITTED at 461.67 s by trial 38 on this host.

The pre-registered drift test is closed (INTEGRATE). Nothing in this task applies a rule beyond judge admission.

## 1. Steps

1. **Check the base.** `git rev-parse HEAD` must print `e02a1307ba8f5c3a05f3eb4457152f2e6608d42a`. Merge nothing, commit
   nothing, edit no tracked file.
2. **Host precheck,** without the Metal lock.
   - Record `vm_stat`, `sysctl vm.swapusage`, `memory_pressure | tail -1`, and the top 10 processes by RSS.
   - Confirm no other model process is running.
   - Free + inactive + speculative must be ≥ 85 GB, and no worker model process may have exited in the last 5 min (trial 37 aborted on machine swap after starting at 63 GB free; trial 38 ran clean after this check). Otherwise wait in 60 s steps, at most 15 min. Never kill a process.
   - Write it to `runs/native-final-qualification-s2c/host-precheck.txt`.
3. **One full trial,** in the foreground:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native \
  request --id native-final-qualification-s2c-1 --candidate e02a1307ba8f5c3a05f3eb4457152f2e6608d42a --tier full --wait
```

4. **Record the ledger rows.** Copy this trial's ledger row and the rows of trials 36 and 38 to
   `runs/native-final-qualification-s2c/judge-rows.json`. Then write a per-cell table to
   `runs/native-final-qualification-s2c/drift.txt`, using TTFT medians of `ttft_s_samples` and TPOT:
   - this trial vs trial 36 (same tree), in %;
   - this trial vs trial 38 (previous tip, same host), in %.
5. **Gate.** Run `gate_native_judge` and its negative control, and save the output to `runs/native-final-qualification-s2c/gate.txt`:

```bash
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control
```

6. Write RESULT.md, check its front matter, and hand off.

## 2. RESULT.md

**Front matter, exactly:**
- `slug: native-final-qualification-s2c`
- `verdict: STOP` (read-only)
- `gate:` PASS only if the trial is ADMITTED **and** GATE PASS **and** CONTROL PASS; else FAIL
- `default_on: false`, `win_bar_met: false`, `strategic_merge: false`
- `regressions: none`, or the cells whose TTFT vs the oMLX baseline is > +2%
- `metric_name: suite_request_latency_s`, `metric_before: 703.78`, `metric_after: <this trial's suite>`,
  `metric_direction: lower`, `metric_level: L2`
- `recipe_outcomes: none`
- `direction_id: native-final-qualification-s2`, `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`
- `direction_reason:` one sentence: verdict, suite, and and the suite change vs trial 36 on the same tree
- `direction_evidence: RESULT.md,runs/native-final-qualification-s2c/judge-rows.json,runs/native-final-qualification-s2c/gate.txt`
- `summary:` one line

**Body:**
- the host pre/post check;
- the judge row per cell and per arm;
- the drift table;
- the gate and control output.

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','regressions','recipe_outcomes','direction_id','direction_outcome')]; assert all(d.get(k) for k in ('slug','verdict','gate','direction_outcome')), 'FRONT MATTER BROKEN'"
```

Then append `TASK-DONE native-final-qualification-s2c` as the last line and run
`python -m orchestrate.campaign.worker_handoff --slug native-final-qualification-s2c`. Leave RESULT.md and `runs/**` untracked.

## 3. Boundaries

- No source edits, no commits, no model loads, no second judge request.
- Never start `omlx-server`. No installs, no pushes, no sudo. Never print credentials. Never edit protected files.

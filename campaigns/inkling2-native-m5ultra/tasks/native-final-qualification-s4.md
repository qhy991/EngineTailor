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
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-final-qualification-s4-1 --candidate dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-final-qualification-s4"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Final qualification (read-only, archive_only): GATE PASS = an ADMITTED full-tier native judge trial on the exact Stage-4 integration tip dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d (judge admission: semantic PASS, 0 garbled, every cell TTFT <= 2% above the oMLX MTP-off baseline, suite gain > 3%) restated by gate_native_judge, plus CONTROL PASS; at most two requests, the second only on NO_RESULT"
headroom_citation: "judge ledger trials 69 (full, 07231829, tree == Stage-4 tip dd4cfdf3) ADMITTED 304.46 s and 70 (full, dd4cfdf3, read-only calibration native-s4-attainable-roofline-a) ADMITTED 304.05 s; previous tip trial 66 (50ddec91) ADMITTED 305.91 s; owner authorization OWNER-AUTHORIZATION-20261126-continuation-24h-stage4.md (closure: exact-tip final qualification, promote-target --dry-run, frontier synthesis, stop-early)"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 110
---

# TASK native-final-qualification-s4: read-only exact-tip final qualification of the Stage-4 tip dd4cfdf3

This is a **read-only measurement task** (`change_class: measurement`, `integration_policy: archive_only`).
- You write no source, make no commit and load no model.
- You request a full native-judge trial on the exact Stage-3 integration tip and report it.
- Flow: `ralph_loop`.

**Hard time box: 110 min wall.**
- Submit the first judge request **within 10 minutes of dispatch**. A full trial takes ≈ 30–35 min.
- Write RESULT and hand off as soon as the deciding trial returns.

## 0. Why

The owner's Stage-4 authorization (`campaigns/inkling2-native-m5ultra/OWNER-AUTHORIZATION-20261126-continuation-24h-stage4.md`)
reserves the end of the stage for an exact-tip final qualification. `promote-target` needs a task that is:
- read-only;
- archive-only;
- full coverage;
- started from the exact tip;
- independently verified and archived.

The judge gate binds the exact commit, so the integration tip needs its own trial:
- The tip is **`dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`**. Its tree is byte-identical to `07231829`, which ledger trial **69** ADMITTED at
  **304.46 s**; trial **70** (the read-only calibration `native-s4-attainable-roofline-a`) ADMITTED this exact commit at
  **304.05 s**.
- The previous tip (`6ae0af7a`, tree `50ddec91`) was ADMITTED by trial 66 at 305.91 s.

**Two attempts at most (owner budget).**
- Make a second request (`native-final-qualification-s4-2`) **only** if the first returns **no measurement**: receipt status not `done`, or ledger
  `status` not `measured` (`memory_abort`, `error`, `timeout`, `refused`).
- **Never** make a second request after a measured verdict, whatever it is: ADMITTED, REJECTED or anything else.
- A measured REJECTED stands as a finding, with gate FAIL.
- Since main `cc3b5875` the judge settles memory between its arms. Trials 41–70 all settled cleanly.

## 1. Steps

1. **Check the base.** `git rev-parse HEAD` must print `dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`. Merge nothing, commit nothing, edit no tracked file.
2. **Host precheck,** without the Metal lock.
   - Record `vm_stat`, `sysctl vm.swapusage`, `memory_pressure | tail -1`, and the top 10 processes by RSS.
   - "Pages free" must be ≥ 40 GB, and no model process may be alive (`native_e2e`, `native_gate`, `native_semantic`,
     `inkling2_capture_driver`). If `ps` is denied, check that the capture service's `status.json` has `current: null`.
   - Otherwise wait in 60 s steps, at most 15 min. Never kill a process.
   - Write it to `runs/native-final-qualification-s4/host-precheck.txt`.
3. **Full trial,** in the foreground:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native \
  request --id native-final-qualification-s4-1 --candidate dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d --tier full --wait
```

   Make the second request (`--id native-final-qualification-s4-2`) only under the rule in section 0. Wait ≥ 3 min and repeat the precheck first.
4. **Record the ledger rows.** Copy this task's ledger row(s) and the rows of trials 69, 70 and 66 to
   `runs/native-final-qualification-s4/judge-rows.json`. Write a per-cell table to `runs/native-final-qualification-s4/drift.txt`, using TTFT medians of `ttft_s_samples` and
   TPOT:
   - the deciding trial vs trials 69 and 70 (same tree), in %;
   - the deciding trial vs trial 66 (previous tip), in %.
5. **Gate.** Run `gate_native_judge` and its negative control, and save the output to `runs/native-final-qualification-s4/gate.txt`. Use the control
   checkout's module path below (the trusted entry).

```bash
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control
```

6. Write RESULT.md, check its front matter, and hand off.

## 2. RESULT.md

**Front matter, exactly:**
- `slug: native-final-qualification-s4`
- `verdict: STOP` (read-only)
- `gate:` PASS only if the deciding trial is ADMITTED **and** GATE PASS **and** CONTROL PASS; otherwise FAIL
- `default_on: false`, `win_bar_met: false`, `strategic_merge: false`
- `regressions: none`, or the cells whose TTFT vs the oMLX baseline is > +2%
- `metric_name: suite_request_latency_s`, `metric_before: 703.78`, `metric_after: <the deciding trial's suite>`,
  `metric_direction: lower`, `metric_level: L2`
- `recipe_outcomes: none`
- `direction_id: native-final-qualification-s4`, `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`
- `direction_reason:` one sentence: verdict, suite, and the change vs trials 69 / 70 on the same tree
- `direction_evidence: RESULT.md,runs/native-final-qualification-s4/judge-rows.json,runs/native-final-qualification-s4/gate.txt`
- `summary:` one line

**Body:**
- the host pre/post check;
- each request's receipt;
- the judge row per cell and per arm, including each arm's settle record;
- the drift table;
- the gate and control output.

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','regressions','recipe_outcomes','direction_id','direction_outcome')]; assert all(d.get(k) for k in ('slug','verdict','gate','direction_outcome')), 'FRONT MATTER BROKEN'"
```

Then append `TASK-DONE native-final-qualification-s4` as the last line and run: python -m orchestrate.campaign.worker_handoff --slug native-final-qualification-s4 Leave
RESULT.md and `runs/**` untracked.

## 3. Boundaries

- No source edits, no commits, no model loads. No judge request beyond the rule in section 0.
- Never start `omlx-server`. No installs, no pushes, no sudo. Never print credentials. Never edit protected files.

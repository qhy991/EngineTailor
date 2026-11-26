---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 40
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-small-kernel-latency-confirm/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-small-kernel-latency-confirm-none --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: "none"
direction_id: "native-verify-small-kernel-latency"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "ENABLE = an ADMITTED full-tier native judge trial on the exact candidate commit (trial 66: semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it) AND the pre-registered same-host rule of evidence/PREREG-small-kernel-reference-20261126T0850Z.md (per prompt length TTFT sum(66) <= 1.02 x R', every cell TPOT(66) <= R', R' = round manager-ref-8b5661da-1) holds as computed by the committed evidence/prereg-small-kernel-apply.py; WIN bar of the original task (<= 295.29 s) unchanged and not met"
headroom_citation: "native judge ledger trial 66 (full, 50ddec91, task native-verify-small-kernel-latency-b): ADMITTED 305.91 s, -1.58% vs trial 64, every cell TPOT -1.74..-3.11%; same-host reference R' (round manager-ref-8b5661da-1, tip 8b5661da); pre-registered rule and script committed 3532f741 before R' existed"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 30
---

# TASK native-verify-small-kernel-latency-confirm: integrate the judge-admitted commit 50ddec91 (no new trial)

This is a **confirmation task**. You write no source, load no model and **submit no judge request**. You apply a
pre-registered rule mechanically to existing trusted evidence, then hand off.

## 0. Why

Read these files in `/Users/infini-studio/Research/EngineTailor-internal/campaigns/inkling2-native-m5ultra/evidence/`:
- `PREREG-small-kernel-reference-20261126T0850Z.md`: the rule, written and committed (`3532f741`) before the reference
  existed;
- `prereg-small-kernel-apply.py`: the committed script that applies it;
- `prereg-small-kernel-result.json`: the manager's output from that script.

In short:
- Task `native-verify-small-kernel-latency-b` produced commit `50ddec91b9845aae143f5b2fa3e40d31bcb95009` (three exact small-kernel rungs:
  `RUNTIME_V_LM_PERM`, `RUNTIME_V_ATTNRES_REGS`, `RUNTIME_V_ROUTER_W16`; token-identical). Native-judge full trial **66**
  ADMITTED it at 305.91 s, and independent verification was ALL GREEN.
- It was archived because its e100k TTFT sum read 1.0214 x its reference (trial 64) against a 1.02 bar; the diff does not
  reach the judged prefill, and a same-session A/B put the unchanged base at the same e100k TTFT.
- The pre-registered same-host test re-measures the reference once (`manager-ref-8b5661da-1`, tip `8b5661da`) and keeps the
  same thresholds.

## 1. Steps

1. Run `git merge --ff-only 50ddec91b9845aae143f5b2fa3e40d31bcb95009`. The commit descends from your base `8b5661da`. Then `git rev-parse HEAD` must
   print exactly that commit. **Commit nothing.**
2. Run the committed script and save its output:

   ```bash
   python3 -I /Users/infini-studio/Research/EngineTailor-internal/campaigns/inkling2-native-m5ultra/evidence/prereg-small-kernel-apply.py runs/native-verify-small-kernel-latency-confirm/regression-check.json
   ```

   - Its `decision` must equal the one in `evidence/prereg-small-kernel-result.json`, and every number must agree to 0.01%.
   - Also copy the ledger rows of trials **64**, **66** and the R' trial (round `manager-ref-8b5661da-1`) from
     `~/Research/inkling2-native-judge-evidence/ledger/trials.jsonl` to `runs/native-verify-small-kernel-latency-confirm/judge-rows.json`.
3. Run the registered gate and its control, and save the output to `runs/native-verify-small-kernel-latency-confirm/gate.txt`:

```bash
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control
```

4. Write RESULT.md (section 2), check the front matter, and hand off.

## 2. RESULT.md

| condition | verdict | gate | default_on | win_bar_met | strategic_merge |
|---|---|---|---|---|---|
| gate PASS, control PASS, script decision `INTEGRATE 50ddec91` (agreeing with the manager's result) | `ENABLE` | PASS | true | false | true |
| anything else | `STOP` | as printed | false | false | false |

- `regressions:` exactly `none` when the decision is INTEGRATE. Otherwise list the failing prompt lengths or cells. Never put
  free text in that field; explanations go in the body.
- `metric_name: suite_request_latency_s`
- `metric_before: 310.83` (trial 64)
- `metric_after: 305.91` (trial 66)
- `metric_direction: lower`, `metric_level: L2`
- `recipe_outcomes: none`
- `direction_id: native-verify-small-kernel-latency`
  - on ENABLE: `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`;
  - otherwise: `TESTED_STOP`, `MEASURED_STOP`.
- `direction_evidence: RESULT.md,runs/native-verify-small-kernel-latency-confirm/judge-rows.json,runs/native-verify-small-kernel-latency-confirm/regression-check.json,runs/native-verify-small-kernel-latency-confirm/gate.txt`
- ENABLE sentence: integrates three exact small-kernel rungs of the decode / exact verify (permuted loop-mix down lanes,
  attn_res register variant, BF16-transport router; each passed its pre-registered paired rule 5/5), token-identical to the
  base, judged -1.58% vs R with every cell TPOT below R.
- Body: the per-prompt-length and per-cell tables from the script, the gate and control output, the evidence paths, and
  the skills used (`skills/enginetailor-acceptance/SKILL.md`).

Front-matter check, then the marker, then the handoff:

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','regressions','recipe_outcomes','direction_id','direction_outcome')]; assert all(d.get(k) for k in ('slug','verdict','recipe_outcomes','direction_outcome')), 'FRONT MATTER BROKEN'"
```

Then append `TASK-DONE native-verify-small-kernel-latency-confirm` as the last line and run `python -m orchestrate.campaign.worker_handoff --slug native-verify-small-kernel-latency-confirm`. Leave
RESULT.md and `runs/**` untracked.

## 3. Boundaries

- No source edits, no commits, no model loads and **no judge requests**.
- Never start `omlx-server`. No installs, no remote pushes, no sudo. Never print credentials.
- Never edit protected files.

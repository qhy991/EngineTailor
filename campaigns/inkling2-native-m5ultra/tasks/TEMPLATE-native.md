---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "{SOURCE_FILES}"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id {SLUG}-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: {PHASE}
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "{FLOOR_ITEM}"
recipe_ids: "{RECIPE_IDS}"
direction_id: "{DIRECTION_ID}"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "ENABLE = an ADMITTED full-tier native judge trial on the exact candidate commit: semantic PASS, 0 garbled, no cell TTFT regression > 2%, suite gain > 3% vs the oMLX MTP-off baseline; cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "runs/inkling2-native-m5ultra/validation/VALIDATION.md: native quick tier +9.6..10.5% behind oMLX MTP-off; e100k prefill 1790-1839 vs ~2145 tok/s (-17%); decode ~5% slower; prefill faster up to 10k"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 210
---

# TASK {SLUG}: <one falsifiable hypothesis about end-to-end latency of the in-tree engine>

> Manager: copy this file to `campaigns/inkling2-native-m5ultra/tasks/<slug>.md` and fill in every `{...}` and `<...>`.
> - Front matter: `source_change_paths` is an **exact file list**. A directory matches nothing.
>   It must never list a whole-file-protected path: `vendor/loader.py`, `gate.py`, `bench.py`,
>   `smoke.py`, `profile_*.py`.
> - Validate: `python -m orchestrate.task_contract campaigns/inkling2-native-m5ultra/tasks/<slug>.md --strict --require-workload-coverage`.

## 0. Engine, baseline, acceptance

- **Engine.** This is EngineTailor's in-tree engine:
  - `enginetailor/models/inkling2/native.py`;
  - `vendor/model_impl.py`, `vendor/kernels.py` and the rest of `vendor/`, which is the vendored oMLX 0.8.2 text engine.
  - There is **no oMLX at run time**. Never start `omlx-server`. Never import `omlx`.
- **Interpreter.** Engine code runs under the bundled `mlx` interpreter:
  `PYTHONHOME=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11`, with
  `PYTHONPATH=<worktree>:/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages`.
- **Baseline.** The clean oMLX MTP-off run: suite 703.78 s full / 117.76 s quick.
  Never re-measure it. Never edit it.
- **Acceptance.** Only the trusted judge decides. Submit your committed candidate from inside your fence:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native \
  request --id <slug>-<n> --candidate <full 40-hex commit> --tier fast|full --wait
```

The tiers:
- `fast`: about 6 minutes. Screening only.
- `full`: about 50 minutes. This is admission. It decides on:
  - semantic PASS;
  - 0 garbled;
  - no cell TTFT regression above 2%;
  - a suite gain above 3%.

  Teacher-forced and control are recorded, never a veto.
  A big drop in teacher-forced from the validation's 98.4% is an alarm that an operator computes
  wrongly. Report it.

The receipt gives the ledger `trial` number. Cite it in RESULT.md.
Your own timings are op/layer evidence only, never the claim.

## 1. Hypothesis (manager fills)

<mechanism, the attribution rows it rests on, expected gain per cell, falsifier>

## 2. Method — mandatory order

Load and cite:
- `skills/enginetailor-profiling/SKILL.md`
- `skills/metal-profile-report/SKILL.md`, with its M5 notes:
  `~/.claude/skills/metal-profile-report/references/m5-neural-accelerators.md`
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`
- `skills/enginetailor-launch-graph/SKILL.md`, for launch/host-bound work
- `skills/enginetailor-engine-design/SKILL.md`, for fusion and graph scope
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query '<symptom>' --limit 5`.
  Cite page ids, e.g. `mlx-async-evaluation`, `gemm-moe`, `mlx-deployment`, `metal-profiling`.

Then:
1. **Timeline / attribution.**
   - `mx.export_to_dot` before `mx.eval` gives per-region primitive counts.
     It is host-only and safe to run alongside a judge trial.
   - `mx.metal.start_capture` gives named-kernel GPU time. It needs the GPU and the lock.
   - Also per-visit timing over `layer_schedule()`, and `mx.metal.get_peak_memory`.
2. **Bottleneck op.** Rank it by share of the decode step and of 100k prefill.
3. **Per-op.** Check against the unchanged path at the shapes the attribution showed.
4. **Per-layer.** The op's share must fall and no neighbour may grow.
5. **End-to-end:** a `full` judge trial. This is the only claim.

## 3. Starting facts

From `runs/inkling2-native-m5ultra/validation/VALIDATION.md` and the predecessor campaign:
- **Quick tier.** Native +10.5% behind oMLX MTP-off.
  - **e100k prefill 1790–1839 tok/s vs ~2145**, 17% slower. This is the largest cell.
  - Decode about 5% slower.
  - Prefill faster up to 10k.
- **Compile scope.** Only per-layer `_pre`/`_post` is `mx.compile`d (`vendor/model_impl.py:603-604`).
  The rest runs as separate segments across 48 layer visits per forward.
- **Memory.** The engine peaked at 41.5 GB at e100k; the judge watch peaked at 74.8 GB.
  The judge ceiling is 84 GB.
- **Ruled out:**
  - the `MLX_MAX_OPS_PER_BUFFER` commit policy;
  - weight precision as a decode lever;
  - GPU+ANE prefill (ceiling about 0.1%).

## 4. Boundaries

- **Never edit** `gate.py`, `reference_scorer.py`, the oracle or the reference pins, any prompt file,
  `e2e.py`, `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the stored
  baselines, or the judge. The judge refuses a candidate that touches an evaluator.
- **GPU lock.** Any model load you run yourself (attribution, op checks) holds the shared lock:
  `python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- <cmd>`.
  It never runs beside another model process.
  Its physical footprint must stay at or below 84 GB (`footprint -p <pid>`).
- **No package installs.** No `pip install` into shared environments. A missing dependency means stop and escalate.
- Do not push remote refs. Do not request sudo. Never print credentials.

## 5. RESULT.md

Report:
- the attribution tables: primitive counts, kernel GPU time, per-visit timing;
- the op-level and layer-level evidence;
- the judge ledger trial numbers with each verdict and per-cell numbers;
- the exact candidate commit;
- the skills and wiki pages used;
- the verdict, and what would reopen a STOP.

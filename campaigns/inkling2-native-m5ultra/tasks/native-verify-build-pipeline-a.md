---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-build-pipeline-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-build-pipeline-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-verify-build-pipelining"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 47, tree == base e66f4336, 351.90 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 334.30 s (-5% vs R); ENABLE = integration rule holds and suite < 351.90 s"
headroom_citation: "manager capture manager-s3-tip2-e1k-1 of a0d621d8 (e1k, 135 cycles, named shader timeline, ~/Research/inkling2-native-external-evidence/manager-s3-tip2-e1k/e1k.json run.cycles.phases): build window 3.67 ms wall / 2.01 ms GPU busy (1.67 ms idle), encode 13.91 / 12.89 (1.03 ms idle), host 0.34 ms idle per verify cycle; untraced cycle 19.19 ms; OBSERVER-NOTE-20261125T0721Z (build at 47.7% GPU util on e02a1307)"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 240
---

# TASK native-verify-build-pipeline-a: Stage 3, unit 5 — submit the verify while it is still being built

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is recorded in the campaign PLAN).
Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-build-pipeline-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-build-pipeline-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-3 lane tip **`e66f4336`** (`e66f43362fb8dd4519c10cc25cb7333867af9006`). MTP on, DSpark depth 2. The verify is exact: every verify row
  is bit-equal to the 1-row decode step, and MTP-on is token-identical to MTP-off. Stage-3 units already in the base:
  - exact loop-mix `gemv_t` and the one-pass looped in_proj;
  - glue rounds 1 and 2: `RUNTIME_G_VIEWS/MOE/CONVF/FOLD/XGATE/LTAIL`.

  Merge nothing.
- **Reference R:** **judge ledger trial 47**, whose tree equals the base, same host, today: **ADMITTED 351.90 s**.
  `metric_before: 351.90`. Cells (TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.2535 | 10.446 |
  | e10k/o1024 | 1.9573 | 10.965 |
  | e100k/o1024 | 24.6319 | 13.504 |
  | e1k/o8192 | 0.2725 | 10.115 |
  | e10k/o8192 | 1.9783 | 9.374 |
  | e100k/o8192 | 24.6562 | 12.551 |

- **Integration rule (pre-registered; governs `regressions`).**
  - For each prompt length, the **sum of the two cells' TTFT medians** must be ≤ 1.02 × R's sum (R: e1k 0.5261 s, e10k 3.9356 s, e100k 49.2881 s).
  - **Every cell TPOT** must be ≤ R.
  - `WIN` needs the rule and suite ≤ 334.30 s. `ENABLE` needs the rule and suite < 351.90 s.
  - Why TTFT is judged per prompt length: at e1k, a median of 3 spreads 247–262 ms between trials of an unchanged prefill
    (`campaigns/inkling2-native-m5ultra/evidence/PREREG-glue-fusion-b-reference-20261125T1550Z.md`). A real per-request cost
    moves both cells of a prompt length.
  - Write `regressions: none` **only** when the rule holds. Otherwise list the failing prompt lengths or cells there, and
    explain in the body.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are `native-verify-build-pipeline-a-<fast|full>-<n>`.
- **Time (hard).** Wall 240 min. If no rung is committed by dispatch + 150 min, STOP without a trial and report what you
  measured. **Start the full trial no later than dispatch + 185 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

The manager's capture of `a0d621d8` (`manager-s3-tip2-e1k-1`, e1k, 135 correlated cycles, traced) splits each verify cycle
by host phase (`~/Research/inkling2-native-external-evidence/manager-s3-tip2-e1k/e1k.json`, `run.cycles.phases`):

| host phase (`native._generate_mtp`) | wall ms/cycle | GPU busy ms/cycle | GPU idle ms/cycle |
|---|---|---|---|
| build: `draft.propose` + `mx.async_eval(props)` + `_verify_forward` graph construction (t0→t1) | 3.67 | 2.01 (the draft) | **1.67** |
| encode: `mx.async_eval(target, …)` (t1→t2) | 13.91 | 12.89 | **1.03** |
| wait: `target.tolist()` (t2→t3) | 2.09 | 2.00 | 0.09 |
| host: accept, rollback, `draft.queue` (t3→t4) | 0.34 | 0 | 0.34 |

Untraced, the cycle is 19.19 ms with about 2.3 ms of idle; trace overhead is about 0.8 ms per cycle. Two mechanisms leave
the GPU idle:
- **(a) Build.** The draft's ~2.0 ms of GPU work finishes while the host is still building the verify graph (3.67 ms wall
  traced).
- **(b) Encode.** The GPU waits for MLX to commit the first verify command buffer.

Submitting the verify in pieces while it is being built hides both, without changing a single kernel: call
`mx.async_eval` on the hidden state after every N visits inside `_verify_forward` (or the model forward it calls),
starting early. Combined with the draft already in flight, the GPU starts on visit 0 while the host builds visit N+1.
**The graph and kernels are unchanged, so outputs are bit-identical by construction.** Only command-buffer boundaries
move. Verify this; do not assume it: no `mx.compile` region may span a split point.

Also in scope: making the build itself cheaper (Python-side graph construction per visit: cached shapes, prebuilt
index arrays, fewer Python-level ops), and the host phase (0.34 ms) where independent of `tl`.

**Expected.** −0.8..−1.6 ms per e1k cycle untraced, which is TPOT −4..−8% at e1k and less at e100k (its cycle is longer);
suite −2.5..−5% vs R.

**Falsifier (pre-registered).** Any one of these:
- the R0 price shows < 0.8 ms per e1k cycle of GPU idle recoverable in the build+encode window (untraced; use the native
  `enginetailor.headroom.driver.CycleRecorder` marks or the engine's `cycle_log`);
- the best split pattern's paired e1k TPOT gain is not positive in every pair;
- outputs are not token-identical;
- the full trial is not ADMITTED.

## 2. Method

1. **R0, price (≤ 40 min).**
   - Measure the untraced e1k cycle with per-phase marks (`build_ms`, `encode_ms`, `wait_ms`, `host_ms`).
   - Measure the verify's host build time per visit (instrument `_verify_forward` or the model forward per visit).
   - Measure the GPU time of the draft alone and of the verify alone with one-command-buffer timing.
   - From these, compute the idle a perfect overlap would remove. Write `runs/native-verify-build-pipeline-a/r0/price.json`.
   - **STOP per the falsifier if it fires.**
   - Optional: a capture-service request of the base (e1k) gives the per-phase GPU occupancy directly (the manager's
     report above is that for `a0d621d8`).
2. **R1, split submission.** Add an `mx.async_eval` of the running hidden state every N visits (pre-registered sweep
   N ∈ {4, 8, 12, 24} on the paired protocol, choose the best; one kill switch `RUNTIME_*` defaulting on, with N as a
   module constant).
   - Check `array_equal` of logits, taps and KV/conv state for full verify cycles and decode steps vs the switch off.
   - **Commit on pass.**
3. **R2, cheaper build (optional, if ≥ 60 min remain).** Profile the Python build of one verify, e.g. with `cProfile` on
   the build window only, and remove host work that does not change the graph: per-visit allocations, repeated
   shape/dtype queries, rebuilt index arrays, `mx.array` constructions of constants. Same checks; paired protocol;
   **commit on pass**.
4. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the 3
   gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
5. **Judge.** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`, RESULT.md and `worker_handoff`.

Load and cite:
- `skills/enginetailor-launch-graph/SKILL.md` (host-sync / launch-bound work: "prove you are launch-bound", "close the
  gap between replays");
- `skills/enginetailor-profiling/SKILL.md`;
- `skills/metal-profile-report/SKILL.md`;
- `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`).

KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'command buffer commit latency async eval overlap' --limit 5`.
Read `OBSERVER-NOTE-20261125T0721Z-first-gpu-trace-and-where-the-idle-is.md`: one command buffer per eval made it
**worse**. The split here keeps MLX's own packing and adds asynchronous submission points.

## 3. Boundaries

- **Scope:** the MTP cycle's host build, submission points and host bookkeeping, plus the decode/verify/draft graph construction, in `vendor/model_impl.py`, `vendor/kernels.py`,
  `vendor/fused_glue.py`, `vendor/mtp_draft.py`, `native.py`.
  - The prefill path is byte-for-byte unchanged.
  - Outputs stay token-identical to the base, and MTP-on stays identical to MTP-off.
  - No EOS, position, prompt or cell special-casing.
  - No arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md

Run the front-matter check from `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 4.

**Verdict:**
- **ADMITTED full trial, a rung committed, integration rule holds:**
  - suite ≤ 334.30 s → `WIN` (`default_on: true`, `win_bar_met: true`);
  - otherwise `ENABLE` (`default_on: true`, `strategic_merge: true`).
  - Either way: `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`.
- **Integration rule fails, or the trial is not ADMITTED:** `STOP`, with the failing prompt lengths or cells in `regressions`.
- **R0 STOP, or no rung:** `STOP` with the priced numbers. `direction_outcome: TESTED_STOP`,
  `direction_reason_code: MEASURED_STOP`.

**Common fields:**
- `slug: native-verify-build-pipeline-a`
- `gate:` the `gate_native_judge` result
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `metric_before: 351.90`, `metric_after:` your full trial's suite
- `recipe_outcomes: none`
- `direction_id: native-verify-build-pipelining`
- `direction_evidence: RESULT.md,runs/native-verify-build-pipeline-a/r0/price.json`
- `summary:` one line

**Body:**
- the R0 price table (per-phase cycle marks, per-visit build time, one-buffer draft and verify GPU, recoverable idle);
- per rung: split points or host cuts, `array_equal` counts, the raw paired samples in order, and ms saved per cycle;
- the six-cell identity table;
- the judge trials (fast and full) with all six cells vs R;
- the integration-rule check: TTFT sums per prompt length, TPOT per cell.

## 5. Self-check before TASK-DONE

0. The done criterion above holds.
1. `array_equal` holds for logits, taps and KV/conv state per verify cycle and decode step, with numbers; for each rung, give
   the split points (or host cuts) and the untraced cycle phases before and after.
2. Token identity on the six full-length judge cells and the gate prompts. MTP-on == MTP-off.
3. The prefill path is unchanged (`git diff` shows no prefill branch touched).
4. The integration rule is checked per prompt length (TTFT sums) and cell by cell (TPOT) against trial 47, and `regressions` says exactly what was found.
5. No protected file was touched. The judge measured the exact final HEAD. Nothing was committed after the full trial.
6. The front matter parses.

## 6. Pre-registered paired protocol (per rung)

- **Setup.** One process under the lock, with model and draft loaded once and MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = this rung's switch off (earlier rungs on); B = on.
- **Primary metric.** TPOT over 256 decode tokens at e1k.
- **Guards.** TPOT over 128 decode tokens at e100k must not regress by > 1%. e1k TTFT must stay within 2%.
- **Pass rule.** Every e1k pair is positive, the median is > 0, and the guards hold. No dropped pairs, no re-runs, no
  optional stopping. For R1's N sweep, run the full protocol for each N and pick the best median; a pick that fails the
  rule is not committed.
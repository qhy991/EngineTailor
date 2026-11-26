---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-inproj-stall-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-inproj-stall-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-verify-inproj-stall"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 59, tree == base 3b7c0bc2, 320.42 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 304.40 s (-5% vs R); ENABLE = integration rule holds and suite < 320.42 s"
headroom_citation: "runs/native-s4-floor-reanchor-a/RESULT.md R5 (capture native-s4-floor-reanchor-a-e1k-1 of 3b7c0bc2, 97.8% of busy named): in-buffer non-kernel 3.50 ms per e1k verify cycle; 0.96 ms/cycle of shader-free in-encoder windows precede the first projection of each attention block (wide_gemv 9x2304x8600 19.8/cycle median 30.7 us after gg1_copyfloat32float32 or attn_res_1_4; q_proj 3x2304x6552 7.9/cycle 29.1 us after gg2_copyfloat32float32; multirow in_proj 18.8/cycle 10.9 us after rms_fused); every other kernel's gap is the 1.2-2.1 us barrier; 1 ms/cycle = 14.96 suite s"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 240
---

# TASK native-verify-inproj-stall-a: Stage 4, unit 2 — the stall before each attention block's first projection (exact)

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is the Stage-3 one, recorded in the
campaign PLAN: the kimi reviewer ended 2 of 7 rlar tasks after actor turn 1 with no judge trial). Section 5 is your
mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-inproj-stall-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-inproj-stall-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`3b7c0bc2`** (`3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5`) = the qualified Stage-3
  runtime of `74875921`. MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to the 1-row decode
  step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial 59** on this exact commit, same host, today: **ADMITTED 320.42 s**.
  `metric_before: 320.42`. Cells (ledger values; TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.25213 | 9.2918 |
  | e1k/o8192 | 0.27133 | 9.0013 |
  | e10k/o1024 | 1.96267 | 9.6049 |
  | e10k/o8192 | 1.97829 | 8.3791 |
  | e100k/o1024 | 24.66701 | 12.2141 |
  | e100k/o8192 | 24.65042 | 11.2899 |

  Same runtime, two earlier trials: 54 (320.57 s) and 58 (320.91 s); three-trial spread 0.15% suite, ≤ 0.32% per cell.
- **Integration rule (pre-registered; governs `regressions`).** For each prompt length the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (R: e1k 0.52346 s, e10k 3.94096 s, e100k 49.31743 s), and **every cell TPOT** ≤ R. `WIN`
  needs the rule and suite ≤ 304.40 s; `ENABLE` needs the rule and suite < 320.42 s. Write `regressions: none` **only**
  when the rule holds; otherwise list the failing prompt lengths or cells there and explain in the body.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-verify-inproj-stall-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request stays
  queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **Time (hard).** Wall 240 min. R0 decides by dispatch + 75 min. If nothing is committed by dispatch + 160 min, STOP
  without a trial. **Start the full trial no later than dispatch + 185 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager, from `runs/native-s4-floor-reanchor-a/RESULT.md` R5)

The e1k verify cycle is 16.71 ms, GPU-bound, with **3.50 ms of in-buffer non-kernel time**. 936 of those gaps per cycle are
the ordinary dependent-dispatch barrier (median 1.54 µs). The rest is concentrated:

| next kernel (attention block's first projection) | count / cycle | median gap | ms / cycle | predecessor kernel |
|---|---:|---:|---:|---|
| `et_inkling2_wide_gemv` 9×2304×8600 (loop-pass in_proj, core sliding layers) | 19.8 | 30.7 µs | 0.627 | `gg1_copyfloat32float32` (2055 cases) or `attn_res_1_4` (1070) |
| `et_inkling2_multirow_gemv` 3×2304×6552 (full-layer q_proj) | 7.9 | 29.1 µs | 0.148 | `gg2_copyfloat32float32` |
| `et_inkling2_multirow_gemv` 3×2304×8600 (pass-0 in_proj) | 18.8 | 10.9 µs | 0.186 | `rms_fused` |

**≈ 0.96 ms per cycle (14.4 suite s, 4.5%)**, inside one encoder (MLX uses one encoder per command buffer here), with no
shader row. No such window precedes the expert, o_proj or lm_head kernels. The untraced cycle matches the traced one within
1.2%, so the time is real, not trace overhead. The capture is in
`/tmp/enginetailor-metal-capture-501/results/native-s4-floor-reanchor-a-e1k-1/` (gap scripts:
`runs/native-s4-floor-reanchor-a/evidence/scripts/r5_gaps.py`, `r5_pred.py`).

What the manager does **not** know, and what R0 must decide:
- **Residency.** `native.RUNTIME_W_WIRED_LIMIT = False` ("off until measured", never measured), and the MTP generate path
  does not even consult it. But the wide_gemv and the pass-0 multirow read the **same** 39.6 MB weight with different gaps
  (31 vs 11 µs), which argues against a pure weight-page cause.
- **Producer side.** All three follow a short FP32 copy / `attn_res` / `rms` chain that builds the projection's input
  (`vendor/model_impl.py` `project()` ~:816–860, `x3` "rms" concatenation; the attention residual mixing before it). A
  wait on a producer (a cross-stream or cross-command-buffer event/fence from the split submission of unit 5, an
  `async_eval` boundary, a copy whose source is still being written) would look exactly like this.
- **Attribution.** A gemv whose shader-profiler start is late (its true duration includes the window). Then the lever is
  the kernel, and 785 GB/s on the wide_gemv vs 1092 GB/s for the 3-row multirow on the same weight is the evidence.

**Expected.** −0.4..−0.8 ms per e1k cycle if a removable cause exists; TPOT −2.5..−5%; suite −2..−4% vs R.

**Falsifiers (pre-registered).**
- **Task-level STOP (R0):** no ablation in R0's list moves the **untraced** e1k cycle by ≥ 0.2 ms in 3 paired AB/BA pairs, or
  the window is shown to be the gemv's own duration and no exact faster kernel is found within R0's budget.
- **Per rung:** not token-identical / not `array_equal` where the rung claims exactness, or the paired e1k TPOT gain is not
  positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 — diagnose (≤ 75 min, pre-registered ablations).** One process under the lock, model + draft loaded once, MTP on,
   e1k prompt, cycle time from the engine's own `cycle_log` (untraced). Each ablation is a temporary switch, 3 pairs
   **AB BA AB**, 256 decode tokens:
   - (a) wired limit on in the MTP path (`mx.set_wired_limit` to the recommended working set, as mlx-lm does), with the
     memory guard: footprint ≤ 84 GB;
   - (b) producer made contiguous / materialized in BF16 one step earlier, so the projection's input is not produced by
     the FP32 copy immediately before it;
   - (c) the split submission (`async_eval` every N visits, unit 5) with N changed so that a command-buffer boundary does /
     does not fall right before these projections; and one command buffer per verify (N = ∞) as a control;
   - (d) a model-free reproduction under the lock: the chain `copy f32 → wide_gemv` (and `attn_res_1_4 → wide_gemv`) at the
     production shapes, with and without each of (a)–(c)'s conditions.
   Optional: one capture-service request of your committed probe (e1k) to confirm the window moved
   (`metal_capture_service.py request … --cells e1k --tokens 256 --time-limit 240 --wait --timeout 1500`).
   Write `runs/native-verify-inproj-stall-a/r0/diagnosis.json` (every pair raw, in order) and apply the task-level STOP.
2. **R1 — the fix**, chosen by R0, with one `RUNTIME_*` kill switch defaulting on: exact by construction (scheduling,
   residency, materialization point or a fused producer that does the same per-element arithmetic in the same order). If
   R0 points at the wide_gemv itself, an exact 9-vector kernel that keeps each row's reduction order (unit 2's proof) and
   reads the weight once at ≥ 1050 GB/s is in scope. The prefill path stays byte-for-byte unchanged.
3. **R2 (optional, only if R1 is committed and ≥ 50 min remain before the trial deadline):** the `attn_res` chain right
   before these projections (`attn_res` = +0.41 ms/cycle above its empty-kernel cost, 88 calls, `attn_res_1_4` median
   8.8 µs): exact merges of whole chains only, each removed dependent dispatch must save ≥ 1.5 µs (T1 priced ≈ 2.7 µs).
4. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the
   3 gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
5. **Paired protocol** (section 6), then **judge** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`,
   RESULT.md and `worker_handoff`.

Load and cite: `skills/enginetailor-launch-graph/SKILL.md` (stalls, submission boundaries), `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-profiling/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`).
KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'MTLFence MTLEvent wait inside compute encoder stall' --limit 5`
and `… 'residency set wired memory gpu page' --limit 5`; cite page ids.

## 3. Boundaries

- **Scope:** `vendor/model_impl.py`, `vendor/kernels.py`, `vendor/fused_glue.py`, `vendor/mtp_draft.py`, `native.py`.
  - The prefill path is byte-for-byte unchanged.
  - Outputs stay token-identical to the base; MTP-on stays identical to MTP-off.
  - No EOS, position, prompt or cell special-casing. No arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md

Run the front-matter check from `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 4.

**Verdict:**
- **ADMITTED full trial, a rung committed, integration rule holds:** suite ≤ 304.40 s → `WIN` (`default_on: true`,
  `win_bar_met: true`); otherwise `ENABLE` (`default_on: true`, `strategic_merge: true`). Either way
  `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`.
- **Integration rule fails, or the trial is not ADMITTED:** `STOP`, with the failing prompt lengths or cells in `regressions`.
- **R0 STOP, or no rung:** `STOP` with the diagnosis. `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`.

**Common fields:** `slug: native-verify-inproj-stall-a`; `gate:` the `gate_native_judge` result;
`metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`; `metric_before: 320.42`,
`metric_after:` your full trial's suite; `recipe_outcomes: none`; `direction_id: native-verify-inproj-stall`;
`direction_evidence: RESULT.md,runs/native-verify-inproj-stall-a/r0/diagnosis.json`; `summary:` one line.

**Body:** the R0 ablation table with every raw pair in order and which falsifier fired; the identified cause (measured fact
vs inference); per rung: what changed, exactness evidence, the raw paired samples in order and ms saved per cycle; the
six-cell identity table; the judge trials (fast and full) with all six cells vs R; the integration-rule check (TTFT sums per
prompt length, TPOT per cell).

## 5. Self-check before TASK-DONE

0. The done criterion above holds.
1. R0's ablations ran in the pre-registered order with all pairs recorded; the task-level STOP was applied honestly.
2. Token identity on the six full-length judge cells and the gate prompts. MTP-on == MTP-off.
3. The prefill path is unchanged (`git diff` shows no prefill branch touched).
4. The integration rule is checked per prompt length (TTFT sums) and cell by cell (TPOT) against trial 59, and
   `regressions` says exactly what was found.
5. No protected file was touched. The judge measured the exact final HEAD. Nothing was committed after the full trial.
6. The front matter parses.

## 6. Pre-registered paired protocol (per rung)

- **Setup.** One process under the lock, with model and draft loaded once and MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = this rung's switch off (earlier rungs on); B = on.
- **Primary metric.** TPOT over 256 decode tokens at e1k.
- **Guards.** TPOT over 128 decode tokens at e100k must not regress by > 1%. e1k TTFT must stay within 2%.
- **Pass rule.** Every e1k pair is positive, the median is > 0, and the guards hold. No dropped pairs, no re-runs, no
  optional stopping.

<!-- WORKER_ADDENDUM -->

<!-- Appended to every campaign TASK.md by dispatch.py. Worker-facing. -->
## Campaign addendum — verdict contract, vendor rights, RESULT front-matter

You are a worker in a bounded campaign. A deterministic supervisor collects
your `RESULT.md` and performs the task's independent verification. The compiled
contract's `integration_policy` controls source admission: an `archive_only`
task cannot promote source, and `owner_review` does not grant automatic merging.
An eligible automated result enters the campaign integration lane; final
qualification and promotion to `main` are separate. Make your RESULT
machine-collectable.

Read `.task-contract.json` before this prose. Its exact target, benchmark,
metric direction/repeats, budget, and gate are the dispatch-time authority.
When it contains `optimization_intake`, its `selected_candidate_ids` are the
only pre-reviewed third-party candidates granted to this task. Admission means
"measure this bounded trial," not "use by default." Do not silently add a new
network-discovered dependency; report it for the manager's next focused
snapshot/intake revision.

### Current evidence and handoff

At each turn, reconcile the task's pinned inputs and dated amendments with the
latest trusted request/terminal receipts before acting on a prior handoff.
Follow `docs/AGENT-OPTIMIZATION.md#current-state-and-handoff` from the repository root:
keep measured facts, inferred causes, conditional forecasts and unknowns
distinct. Report coverage by exact candidate commit and workload case; do not
combine another commit's best size or shape result into this candidate's record.
Record the next decision and missing evidence without authorizing a new request
or overwriting historical outcomes. A handoff summary is a reading aid, not
the authority for request completion, remaining budget or source qualification.

### Skills and knowledge libraries

Before choosing a lever, open the repository skills that fit this task, and
query the knowledge library for this task's backend. `AGENTS.md` lists both
under "Knowledge sources every optimization agent uses". Use only the rows for
the backend this task targets, which its contract's `execution_platform` or
the `hardware` in `TASK.md` names. A skill name in your session listing is not
a reading. Wiki pages and recipes are hypotheses for this target, never
acceptance. List the skills, recipe ids and wiki page ids you used in
RESULT.md. Report a missing skill or library checkout as a missing capability.

### Machine-enforced delivery boundary

- Commit worker-owned source, tests, recipes, and reproducible vendored code.
- Keep root `RESULT.md` and all `runs/**` evidence present but
  **untracked/ignored**. Never use `git add -f` on them. The orchestrator
  archives both after independent verification.
- For a local CUDA allocator, use only the dispatch-owned `CUDA_VISIBLE_DEVICES`
  recorded in `.gpu-lease`. Do not probe for a “better” GPU or override it.
- On a broker-managed campaign, the worker shell is CPU-shielded at `-1`.
  Use `python -m orchestrate.campaign.broker --mode shared|exclusive
  --label <slug>-<phase> -- <exact command>` for every model load, CUDA gate,
  benchmark or profiler. Use `exclusive` for timing/profile; record each
  `gpuq-*` job id and terminal state. Only `gpu-run` grants device visibility.
  The `.gpu-lease` value `-1` is the CPU shield, not a GPU allocation.
  The broker wrapper forwards the pinned model path and the activated Python
  `PATH` explicitly. For task-local candidate flags, put `env KEY=VALUE`
  after the wrapper's `--`, inside the broker child command.
- After preparing the contract's required source/evidence state and final RESULT
  marker, run
  `python -m orchestrate.campaign.worker_handoff --slug <this-slug>`. Do not
  print completion in the TUI until it reports `HANDOFF READY`. Candidate tasks
  commit their source; read-only measurement tasks retain their dispatch HEAD.

### Verdict classes (put one in RESULT front-matter)

When `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`, every terminal candidate must
also retain an original-versus-candidate output review. After committing the
candidate, run the trusted semantic comparison entry documented in
`docs/reproduction/MAC-SEMANTIC-COMPARE.md`, using
`ENGINETAILOR_SEMANTIC_BASELINE` as the frozen original,
`ENGINETAILOR_SEMANTIC_BASELINE_VARIANT` (default `public`) as its variant,
and `ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT` as the candidate variant. Store
evidence under `runs/<slug>/semantic/`. Read every answer pair and complete the
generated `review.json`: unchanged factual mistakes in the original are not
optimization regressions; changes in meaning, dropped material, new nonsense
or truncation require explanation and fail unless resolved. An uncertain pair
blocks acceptance. Quote differences and your reasoning in RESULT.md. Rerun
after any further source commit; stale evidence is rejected. The supervisor
checks the evidence binding and review completion before the unchanged numeric
gate; the review is the agent's judgment, not an independent semantic oracle.

- **WIN** — measured e2e clears the win bar on the default path. Requires a
  same-session paired A/B and `GATE PASS`. Set `default_on: true`,
  `win_bar_met: true`.
- **ENABLE** — either (a) a task-qualified stable paired positive E2E gain that
  misses the optional major-WIN bar, or (b) durable substrate (op-fusion
  scaffolding, an env-gated fuse, a vendor hook that unblocks a later role).
  Both require `GATE PASS`, smoke PASS, no oracle edits, no regression beyond
  noise, `strategic_merge: true`, and one sentence explaining the integration
  value. For (a), preserve every paired sample and apply the TASK's prospective
  stability rule; the path may be default-ON with explicit rollback. For (b),
  prefer a default-OFF kill switch and name its concrete consumer.
- **STOP** — the bounded task did not meet its acceptance rule. Distinguish a
  falsified mechanism from an inconclusive measurement or implementation block,
  and say what evidence would reopen it. Preserve the exact diff and evidence
  for archival. Routine rejects do not become permanent runtime variants.
- **FAIL** — gate/smoke/guard red. Do not claim a merge.

### Vendor / dependency source edits are ALLOWED and encouraged

If measurement shows the installed binary/API leaves headroom or blocks a
correct fuse, a task may allow patches to **DeepGEMM / FlashInfer / sgl-kernel /
Triton** and similar tip-path libraries. This addendum does not expand the
compiled `source_change_paths` allowlist. Report a needed out-of-scope edit for
a subsequent bounded task. Within the allowed paths, prefer a vendored/editable
pin under repo control so the merge is reproducible.
**Record the exact package + commit/hash in RESULT.** Upstream PR is optional.
The enginetailor **oracle / gate / harness** semantics remain protected, together
with every other path and input frozen by the task.

**Do not** `pip install` / upgrade tip packages in-session — the shared env is
pinned in Phase 0 (`python scripts/probe_vendor_env.py --require`). Missing
imports → STOP and escalate. Never mutate stock `site-packages`; deepen under
`vendor/` (see `docs/library-source-fusion.md`).

This also applies to a shared portable `ENGINETAILOR_VENV`: no worker may install,
uninstall, or upgrade even a small runtime dependency. Environment repair is a
single-owner Phase-0 action performed before parallel dispatch; after that the
manager re-freezes the package inventory and workers only consume it.

### Required RESULT.md front-matter (collected by the supervisor)

```
---
slug: <this-slug>
verdict: WIN | ENABLE | STOP | FAIL
gate: PASS | FAIL | n/a
default_on: true | false          # did you change the tip default path?
win_bar_met: true | false         # WIN only: measured bar cleared?
strategic_merge: true | false     # ENABLE only: durable substrate?
regressions: none                 # or a short description if any guardrail moved
metric_name: pp8k_ms              # the one headline metric you moved (optional)
metric_before: 52.95
metric_after: 51.40
metric_direction: lower            # lower latency | higher throughput
sla_target:                         # numeric absolute target, if TASK uses an SLA
metric_level: L2                    # default-ON WIN requires L2 or L3
cell: 2
gate_module: enginetailor.models.qwen3.gate              # copy the model-specific TASK authority
precision: bf16                     # fp8 requires fp8_baseline_attr below
fp8_baseline_attr:
recipe_outcomes: recipe-a=HELD;recipe-b=DID_NOT_HOLD
direction_id: native-gqa-attention
direction_outcome: TESTED_WIN | TESTED_STOP | TESTED_FAIL | PARKED | BLOCKED
direction_reason_code: MEASURED_WIN | MEASURED_STOP | CORRECTNESS_FAIL | IMPLEMENTATION_BLOCKED
direction_reason: one falsifiable, target-specific conclusion
direction_evidence: RESULT.md,runs/<slug>/paired-ab.json
direction_reopen_trigger:                 # required for PARKED/BLOCKED
summary: one-line observed outcome (no next-candidate recommendation)
---
```

Then the usual body: evidence (top kernels / wall share), hypothesis, the
paired A/B numbers, the concrete recommendation each consulted recipe changed,
and the `VERDICT` docstring for every variant. `recipe_outcomes` must classify
every id in TASK `recipe_ids` exactly once as `HELD`, `DID_NOT_HOLD`, or
`NOT_APPLICABLE`; worker handoff and the supervisor both enforce this before
verification. Finish with `TASK-DONE <slug>` as the exact final non-empty line
in `RESULT.md`.

The direction fields are mandatory when `.task-contract.json` declares
`direction_policy_version: 1`. They bind your conclusion to the exact
dispatch-time direction snapshot. A worker may report newly discovered ideas
in the body, but must not self-dispatch them; the manager decides whether to
register them as new autonomous directions.

---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,runs/native-verify-loop-mix-exact-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-loop-mix-exact-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: "none"
direction_id: "native-verify-dense-gemv"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 41 on base 0d6d3c06, 427.02 s): every cell TTFT <= 1.02 x R and every cell TPOT <= R. WIN = integration rule holds and suite <= 405.67 s (-5% vs R); ENABLE = integration rule holds and suite < 427.02 s"
headroom_citation: "runs/native-s3-kernel-attribution-a/RESULT.md (judge trial 41 = R, 427.02 s; named e100k shader timeline): fp32 loop-message mixing gemv_t_float32 x48+x24 per verify cycle, 1.95 ms named at <= 12% of roof (fp32 copies of bf16 weights, vendor/model_impl.py:_mix_messages), plus the loop-pass in_proj on MLX gemv_wide_bfloat16_nv3 at 69.8 us vs 36.0 us for et_inkling2_multirow_gemv on the same weight; realistic lever 2.47-2.51 ms/cycle = 36 s of the suite"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 240
---

# TASK native-verify-loop-mix-exact-a: Stage 3, unit 2 — exact loop-message mixing and loop-pass in_proj on the verify and decode paths

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is recorded in the campaign PLAN).
Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-loop-mix-exact-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-loop-mix-exact-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-3 lane tip **`0d6d3c06`** (runtime == Stage-2 tip `e02a1307`). MTP on (DSpark depth 2) with the exact
  verify: every verify row runs the 1-row decode step's own kernel instances, so MTP-on is token-identical to MTP-off.
  Merge nothing.
- **Reference R:** **judge ledger trial 41** on this exact base, same host, today: **ADMITTED 427.02 s**. `metric_before:
  427.02`. Its six cells (TTFT s / TPOT ms): e1k/o1024 0.258 / 13.44; e10k/o1024 1.976 / 14.03; e100k/o1024 24.891 / 16.30;
  e1k/o8192 0.275 / 13.00; e10k/o8192 1.994 / 11.88; e100k/o8192 24.944 / 15.14.
- **Integration rule (pre-registered; governs `regressions`):** every cell TTFT ≤ 1.02 × R and every cell TPOT ≤ R.
  `WIN` needs that and suite ≤ 405.67 s; `ENABLE` needs that and suite < 427.02 s. Write `regressions: none` **only** when the
  rule holds; otherwise list the failing cells there and explain in the body (never in the field).
- **Judge** (outside your fence; never wrap a request in `lock_run`):
```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native \
  request --id native-verify-loop-mix-exact-a-<fast|full>-<n> --candidate <full 40-hex commit> --tier fast|full --wait
```
- **Memory hygiene.** Before every judge request and every model load of your own: `vm_stat` "Pages free" ≥ 40 GB and no
  model process alive (`native_e2e`, `native_gate`, `native_semantic`, `inkling2_capture_driver`, your own scripts). Wait
  ≥ 3 min after your own model process exits before a judge request. Every model load of your own holds the lock:
  `python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- <cmd>` with the engine interpreter
  (oMLX app CPython 3.11 + MLX 0.32.4 via `PYTHONHOME` / `PYTHONPATH`, as in earlier tasks). Footprint ≤ 84 GB; swap
  growth ≤ 2 GB.
- **Time (hard).** Wall 240 min. If no rung is committed by dispatch + 150 min: STOP without a trial and report what you
  measured. **Start the full trial no later than dispatch + 185 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager, from `runs/native-s3-kernel-attribution-a/RESULT.md`)

The e1k verify cycle is 24.09 ms against an 8.55 ms floor. The bf16 multirow gemvs, experts and lm_head run at 67–117% of
roof, so they are not the lever. Two items in the dense family are:

- **(a) fp32 loop-message mixing.** `_mix_messages` (`vendor/model_impl.py:403`) projects `[x; message]` through
  `loop_down` ([N, 2, H, r]) and `loop_gain_forget` ([N, r, 2H]). Both are **FP32 copies of BF16 weights**
  (`model_impl.py:1127-1128` and the docstring). They run as `gemv_t_float32_bm1_bn2_*` dispatches: ×48 + ×24 per verify
  cycle, 36.5 µs each on ~4.7 MB, about 129 GB/s, which is 12% of the 1057–1086 GB/s roof. The exact verify issues the N = 1
  (`_post`) gate product as **one call per row** plus a concatenate (`model_impl.py:441-446`). Named time is 1.95 ms per
  cycle and the floor is about 0.27 ms.
- **(b) the loop-pass in_proj** (loop-core passes 2–3, the `x3` / mixed q/k/v path in `_pre`) runs on MLX
  `gemv_wide_bfloat16_nv3`: 20 dispatches per cycle, 69.8 µs each. `et_inkling2_multirow_gemv` reads the same 39.6 MB weight
  in 36.0 µs. The role is inferred from count, shape and code path. Confirm it first.

**Mechanism for exactness.** A weight stored in FP32 that holds an exact BF16 value can be read as BF16 and widened in
registers to the identical FP32 value. A kernel that keeps MLX's per-row reduction order (`gemv_t` tiling: the thread → K
slice mapping, the simdgroup reductions, the order of the final adds) then produces bit-identical outputs while reading
half the bytes. Doing all rows of a call in one weight pass removes the per-row dispatches. This is the same "keep the
K-ordered accumulate, change only the traffic" pattern as Stage-2 units 3, 4 and 6 and as recipe
`qmm-bm64-doubles-weight-tile-reuse`. Apply the change **identically on the 1-row decode and the L-row verify**, so that the
verify stays bit-equal to the decode and both stay bit-equal to the base.

**Expected.** Verify −1.5..−2.6 ms per cycle at every context; TPOT −6..−11% per cell; suite −5..−9% vs R.

**Falsifier (pre-registered).** Any one of these:
- R0 finds the loop-mix weights are **not** exactly BF16-representable, and no other exact route exists;
- R0's one-command-buffer price of (a) + (b) is < 1.0 ms per e1k cycle;
- no faster variant is `array_equal` to the current outputs;
- the paired e1k TPOT gain is not positive in every pair;
- the full trial is not ADMITTED.

## 2. Method

1. **R0 — confirm and price (≤ 40 min).**
   - Check `w == w.astype(bf16).astype(f32)` for every `loop_down` / `loop_gain_forget` tensor (all layers).
   - List every kernel launched by `_mix_messages` and by the loop-pass in_proj on one exact verify visit (L = 3) and on one
     1-row decode visit, with shapes, dtypes and the MLX kernel each one dispatches (`mx.export_to_dot` or source reading).
   - Price (a) and (b) per cycle by one-command-buffer GPU timing (`MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` huge;
     wait = GPU), as in `campaigns/inkling2-native-m5ultra/evidence/s2u6-salvage/worker-RESULT.md`.
   - Write `runs/native-verify-loop-mix-exact-a/r0/price.json`. **STOP per the falsifier if it fires.**
2. **R1 — exact loop-mix kernel.** A Metal kernel (`mx.fast.metal_kernel`, in `vendor/kernels.py` beside the existing
   `et_inkling2_*` kernels) that reads the BF16 weight copies (prepared once at load or first use, like `_pc_prepare`) and
   reproduces MLX `gemv_t_float32`'s per-row reduction order, for every row of a call in one weight pass. Use it on the
   decode and verify `_mix_messages` paths only, behind a kill switch that defaults on (`RUNTIME_*` flag in the module's
   style). **The prefill branch (`pf`) and every prefill shape stay byte-for-byte unchanged.**
   - `array_equal` per call on real tensors from e1k and e100k decode and verify visits (all 24 loop-core message visits);
   - then logits and KV/conv state bit-equal to the base for full verify cycles and decode steps.
   - Paired protocol (section 6). **Commit on pass.**
3. **R2 — loop-pass in_proj (optional, if ≥ 60 min remain at the start).** Confirm the role of `gemv_wide_bfloat16_nv3`.
   Find an exact route that keeps the decode's per-row reduction order: the same kernel family over all rows in one
   weight pass, or `et_inkling2_multirow_gemv` **only if** it is `array_equal` to the decode's call at that shape. Same
   per-call / logits / state checks; paired protocol; **commit on pass**. If no exact route exists, record why and keep R1.
4. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the 3
   gate prompts × 128 tokens, with MTP on. Split the runs; tool calls cap at 10 min.
5. **Judge.** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`, RESULT.md and `worker_handoff`.

Load and cite: `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-acceptance/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`).
KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'gemv_t float32 reduction order simdgroup' --limit 5`; cite page
ids. Read the Stage-2 exactness recipe draft
`campaigns/inkling2-native-m5ultra/evidence/s2u3-salvage/r1/recipes/exact-speculative-verify-by-per-row-kernel-identity.md`.
MLX's `gemv_t` source is in the bundled MLX package (`mlx/backend/metal/kernels/gemv*.h` under the engine site-packages, or
the MLX 0.32.4 source); cite the file you copied the reduction order from.

**Optional measurement.** To see named kernel time for your own commit, use the capture service (outside your fence; it
runs a fixed trusted driver on a committed candidate). Read the docstring of
`/Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py` first. Request e100k, because only e100k captures
recorded shader names in T1. Analyze from the control checkout with `python3 -m enginetailor headroom report`. This is
evidence, never acceptance.

## 3. Boundaries

- **Scope:** `_mix_messages` on decode and verify, the loop-pass in_proj, and the kernels they call, in `vendor/model_impl.py`,
  `vendor/kernels.py`, `vendor/fused_glue.py`, `native.py`.
  - The prefill path is byte-for-byte unchanged.
  - Outputs stay token-identical to the base, and MTP-on stays identical to MTP-off.
  - No EOS, position, prompt or cell special-casing.
  - Do not narrow any weight's arithmetic: BF16 storage is only a transport for exactly representable values.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','regressions','recipe_outcomes','direction_id','direction_outcome','direction_reason_code')]; assert all(d.get(k) for k in ('slug','verdict','direction_outcome')), 'FRONT MATTER BROKEN'"
```

- **ADMITTED full trial with a rung committed and the integration rule holding:** suite ≤ 405.67 s → `WIN`
  (`default_on: true`, `win_bar_met: true`); otherwise `ENABLE` (`default_on: true`, `strategic_merge: true`).
  `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`.
- **Integration rule fails, or not ADMITTED:** verdict `STOP`. List the failing cells in `regressions` and give the full
  numbers in the body.
- **R0 STOP, or no rung:** `STOP` with the priced numbers. `direction_outcome: TESTED_STOP`,
  `direction_reason_code: MEASURED_STOP`.
- Common fields: `slug: native-verify-loop-mix-exact-a`; `gate:` the `gate_native_judge` result (`PYTHONSAFEPATH=1
  /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python
  /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .`);
  `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`, `metric_before: 427.02`,
  `metric_after:` your full trial's suite; `recipe_outcomes: none`; `direction_id: native-verify-dense-gemv`;
  `direction_reason:` one sentence; `direction_evidence: RESULT.md,runs/native-verify-loop-mix-exact-a/r0/price.json`; `summary:` one line.
- **Body:** the R0 table; per-rung `array_equal` counts; the paired samples (raw, in order); the six-cell identity table; the
  judge trials (fast and full) with all six cells vs R (TTFT, TPOT, request latency); the integration-rule check, cell by
  cell.

## 5. Self-check before TASK-DONE

0. The done criterion above holds.
1. Weight representability is checked for every tensor; `array_equal` holds per call and for logits and state, with numbers.
2. Token identity on six full-length judge cells and the gate prompts; MTP-on == MTP-off.
3. The prefill path is unchanged (`git diff` shows no prefill branch touched).
4. The integration rule is checked cell by cell against trial 41, and `regressions` says exactly what it found.
5. No protected file touched. The judge measured the exact final HEAD. Nothing committed after the full trial.
6. The front matter parses.

## 6. Pre-registered paired protocol

- **Setup.** One process under the lock, model and draft loaded once, MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = switch off; B = on.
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

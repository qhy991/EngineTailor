---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-gpu-residual-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-gpu-residual-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.5"
recipe_ids: "none"
direction_id: "native-verify-gpu-residual"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 52, tree == base d2c96a76, 322.04 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 305.94 s (-5% vs R); ENABLE = integration rule holds and suite < 322.04 s"
headroom_citation: "manager capture manager-s3-tip4-e1k-1 of d2c96a76 (e1k, 213,722 named rows, 100% of buffers; planning-drafts/tip4-e1k-class-table.txt): cycle 16.62 ms untraced, GPU-bound, GPU busy 15.75 ms with 3.41 ms in-buffer bubbles; expert w2 gather_qmv_tile 39.8 us x43.7 (~59% of roof) vs w13 54.8 us (~84%); glue 1.55 ms in 732 dispatches + attn_res 0.51 in 88; 9-row in_proj wide_gemv 49.0 us x19.9 (~74%)"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 300
---

# TASK native-verify-gpu-residual-a: Stage 3, unit 7 — the residual GPU work of the GPU-bound verify cycle (exact)

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is recorded in the campaign PLAN).
Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-gpu-residual-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-gpu-residual-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-3 lane tip **`d2c96a76`** (`d2c96a76d70c20a13ff863fe3f836755465067a5`). MTP on, DSpark depth 2. The verify is exact: every verify row
  is bit-equal to the 1-row decode step, and MTP-on is token-identical to MTP-off. Stage-3 units already in the base:
  - exact loop-mix `gemv_t` and the one-pass looped in_proj;
  - glue rounds 1 and 2: `RUNTIME_G_VIEWS/MOE/CONVF/FOLD/XGATE/LTAIL`;
  - split submission of the exact verify (unit 5);
  - draft-only q4 DSpark heads on the k used rows (unit 6, `RUNTIME_D_HEAD_BITS = 4`).

  Merge nothing.
- **Reference R:** **judge ledger trial 52**, whose tree equals the base, same host, today: **ADMITTED 322.04 s**.
  `metric_before: 322.04`. Cells (TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.2528 | 9.322 |
  | e10k/o1024 | 1.9563 | 9.651 |
  | e100k/o1024 | 24.6154 | 12.290 |
  | e1k/o8192 | 0.2727 | 9.044 |
  | e10k/o8192 | 1.9787 | 8.419 |
  | e100k/o8192 | 24.6305 | 11.392 |

- **Integration rule (pre-registered; governs `regressions`).**
  - For each prompt length, the **sum of the two cells' TTFT medians** must be ≤ 1.02 × R's sum (R: e1k 0.5256 s, e10k 3.9350 s, e100k 49.2459 s).
  - **Every cell TPOT** must be ≤ R.
  - `WIN` needs the rule and suite ≤ 305.94 s. `ENABLE` needs the rule and suite < 322.04 s.
  - Why TTFT is judged per prompt length: at e1k, a median of 3 spreads 247–262 ms between trials of an unchanged prefill
    (`campaigns/inkling2-native-m5ultra/evidence/PREREG-glue-fusion-b-reference-20261125T1550Z.md`). A real per-request cost
    moves both cells of a prompt length.
  - Write `regressions: none` **only** when the rule holds. Otherwise list the failing prompt lengths or cells there, and
    explain in the body.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are `native-verify-gpu-residual-a-<fast|full>-<n>`.
- **Time (hard).** Wall 300 min. If no rung is committed by dispatch + 180 min, STOP without a trial and report what you
  measured. **Start the full trial no later than dispatch + 240 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

The manager's capture of `d2c96a76` (`manager-s3-tip4-e1k-1`, e1k, 213,722 named shader rows on 100% of buffers; table
`campaigns/inkling2-native-m5ultra/planning-drafts/tip4-e1k-class-table.txt`):
- **cycle** 16.62 ms untraced. It is **GPU-bound**: 94–98% occupancy in every host phase, only 1.28 ms idle.
- **GPU busy** 15.75 ms = experts 4.97 + dense 3.70 + glue 1.55 (732 dispatches) + attention 0.81 + lm_head 0.80 +
  attn_res 0.51 (88 dispatches) + draft + **3.41 ms of in-buffer bubbles** (~2.6 µs per dispatch).
- The floor is 1.84× below GPU busy.

Three **exact** levers remain. 1 ms per e1k cycle is worth about 5% of the suite.

1. **The expert w2 kernel.**
   - `et_inkling2_gather_qmv_tile__…_4_16_1152_2304_3_8` runs 39.8 µs × 43.7 per cycle = 1.73 ms on ≈ 24 MB per dispatch,
     about **59% of the measured 1085 GB/s roof**.
   - The w13 kernel of the same family (`…_2304_2304…`) reaches about 84%.
   - w2 reduces over K = 1152, half of w13's K, so each threadgroup has half the work to hide its latency.
   - **Exact route:** change only the mapping of output tiles to threadgroups and simdgroups (outputs per simdgroup,
     threadgroups per expert, N split). Keep every output element's K-reduction exactly as it is: the same thread → K slice
     mapping, the same simdgroup reduction and the same final-add order, which are the MLX qmv order that the verify's
     per-row identity relies on.
   - At w13's efficiency this saves about 0.55 ms per cycle.
2. **Merge adjacent row-local custom kernels within each visit.**
   - Earlier rounds fused glue chains into separate custom kernels. Many of them now run back to back on the same rows:
     `et_inkling2_rms_fused` (4 variants, ≈ 180 per cycle), `l2_clip` (≈ 105), `convf_static_*` (≈ 128),
     `moe_swiglu_scaled` (41), MLX `rms` float32 (53), `g3_copy` (30).
   - Where the consumer reads only the producer's own rows, two adjacent kernels can become one. The fused kernel must do
     the same per-element arithmetic in the same order with the same intermediate roundings, and use no FMA contraction
     the originals did not.
   - Target: −250..−450 dispatches per cycle at ≈ 2.6 µs each plus their kernel time, about 0.7–1.2 ms per cycle.
3. **The 9-row loop-pass in_proj** (optional).
   - `et_inkling2_wide_gemv__…_9_2304_8600…` runs 49.0 µs × 19.9 per cycle on 39.6 MB, about 74% of roof. The 3-row
     `multirow_gemv` on the same weight runs at 100%.
   - An exact kernel with the 9 vectors in one weight pass, keeping the per-row reduction order unit 2 proved, saves about
     0.25 ms per cycle.

**Expected.** −1.0..−1.8 ms per e1k cycle; TPOT −6..−10%; suite −4..−8% vs R.

**Falsifier (one per rung, pre-registered).**
- A rung whose R0 price is below its own floor does not run:
  - rung 1 < 0.25 ms per cycle;
  - rung 2 < 0.30 ms per cycle;
  - rung 3 < 0.12 ms per cycle.
- A rung that is not `array_equal`, or whose paired e1k TPOT gain is not positive in every pair, is not committed.
- **Task-level STOP:** the summed R0 price of all three rungs is < 0.8 ms per e1k cycle, or no rung commits.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 — price (≤ 40 min).**
   - **Rung 1:** a standalone microbenchmark of the w2 kernel at the production shape and real expert indices, with GPU time
     at 2–3 alternative tilings. Confirm `array_equal` for each tiling before timing it.
   - **Rung 2:** an `mx.export_to_dot` census of one exact verify cycle and one decode step by visit type, using unit 3's
     tool `runs/native-verify-glue-fusion-exact-a/evidence/r0/census.py`. List the adjacent row-local custom-kernel pairs
     and chains, with dispatches per cycle and a merge plan for each. Reuse unit 3's per-dispatch price of 2.4–2.6 µs; do not
     re-price it.
   - **Rung 3:** a microbenchmark of the 9-vector in_proj at its shape.
   - Write `runs/native-verify-gpu-residual-a/r0/price.json`. **Apply the per-rung and task-level falsifiers.**
2. **Rungs, in order of price per hour of work.** Each rung:
   - one `RUNTIME_*` kill switch, defaulting on;
   - the same change on the 1-row decode and the L-row exact verify, with the prefill path byte-for-byte unchanged;
   - `array_equal` per call on real e1k and e100k tensors (every visit type), then logits, taps and KV/conv state bit-equal
     to the base for full verify cycles and decode steps;
   - the paired protocol (section 6); **commit on pass**.
3. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the 3
   gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
4. **Judge.** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`, RESULT.md and `worker_handoff`.

Load and cite: `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-acceptance/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`),
`skills/enginetailor-launch-graph/SKILL.md`. KernelWiki:
`/Users/infini-studio/src/metal-kernelwiki/mwiki query 'quantized gemv tile occupancy short K latency hiding' --limit 5` and
`… 'fuse elementwise kernels launch overhead' --limit 5`; cite page ids.

Prior art in this lane:
- the expert kernel's exactness argument: Stage-2 unit 4, `campaigns/inkling2-native-m5ultra/evidence/s2u4-salvage/`;
- the row-local fusion pattern and kill switches: units 3–4, `runs/native-verify-glue-fusion-exact-{a,b}/RESULT.md`;
- the unit-2 kernels: `git log a0d621d8 -3`.

**Optional evidence.** The capture service gives named kernel time for your commit. Read the docstring of
`/Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py` first, and request e1k (named in the manager's
last three captures). Analyze from the control checkout with `python3 -m enginetailor headroom report`. This is evidence,
never acceptance.

## 3. Boundaries

- **Scope:** the decode/verify/draft kernels and their row-local glue, in `vendor/model_impl.py`, `vendor/kernels.py`,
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
  - suite ≤ 305.94 s → `WIN` (`default_on: true`, `win_bar_met: true`);
  - otherwise `ENABLE` (`default_on: true`, `strategic_merge: true`).
  - Either way: `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`.
- **Integration rule fails, or the trial is not ADMITTED:** `STOP`, with the failing prompt lengths or cells in `regressions`.
- **R0 STOP, or no rung:** `STOP` with the priced numbers. `direction_outcome: TESTED_STOP`,
  `direction_reason_code: MEASURED_STOP`.

**Common fields:**
- `slug: native-verify-gpu-residual-a`
- `gate:` the `gate_native_judge` result
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `metric_before: 322.04`, `metric_after:` your full trial's suite
- `recipe_outcomes: none`
- `direction_id: native-verify-gpu-residual`
- `direction_evidence: RESULT.md,runs/native-verify-gpu-residual-a/r0/price.json`
- `summary:` one line

**Body:**
- the R0 price table per rung (microbenchmarks, census of adjacent row-local kernels) and which falsifiers fired;
- per rung: what changed, `array_equal` counts, dispatches removed, the raw paired samples in order, and ms saved per cycle;
- the six-cell identity table;
- the judge trials (fast and full) with all six cells vs R;
- the integration-rule check: TTFT sums per prompt length, TPOT per cell.

## 5. Self-check before TASK-DONE

0. The done criterion above holds.
1. `array_equal` holds per call and for logits, taps and KV/conv state per verify cycle and decode step, with numbers;
   per rung, the kernel or merge it changed and the dispatch count before and after.
2. Token identity on the six full-length judge cells and the gate prompts. MTP-on == MTP-off.
3. The prefill path is unchanged (`git diff` shows no prefill branch touched).
4. The integration rule is checked per prompt length (TTFT sums) and cell by cell (TPOT) against trial 52, and `regressions` says exactly what was found.
5. No protected file was touched. The judge measured the exact final HEAD. Nothing was committed after the full trial.
6. The front matter parses.

## 6. Pre-registered paired protocol (per rung)

- **Setup.** One process under the lock, with model and draft loaded once and MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = this rung's switch off (earlier rungs on); B = on.
- **Primary metric.** TPOT over 256 decode tokens at e1k.
- **Guards.** TPOT over 128 decode tokens at e100k must not regress by > 1%. e1k TTFT must stay within 2%.
- **Pass rule.** Every e1k pair is positive, the median is > 0, and the guards hold. No dropped pairs, no re-runs, no
  optional stopping. For rung 1, a tiling sweep is screened standalone (R0); only the chosen tiling runs the paired
  protocol, and it is committed only if it passes.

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

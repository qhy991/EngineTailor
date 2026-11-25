---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-mtp-draft-cost-b/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-mtp-draft-cost-b-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: "speculative-acceptance-beats-the-bandwidth-wall,speculative-attention-arithmetic-changes-cycle-count"
direction_id: "native-mtp-draft-cost"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 54, tree == base 74875921, 320.57 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 304.54 s (-5% vs R); ENABLE = integration rule holds and suite < 320.57 s"
headroom_citation: "draft parameter inventory of capture manager-s3-tip4-e1k-1 (d2c96a76): 0.390 GB per proposal block, 262 MB of it FP32 (layers.N.mlp 203 MB, self_attn 75 MB); runs/native-mtp-draft-cost-a/RESULT.md: draft 1.56 ms one-buffer per e1k cycle after unit 6 (block forward 0.98 + Markov steps 0.56); runs/native-verify-gpu-residual-a/RESULT.md: verify kernels near exhausted under exactness; cycle GPU-bound"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 270
---

# TASK native-mtp-draft-cost-b: Stage 3, unit 8 — the DSpark draft's own weights and glue (round 2)

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is recorded in the campaign PLAN).
Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-mtp-draft-cost-b`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-mtp-draft-cost-b` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-3 lane tip **`74875921`** (`7487592175273268d7ce25c0ae2ceed8422997f6`). MTP on, DSpark depth 2. The verify is exact: every verify row
  is bit-equal to the 1-row decode step, and MTP-on is token-identical to MTP-off. Stage-3 units already in the base:
  - exact loop-mix `gemv_t` and the one-pass looped in_proj;
  - glue rounds 1 and 2: `RUNTIME_G_VIEWS/MOE/CONVF/FOLD/XGATE/LTAIL`;
  - split submission of the exact verify (unit 5: `async_eval` every 4 visits);
  - draft-only q4 DSpark heads on the k used rows (unit 6, `RUNTIME_D_HEAD_BITS = 4`);
  - the w13 expert qmv + swiglu in one launch (unit 7, `RUNTIME_R2_SWIGLU_EPI`).

  Merge nothing.
- **Reference R:** **judge ledger trial 54**, whose tree equals the base, same host, today: **ADMITTED 320.57 s**.
  `metric_before: 320.57`. Cells (TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.2522 | 9.278 |
  | e10k/o1024 | 1.9606 | 9.598 |
  | e100k/o1024 | 24.6224 | 12.231 |
  | e1k/o8192 | 0.2745 | 8.996 |
  | e10k/o8192 | 1.9774 | 8.374 |
  | e100k/o8192 | 24.6416 | 11.322 |

- **Integration rule (pre-registered; governs `regressions`).**
  - For each prompt length, the **sum of the two cells' TTFT medians** must be ≤ 1.02 × R's sum (R: e1k 0.5267 s, e10k 3.9380 s, e100k 49.2640 s).
  - **Every cell TPOT** must be ≤ R.
  - `WIN` needs the rule and suite ≤ 304.54 s. `ENABLE` needs the rule and suite < 320.57 s.
  - Why TTFT is judged per prompt length: at e1k, a median of 3 spreads 247–262 ms between trials of an unchanged prefill
    (`campaigns/inkling2-native-m5ultra/evidence/PREREG-glue-fusion-b-reference-20261125T1550Z.md`). A real per-request cost
    moves both cells of a prompt length.
  - Write `regressions: none` **only** when the rule holds. Otherwise list the failing prompt lengths or cells there, and
    explain in the body.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are `native-mtp-draft-cost-b-<fast|full>-<n>`.
- **Time (hard).** Wall 270 min. If no rung is committed by dispatch + 160 min, STOP without a trial and report what you
  measured. **Start the full trial no later than dispatch + 210 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

The verify cycle is GPU-bound: 94–98% occupancy in every host phase, from the manager's capture of `d2c96a76`. T7 found the
verify kernels close to exhausted under exactness:
- the best exact w2 tiling was 1% faster than stock;
- a removed short launch is worth only about 1 µs now.

The DSpark draft is still on the GPU critical path:
- **Draft GPU per e1k cycle** after unit 6 (`runs/native-mtp-draft-cost-a/RESULT.md`, "Not done"): 1.56 ms one-buffer,
  made of the block forward (0.98 ms) and two Markov steps (0.56 ms).
- **The draft's own weights** (`draft.*` in the parameter inventory of capture `manager-s3-tip4-e1k-1`, 0.390 GB):
  - `layers.N.mlp` 203 MB;
  - `layers.N.self_attn` 75 MB;
  - `markov_head.markov_w1` 103 MB, an embedding: only gathered rows are read;
  - `markov_head.rnn_proj` 7.9 MB.
- **Dtypes:** 262 MB of the draft's weights are FP32 and 128 MB BF16. Every proposal block reads the layer weights for its
  8 non-causal rows.

**Why outputs stay token-identical whatever the draft does** (same as unit 6): the verify is exact, so accepted tokens must
equal the target's argmax. The draft changes only acceptance and cycle count. Unit 6's draft-only q4 heads moved
acceptance by under 1.4% and left the judge texts byte-identical (18/18).

**Rungs, each paired on TPOT with acceptance recorded per arm:**
- **R1, draft-only lower-precision layer weights.** Prepare once at `attach_draft`: FP32 → BF16, then q8, then q4 (MLX
  affine, group 64) for the draft's attention and MLP projections, and `rnn_proj`. The target is untouched. Expected
  −0.2..−0.5 ms per cycle: fewer bytes, plus BF16/quantized kernels replacing FP32 ones on 8 rows.
- **R2, exact draft glue.** In the block forward and the Markov step (`step_logits`: concat, rnn_proj, sigmoid/tanh blend,
  folded head, softcap, vocab mask, full-vocab argmax over 201,024), fuse row-local chains with the units 3–4 rules. A fused
  softcap + mask + argmax over the vocabulary must return the same index as the stock chain (`array_equal` on proposals and
  logits). Expected −0.1..−0.3 ms.
- **R3 (optional), anything else priced in R0**, for example draft attention over its ring, or the `markov_w1` gather.

**Expected.** −0.3..−0.7 ms per e1k cycle; TPOT −2..−4%; suite −1.5..−3.5% vs R.

**Falsifier (per rung, pre-registered).**
- **R1:** not committed unless the paired e1k TPOT gain is positive in every pair (acceptance is reported, not ruled on).
- **R2:** not committed unless `array_equal` holds on proposals and logits and the paired rule holds.
- **Task-level STOP:** R0 prices the draft's GPU at < 0.6 ms per e1k cycle (production packing), or no rung commits.
- The final outputs must be token-identical to the base. If they are not, that exposes a verify-exactness bug: STOP and
  report it.
- The full trial must be ADMITTED.

## 2. Method

1. **R0, price (≤ 30 min).**
   - One-command-buffer GPU time of `propose` (k = 2) on real e1k and e100k state, split into block forward per layer
     (attention, MLP) and Markov steps, at FP32/BF16 as loaded.
   - The production paired cycle with the draft weights cast to BF16 (a quick probe).
   - List the draft's primitives per proposal (`mx.export_to_dot`).
   - Write `runs/native-mtp-draft-cost-b/r0/price.json`. **Apply the task-level falsifier.**
2. **R1.**
   - One `RUNTIME_D_*` switch with a bits setting: 0 = as loaded, 16 = BF16, 8, 4.
   - Run the paired protocol per setting against R1-off, in order BF16 → q8 → q4. Pick the best setting that passes; ties go
     to the higher precision. Pre-register this order and tie rule in `runs/native-mtp-draft-cost-b/r1/preregistration.md` **before the first
     timing**.
   - Peak memory: a q4 copy is about +0.03 GB; the FP32 originals stay for the rollback setting 0.
   - **Commit on pass.**
3. **R2.** Exact fusions with the same checks; **commit on pass**.
4. **Identity.**
   - The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the 3 gate prompts ×
     128 tokens, with MTP on and MTP-on == MTP-off.
   - Report `tokens_per_cycle` per cell vs the base.
   - Split the runs; tool calls cap at 10 min.
5. **Judge.** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`, RESULT.md and `worker_handoff`.

Load and cite:
- `skills/enginetailor-acceptance/SKILL.md`. The draft-only numerics change must not reach the output; say which bar
  applies.
- `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`).
- Unit 6 (`runs/native-mtp-draft-cost-a/RESULT.md`) for the q4 preparation and the paired tooling.

## 3. Boundaries

- **Scope:** the DSpark draft (`vendor/mtp_draft.py`), its preparation at `attach_draft` (`native.py`), and the kernels it calls, in `vendor/model_impl.py`, `vendor/kernels.py`,
  `vendor/fused_glue.py`, `vendor/mtp_draft.py`, `native.py`.
  - The prefill path is byte-for-byte unchanged.
  - Outputs stay token-identical to the base, and MTP-on stays identical to MTP-off.
  - No EOS, position, prompt or cell special-casing.
  - No arithmetic narrowing **of the target**: the verify, the target lm_head and every target weight stay as they are. A
    draft-only lower-precision copy is allowed (R2) because the exact verify keeps the outputs token-identical.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md

Run the front-matter check from `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 4.

**Verdict:**
- **ADMITTED full trial, a rung committed, integration rule holds:**
  - suite ≤ 304.54 s → `WIN` (`default_on: true`, `win_bar_met: true`);
  - otherwise `ENABLE` (`default_on: true`, `strategic_merge: true`).
  - Either way: `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`.
- **Integration rule fails, or the trial is not ADMITTED:** `STOP`, with the failing prompt lengths or cells in `regressions`.
- **R0 STOP, or no rung:** `STOP` with the priced numbers. `direction_outcome: TESTED_STOP`,
  `direction_reason_code: MEASURED_STOP`.

**Common fields:**
- `slug: native-mtp-draft-cost-b`
- `gate:` the `gate_native_judge` result
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `metric_before: 320.57`, `metric_after:` your full trial's suite
- `recipe_outcomes:` classify the two task recipes (`<id>=HELD|DID_NOT_HOLD|NOT_APPLICABLE`, `;`-separated)
- `direction_id: native-mtp-draft-cost`
- `direction_evidence: RESULT.md,runs/native-mtp-draft-cost-b/r0/price.json`
- `summary:` one line

**Body:**
- the R0 price table (draft parts per layer and Markov step, one-buffer GPU; primitives per proposal);
- per rung: what changed, `array_equal` counts (R1, R3), acceptance histograms per arm (R1), the raw paired samples in order,
  and ms saved per cycle;
- the six-cell identity table;
- the judge trials (fast and full) with all six cells vs R;
- the integration-rule check: TTFT sums per prompt length, TPOT per cell.

## 5. Self-check before TASK-DONE

0. The done criterion above holds.
1. R2/R3: `array_equal` of proposals and their logits, with numbers. R1: the target path unchanged (`git diff`), acceptance
   per arm reported, and the paired rule held on TPOT.
2. Token identity on the six full-length judge cells and the gate prompts. MTP-on == MTP-off.
3. The prefill path is unchanged (`git diff` shows no prefill branch touched).
4. The integration rule is checked per prompt length (TTFT sums) and cell by cell (TPOT) against trial 54, and `regressions` says exactly what was found.
5. No protected file was touched. The judge measured the exact final HEAD. Nothing was committed after the full trial.
6. The front matter parses.

## 6. Pre-registered paired protocol (per rung)

- **Setup.** One process under the lock, with model and draft loaded once and MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = this rung's switch off (earlier rungs on); B = on.
- **Primary metric.** TPOT over 256 decode tokens at e1k.
- **Guards.** TPOT over 128 decode tokens at e100k must not regress by > 1%. e1k TTFT must stay within 2%.
- **Pass rule.** Every e1k pair is positive, the median is > 0, and the guards hold. No dropped pairs, no re-runs, no
  optional stopping. For R1, run BF16, q8 and q4 each as their own protocol against R1-off, in the pre-registered order;
  commit only a setting that passes. Record `tokens_per_cycle` for every request.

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

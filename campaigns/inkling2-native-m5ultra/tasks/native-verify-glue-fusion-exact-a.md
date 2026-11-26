---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-glue-fusion-exact-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-glue-fusion-exact-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.5"
recipe_ids: "none"
direction_id: "native-verify-dispatch-overhead"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 43, tree == base e90c4137, 398.11 s): every cell TTFT <= 1.02 x R and every cell TPOT <= R. WIN = integration rule holds and suite <= 378.20 s (-5% vs R); ENABLE = integration rule holds and suite < 398.11 s"
headroom_citation: "runs/native-s3-kernel-attribution-a/RESULT.md (named e100k shader timeline on 0d6d3c06): ~1,900 dispatches per verify cycle with ~2.2 us of in-buffer non-kernel GPU time each (4.26 ms e1k / 5.22 ms e100k per cycle) plus 1.79 ms of glue kernels in ~1,350 dispatches; realistic 52 s / upper 103 s of the 427 s suite; glue census campaigns/inkling2-native-m5ultra/planning-drafts/glue-census-e100k-from-T1.md. Owner widened the Stage-3 scope to include it: OWNER-NOTE-20261125T1100-stage3-scope-widened.md"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 300
---

# TASK native-verify-glue-fusion-exact-a: Stage 3, unit 3 — fewer, fused dispatches in the exact verify cycle

**Flow:** `ralph_loop` (single agent; the deviation from the owner's `rlar` default is recorded in the campaign PLAN).
Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-glue-fusion-exact-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-glue-fusion-exact-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-3 lane tip **`e90c4137`**: the seed plus unit 2 (exact BF16-transport loop-mix `gemv_t` and the
  one-pass looped in_proj). MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to the 1-row decode
  step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial 43**, whose tree equals the base, same host, today: **ADMITTED 398.11 s**.
  `metric_before: 398.11`. Cells (TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.2544 | 12.308 |
  | e10k/o1024 | 1.9602 | 12.848 |
  | e100k/o1024 | 24.6445 | 15.259 |
  | e1k/o8192 | 0.2722 | 11.924 |
  | e10k/o8192 | 1.9810 | 10.909 |
  | e100k/o8192 | 24.6463 | 14.160 |

- **Integration rule (pre-registered; governs `regressions`):** every cell TTFT ≤ 1.02 × R and every cell TPOT ≤ R.
  - `WIN` needs the rule and suite ≤ 378.20 s.
  - `ENABLE` needs the rule and suite < 398.11 s.
  - Write `regressions: none` **only** when the rule holds. Otherwise list the failing cells there and explain in the body.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are `native-verify-glue-fusion-exact-a-<fast|full>-<n>`.
  That means "Pages free" ≥ 40 GB, no model process alive, and a ≥ 3 min wait after your own model exits before a judge
  request.
- **Time (hard).** Wall 300 min.
  - If no rung is committed by dispatch + 180 min, STOP without a trial and report what you measured.
  - **Start the full trial no later than dispatch + 240 min.**
  - Commit nothing after the full trial.

## 1. Hypothesis (manager)

T1's named e100k shader timeline (`runs/native-s3-kernel-attribution-a/RESULT.md`, R2) counted the verify cycle's
dispatches:
- **~1,900 per cycle**;
- **~1,350 of them glue**, kernels with a 1.1–2 µs median;
- each dispatch carries **≈ 2.2 µs of in-buffer non-kernel GPU time**. That totals 4.3 ms per cycle at e1k and 5.2 ms at
  e100k, and it counts as GPU busy.

Census by family, from `campaigns/inkling2-native-m5ultra/planning-drafts/glue-census-e100k-from-T1.md`, in dispatches per
cycle on the pre-unit-2 seed:

| family | dispatches per cycle |
|---|---|
| MLX compiled elementwise chains | 410 |
| strided/general copies | 246 |
| `et_inkling2_rms_fused` | 159 |
| `et_inkling2_conv_window` | 141 |
| MLX gather | 128 |
| `et_inkling2_l2_clip` | 120 |
| attn_res kernels | 118 |
| MLX `rms_norm` | 81 |
| small reductions | 76 |

Most of these are **row-local** (per element or per row, with no reduction across rows). The exact verify keeps them
batched, so fusing a chain of row-local ops into one kernel can be **bit-exact**, provided the fused kernel performs the same
per-element operations in the same order with the same intermediate roundings, and none of them is contracted into an FMA
unless the original was. Stage-2 unit 6 (`native-decode-glue-fusion-exact-a`: L2 clip, RMSNorm + casts, conv window) proved
the pattern on this stack.

**What a removed dispatch is worth:**
- T1 measured ≈ 2.2 µs in-buffer per dispatch boundary in production packing.
- Stage-2 unit 6 measured ≈ 1.2 µs of GPU per removed launch with one-command-buffer timing.
- So measure in **production packing** (paired TPOT), not only in one-buffer mode.

**Expected.** −400..−900 dispatches per cycle, which is −1.0..−2.5 ms per cycle; TPOT −4..−10%; suite −3..−8% vs R.

**Falsifier (pre-registered).** Any one of these:
- R0's in-chain microbenchmark shows < 1.0 µs per removed dispatch in production packing **and** the base's glue kernels
  total < 1.5 ms per e1k cycle;
- a rung that removes N dispatches per cycle saves < 1.5 µs × N of paired e1k cycle time;
- no fused variant is `array_equal` to the current outputs;
- the paired e1k TPOT gain is not positive in every pair;
- the full trial is not ADMITTED.

## 2. Method

1. **R0, census and price (≤ 45 min).**
   - **Count.** On the base, count the kernel-launching primitives of one exact verify cycle and one draft proposal, by
     source site, with `mx.export_to_dot`. Unit 2's tool `runs/native-verify-loop-mix-exact-a/evidence/r0/census.py` shows
     the method. Group the counts by visit type (layer 0, sliding, full, loop-core passes 2–3 with messages) and by function:
     `_pre`/`_xstep_pre_compiled`, attention prep and KV publish, `_post`, attn_res mixing, MoE route/gather/combine, conv
     windows, taps, the draft.
   - **Price the dispatch.** Measure the marginal in-chain cost of one extra trivial dispatch in production packing: a chain
     of N tiny kernels inside a real verify cycle versus without them, paired.
   - **Price the glue.** Measure the glue kernels' own GPU time per cycle with one-command-buffer timing (as in
     `campaigns/inkling2-native-m5ultra/evidence/s2u6-salvage/worker-RESULT.md`).
   - **Output.** Write `runs/native-verify-glue-fusion-exact-a/r0/census.json` and `price.json`, plus a table of the ten largest chains: site, dispatches
     per cycle, row-local or not, and fusion plan. **STOP per the falsifier if it fires.**
2. **R1..Rn, fuse the largest row-local chains** in order of dispatches removed per hour of work.
   - Typical candidates:
     - the per-visit norm → clip → cast → conv-window chain as one kernel;
     - copies and gathers folded into the consumer by indexing in place;
     - adjacent compiled elementwise regions merged;
     - the attn_res mix with its neighbouring casts.
   - Rules for every rung:
     - one `RUNTIME_*` kill switch per rung, defaulting on;
     - the same change on the 1-row decode and the L-row verify, so the verify stays bit-equal to the decode;
     - the prefill path stays byte-for-byte unchanged.
   - Checks for every rung:
     - `array_equal` per call on real e1k and e100k tensors (every visit type);
     - then logits, taps and KV/conv state bit-equal to the base for full verify cycles and decode steps;
     - the dispatch count before and after;
     - the paired protocol (section 6).
   - **Commit each rung that passes.** Re-census after each commit.
3. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the 3
   gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
4. **Judge.** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`, RESULT.md and `worker_handoff`.

**Skills and references.**
- Load and cite: `skills/enginetailor-launch-graph/SKILL.md` (dispatch-bound work), `skills/enginetailor-profiling/SKILL.md`,
  `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`).
- KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'fuse elementwise kernels launch overhead fast math' --limit 5`.
  Cite page ids.
- Prior exact fusions: `vendor/kernels.py` `et_inkling2_rms_fused`, `et_inkling2_l2_clip`, `et_inkling2_conv_window`
  (Stage-2 unit 6), and the unit-2 kernels (`git log -1 e90c4137`).
- MLX compiled-kernel source generation (`mlx/backend/metal/compiled.cpp`, MLX 0.32.4) shows the exact per-element code a
  compiled region emits. Cite what you copied.

**Optional evidence.** The capture service (`/Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py`;
read its docstring first) gives named shader time for your committed candidate. Only e100k captures recorded names in T1.
Analyze from the control checkout with `python3 -m enginetailor headroom report`. This is evidence, never acceptance.

## 3. Boundaries

- **Scope:** decode, verify and draft dispatch structure in `vendor/model_impl.py`, `vendor/kernels.py`,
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
  - suite ≤ 378.20 s → `WIN` (`default_on: true`, `win_bar_met: true`);
  - otherwise `ENABLE` (`default_on: true`, `strategic_merge: true`).
  - Either way: `direction_outcome: TESTED_WIN`, `direction_reason_code: MEASURED_WIN`.
- **Integration rule fails, or the trial is not ADMITTED:** `STOP`, with the failing cells in `regressions`.
- **R0 STOP, or no rung:** `STOP` with the priced numbers. `direction_outcome: TESTED_STOP`,
  `direction_reason_code: MEASURED_STOP`.

**Common fields:**
- `slug: native-verify-glue-fusion-exact-a`
- `gate:` the `gate_native_judge` result
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `metric_before: 398.11`, `metric_after:` your full trial's suite
- `recipe_outcomes: none`
- `direction_id: native-verify-dispatch-overhead`
- `direction_evidence: RESULT.md,runs/native-verify-glue-fusion-exact-a/r0/price.json`
- `summary:` one line

**Body:**
- the R0 census and price tables;
- per rung: dispatches removed, `array_equal` counts, the raw paired samples in order, and µs saved per removed dispatch;
- the six-cell identity table;
- the judge trials (fast and full) with all six cells vs R;
- the integration-rule check, cell by cell.

## 5. Self-check before TASK-DONE

0. The done criterion above holds.
1. `array_equal` holds per call and for logits, taps and state, with numbers. Dispatch counts are reported before and after
   each rung.
2. Token identity on the six full-length judge cells and the gate prompts. MTP-on == MTP-off.
3. The prefill path is unchanged (`git diff` shows no prefill branch touched).
4. The integration rule is checked cell by cell against trial 43, and `regressions` says exactly what was found.
5. No protected file was touched. The judge measured the exact final HEAD. Nothing was committed after the full trial.
6. The front matter parses.

## 6. Pre-registered paired protocol (per rung)

- **Setup.** One process under the lock, with model and draft loaded once and MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = this rung's switch off (earlier rungs on); B = on.
- **Primary metric.** TPOT over 256 decode tokens at e1k.
- **Guards.** TPOT over 128 decode tokens at e100k must not regress by > 1%. e1k TTFT must stay within 2%.
- **Pass rule.** Every e1k pair is positive, the median is > 0, the guards hold, and the median cycle saving is
  ≥ 1.5 µs × the dispatches removed. No dropped pairs, no re-runs, no optional stopping.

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

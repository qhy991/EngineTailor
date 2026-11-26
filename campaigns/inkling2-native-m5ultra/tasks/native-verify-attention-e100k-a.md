---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-attention-e100k-a/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-attention-e100k-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: "none"
direction_id: "native-verify-attention-e100k"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 61, tree == base a1c8e7af, 318.12 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 302.22 s (-5% vs R); ENABLE = integration rule holds and suite < 318.12 s"
headroom_citation: "campaigns/inkling2-native-m5ultra/planning-drafts/e100k-decode-attribution-3b7c0bc2.txt (manager attribution of capture native-s4-floor-reanchor-a-e100k-1, decode window, 61 cycles): full-attention verify pass 1 xattn_pass1_rows L3 WINDOW0 BLOCKS128 = 8 calls x 557 us = 4.385 ms per e100k cycle for 419.7 MB of K+V per call (753 GB/s, 69% of the 1094 GB/s in-session anchor; floor 3.07 ms/cycle, gap 1.33 ms); ~4,608 e100k cycles per suite (1 ms/cycle = 4.6 s)"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 270
---

# TASK native-verify-attention-e100k-a: Stage 4 — stream the long-context verify attention closer to the roof (exact)

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-attention-e100k-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-attention-e100k-a` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`a1c8e7af`** (`a1c8e7af17cd99cfc3f225d49b2a5abf61490b19`; tree == `fa92518e`, the Stage-4 tip after the lm_head screen). MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to
  the 1-row decode step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial 61** (`fa92518e`, tree == base, same host, today; integrated through the pre-registered same-host rule vs trial 62): **ADMITTED 318.12 s**. `metric_before: 318.12`.
  Cells (ledger values; TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.25738 | 9.1984 |
  | e1k/o8192 | 0.27794 | 8.8520 |
  | e10k/o1024 | 1.97268 | 9.5104 |
  | e10k/o8192 | 1.99836 | 8.2649 |
  | e100k/o1024 | 24.71788 | 12.1867 |
  | e100k/o8192 | 24.78121 | 11.2722 |

- **Integration rule (pre-registered; governs `regressions`).** For each prompt length the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (R: e1k 0.53532 s, e10k 3.97105 s, e100k 49.49909 s), and **every cell TPOT** ≤ R. `WIN` needs the rule and suite ≤ 302.22 s
  (−5% vs R); `ENABLE` needs the rule and suite < 318.12 s. Write `regressions: none` **only** when the rule holds.
  - Host note (evidence, not a rule change): today's four trials of one runtime span 320.42–321.93 s, and the e1k TTFT sum
    moved +1.9% between 01:20Z and 04:00Z on an unchanged tree (`evidence/PREREG-lmhead-screen-reference-20261126T0400Z.md`).
    Your change does not touch prefill; report your own same-session prefill A/B so a TTFT reading can be judged.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-verify-attention-e100k-a-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request stays
  queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **Time (hard).** Wall 270 min. R0 decides by dispatch + 60 min. If nothing is committed by dispatch + 180 min, STOP
  without a trial. **Start the full trial no later than dispatch + 215 min.** Commit nothing after the full trial.

## 1. Hypothesis (manager)

- **Where the time is** (manager attribution of the worker capture `native-s4-floor-reanchor-a-e100k-1` of `3b7c0bc2`,
  decode window only, 61 cycles: `campaigns/inkling2-native-m5ultra/planning-drafts/e100k-decode-attribution-3b7c0bc2.txt`).
  The e100k verify cycle is 21.78 ms untraced; named kernels: attention 5.16, experts 4.53, glue 3.73, dense 2.28,
  lm_head 0.80 ms/cycle. The single largest row is the full-attention pass 1,
  `et_inkling2_xattn_pass1_rows<…, L 3, WINDOW 0, BLOCKS 128>`: **8 calls/cycle × 557 µs = 4.385 ms/cycle**.
  - Each call streams one full layer's K + V at ≈ 102.4k keys: 102,464 × 8 KV heads × 128 × 2 B × 2 = **419.7 MB** →
    **753 GB/s ≈ 69%** of the in-session read anchor (1094 GB/s; dependent BF16 streaming fit 1097–1146 GB/s, Stage-4 T1
    R3). Floor ≈ 384 µs per call = 3.07 ms/cycle; **gap ≈ 1.33 ms per e100k cycle**.
  - Suite weight: ≈ 4,608 e100k verify cycles per suite (512 + 4,096) → 1 ms/cycle at e100k ≈ 4.6 s ≈ 1.4%; e10k adds a
    tenth of the bytes per cycle over ≈ 5,300 cycles.
- **Why it is below the roof (from the source, `vendor/kernels.py _XATTN_PASS1` / `_XATTN_PASS1_ROWS`).** Grid = 8 KV
  heads × 128 blocks = 1024 threadgroups of GQA × L = 9 simdgroups. Every simdgroup loads **the same** K and V rows of its
  KV head itself (8-byte loads per lane, TK = 4 keys in flight), so each key is read 9× from device memory/L1 per
  threadgroup and memory-level parallelism per byte is low.
- **Exact levers (the per-(row, block) arithmetic is untouched):**
  1. **Cooperative staging.** The 288 threads of a threadgroup load each TK-key slab of K and V once (16-byte loads)
     into threadgroup memory; every simdgroup then reads its lanes' elements from there and runs the identical sequence
     (same `qk_per_thread` slice, `simd_sum`, rel-bias add, online max / `fast::exp` / sum, `o = o·factor + exp·v`, in
     the same key order i = block, block + BLOCKS, …, same TK grouping and same tail loop). Loaded values are the same
     BF16 bits, so the output is bit-identical.
  2. **Deeper prefetch / double buffering** of those slabs (loads of slab j+1 overlap compute on slab j).
  3. Pass 2 and `BLOCKS = 128` are **unchanged** (changing the partition changes the arithmetic and breaks MTP-on ==
     MTP-off, because the 1-row decode runs MLX's `sdpa_vector_2pass` with the same partition).
  Sliding-window layers (`WINDOW 1024`, 8.3 µs × 39/cycle) may take the same kernel if it is exact there too; not required.
- **Expected.** 69% → 85–92% of the anchor: **−0.8..−1.1 ms per e100k cycle**, ≈ **−0.1 ms per e10k cycle**:
  suite **−1.2..−1.8%**. e1k unchanged.

**Falsifiers (pre-registered).**
- **Task-level STOP (R0):** at the production shape (real K/V of an e100k verify, L = 3, full layer), no exact variant is
  ≥ 1.15× faster than the current pass 1 (i.e. < 0.5 ms/cycle at e100k), or none is `array_equal` to it.
- **Per rung:** not `array_equal` per call (every full-attention visit of real e100k and e10k verify cycles, partials +
  sums + maxs and the pass-2 output), or the paired e100k TPOT gain not positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 (≤ 60 min).** Under the lock, one e100k request with a hook that keeps the inputs of ≥ 3 full-attention verify
   calls (q, K/V views, rel, sink, base) and one e10k request likewise (no behaviour change). Model-free on those inputs
   (dependent chain, best of ≥ 5, one command buffer): the current pass 1; candidate variants (staging slab TK ∈ {4, 8, 16},
   double buffer on/off, threads per load); `array_equal` of partials / sums / maxs **before** timing a variant. Write
   `runs/native-verify-attention-e100k-a/r0/price.json` and apply the task-level STOP.
2. **R1.** The fastest exact variant behind `RUNTIME_V_XATTN_STAGE` (default on when committed; off = the current
   kernel). Full layers only unless the sliding variant is also exact and faster. Prefill, the 1-row decode (MLX SDPA) and
   the draft are byte-for-byte unchanged.
3. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the
   3 gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
4. **Paired protocol** (section 6), then **judge** `fast`, then `full`, on the final HEAD. Then `gate_native_judge` +
   negative control, RESULT.md and `worker_handoff`.

Load and cite: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-profiling/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`. KernelWiki:
`/Users/infini-studio/src/metal-kernelwiki/mwiki query 'decode attention split-k kv streaming bandwidth threadgroup memory' --limit 5`
and `… 'sdpa vector 2pass metal' --limit 5`; cite page ids. Prior art: `runs/native-verify-attention-exact-a/RESULT.md`
(the rows-in-threadgroup proof).

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/model_impl.py` (routing / switch only).
- Prefill, 1-row decode and the draft are byte-for-byte unchanged. Outputs token-identical to the base. No EOS, position,
  prompt or cell special-casing. No arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4. RESULT.md / 5. Self-check

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–5, with this slug, direction
`native-verify-attention-e100k`, `metric_before: 318.12`, `direction_evidence:
RESULT.md,runs/native-verify-attention-e100k-a/r0/price.json`, and the rule vs trial 61.

## 6. Pre-registered paired protocol (per rung)

- **Setup.** One process under the lock, model and draft loaded once, MTP on. One untimed warm-up per arm.
  `mx.clear_cache()` between requests.
- **Order.** Five pairs, **AB BA AB BA AB**. A = this rung's switch off; B = on.
- **Primary metric.** TPOT over 128 decode tokens at **e100k**.
- **Guards.** e1k TPOT over 256 tokens must not regress by > 0.5%; e10k TPOT over 128 tokens must not regress; e100k
  TTFT within 1% (prefill untouched).
- **Pass rule.** Every e100k pair positive, the median > 0, the guards hold. No dropped pairs, no re-runs, no optional
  stopping.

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

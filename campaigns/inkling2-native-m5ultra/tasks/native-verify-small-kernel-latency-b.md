---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/inkling2/native.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/fused_glue.py,enginetailor/models/inkling2/vendor/mtp_draft.py,runs/native-verify-small-kernel-latency-b/"
integration_policy: automated
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-verify-small-kernel-latency-b-full-1 --candidate <commit> --tier full --wait"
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
win_bar: "Judge admission (unchanged): an ADMITTED full-tier native judge trial on the exact candidate commit (semantic PASS, 0 garbled, no cell TTFT > 2% above the oMLX MTP-off baseline, suite gain > 3% vs it). Integration (pre-registered, vs same-host reference R = judge trial 64, tree == base 8b5661da, 310.83 s): for each prompt length (e1k, e10k, e100k) the sum of the two cells' TTFT medians <= 1.02 x the same sum for R, and every cell TPOT <= R. WIN = integration rule holds and suite <= 295.29 s (-5% vs R); ENABLE = integration rule holds and suite < 310.83 s"
headroom_citation: "campaigns/inkling2-native-m5ultra/evidence/small-kernel-latency-a-salvage/ (task native-verify-small-kernel-latency-a, interrupted by an external SIGTERM): R0 price.json prices three exact rungs at -0.543 ms per verify cycle (loopmix_down permuted lane mapping -0.299, attn_res register variant -0.130, router BF16-transport TM1 -0.114), every candidate array_equal on all recorded decode and verify calls; R1 paired e1k TPOT/256 +2.254% 5/5 before the interruption; decode small kernels ~2.0 ms per cycle vs ~0.1 ms byte floor (planning-drafts/decode-small-kernels-3b7c0bc2.txt)"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 240
---

# TASK native-verify-small-kernel-latency-b: Stage 4 — finish the small-kernel latency unit from its salvaged patch (exact)

**Flow:** `ralph_loop` (Stage-3 recorded deviation from `rlar`). Section 5 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. either a **full** native-judge trial of the final HEAD has returned, or R0's pre-registered STOP fired;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-verify-small-kernel-latency-b`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-verify-small-kernel-latency-b` prints `HANDOFF READY`.

## 0. Base, reference, acceptance

- **Base:** the Stage-4 lane tip **`8b5661da`** (`8b5661da7734727ee849b15e41ea3af41ca36002`; tree == `6af2659d`). MTP on, DSpark depth 2. The verify is exact: every verify row is bit-equal to
  the 1-row decode step, and MTP-on is token-identical to MTP-off. Merge nothing.
- **Reference R:** **judge ledger trial 64** (`6af2659d`, tree == base, same host, today): **ADMITTED 310.83 s**. `metric_before: 310.83`.
  Cells (ledger values; TTFT s / TPOT ms):

  | cell | TTFT s | TPOT ms |
  |---|---|---|
  | e1k/o1024 | 0.25369 | 9.0535 |
  | e1k/o8192 | 0.27690 | 8.7787 |
  | e10k/o1024 | 1.96864 | 9.3937 |
  | e10k/o8192 | 1.97938 | 8.1538 |
  | e100k/o1024 | 24.61576 | 11.6010 |
  | e100k/o8192 | 24.62628 | 10.7039 |

- **Integration rule (pre-registered; governs `regressions`).** For each prompt length the **sum of the two cells' TTFT
  medians** ≤ 1.02 × R's sum (R: e1k 0.53059 s, e10k 3.94802 s, e100k 49.24204 s), and **every cell TPOT** ≤ R. `WIN` needs the rule and suite ≤ 295.29 s
  (−5% vs R); `ENABLE` needs the rule and suite < 310.83 s. Write `regressions: none` **only** when the rule holds.
  - Host note (evidence, not a rule change): on an unchanged tree today the e1k TTFT sum has moved by +1.9% between trials
    a few hours apart. Your change must not touch prefill; report your own same-session prefill A/B.
- **Judge, memory hygiene, lock, engine interpreter:** exactly as in
  `campaigns/inkling2-native-m5ultra/tasks/native-verify-loop-mix-exact-a.md`, section 0. Request ids are
  `native-verify-small-kernel-latency-b-<fast|full>-<n>`. A tool-call limit may kill the judge client while the request
  stays queued: poll `/tmp/enginetailor-inkling2-native-judge-501/receipts/<id>.json` until `status: done`.
- **No-commit outcome.** If you end without a candidate commit, the independent verifier will show RED (the gate binds
  the exact commit and the merged tip has no trial of its own); that is expected, report the STOP normally.
- **Time (hard).** Wall 240 min. The substrate commit and the exactness re-check by dispatch + 40 min. If no rung is
  committed by dispatch + 150 min, STOP without a trial. **Start the full trial no later than dispatch + 185 min.**
  Commit nothing after the full trial.

## 0a. Why a continuation, and what you start from (read first)

- Task `native-verify-small-kernel-latency-a` was **interrupted by an external SIGTERM** at 07:23:42Z, 64 min into its box
  (`worker-host.json`: `InterruptedError signal:15`), mid-way through its R1 paired run. Nothing was committed, so no
  result exists. This is not a scientific outcome; you finish the unit.
- **Everything it produced is salvaged** in `campaigns/inkling2-native-m5ultra/evidence/small-kernel-latency-a-salvage/`
  (`SHA256SUMS` there):
  - `uncommitted.patch` (sha256 `24c1b0914360e9a6ea465734822753f7cdb1ff7717e6d10435ff29f3a2eb31c4`): the R1–R4 implementation in `vendor/kernels.py` and `vendor/model_impl.py`,
    switches `RUNTIME_V_LM_PERM`, `RUNTIME_V_ATTNRES_REGS`, `RUNTIME_V_ROUTER_W16` (default True in the patch) and
    `RUNTIME_V_GATES_SGS8` (False). It applies cleanly to your base (checked by the manager).
  - `price.json` (R0: −0.543 ms per verify cycle for R1–R3, every candidate `array_equal` on all recorded calls; route_topk
    has no faster exact variant), `exactness.json`, `PREREGISTRATION.md` (+ its 06:56Z amendment dropping R4),
    `paired-ab-R1.json` / `paired-R1-R4.log` (the interrupted R1 run: e1k +2.254%, 5/5; e100k 3.5 of 5 pairs),
    `gemv-t-lane-sequence-permuted-copy-exact.md` (the worker's recipe draft).
- **Start:** `git apply` the patch, set all four switches' defaults to **False**, commit (`R0 substrate, switches off`).
  Re-run the exactness checks of `exactness.json` on this commit (they must reproduce: per-call `array_equal` on real
  decode + verify inputs, verify cycles bit-equal to sequential decode). Do **not** re-price R0 unless a check fails.
- **Paired protocol:** run the **pre-registered** R1 → R2 → R3 protocol of `PREREGISTRATION.md` (as amended) **from
  scratch in this session**; each rung that passes gets its own commit flipping only its switch default to True. The
  interrupted run is reported in RESULT and not used for any decision (it was cut by an external signal, not by optional
  stopping).
- **Shared GPU.** Another local session runs a MiniMax-H3 video job under the same `/tmp/enginetailor-metal.lock`.
  `lock_run` and the judge wait for it automatically. Record every wait > 2 min (start/end) in RESULT. Never signal,
  kill or touch a process that is not yours. If the lock is held for > 60 min at a stretch, write RESULT with what you
  have and STOP.

## 1. Hypothesis (manager)

- **The lesson of unit 5** (`runs/native-verify-attention-e100k-a/RESULT.md`): an exact decode kernel at 69% of the byte
  roof was bound by its per-key `simd_sum` shuffles, not DRAM; a transpose-reduce on `simd_sum`'s own xor tree plus
  wider register tiles made it 1.185× faster **bit-exactly**. The cooperative staging the manager proposed was slower.
  So: test loads-only and no-reduction copies first, then fix the actual bound.
- **The candidates** (manager attribution of the decode window of capture `native-s4-floor-reanchor-a-e100k-1`, 61 cycles;
  `campaigns/inkling2-native-m5ultra/planning-drafts/decode-small-kernels-3b7c0bc2.txt`; these kernels are
  context-independent and unchanged since, so e1k costs the same):

  | family (source) | calls / cycle | median | ms / cycle | bytes per call | why it looks latency-bound |
  |---|---:|---:|---:|---|---|
  | `et_inkling2_loopmix_down` (`kernels.loopmix_down_pair`, `_loopmix_tail_kernel("down")`) | 47.2 | 12.7 µs | **0.597** | 0.59 MB BF16 | ≈ 46 GB/s; grid `(sgs_total·64, n·rows)` is a handful of threadgroups; each lane's K-chain is long |
  | `omlx_inkling2_attn_res_{1_4,3_1,2_1,4_1,1_1}` (`kernels._attn_res_kernel`) | 119 | 3.8–8.8 µs | **0.695** | ≤ 0.2 MB | **one threadgroup per token row** (3 threadgroups at L = 3): dots over H = 2304, softmax, weighted sum |
  | `et_inkling2_multirow_gemv` float 3×2304×128 (router) | 47.2 | 6.4 µs | **0.300** | 1.18 MB FP32 | ≈ 184 GB/s (T1: dispatch-bound at its t0) |
  | `et_inkling2_loopmix_gates` | 47.2 | 4.2 µs | 0.242 | 0.59 MB | as `loopmix_down` |
  | `omlx_inkling2_route_topk` | 51.1 | 3.8 µs | 0.195 | tiny | 128-way top-8 per row |

  Sum ≈ **2.0 ms per verify cycle**; their byte floor is ≈ 0.1 ms. 1 ms per e1k cycle ≈ 15 suite s ≈ 4.8%.
- **Exact restructurings that keep every output's arithmetic sequence** (each output's partial sums over the same index
  sets, in the same order, reduced by the same tree, with the same final additions):
  - `attn_res`: the per-row partition is fixed by `TG` (thread h-stride), the `simd_sum` per simdgroup and the in-order
    `t += red[i][j]` over simdgroups. Spread one row's simdgroups over **several threadgroups** (each computes exactly one
    original simdgroup's `acc` and `simd_sum`), then a second pass sums `red` in the original j order, does the softmax
    and the weighted sum (itself parallel over h). Or keep one threadgroup and raise ILP. Price both.
  - `loopmix_down` / `loopmix_gates`: each lane's K-chain order is fixed (unit 2/4 of Stage 3 proved it against MLX
    `gemv_t`); more lanes per column would change it, but **more columns per launch, deeper load pipelining, or
    cooperative staging of the weight slab by extra loader threads** keep it.
  - router gemv / `route_topk`: more rows or outputs per launch; amortized reductions on the same tree.
- **Expected.** −0.4..−0.8 ms per verify cycle (all cells), suite **−1.9..−3.8%**.

**Falsifiers (pre-registered).**
- **Task-level STOP (R0):** model-free at the production shapes with real inputs, the best exact variants of the top three
  families together save < 0.25 ms per verify cycle, or none is `array_equal`.
- **Per rung (one per family):** not `array_equal` per call on real decode + verify inputs, or the paired e1k TPOT gain not
  positive in every pair → not committed.
- The full trial must be ADMITTED.

## 2. Method

1. **R0 — price (≤ 60 min).** Under the lock, one e1k request with a hook that keeps the real inputs of every call of the
   five families for ≥ 3 verify cycles and ≥ 3 decode steps (no behaviour change). Model-free on those inputs (dependent
   chain, best of ≥ 5, one command buffer, warm compile): the current kernel; a loads-only copy; a no-reduction copy
   (unit 5's diagnosis); then candidate exact variants. `array_equal` **before** timing any variant. Write
   `runs/native-verify-small-kernel-latency-b/r0/price.json` and apply the task-level STOP.
2. **Rungs**, ordered by R0 price per hour of work, one `RUNTIME_*` kill switch each (default on when committed), the
   same change on the 1-row decode and the L-row exact verify, prefill byte-for-byte unchanged. Each: `array_equal` per
   call (decode + verify, every visit type), then logits / taps / KV / conv state bit-equal for full verify cycles and
   decode steps; then the paired protocol (section 6); **commit on pass**.
3. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the
   3 gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
4. Judge `fast`, then `full`, on the final HEAD. Then `gate_native_judge` + negative control, RESULT.md and
   `worker_handoff`.

Load and cite: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`,
`skills/enginetailor-profiling/SKILL.md`, `skills/enginetailor-acceptance/SKILL.md`, `skills/enginetailor-launch-graph/SKILL.md`.
KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'small kernel latency occupancy few threadgroups apple gpu' --limit 5`
and `… 'simd_sum reduction tree shuffle cost' --limit 5`; cite page ids. Prior art: the unit-5 recipe
`runs/native-verify-attention-e100k-a/evidence/r1/recipes/simd-sum-transpose-reduce-exact.md`; Stage-3 loop-mix proofs
`runs/native-verify-loop-mix-exact-a/RESULT.md`, `runs/native-verify-glue-fusion-exact-b/RESULT.md` (R2).

## 3. Boundaries

- **Scope:** `vendor/kernels.py`, `vendor/model_impl.py`, `vendor/fused_glue.py`, `vendor/mtp_draft.py`, `native.py`.
  - Prefill byte-for-byte unchanged. Outputs token-identical to the base; MTP-on identical to MTP-off.
  - No EOS, position, prompt or cell special-casing. No arithmetic narrowing.
- **Never edit:** `gate.py`, `gate_native_judge.py`, `reference_scorer.py`, the oracle or pins, prompt files, `e2e.py`,
  `native_e2e.py`, `native_gate.py`, `semantic.py`, `native_semantic.py`, the baselines, the judge, the capture service, or
  `vendor/loader.py`.
- No installs, no pushes, no sudo. Never print credentials. Every file under `runs/**` ≤ 50 MiB.

## 4–6. RESULT / self-check / paired protocol

As `campaigns/inkling2-native-m5ultra/tasks/native-verify-gpu-residual-a.md` sections 4–6, with this slug, direction
`native-verify-small-kernel-latency`, `metric_before: 310.83`, `direction_evidence:
RESULT.md,runs/native-verify-small-kernel-latency-b/r0/price.json`, and the rule vs trial 64.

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

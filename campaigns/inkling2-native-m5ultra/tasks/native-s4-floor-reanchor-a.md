---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 150
hmz_protect: "/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-full-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-baselines/baseline-quick-omlx-mtpoff.json,/Users/infini-studio/.config/enginetailor/inkling2-native-judge/judge.json"
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "formal long-context commentary prompts (Wealth of Nations) at exactly 1024 / 10240 / 102400 chat-templated tokens, outputs 1024 and 8192 tokens, batch 1, greedy, ignore_eos, thinking budget 0, cold cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "text", "scope": "Formal long-context commentary: chat-templated inputs of 1024, 10240 and 102400 tokens, outputs of 1024 and 8192 tokens, batch 1, concurrency 1, greedy, ignore_eos, thinking budget 0, cold cache", "production_source": "Owner-specified workload (2026-11-22, carried into inkling2-native-m5ultra): formal prompts covering 1k/10k/100k and outputs of 1k-10k; equal weights over the six cells; prompts frozen in enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json", "metrics": {"prefill": {"protocol": "prompt_tokens / in-process TTFT per request (native_e2e prefill_tok_s)"}, "ttft": {"protocol": "in-process request start to first generated token, prefill and its sync included (native_e2e)"}, "tpot": {"protocol": "in-process decode time / (completion_tokens - 1) per request (native_e2e)"}, "request_latency": {"protocol": "TTFT + server generation_duration per request; primary metric suite_request_latency_s = sum over cells of the median"}, "peak_memory": {"protocol": "mx.get_peak_memory per request plus the judge's phys_footprint watch, reported, ceiling 84 GB"} }, "cases": [{"id": "e1k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e1k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 1024, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e1k (Wealth of Nations, chat-templated exactly 1024 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e10k-o8192", "role": "primary", "weight": 0.166667, "input_tokens": 10240, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e10k (Wealth of Nations, chat-templated exactly 10240 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o1024", "role": "primary", "weight": 0.166667, "input_tokens": 102400, "output_tokens": 1024, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}, {"id": "e100k-o8192", "role": "primary", "weight": 0.166665, "input_tokens": 102400, "output_tokens": 8192, "max_context_tokens": 1048576, "input_suite": "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json window e100k (Wealth of Nations, chat-templated exactly 102400 tokens)", "correctness_protocol": "inkling2_native_judge: native_semantic SEMANTIC PASS and 0 garbled (admission); native_gate teacher-forced + negative control recorded only", "regression_rule": "judge full tier, median of 3 vs stored oMLX MTP-off baseline: TTFT within 2%; suite gain > 3%; per-cell TPOT recorded only (decode is content-noisy)", "batch": 1, "concurrency": 1, "cache_state": "cold: --no-cache server, cached_tokens must be 0"}], "supported_input_lengths": [1024, 10240, 102400], "excluded_lengths": [{"input_tokens": 2048, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 4096, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 8192, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 16384, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}, {"input_tokens": 32768, "reason": "owner workload declares 1k/10k/100k formal windows; the 1k-16k gate suite (inkling2-prompts.json p1024/p4096/p16384) covers short-context correctness", "evidence": "runs/inkling2-native-m5ultra/validation/VALIDATION.md"}]}'
primary_metric: "suite_request_latency_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-s4-floor-reanchor-a-full-1 --candidate 3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5 --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-s4-floor-reanchor"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Read-only calibration (archive_only, verdict STOP): GATE PASS = an ADMITTED full-tier native judge trial on the exact Stage-4 seed 3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5 (runtime byte-identical to the qualified tip 74875921; judge admission: semantic PASS, 0 garbled, every cell TTFT <= 2% above the oMLX MTP-off baseline, suite gain > 3%) restated by gate_native_judge; that trial is also the same-host Stage-4 reference R. Deliverable = corrected tip work model, in-session anchor suite and the per-class measured-minus-attainable gap table with priced levers"
headroom_citation: "campaigns/inkling2-native-m5ultra/evidence/roofline-ladder-20261126/README.md: tip 74875921 e1k verify cycle 16.527 ms = floor 8.558 (51.8%) + GPU above floor 7.125 (43.1%) + idle 0.842 (5.1%); efficiency 55-65% depending on anchor (same capture: sum 1093 GB/s read-only, copy 937 GB/s read+write); the rule table's draft class still prices the BF16 lm_head (926 MB) and BF16 markov_w1 (103 MB) that T6 replaced with q4 draft-only copies"
budget_limit: "one bounded hmz worker task inside the 24 h Stage-4 window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 120
---

# TASK native-s4-floor-reanchor-a: Stage 4, item 1 — re-anchor the floor in-session and price every class's gap

**Read-only calibration** (`change_class: measurement`, `integration_policy: archive_only`). You write no tracked source and
make no commit (the handoff checks that the tree equals the dispatch base). Scripts and outputs live untracked under
`runs/native-s4-floor-reanchor-a/`. Flow: `ralph_loop`. Section 6 is your mandatory self-check before TASK-DONE.

**This task is done only when all four hold:**
1. the full judge trial of the base (R0) has returned, and the e1k capture (R1) has returned a receipt;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-s4-floor-reanchor-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-s4-floor-reanchor-a` prints `HANDOFF READY`.

**Hard time box:** 120 min wall. Write RESULT by dispatch + 110 min with whatever has been measured. Priority if time runs
short: R0 receipt → corrected work model (R2) → anchor suite (R3) → e1k class table (R4) → lever pricing (R6) → the rest.

## 0. Base, why, and what decides

- **Base:** the Stage-4 seed **`3b7c0bc2`** = trusted main `62b9c569` + the runtime files of the qualified Stage-3 tip
  `74875921`, byte-identical (the only `enginetailor/models/inkling2/` difference is the gate module's judge-config re-pin,
  which is protected and not runtime). Same tree runtime as judge trials **54 (320.57 s)** and **58 (320.91 s)**. MTP on
  (DSpark depth 2), exact verify. Merge nothing.
- **Why (owner, `campaigns/inkling2-native-m5ultra/OWNER-AUTHORIZATION-20261126-continuation-24h-stage4.md`, scope 1):**
  *"First task of the stage should be the calibration, not the optimization: re-anchor the floor in-session (read-only
  `sum` and read+write `copy` primitive in the same capture) so the target stops being a moving reference … Then attack the
  class with the largest measured-minus-floor gap."*
- **What is known** (`campaigns/inkling2-native-m5ultra/evidence/roofline-ladder-20261126/README.md`, `final.json`):
  - e1k verify cycle **16.527 ms** = floor 8.558 (51.8%) + GPU above floor 7.125 (43.1%) + idle 0.842 (5.1%).
  - The floor prices **all** traffic at the read-only `sum_bf16_4GiB` rate (1085 GB/s). The same capture's read+write
    `copy_neg_bf16_4GiB` reached 937 GB/s (`achievable_from` in `enginetailor/headroom/workmodel.py` takes the max).
  - Named rows: `gather_qmv_tile_swiglu` (w13) 2.530 ms/cycle (43.7 × 57.4 µs), `gather_qmv_tile` (w2) 1.435 ms/cycle
    (36.1 × 39.9 µs), `wide_gemv` 9×2304×8600 0.971 ms, lm_head `multirow_gemv` 3×2304×201024 0.800 ms (1 × 795.5 µs),
    four `multirow_gemv` families 2.68 ms, 1259 shader rows and 141 command buffers per cycle. Named covers 76% of busy.
- **What is suspect (the manager checked the inventory; you verify from code):**
  1. The rule table `enginetailor/headroom/rules/inkling2-verify.json` was written at `e02a1307`. Its **draft** class still
     prices `^lm_head\.` (BF16, 926 MB) and `^draft\.` including `draft.markov_head.markov_w1.weight` (BF16 [201024, 256],
     103 MB). Since Stage-3 T6 (`runs/native-mtp-draft-cost-a/RESULT.md`; `vendor/mtp_draft.py` `prepare`/`_D_HEAD_GROUP`,
     `RUNTIME_D_HEAD_BITS = 4`) the draft reads **q4 draft-only copies** of both, on the k used rows. The parameter
     inventory (`orchestrate/inkling2_capture_driver.py inventory()` → `module.parameters()`) does not see those copies.
     Expected effect: the draft class falls from 1.317 GB to roughly 0.5–0.6 GB, i.e. the floor is overstated by ~0.6–0.7 ms.
  2. The **dense** class counts every non-expert parameter at its stored width. Stage-3 T2
     (`runs/native-verify-loop-mix-exact-a/RESULT.md`) moved the loop-controller mixing to BF16 transport; check whether the
     inventory still counts FP32 copies or both.
  3. The expert `fraction` uses the distinct-expert share **0.698** measured at `e02a1307`. Re-measure it at the tip if you
     can do so from the capture or an in-process count; otherwise keep it and say so.
  4. The attention bytes are fixed at the e1k mid-request context (1152). Keep, but state the context the capture saw.
- **What decides.** Nothing is admitted here. The deliverable is the **class table (R4)** and the **priced lever list
  (R6)**, from which the manager dispatches the Stage-4 units. Two dependent directions are already registered and wait on
  this task: `native-verify-lmhead-screen` and `native-verify-expert-bandwidth`.

## 1. Tools

- **Judge** (outside your fence; never wrap a request in `lock_run`; it takes the accelerator lock itself). Precheck before
  every judge or capture request: `vm_stat` "Pages free" ≥ 40 GB and no model process alive (no `native_e2e` /
  `native_gate` / `native_semantic` / `inkling2_capture_driver`; if `ps` is denied, check that your last receipt is final
  and the capture service `status.json` has `current: null`).
```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native \
  request --id native-s4-floor-reanchor-a-full-1 --candidate 3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5 --tier full --wait
```
  A tool-call limit may kill the client while the request stays queued: the service owns it. Poll
  `/tmp/enginetailor-inkling2-native-judge-501/receipts/native-s4-floor-reanchor-a-full-1.json` until `status: done`.
- **Capture service** (outside your fence; freezes the commit, takes the lock, runs the trusted driver once untraced and
  once under `python -m enginetailor headroom capture --launch` with the shader timeline bound; the driver also runs the
  `achievable_rates()` anchors and writes `inventory.json`). Read the docstring of
  `/Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py` first.
```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py request \
  --id native-s4-floor-reanchor-a-e1k-1 --candidate 3b7c0bc22dbdf94ba7c9800aad38a46d457ac0a5 \
  --cells e1k --tokens 256 --time-limit 240 --wait --timeout 1500
```
  Results: `/tmp/enginetailor-metal-capture-501/results/<id>/`; receipt `…/receipts/<id>.json`. Shader names are missing
  in about 1 of 3 captures (host state, not configuration; PLAN Stage 3, 16:35Z). If `metal-shader-profiler-intervals`
  has 0 rows, re-request once (`-e1k-2`). Do not run `xctrace` yourself.
  - The manager's capture of the byte-identical runtime `74875921` (2026-11-26, 227k+ named rows) is a second sample you may
    use for cross-checks: `~/Research/inkling2-native-external-evidence/captures/manager-s3-final-74875921-e1k-1/`
    (`capture/`, `driver-untraced.json`, `inventory.json`). Your own capture is the in-session one.
- **Headroom tool** (pure Python, run from `/Users/infini-studio/Research/EngineTailor-internal`). Read
  `skills/metal-profile-report/references/headroom-report.md` first.
```bash
cd /Users/infini-studio/Research/EngineTailor-internal
python3 -m enginetailor headroom workmodel --inventory <results>/inventory.json \
  --rules <your corrected rules copy> --achievable <results>/driver.json --out <run dir>/work-e1k-corrected.json
python3 -m enginetailor headroom report --xml <results>/*.xml --driver <results>/driver.json \
  --phase e1k_TRACED --untraced-phase e1k_untraced --work-model <run dir>/work-e1k-corrected.json \
  --kernel-classes <your class map> --lang zh \
  --out <worktree>/runs/native-s4-floor-reanchor-a/e1k.html --json <worktree>/runs/native-s4-floor-reanchor-a/e1k.json
```
  Produce the report twice: once with the **unchanged** rule table (it must reproduce ≈ 8.56 ms; if not, explain) and once
  with your corrected copy. Never edit `enginetailor/headroom/rules/*` in place.
- **Your own Metal micro-benchmarks** (model-free; R3, R6). Run them with the engine interpreter (the oMLX app CPython
  3.11 + MLX 0.32.4 via `PYTHONHOME` / `PYTHONPATH`, as in earlier Stage-3 tasks; `enginetailor/models/inkling2/native.py
  python_env()` documents it) and **always under the lock**:
  `python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- <cmd>`. They wait automatically while the
  judge or the capture service holds the GPU. No model load of your own is needed; loading only `lm_head.weight` from the
  checkpoint for R6a is allowed (≈ 1 GB). Footprint ≤ 84 GB; swap growth ≤ 2 GB.

## 2. Protocol

**R0. Reference + gate (submit immediately).** The GPU is idle now. While it runs (~22 min), do R2 (CPU-only). Record all
six cells (TTFT, TPOT, request latency, tokens per cycle if present) in RESULT. This trial is the **same-host Stage-4
reference R** for every later integration decision; compare it cell by cell with trials 54 and 58 (same runtime) and state
the spread (this is a three-sample A/A on one tree).

**R1. Capture (after R0's receipt; wait ≥ 3 min and pass the precheck).** e1k as above (untraced twin on). Optional, only if
≥ 40 min remain after R4 is drafted: e100k `--cells e100k --tokens 128 --time-limit 420 --timeout 2100` (for the e100k
verify-attention direction). Record capture overhead (traced vs untraced cycle).

**R2. Corrected tip work model (CPU-only; may start during R0).** Copy the rule table into your run dir and audit every
rule against the code **at the base** (`vendor/mtp_draft.py`, `vendor/model_impl.py`, `vendor/kernels.py`, `native.py`):
what each verify cycle actually reads, at which width, how many times. For each changed rule: the old bytes, the new bytes,
and the code line that justifies it. Items 1–4 of section 0 at least. Output `work-e1k-corrected.json` and a diff table
(class, old GB, new GB, old floor ms, new floor ms).

**R3. In-session anchor suite (one process, under the lock, immediately before or after R1; ≤ 12 min of GPU).**
1. `sum` (read-only) and `copy` (read+write, bytes counted twice) at 4 GiB, exactly as `enginetailor/headroom/driver.py
   achievable_rates()`, so they tie to the capture's own anchors. Report both and their ratio.
2. **Per-dispatch size ladder in production packing.** A read-only streaming kernel (reduce or gemv-shaped, BF16 and 4-bit
   packed) over S ∈ {1, 2.5, 5, 14, 25, 40, 50, 100, 926} MB, run as (i) one dispatch and (ii) N back-to-back
   **dependent** dispatches in one command buffer (N ≈ 48, the visit count). Fit time(S) = t0 + S / BW_eff and report t0
   (the fixed cost per dependent dispatch: ramp + tail + barrier) and BW_eff. Best of ≥ 5, median reported too.
3. **Gathered read** mirroring the expert path: from a pool of 128 chunks of the expert sizes (w13 ≈ 3.0 MB, w2 ≈ 1.5 MB
   with their scales; derive the exact sizes from the inventory), read the 16–17 distinct chunks one visit touches. Same two
   packings.
4. **Minimum dependent-dispatch cost**: a chain of N tiny kernels (one threadgroup) vs N independent ones in one encoder.
   This is the unit price of a removed short dispatch on this box today (Stage 3 measured ≈ 2.5 µs host-bound and
   ≈ 1.05 µs GPU-bound in-cycle; the owner's bar for any glue unit is ≥ 1.5 µs saved per removed dispatch).
5. Say which anchor each class should be priced at, and why (weight streaming is read-mostly; writes are tiny).

**R4. The class table (main deliverable), e1k, per cycle, from your capture.** Rows: experts w13, experts w2, draft-block
experts (the 8-row `gather_qmv_tile*` calls), dense multirow families (one row each), wide in_proj, verify lm_head, draft
(layers / q4 head / Markov fold), attention, glue, attn_res, in-buffer non-kernel, idle. Columns:
named ms (state sampling coverage and the reconcile factor to GPU busy) | dispatches | bytes (corrected) | **byte floor**
at the in-session read-only rate | **dispatch-aware attainable** = Σ over dispatches of (t0 + bytes / BW_eff(size)) from
R3 | measured − attainable (ms) | achieved GB/s | share of roof (both anchors). Plus the restated waterfall (floor / above
floor / idle) with the corrected floor at both anchors, replacing the "55–65 %" range by one number per anchor.

**R5. The in-buffer non-kernel time** (≈ 3.4–3.7 ms per cycle; Stage 3 could not attribute it). Decompose it from the trace
into gaps at command-buffer boundaries (141 per cycle), at encoder boundaries, and between consecutive kernels inside one
encoder; give count × median gap for each. Compare the per-kernel gap with R3.4's price. This is the evidence for or
against any further dispatch-count unit.

**R6. Lever pricing for the Stage-4 units**, each in ms per e1k cycle and in **suite seconds** (use R0's cells: decode
seconds per cell ÷ cycles per cell; e100k cycles from R0's TPOT and tokens per cycle), at the attainable floor and at a
realistic 60 %, each with the falsifier the unit should start with:
- **(a) Verify lm_head certified screen** (direction `native-verify-lmhead-screen`). Model-free micro-benchmark in
  production packing at 3 rows: the current BF16 `kernels.multirow_gemv(lm_head.weight, h)` vs (q4 g`_D_HEAD_GROUP`
  quantized matmul over the same weight, as `mtp_draft.py` builds it) + a per-row bound gemv over a [201024, 2304/G]
  error matrix + selection of the top-K upper bounds (K ∈ {16, 64, 256}) + gather recheck of K rows. Random activations are
  fine for time; use the real `lm_head.weight` for the quantized copy so the error matrix has real magnitudes, and report
  the bound's median width in logits for a few random unit-norm rows (a looseness indicator only). **Do not implement the
  lever**; price it.
- **(b) Expert path** (direction `native-verify-expert-bandwidth`): measured − attainable for w13, w2 and the draft-block
  expert calls; what an exact merge of dispatches per visit could save at R3's t0.
- **(c) Dense multirow and the wide in_proj**: measured − attainable per family.
- **(d) Residual dispatch / glue**: R5 × R3.4; whether any chain clears ≥ 1.5 µs per removed dispatch.
- **(e) e100k verify attention** (`native-verify-attention-e100k`): from your e100k capture if taken, else from
  `runs/native-s3-kernel-attribution-a/` (seed `0d6d3c06`, older), saying which.
- **(f) Prefill** (`native-prefill-sliding-attention-nax`, `native-prefill-glue-r2`): restate
  `campaigns/inkling2-native-m5ultra/planning-drafts/prefill-price-e100k-from-T1.txt` against R0's TTFT; no new capture.
- **(g) MTP depth** (`native-mtp-depth-resweep`): restate the forecast with the corrected per-row costs if R4 changes them.

## 3. Boundaries

- Read-only: no tracked-file edits, no commits, no installs, no sudo, no pushes. Never print credentials.
- No model process of your own: every full-model load goes through the judge or the capture service. Do not run `xctrace`.
- Every GPU micro-benchmark holds the lock. Never wrap a judge or capture request in `lock_run`.
- Evidence under `runs/native-s4-floor-reanchor-a/` (≤ 50 MiB per file; copy the small results you use, cite the
  service's `results/<id>/SHA256SUMS`; never copy a `.trace`).

## 4. Skills

Read before R3: `skills/enginetailor-measurement-design/SKILL.md` (anchors and admission), `skills/metal-profile-report/SKILL.md`
and `references/headroom-report.md`, `skills/enginetailor-profiling/SKILL.md`. Query the Metal KernelWiki
(`$ENGINETAILOR_METAL_KERNELWIKI/mwiki query ...`) for dispatch ramp/tail cost and gemv bandwidth on Apple GPUs; cite page
ids. List what you used in RESULT.

## 5. RESULT.md

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','recipe_outcomes','direction_id','direction_outcome','direction_reason_code')]; assert all(d.get(k) for k in ('slug','verdict','direction_outcome')), 'FRONT MATTER BROKEN'"
```

**Front matter:**
- `slug: native-s4-floor-reanchor-a`
- `verdict: STOP` (read-only calibration)
- `gate:` run `PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .`; write `PASS` if it prints GATE PASS, otherwise `FAIL`.
- `default_on: false`, `win_bar_met: false`, `strategic_merge: false`, `regressions: none`
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `metric_before: 703.78` (the judge's oMLX MTP-off baseline); `metric_after:` R0's suite seconds, or omit if R0 returned no measurement
- `recipe_outcomes: none`
- `direction_id: native-s4-floor-reanchor`, `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`
- `direction_reason:` one sentence: the corrected floor at both anchors and the class with the largest measured − attainable gap
- `direction_evidence: RESULT.md,runs/native-s4-floor-reanchor-a/class-table.json`
- `summary:` one line

**Body:** R0 cells and the three-trial A/A table; the R2 rule diff; the R3 anchors and fitted t0 / BW_eff; the R4 class
table; the R5 decomposition; the R6 pricing with falsifiers; capture coverage and overhead; paths and sha256 of every
service result used; measured facts vs inference vs unknowns.

## 6. Self-check before TASK-DONE

- [ ] R0 receipt read; trial number, verdict and six cells in RESULT, with the A/A comparison to trials 54 and 58.
- [ ] The unchanged rule table reproduces ≈ 8.56 ms (or the difference is explained); every changed rule cites code.
- [ ] Every R4 number names its source (named shader / reconciled / work model / micro-benchmark).
- [ ] Sampling coverage and reconcile factor stated; nothing extrapolated silently.
- [ ] `git status --porcelain --untracked-files=no` is empty and HEAD == the dispatch base.
- [ ] No `.trace` and no file > 50 MiB under `runs/`.

**Then:** append `TASK-DONE native-s4-floor-reanchor-a` as the last line and run
`python -m orchestrate.campaign.worker_handoff --slug native-s4-floor-reanchor-a`.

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

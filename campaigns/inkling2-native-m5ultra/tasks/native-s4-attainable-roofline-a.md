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
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-s4-attainable-roofline-a-full-1 --candidate dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-s4-attainable-roofline"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Read-only calibration (archive_only, verdict STOP): GATE PASS = an ADMITTED full-tier native judge trial on the exact Stage-4 tip dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d (judge admission: semantic PASS, 0 garbled, every cell TTFT <= 2% above the oMLX MTP-off baseline, suite gain > 3%) restated by gate_native_judge. Deliverable = the per-class attainable roofline (floor by same-capture anchor, dispatch-aware attainable per class, experts parallelism-limited) per e1k cycle and per suite, and the tip's distance to it"
headroom_citation: "runs/native-s4-floor-reanchor-a/RESULT.md: byte floor 7.652 ms at the sum anchor (1094 GB/s) vs 7.894 ms at copy (1061 GB/s); copy anchor 937-1061 GB/s across processes; dependent fit t0 3.71 us + S/1097 GB/s; experts w13 26.1 + 1.87 us/distinct and w2 31.5 + 0.67 us/distinct (1.02 ms gap at attainable, 0 at 60% of bandwidth); owner note OWNER-NOTE-20261126T1350-attainable-roofline.md; tip dd4cfdf3 e1k cycle 15.78 ms (planning-drafts/tip5-dd4cfdf3-e1k-family-compare.txt)"
budget_limit: "one bounded hmz worker task inside the 24 h Stage-4 window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 150
---

# TASK native-s4-attainable-roofline-a: Stage 4 — measure the attainable roofline and the tip's distance to it (read-only)

**Read-only calibration** (`change_class: measurement`, `integration_policy: archive_only`). You change no kernel, write no
tracked source and make no commit (the handoff checks that the tree equals the dispatch base). Scripts and outputs live
untracked under `runs/native-s4-attainable-roofline-a/`. Flow: `ralph_loop`. Section 6 is your mandatory self-check.

**This task is done only when all four hold:**
1. the full judge trial of the base (R0) has returned, and the e1k capture (R1) has returned a receipt;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with the line TASK-DONE native-s4-attainable-roofline-a;
4. the worker handoff command (section 5) prints HANDOFF READY.

**Hard time box:** 150 min wall. Write RESULT by dispatch + 140 min with whatever has been measured. Priority if time runs
short: R0 receipt → anchor suite (R2) → e1k class table with attainable (R4) → per-cycle and suite numbers (R5) → e100k → the rest.

## 0. Why, base, what decides

- **Owner direction** (verbatim in `campaigns/inkling2-native-m5ultra/OWNER-NOTE-20261126T1350-attainable-roofline.md`):
  replace the byte roofline with the **attainable** roofline. Three points:
  1. **Anchor undecided.** The floor is priced at the read-only rate (≈ 1094 GB/s) while the same capture's read+write copy
     primitive read 937 GB/s, so efficiency is quoted as a 55–65% range. Measure both primitives **in the same capture /
     same process** and give the floor as a function of the anchor.
  2. **Attainable per class, not the byte ceiling.** The expert path is parallelism-limited, not bandwidth-limited
     (w13 ≈ 26.1 µs + 1.87 µs per distinct expert, w2 ≈ 31.5 µs + 0.67 µs per visit; 1.02 ms of gap at attainable, 0 at
     60% of bandwidth), and experts are 41.5% of the byte floor, which they cannot reach by construction. Use the
     dispatch-aware model t0 + S / BW_eff (Stage-4 T1: t0 = 3.71 µs, BW_eff = 1097 GB/s) as the attainable value and give
     an attainable bound **per class**.
  3. **Deliverable:** the attainable-roofline value **per e1k verify cycle and per suite**, and how far the current tip is
     from it — as a ratio (measured / attainable) and a share (attainable / measured).
- **Base:** **`dd4cfdf3`** (`dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d`, the Stage-4 lane tip; tree == judged `07231829`). MTP on, DSpark depth 2, exact verify. Merge nothing.
  This is the owner's `dd4cfdf3` (judge trial 69 on the same tree: 304.46 s; manager capture e1k cycle 15.78 ms
  untraced, 1.832 tokens per cycle). R0 gives a fresh full trial on the exact commit.
- **Prior evidence you start from (read first):**
  - `runs/native-s4-floor-reanchor-a/RESULT.md` (Stage-4 T1, the format this task follows): corrected work model
    (`evidence/r2/rules-corrected.json`, `scripts/build_rules.py`), anchor suite (`evidence/scripts/r3_anchor_suite.py`:
    sum / copy / rowsum, the dependent size ladder that gave t0 = 3.71 µs + S/1097 GB/s, the gathered expert read), the
    class table and the reconcile method.
  - `runs/native-verify-inproj-stall-a/RESULT.md`: the shader table under-records some dispatches (loop-mix, attention
    norms); **reconcile every family's recorded rows against the code's dispatch count** before calling time idle.
  - `runs/native-mtp-depth-resweep-a/RESULT.md` and `runs/native-verify-marginal-row-a/RESULT.md`: the marginal verify row
    costs +1.9..+2.6 ms per cycle and it is **GPU work inside already multi-row kernels** (experts 62%); the host only
    waits for it inside `mx.async_eval` (build time grows with GPU backpressure, not with host code).
  - Manager capture of `dd4cfdf3`: `/tmp/enginetailor-metal-capture-501/results/manager-s4-tip-dd4cfdf3-e1k-2/`
    (204,487 named rows; family table `campaigns/inkling2-native-m5ultra/planning-drafts/tip5-dd4cfdf3-e1k-family-compare.txt`).
  - Integrations since T1's work model that change bytes or dispatch counts: certified q8 lm_head screen
    (`RUNTIME_V_HEAD_SCREEN`), BF16-transport router (`RUNTIME_V_ROUTER_W16`), permuted loop-mix lanes, attn_res register
    variant, verify attention TK = 8 (`RUNTIME_V_XATTN_STAGE`), prefill glue rungs (`RUNTIME_P_*`). Audit each in code.

## 1. Tools

Use the tool section of `campaigns/inkling2-native-m5ultra/tasks/native-s4-floor-reanchor-a.md` (section 1) exactly:
judge service, capture service, the native headroom tool, your own Metal micro-benchmarks with the engine interpreter
under the accelerator lock. Commands (the ids are this task's):

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native request --id native-s4-attainable-roofline-a-full-1 --candidate dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d --tier full --wait
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py request --id native-s4-attainable-roofline-a-e1k-1 --candidate dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d --cells e1k --tokens 256 --time-limit 240 --wait --timeout 1500
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py request --id native-s4-attainable-roofline-a-e100k-1 --candidate dd4cfdf37fee8cd9eb8379e18738ba743cfaaa6d --cells e100k --tokens 128 --time-limit 420 --wait --timeout 2100
```

- A tool-call limit may kill a waiting client while the request stays queued: poll the receipt under
  `/tmp/enginetailor-inkling2-native-judge-501/receipts/` or `/tmp/enginetailor-metal-capture-501/receipts/`.
- If a capture's `metal-shader-profiler-intervals` table has 0 rows, re-request once (`-2`).
- Precheck before every judge or capture request: Pages free ≥ 40 GB and no model process alive. Never wrap a judge or
  capture request in the lock; every micro-benchmark of your own holds it.

## 2. Protocol

**R0 — reference (submit first; the GPU is idle at dispatch).** One full judge trial of the exact base. Record the six
cells. It gives this task its gate and the measured suite for the distance in R5.

**R1 — captures of the base (after R0's receipt, ≥ 3 min gap):** e1k (256 tokens) and e100k (128 tokens); e10k
(`--cells e10k --tokens 192 --time-limit 300 --timeout 1800`) if ≥ 40 min remain after R4 is drafted. Each capture's
`driver.json` carries **read-only `sum` and read+write `copy_neg` measured in the same process as that capture** — these are
the owner's "same capture" anchors; tabulate them for every capture.

**R2 — anchor suite (one process under the lock, ≤ 15 min of GPU).**
1. Interleave ≥ 8 repeats of: `sum` 4 GiB (read-only), `copy_neg` 4 GiB (read+write, bytes counted twice), `rowsum` 4 GiB, and
   the production BF16 `kernels.multirow_gemv` at R = 3 streaming distinct weights of 25 MB and 926 MB (the best
   production read rate). Report min / median / max of each.
2. Re-measure the dependent-dispatch size ladder (T1 R3.2 method, same S points) and refit t0 and BW_eff (all S, and
   S ≤ 25 MB). Report your fit next to T1's (3.71 µs + S/1097 GB/s; 6.31 µs + S/1146 GB/s).
3. Re-measure the gathered expert read (T1 R3.3: w13 and w2 at d = 8 / 17 / 24 distinct experts) on the base kernels.
4. Minimum dependent dispatch cost (T1 R3.4).
5. **Floor as a function of the anchor:** for the base's corrected bytes per cycle, floor(anchor) = bytes / anchor for
   anchor ∈ {copy min, copy median, sum median, best production gemv}. One table, one row per anchor.

**R3 — corrected work model at the base.** Start from T1's `rules-corrected.json`; update every rule the integrations
above changed (each change: old bytes → new bytes and the code line). Build work models for e1k, and for e10k / e100k
with their mid-request KV bytes (state the context assumed).

**R4 — attainable per class (main deliverable), per e1k cycle (and e100k).** For each class (experts w13 / w2 / MXFP8,
dense multirow families, wide in_proj, lm_head screen + recheck, draft (layers / head / fold / attention), verify
attention, glue, attn_res, loop-mix, argmax / route_topk, in-buffer non-kernel, idle):
- measured ms per cycle (named, reconciled per family against the code's dispatch count — state recorded vs code counts);
- dispatches per cycle and unique bytes per dispatch;
- **byte floor** at each R2 anchor;
- **attainable** = Σ over the class's dispatches of (t0 + S_d / BW_eff), with your R2 fit (report T1's fit too). For
  activation-only classes use dispatches × the minimum dependent dispatch cost. For the **experts** give both (a) the
  formula on each visit's distinct-expert bytes and (b) the measured parallelism-limited model (R2.3); state which one is
  the attainable bound and why (owner: experts are parallelism-limited by construction);
- measured − attainable, measured / attainable.
Then the cycle waterfall: attainable / GPU above attainable / idle / host-visible (use `cycle_log` build / encode / wait).

**R5 — the numbers the owner asked for.**
- **Attainable per e1k verify cycle** (ms), and per e10k / e100k cycle.
- **Attainable suite** (s): decode = Σ over the six cells of (cycles × attainable cycle at that context), cycles from R0
  (completion tokens − 1) ÷ tokens per cycle; plus prefill. Give the suite twice: (i) prefill at its measured R0 TTFT
  (decode-only attainable), (ii) prefill at an attainable prefill from a FLOP + byte model at the measured matmul and
  attention rates (state it as coarser).
- **Distance of the tip `dd4cfdf3`:** measured / attainable (×) and attainable / measured (%), per e1k cycle and per suite
  (both suite variants), using your R0 trial and R1 capture, and also against the owner's quoted numbers (trial 69
  304.46 s; e1k cycle 15.78 ms untraced, 1.832 tokens per cycle) so the two agree or the difference is explained.
- Put them in `runs/native-s4-attainable-roofline-a/attainable.json` with keys `anchors`, `floor_by_anchor`, `fit`,
  `classes`, `cycle`, `suite`, `distance`, each value with its source.

**R6 — report.** Run the headroom report (zh) for each capture with your corrected work model and save the HTML next to
the JSON; write a one-page zh summary `runs/native-s4-attainable-roofline-a/attainable.html` or `.md` with the conclusions
first (the three owner points, then the tables). The manager commits it to the campaign's evidence directory.

## 3. Boundaries

- Read-only: no kernel change, no tracked-file edits, no commits, no installs, no sudo, no pushes. Never print credentials.
- No full-model process of your own outside the lock; every capture through the service; never run xctrace yourself.
- Evidence under `runs/native-s4-attainable-roofline-a/` (≤ 50 MiB per file; never copy a .trace).

## 4. Skills

Read before R2: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`
and its `references/headroom-report.md`, `skills/enginetailor-profiling/SKILL.md`. Query the Metal KernelWiki
(`/Users/infini-studio/src/metal-kernelwiki/mwiki`) for gather / gemv bandwidth and dispatch cost; cite page ids.

## 5. RESULT.md

Front matter: slug native-s4-attainable-roofline-a; verdict STOP (read-only calibration); gate: run the control-checkout
gate below and write PASS if it prints GATE PASS, otherwise FAIL; default_on false; win_bar_met false; strategic_merge
false; regressions none; metric_name suite_request_latency_s; metric_direction lower; metric_level L2; metric_before
703.78; metric_after: R0's suite seconds; recipe_outcomes none; direction_id native-s4-attainable-roofline;
direction_outcome TESTED_STOP; direction_reason_code MEASURED_STOP; direction_reason: one sentence with the attainable e1k
cycle, the attainable suite and the tip's distance; direction_evidence RESULT.md,runs/native-s4-attainable-roofline-a/attainable.json;
summary: one line.

```bash
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
```

Front-matter check, then the final line, then the handoff:

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','recipe_outcomes','direction_id','direction_outcome','direction_reason_code')]; assert all(d.get(k) for k in ('slug','verdict','direction_outcome')), 'FRONT MATTER BROKEN'"
python -m orchestrate.campaign.worker_handoff --slug native-s4-attainable-roofline-a
```

**Body:** R0 cells; the anchor tables (per capture and R2 suite); floor-by-anchor; the R3 rule diff; the R4 class table;
the R5 numbers; coverage and reconcile; paths and sha256 of every service result used; measured facts vs inference vs
unknowns.

## 6. Self-check before TASK-DONE

- [ ] R0 receipt read; trial number, verdict, six cells in RESULT.
- [ ] Every anchor value names its process and capture; the floor-by-anchor table is present.
- [ ] Every class's attainable states its formula, its S and dispatch count, and its fit; experts give (a) and (b).
- [ ] Recorded vs code dispatch counts reconciled per family; nothing extrapolated silently.
- [ ] attainable.json has every key of R5; the distance is given per e1k cycle and per suite (both variants).
- [ ] `git status --porcelain --untracked-files=no` is empty and HEAD == the dispatch base. No .trace, no file > 50 MiB.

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

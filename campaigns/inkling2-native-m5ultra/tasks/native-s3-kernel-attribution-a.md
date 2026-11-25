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
benchmark_command: "python3 orchestrate/inkling2_judge_service.py --engine native request --id native-s3-kernel-attribution-a-full-1 --candidate 0d6d3c061163bfa44516f7d81db36543137eabda --tier full --wait"
benchmark_repeats: 3
noise_budget: "docs/CALIBRATION.md 2026-11-23: TTFT ~1% A/A; greedy MTP-off decode is content-noisy per cell, the suite total moved 1.0% between two reference runs; admission needs > 3% suite gain"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "inkling2-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "native-s3-kernel-attribution"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "inkling2-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/inkling2-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "4b254f1c2a0c714f883584baa4f145a22ba1d2714bff9889648006249003950c"
ecosystem_candidate_ids: "mlx,omlx"
win_bar: "Read-only diagnostic (archive_only, verdict STOP): GATE PASS = an ADMITTED full-tier native judge trial on the exact Stage-3 seed 0d6d3c061163bfa44516f7d81db36543137eabda (judge admission: semantic PASS, 0 garbled, every cell TTFT <= 2% above the oMLX MTP-off baseline, suite gain > 3%) restated by gate_native_judge; that trial is also the same-host Stage-3 reference R. Deliverable = named-kernel attribution of the e1k and e100k MTP verify cycle and a priced lever ranking"
headroom_citation: "successor-draft/SUCCESSOR-PLAN.md Owner direction: mst_report e1k verify on e02a1307 (== seed runtime) cycle 23.89 ms = 2.78x its 8.60 ms floor, 81% of the excess in kernels above floor (experts 43% of roof, dense gemv 37%), 19% idle; OBSERVER-NOTE-20261125T0530: replay vs ablation disagree up to 12x on the same class; OBSERVER-NOTE-20261125T0721Z: the attach-mode trace had no kernel identity"
budget_limit: "one bounded hmz worker task inside the 24 h campaign window; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.inkling2.gate_native_judge
gate_command: "python -m enginetailor.models.inkling2.gate_native_judge"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
worker_wall_minutes: 130
---

# TASK native-s3-kernel-attribution-a: Stage 3, item 1 — named-kernel attribution of the MTP verify cycle

**Read-only measurement** (`change_class: measurement`, `integration_policy: archive_only`). You write no source and make no
commit (the handoff checks that the tree equals the dispatch base). Flow: `ralph_loop`. Section 5 is your mandatory
self-check before TASK-DONE.

**This task is done only when all four hold:**
1. the full judge trial of the base (R0) has returned, and at least the e1k capture (R1) has returned a receipt;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with `TASK-DONE native-s3-kernel-attribution-a`;
4. `python -m orchestrate.campaign.worker_handoff --slug native-s3-kernel-attribution-a` prints `HANDOFF READY`.

**Hard time box:** 130 min wall. Write RESULT by dispatch + 120 min with whatever has been measured. Priority if time runs
short: R0 receipt → e1k attribution table → lever ranking → e100k → everything else.

## 0. Base, why, and what decides

- **Base:** the Stage-3 seed **`0d6d3c06`** (runtime byte-identical to the Stage-2 tip `e02a1307`: judge trial 40 ADMITTED
  432.18 s). MTP on (DSpark depth 2), exact verify. Merge nothing.
- **Why.** The owner's Stage-3 order puts a named-kernel capture first, to aim the two largest priced levers. Two in-process
  instruments disagree about them:

  | class (e1k verify, per cycle) | ablation work model (headroom report on e02a1307, one command buffer) | replay (48 isolated visits) |
  |---|---|---|
  | experts | 9.24 ms vs 3.56 ms floor (43% of roof) | 6.37 ms vs a 5.23 ms unique-expert floor (1.22x) |
  | dense gemv | 8.30 ms vs 2.77 ms floor (37% of roof) | 1.86 ms |
  | attention | 1.86 ms | 0.84 ms |

  Sources: `~/Research/inkling2-native-external-evidence/mst-report-v2-validation-20261125/inputs/work-e1k-verify.json`,
  `campaigns/inkling2-native-m5ultra/evidence/s2u4-salvage/r0/price-verify.json` (pre-units-6-8, e100k column also there),
  `campaigns/inkling2-native-m5ultra/OBSERVER-NOTE-20261125T0530-roofline-gap.md`,
  `campaigns/inkling2-native-m5ultra/OBSERVER-NOTE-20261125T0721Z-first-gpu-trace-and-where-the-idle-is.md` (GPU busy
  20.2 ms per verify cycle; kernel durations flat; the attach-mode trace had **no kernel names**).
- **What decides.** Named shader time *in the production chain*. On this M5 Ultra, shader names are recorded only when the
  process is **launched** under xctrace with a bound template (`skills/metal-profile-report/references/shader-timeline.md`:
  1,554 named rows, ~63% of command buffers sampled). xctrace aborts inside your seatbelt, so use the **capture service**
  (section 1), which runs a fixed trusted driver outside it.

## 1. Tools

**Judge** (outside your fence; never wrap a request in `lock_run`). Precheck before every judge or capture request: `vm_stat` "Pages free" ≥ 40 GB (an idle box reads ~55 GB free + ~25 GB reclaimable file cache) and no model process alive (no `native_e2e` / `native_gate` / `native_semantic` / `inkling2_capture_driver` in `ps`; if `ps` is denied, check that your last judge receipt is final and the capture service `status.json` has `current: null`). The judge now settles memory between its arms (main `cc3b5875`):
```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native \
  request --id native-s3-kernel-attribution-a-full-1 --candidate 0d6d3c061163bfa44516f7d81db36543137eabda --tier full --wait
```

**Capture service** (outside your fence; it freezes the commit, takes the accelerator lock itself, runs the trusted driver
`orchestrate/inkling2_capture_driver.py` (it also writes `inventory.json` and the measured `roofline` rates) once untraced and once under `python -m enginetailor headroom capture --launch` with the shader
timeline bound, and returns `driver.json`, `capture.json`, the exported table XMLs and `SHA256SUMS` under its `results/<id>/`
directory in `/tmp`; the `.trace` stays outside, its path is in the receipt). Read the service docstring first:
`/Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py`.
```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py request \
  --id native-s3-kernel-attribution-a-e1k-1 --candidate 0d6d3c061163bfa44516f7d81db36543137eabda \
  --cells e1k --tokens 256 --time-limit 240 --wait --timeout 1500
```
- Driver phases are named `<cell>_untraced` and `<cell>_TRACED`; each has `cycle_log`, `starts` (wall clock at each cycle
  start), `tokens_per_cycle`, medians.
- Add `--timeout <s>` to every `--wait` (e1k 1500, e100k 2100, e10k 1800). Results: `/tmp/enginetailor-metal-capture-501/results/<id>/`;
  receipt: `/tmp/enginetailor-metal-capture-501/receipts/<id>.json`. The manager's smoke probe
  (`manager-smoke-probe-1`, 09:33Z) returned 4,364 named shader rows, e.g. `gemv_t_bfloat16_*`, `steel_gemm_fused_nax_*`.
- If the service is not running or a capture fails twice, do **not** improvise a capture yourself: record the receipt, fall
  back to in-process evidence for the affected cell, and say so.

**Headroom tool** (native, inside your fence, pure Python; owner note main `ea09d820`: the salvage scripts and
`mst_report.py` are retired — use this). Read `skills/metal-profile-report/references/headroom-report.md` and
`skills/metal-profile-report/SKILL.md` first. Run from the repository root `/Users/infini-studio/Research/EngineTailor-internal` (your base
predates the package):
```bash
cd /Users/infini-studio/Research/EngineTailor-internal
# work model from the driver's parameter inventory, the rule table and the measured rates (reproduces the 8.60 ms e1k floor)
python3 -m enginetailor headroom workmodel --inventory <results>/inventory.json \
  --rules enginetailor/headroom/rules/inkling2-verify.json --achievable <results>/driver.json --out <your run dir>/work-e1k.json
python3 -m enginetailor headroom report --xml <results>/*.xml --driver <results>/driver.json \
  --phase e1k_TRACED --untraced-phase e1k_untraced --work-model <your run dir>/work-e1k.json \
  --kernel-classes <your class map> --lang zh \
  --out <worktree>/runs/native-s3-kernel-attribution-a/e1k.html --json <worktree>/runs/native-s3-kernel-attribution-a/e1k.json
```
- `rules/inkling2-verify.json` describes the **e1k** verify cycle. For e100k, derive a copy with the e100k K/V read and the
  measured e100k distinct-expert share, keep it in your run dir, and cite each changed number.
- `--suite-e2e` wants a judge `e2e.json`; if you cannot read the judge's trial directory, build the projection from R0's
  receipt cells and say so.

## 2. Protocol

**R0. Reference + gate (start immediately).** Submit the full judge trial above **first**, before any capture: the GPU is
idle now, and starting a model right after another one exits is what voided trials 37 and 39. While it runs (~35 min),
prepare R2 (work models, class map, parsing). This trial is the **same-host Stage-3 reference R** for every later integration
decision; record all six cells (TTFT, TPOT, request latency, accept rate) in RESULT.

**R1. Captures (after R0's receipt).** Wait ≥ 3 min after the receipt and pass the precheck above, then:
1. e1k: `--cells e1k --tokens 256 --time-limit 240` (untraced twin on).
2. e100k: `--cells e100k --tokens 128 --time-limit 420` (untraced twin on). The e100k prefill (~25 s) is inside the
   recording; only decode cycles are analyzed.
3. Optional if ≥ 35 min remain: e10k, `--tokens 192 --time-limit 300`.
One request at a time; read each receipt before the next. Record capture overhead (traced vs untraced cycle) per cell.

**R2. Attribution per cell (steady full-depth cycles, skip cycle 0).**
1. **Class map** from the actual shader names (inspect the named-shader table first). Expected families: routed experts
   (MLX `gather_qmv*` / `qmv*` at expert shapes, the engine's dedup/tile-major expert kernels, `et_inkling2_moe_combine*`,
   `omlx_inkling2_route_topk`), dense gemv (`et_inkling2_multirow_gemv*`, MLX `qmv`/`gemv` at dense shapes), attention
   (`et_inkling2_xattn_pass1/2`, MLX `sdpa_vector*`), lm_head (the vocab-size projection), draft (kernels inside the draft
   window of each cycle: between the cycle start and the verify submission), glue (`et_inkling2_rms_fused`, `l2_clip`,
   `conv_window`, MLX elementwise/reductions/copies). Names shared by several projections do not identify the role: split
   by dispatch shape or by position in the cycle where you can, otherwise say "shared".
2. **Work model** per cell with `headroom workmodel` (section 1): the inventory and the achievable rates come from the
   capture's untraced run (`inventory.json`, `driver.json` `roofline`); the e1k rule table is
   `enginetailor/headroom/rules/inkling2-verify.json`. Compare the rates with timeline-salvage's 1080.5 GB/s / 110.8 TFLOP/s.
3. **The table** (the main deliverable), per cell: class | named GPU ms/cycle (sampled, extrapolated to 100% of command
   buffers; state the coverage) | ms reconciled to trace GPU busy (state the factor) | floor ms | share of roof | ablation ms |
   replay ms | verdict on the disagreement. Plus: GPU busy and idle per cycle, idle split by host phase
   (build / encode / wait / host from `cycle_log` + `starts`), and the **top 15 kernels** by ms/cycle with dispatch count,
   mean duration and achieved GB/s where the bytes per dispatch are known.
4. **Resolve the instruments.** For experts and dense gemv: is in-chain time per kernel high (kernel efficiency: the kernel
   itself runs well below bandwidth at M = 3 rows), or are the kernels near bandwidth and the time is in many short
   dispatches / low occupancy / serialization? Say which instrument (ablation or replay) was closer, and why.

**R3. Ranking for the Stage-3 units.** For each of: expert path fused per visit; dense multirow gemv; pipelining the build
window (idle); e100k verify attention; MTP depth — give the recoverable ms/cycle at 100% and at 60% of roof, converted to
**suite seconds over all six cells** (use R0's cells: decode seconds per cell / cycles per cell; e10k measured or marked
interpolated), and the falsifier the unit should start with. This ranking is what the manager dispatches from.

## 3. Boundaries

- Read-only: no tracked-file edits, no commits, no installs, no sudo, no pushes. Never print credentials.
- No model process of your own: every model load goes through the judge or the capture service. Do not run `xctrace`
  yourself.
- Evidence under `runs/native-s3-kernel-attribution-a/` (≤ 50 MiB per file; copy the small results you use, cite the service's
  `results/<id>/SHA256SUMS`; never copy a `.trace`).

## 4. RESULT.md

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','recipe_outcomes','direction_id','direction_outcome','direction_reason_code')]; assert all(d.get(k) for k in ('slug','verdict','direction_outcome')), 'FRONT MATTER BROKEN'"
```

**Front matter:**
- `slug: native-s3-kernel-attribution-a`
- `verdict: STOP` (read-only diagnostic)
- `gate:` run `PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .`; write `PASS` if it prints GATE PASS, otherwise `FAIL`.
- `default_on: false`, `win_bar_met: false`, `strategic_merge: false`, `regressions: none`
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `metric_after:` R0's suite seconds (the reference), or omit if R0 returned no measurement
- `recipe_outcomes: none`
- `direction_id: native-s3-kernel-attribution`, `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`
- `direction_reason:` one sentence: the dominant in-chain class and the resolved instrument disagreement
- `direction_evidence: RESULT.md,runs/native-s3-kernel-attribution-a/attribution.json`
- `summary:` one line

**Body:** R0 cells table; the R2 table per cell; top-15 kernels; the instrument resolution; the R3 ranking with suite
seconds; capture overhead and coverage; the paths and sha256 of every service result you used; what is unknown.

## 5. Self-check before TASK-DONE

- [ ] R0 receipt read; its trial number, verdict and six cells are in RESULT.
- [ ] Every number in the R2 table names its source (named shader / reconciled / work model / ablation / replay).
- [ ] Sampling coverage and the reconcile factor are stated; nothing is extrapolated silently.
- [ ] `git status --porcelain --untracked-files=no` is empty and HEAD == the dispatch base.
- [ ] No `.trace` and no file > 50 MiB under `runs/`.
- [ ] `regressions: none` (read-only: nothing changed).

**Then:** append `TASK-DONE native-s3-kernel-attribution-a` as the last line and run
`python -m orchestrate.campaign.worker_handoff --slug native-s3-kernel-attribution-a`.

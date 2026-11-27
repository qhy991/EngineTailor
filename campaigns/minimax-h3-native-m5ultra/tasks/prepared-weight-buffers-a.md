---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.h,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.h,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,runs/prepared-weight-buffers-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id prepared-weight-buffers-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 14 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "growing-window-ramp-cost-is-first-touch"
direction_id: "prepared-weight-memory-type"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "campaigns/minimax-h3-native-m5ultra/evidence/prepared-weight-denoise-excess.md: judge trial 14 candidate denoise +0.97..+1.06 s per 896x512 cell (s4 -0.05 s) vs the same trial baseline arm that uses Metal-allocated int8 buffers; total +4.96 s = 2.0% of the 247.9 s tip suite"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 170
---

# TASK prepared-weight-buffers-a: give denoise Metal-allocated weight memory, with the same bytes

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `31091cb98df0bf25910ee0aee7d3104469f8ebf0`. The tip:
> - runs the DiT core on a background thread;
> - loads prepared AdaLN tables and int8 weights from the build tree;
> - warms the prepared files with a background `pread` walk;
> - runs the fl2va VAE encode beside vision → text.
>
> Flow `rlar`: you (actor) execute the plan; the reviewer (`opus-high`) reads your diff and evidence every round.

## 0. Engine, baseline, acceptance

- **Engine and runs.**
  - Build and run only through `build.py` / `runner.py`.
  - Every build you run must hold the prepared set. Create it with
    `<build>/src/h3 --enginetailor-prepare -d $ENGINETAILOR_MODEL_DIR` with cwd = `<build>/src`, as the judge does.
  - Keep **at most two prepared sets on disk** (2 × 20.8 GB). Delete scratch sets and build trees you no longer need.
- **Local absolute times are not judge times.** The last two workers saw local baselines 2–12 s off the judge's,
  because extra prepared sets were resident. Read only paired deltas inside one pass. The judge is the authority.
- **Acceptance.** Only the trusted judge decides:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id prepared-weight-buffers-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait --timeout 5400
```

- **Byte-identical output on every run.** Only the memory that holds the int8 and scale bytes changes, never the
  bytes or the kernels.
- **Your base is not the baseline.** The claim is the increment over reference R = judge ledger trial 14
  (`fl2va-encoder-overlap-a-full-1`, candidate `05349f46`, whose vendored tree equals your base). R's suite_change is
  -26.3640%, with cells s1 -30.512%, s2 -29.590%, s3 -29.632%, s4 -17.668%, s5 -29.243%, s6 -29.905%.
  - The rule is pre-registered in `campaigns/minimax-h3-native-m5ultra/PLAN.md` § Integration rule:
    - inc ≤ −0.5%;
    - every cell ratio ≤ +1.5%;
    - your own full trial ADMITTED.
  - Report inc, the per-cell ratios, the pair-0/pair-1 runs and each cell's candidate-vs-baseline denoise wall.
- **Pre-registered judge use.**
  - At most two `fast` trials and one `full`.
  - Request `full` only after a `fast` trial on the same commit that is `SCREENED`, all exact, with
    `prepare.status == "prepared"`, and whose s1 + s3 fast cells are ≥ 0.5% better than R's same cells.
  - Start `full` by dispatch + 140 min. Write RESULT by dispatch + 165 min.
- **s1 noise.** s1's A/A change has reached the 1.5% cell bar. A `full` REJECTED by s1 alone is reported as such and
  not re-run.
- **Gate line.** Record it from the controller's gate copy (`tasks/TEMPLATE-native.md` §4b):
  `/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --runtime-worktree "$(pwd)"`.
- **No GPU work concurrent with denoise.** Read `campaigns/minimax-h3-native-m5ultra/evidence/determinism-risk-concurrent-denoise.md`.
  Every copy or blit must complete and be joined before the DiT is first used.

## 1. Hypothesis

**Measured** (`campaigns/minimax-h3-native-m5ultra/evidence/prepared-weight-denoise-excess.md`):
- In judge trial 14, candidate denoise is **+0.97 to +1.06 s per 896×512 cell** against the same trial's baseline
  arm, and −0.05 s at s4. The total is +4.96 s, 2.0% of the suite.
- The candidate's int8 weights are no-copy file mappings (`h3_dit_load_int8` → `h3_gpu_tensor_map_region`:
  `mmap MAP_PRIVATE` + `newBufferWithBytesNoCopy`).
- The baseline's int8 weights are Metal-allocated buffers (`h3_gpu_tensor_new_i8` → `newBufferWithLength`) that its
  quantizer writes.

**Mechanism (inference, to be discriminated in step 1).** The cost is a per-step weight-access cost on file-backed
16 KiB pages: GPU TLB/page-table reach, or residual faults. Compute hides it at s4.

**Lever.** In `h3_dit_load_int8`, allocate each matrix's int8 and scales with `h3_gpu_tensor_new_i8` /
`h3_gpu_tensor_new_f32`, as the stock quantizer path does. Fill them with the same bytes. Then drop the mapping.

Candidate fills to screen in step 2:
- **(a)** `pread` straight into `contents`, spread over several threads inside the DiT core thread's lifetime. The
  residency walk may then become redundant; measure it with the walk on and off.
- **(b)** Keep the no-copy mapping as a source and **blit** into a `newBufferWithLength` buffer (shared or private
  storage) on the DiT core's own queue. Commit and wait for it before the core returns.

**Expected gain.** −0.9 to −1.0 s per 896×512 cell, about −5 s on the suite. Increment −1.0% to −2.5% (forecast,
not a claim).

**Falsifiers.**
- On `s2-conflict`, denoise does not drop by ≥ 0.6 s.
- The DiT load window grows past the encoders by as much as denoise saves.
- The extra footprint or page-cache pressure slows the encoders.
- Any run is not exact.
- inc > −0.5%.

## 2. Plan (the reviewer checks each point)

1. **Discriminate (≤ 25 min).** On your base build with its prepared set, run `s2-conflict` twice (warm), then:
   - a diagnostic build (never submitted) whose `h3_dit_load_int8` copies the bytes into `newBufferWithLength`
     buffers with a plain single-threaded `pread`, run twice.

   Compare denoise walls inside the pass. If the diagnostic does not bring denoise within 0.3 s of the stock
   baseline's ~21.5 s, STOP with that evidence.
2. **Mechanism screen.** Variants (a) multi-threaded `pread` and (b) blit, two runs each on `s2-conflict` and `s1`.
   Record:
   - process wall;
   - DiT load window;
   - text encoder wall;
   - denoise;
   - peak footprint.

   Pick by process wall.
3. **Implement** the chosen variant cleanly.
   - Keep the stock path when the prepared files are missing or mismatched.
   - Free the BF16-free mapping or source buffers once the copy is done.
   - Keep the `h3 profile:` format and the stderr word rules.
   - Footprint ≤ 84 GB; report it.
4. **Per-stage A/B.** `s1-establish` and `s2-conflict`, base against candidate, order A B B A. Every run must be
   exact.
5. **End to end.** `fast`, then `full`, under §0.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store.
- Edit only `source_change_paths`. A new source file cannot be added.
- Do not change the prepared file format or what prepare writes.
- **GPU lock.** Run models only through `runner.py`.
- No schedule shortcuts. No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills to load and cite

- `skills/enginetailor-profiling/SKILL.md`
- `skills/metal-profile-report/SKILL.md` with `references/m5-neural-accelerators.md`
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`
- the Metal KernelWiki: `mwiki query 'newBufferWithBytesNoCopy performance storage mode private blit'` (cite page ids)

## 5. RESULT.md

Write `runs/prepared-weight-buffers-a/RESULT.md` with:
- the step-1 discrimination;
- the step-2 table;
- the A/B samples;
- every ledger trial with per-cell pair-0/pair-1 runs and denoise walls;
- inc and the per-cell ratios vs R;
- the exact commit;
- the skills and wiki ids;
- the verdict, and what would reopen a STOP.

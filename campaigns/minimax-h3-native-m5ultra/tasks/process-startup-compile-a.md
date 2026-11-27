---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/main.c,enginetailor/models/minimax_h3/vendor/h3c/h3_metal.m,enginetailor/models/minimax_h3/vendor/h3c/h3_metal.h,runs/process-startup-compile-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id process-startup-compile-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 20 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "metal-shader-registration-history,dispatch-removal-pays-only-on-the-critical-path"
direction_id: "process-startup-compile"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "source: every h3_gpu_create (enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m) compiles the 4333-line h3_shaders.metal with newLibraryWithSource and eagerly builds ~80 compute pipeline states; a fl2va process creates 6 such contexts (video VAE encoder, Qwen vision, Qwen text, DiT core, audio VAE, video VAE decoder), three of them concurrently at process start since the fl2va overlap; fl2va-encoder-overlap-a measured the vision encoder setup growing 1.0 -> 3.9 s under concurrent context creation (local); judge trial 20 (tip fa12c653): pre-denoise window 5.1-7.6 s per cell is bounded by the DiT core window (4.57-6.87 s) which includes its h3_gpu_create, and the video VAE decoder (5.13 s, ~1.3 s host prefix incl. its create) runs after denoise"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 170
---

# TASK process-startup-compile-a: compile the shader library and build its pipelines once per process, not once per stage

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `fa12c6537a0f869d124ac2a5e0709b0722415596`. Flow `rlar`: you (actor) execute the plan; the reviewer (`opus-high`)
> reads your diff and evidence every round.

## 0. Engine, baseline, acceptance

- **Engine and runs.**
  - Build and run only through `build.py` / `runner.py`.
  - Every build you run needs the prepared set. Create it with
    `<build>/src/h3 --enginetailor-prepare -d /Users/infini-studio/ApxInf-Model/MiniMax-H3`, cwd = `<build>/src`.
  - Keep **at most two prepared sets on disk**. Delete scratch sets.
- **Local absolute times are not judge times.** Read only paired deltas inside one pass.
- **Acceptance.** Only the trusted judge decides:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id process-startup-compile-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait --timeout 5400
```

- **Byte-identical output on every run.** Every kernel must come from the same compiled library with the same
  compile options as today (`MTLMathModeSafe`; `H3_METAL_HAS_TENSOR` on M5). Only *how many times* it is compiled
  changes.
- **Your base is not the baseline.** The claim is the increment over reference R = judge ledger trial 20
  (`text-encoder-buffers-a-full-1`, candidate `a5a3bf4e`, whose vendored tree equals your base). R's suite_change is
  -28.1433%; its cells are s1 -33.209%, s2 -31.746%, s3 -31.079%, s4 -19.012%, s5 -30.820%, s6 -31.915%.
  - The rule is in `campaigns/minimax-h3-native-m5ultra/PLAN.md` § Integration rule: inc ≤ −0.5%, every cell ratio
    ≤ +1.5%, and your own full trial ADMITTED.
  - Report inc and the per-cell ratios, plus the pair-0/pair-1 runs.
- **Pre-registered judge use.**
  - At most two `fast` trials and one `full` trial.
  - Request `full` only after a `fast` trial on the same commit is `SCREENED`, all exact, `prepare.status ==
    "prepared"`, and its fast cells are ≥ 0.5% better than R's same cells.
  - Start `full` by dispatch + 140 min. Write RESULT by dispatch + 165 min.
- **Determinism precondition** (`campaigns/minimax-h3-native-m5ultra/evidence/s4-nondeterminism-20261127.md`).
  - If your change starts any new concurrent compile, allocation, upload or GPU context, first run `s4-water` 8 times
    in a row in the pair-1 state, all exact, before any judge trial.
  - Pair-1 state means: before each run, read every `*.safetensors` under `.../MiniMax-H3/FL2VA/transformer` and
    `.../text_encoder` to `/dev/null`.
  - A shared, mutex-protected, build-once cache adds no new GPU work and needs no precondition. A *background warm-up
    compile* thread does need it.
- **s1 noise.** s1's A/A change has reached the 1.5% cell bar. A `full` REJECTED by s1 alone is reported as such and
  not re-run.
- **Gate line:** use the controller copy (`tasks/TEMPLATE-native.md` §4b).

## 1. Hypothesis

**Source** (`h3_gpu.m` `h3_gpu_create`).
- Each call does `newLibraryWithSource` on the 4333-line `h3_shaders.metal`.
- It then eagerly builds about 80 compute pipeline states (`names`, plus the M5 NAX additions).
- A fl2va process creates **six** contexts: video VAE encoder, Qwen vision, Qwen text, DiT core, audio VAE decoder,
  video VAE decoder.
- Since the fl2va overlap, three of them are created concurrently at process start.

**Measured.**
- Locally, the Qwen vision encoder's setup grew 1.0 → 3.9 s under concurrent context creation
  (`runs/fl2va-encoder-overlap-a/RESULT.md` §4, archived on main).
- Judge trial 20: the pre-denoise window (5.1–7.6 s) is bounded by the DiT core (4.57–6.87 s), and the DiT core
  includes a `h3_gpu_create`.
- The video VAE decoder (5.13 s, about 1.3 s host prefix) runs after denoise; its `h3_gpu_create` sits on that path.

**Lever.**
- A **process-wide cache** of `{library, pipelines}`, keyed by `(device, shader source path + content hash,
  compile options)`.
- Build it once under a mutex. Every `h3_gpu_create` reuses the same `id<MTLLibrary>` and the same
  `MTLComputePipelineState` objects; they are immutable and thread-safe.
- Concurrent creators wait for the first one instead of compiling in parallel.
- Each context keeps its own queue, command buffers, caches and buffers. Nothing else is shared.
- Optional, behind the determinism precondition: start the shared build at process start on a background thread, so
  it overlaps tokenization and image loading.

**Expected gain.**
- Critical path: −0.3 to −1.0 s before denoise (from fewer and uncontended compiles) and −0.2 to −0.8 s after denoise
  (from the audio and video VAE contexts).
- Increment −1% to −3%. This is a forecast, not a claim.

**Falsifiers.**
- Step 1 shows each `h3_gpu_create` < 0.1 s, warm, and no contention.
- The cached path does not shorten the pre-denoise window or the video VAE stage by ≥ 0.3 s on s2.
- Any run is not exact.
- inc > −0.5%.

## 2. Plan (the reviewer checks each point)

1. **Attribution (≤ 30 min; diagnostic build, never submitted).** On `s1-establish` and `s2-conflict`, warm:
   - per context: wall time of `newLibraryWithSource`, of the pipeline loop, and of the whole `h3_gpu_create`, with
     its start offset from process start;
   - DiT core sub-phases: `h3_gpu_create`, weight-store open, prepared int8 map, AdaLN table load, residency-walk
     join wait;
   - the `h3_dit_prefetch_join` wait on the main thread.

   Use `h3 diag:` lines only. Never print error, failed, cannot, fatal or abort.
2. **Implement** the cache in `h3_gpu.m`: a static struct guarded by a `pthread_mutex_t` or `dispatch_once` per key.
   - Keep the exact compile options and the M5 TensorOps fallback logic.
   - If TensorOps compile fails, the fallback library must be cached under its own key.
   - Keep `h3_gpu_free` correct; the shared objects are retained by the cache for the process lifetime.
   - Optional: background warm-up from `h3.c`, behind the §0 precondition.
3. **Per-stage A/B.** Run `s1-establish` and `s2-conflict`, base vs candidate, in the order A B B A. Every run must be
   exact. Report process wall, every context's create time, the pre-denoise window, and the video VAE stage.
4. **End to end.** Run `fast`, then `full`, under §0.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`, `h3_shaders.metal`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store.
- Edit only `source_change_paths`. A new source file cannot be added.
- Do not change compile options, kernel sources, or what prepare writes.
- **GPU lock.** Run models only through `runner.py`.
- No schedule shortcuts. No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills to load and cite

- `skills/enginetailor-profiling/SKILL.md`
- `skills/metal-profile-report/SKILL.md`
- `skills/enginetailor-launch-graph/SKILL.md`
- the Metal KernelWiki: `mwiki query 'newLibraryWithSource compile cost pipeline state cache share across queues'`
  (cite page ids)
- recipe `metal-shader-registration-history`

## 5. RESULT.md

Write `runs/process-startup-compile-a/RESULT.md` with:
- the step-1 attribution: every context's create time and the DiT core sub-phases;
- the A/B samples;
- every ledger trial with per-cell pair-0/pair-1 values;
- inc and the per-cell ratios vs R;
- the exact commit;
- the skills and wiki ids;
- the verdict, and what would reopen a STOP.

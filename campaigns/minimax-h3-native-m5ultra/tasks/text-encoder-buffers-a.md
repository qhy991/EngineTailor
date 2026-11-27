---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3_text_encoder.c,enginetailor/models/minimax_h3/vendor/h3c/h3_text_encoder.h,enginetailor/models/minimax_h3/vendor/h3c/h3_multimodal.c,enginetailor/models/minimax_h3/vendor/h3c/h3_multimodal.h,enginetailor/models/minimax_h3/vendor/h3c/h3_vision_encoder.c,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.c,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.h,enginetailor/models/minimax_h3/vendor/h3c/h3.c,runs/text-encoder-buffers-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id text-encoder-buffers-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 14 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "text-encoder-layer-prefetch-overlap,growing-window-ramp-cost-is-first-touch"
direction_id: "text-encoder-path"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "judge trial 14 run records (tip 31091cb9): Qwen text encoder 4.50-5.98 s per cell on the fixed pre-denoise critical path (s1: text 4.50 s vs DiT window 4.67 s; fl2va: vision 0.4-0.6 s then text 5.6-6.0 s, window 6.45-7.70 s), alloc 47.11 GiB cumulative vs 3.89 GiB peak because h3_text_encoder.c prefetch slots allocate fresh Metal buffers per layer (layer_weights_allocate) and pread BF16 into them; text GPU compute ~0.1 s"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 180
---

# TASK text-encoder-buffers-a: stop paying 47 GiB of fresh allocations in the Qwen text encoder, byte for byte

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `31091cb98df0bf25910ee0aee7d3104469f8ebf0`. Flow `rlar`: you (actor) execute the plan; the reviewer (`opus-high`)
> reads your diff and evidence every round.

## 0. Engine, baseline, acceptance

- **Engine and runs.** Build and run only through `build.py` / `runner.py`.
  - Every build you run needs the prepared set. Create it by running `<build>/src/h3 --enginetailor-prepare -d
    $ENGINETAILOR_MODEL_DIR/MiniMax-H3` with cwd = `<build>/src`. The model path is the runner's `contracts.MODEL_DIR`.
  - **Keep at most two prepared sets on disk.** Delete the scratch ones.
- **Local absolute times are not judge times.** Read only paired deltas inside one pass.
- **Acceptance.** Only the trusted judge decides:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id text-encoder-buffers-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait --timeout 5400
```

- **Byte-identical output on every run.** The same bytes reach the same kernels. Only where the weight bytes live
  changes, and how that memory is allocated.
- **Your base is not the baseline.** The claim is the increment over reference R = judge ledger trial 14
  (`fl2va-encoder-overlap-a-full-1`, candidate `05349f46`, whose vendored tree equals your base). R's suite_change is
  -26.3640%; its cells are s1 -30.512%, s2 -29.590%, s3 -29.632%, s4 -17.668%, s5 -29.243%, s6 -29.905%.
  - The rule is in `campaigns/minimax-h3-native-m5ultra/PLAN.md` § Integration rule: inc ≤ −0.5%, every cell ratio
    ≤ +1.5%, and your own full trial ADMITTED.
  - Report inc and the per-cell ratios, the pair-0 and pair-1 runs, and each cell's text-encoder wall per arm.
- **Pre-registered judge use.**
  - At most two `fast` trials and one `full` trial.
  - Request `full` only after a `fast` trial on the same commit that is `SCREENED`, all exact, with
    `prepare.status == "prepared"`, and with fast cells ≥ 0.5% better than R's same cells.
  - Start `full` by dispatch + 150 min. Write RESULT by dispatch + 175 min.
- **Determinism precondition** (`campaigns/minimax-h3-native-m5ultra/evidence/s4-nondeterminism-20261127.md`).
  - If your change adds a concurrent allocator, upload or GPU context, first run `s4-water` **8 times in a row** in the
    pair-1 state, all exact, before any judge trial.
  - Pair-1 state: before each run, read every `*.safetensors` under `.../MiniMax-H3/FL2VA/transformer` and
    `.../text_encoder` to `/dev/null`.
  - If any of the 8 runs is not exact, STOP and report.
- **s1 noise.** s1's A/A change has reached the 1.5% cell bar. A `full` REJECTED by s1 alone is reported as such and
  not re-run.
- **Gate line:** use the controller copy, as `tasks/TEMPLATE-native.md` §4b says.

## 1. Hypothesis

**Measured** (judge trial 14 run records):
- The Qwen text encoder takes 4.50–5.98 s per cell, on the fixed critical path before denoise.
  - In s1, text is 4.50 s and the DiT load window is 4.67 s.
  - In fl2va, vision takes 0.4–0.6 s, then text 5.6–6.0 s, inside a window of 6.45–7.70 s.
- Allocation is **47.11 GiB cumulative against a 3.89 GiB peak**.
- The text GPU compute is about 0.1 s.

**Mechanism (source, `h3_text_encoder.c`).**
- Each of the `depth` prefetch slots (3 on M5) calls `prefetch_slot_start → layer_weights_allocate` for every layer.
  That makes **fresh** `h3_gpu_tensor_new_bf16` buffers (`newBufferWithLength`) for all of the layer's matrices.
- Up to 8 lanes then `pread` (`h3_gpu_tensor_read_file_bf16`) the BF16 bytes into them. `retire_deferred` frees them
  after the layer.
- So every process zero-fill-faults about 47 GiB of fresh pages (≈ 3 M faults) and then copies 47 GiB.

**Levers, to screen.**
- **(a) Persistent slot buffers.** Allocate each slot's `text_layer_weights` buffers once, at the largest layer
  shape, and reuse them for every layer that slot serves. Every layer has the same shapes. Free them at the end.
  - Keep exactly today's synchronization: a slot may be refilled only after the GPU has finished the layer that used
    it. Find where today's code guarantees that (the submit/wait before `retire_deferred`), and keep it.
- **(b) Zero-copy mapping** of the layer weights. Upstream's `H3_ZERO_COPY_WEIGHTS=1` maps every weight no-copy, so
  measure that first as an env-only A/B. Note that mapped weights cost denoise about 1 s per cell
  (`evidence/prepared-weight-denoise-excess.md`); the text encoder may behave differently, since it reads each
  weight once.
- **(c)** (a) plus more prefetch lanes or depth, if the attribution shows the reads are the long pole.

**Expected gain.** −1 to −2.5 s per cell, bounded below by the DiT core time. Increment −2% to −5%. This is a
forecast, not a claim.

**Falsifiers.**
- Step 1 shows allocation plus zero-fill < 1 s of the text encoder.
- The DiT core bounds the window in every cell.
- Any run is not exact.
- inc > −0.5%.

## 2. Plan (the reviewer checks each point)

1. **Attribution (≤ 30 min, diagnostic build, never submitted).** On `s1-establish` and `s2-conflict`, warm:
   - text encoder:
     - total;
     - `h3_gpu_create`;
     - weight-store open;
     - the sum of `layer_weights_allocate` time;
     - the sum of pread time (per lane, and wall);
     - time the compute thread waits for a slot;
     - GPU wait per layer;
   - **DiT core duration**: from thread start to `h3_dit_core_start` returning;
   - `h3_gpu_create` time in **every** stage (VAE encoder, vision, text, DiT, audio VAE, video VAE). This prices
     direction `process-startup-compile`.

   Use `h3 diag:` lines only. Never print error, failed, cannot, fatal or abort.
2. **Screen** (a), (b) and (c): two runs each on `s1-establish` and `s2-conflict`, pass-paired against the base.
   Report process wall, text wall, DiT load window, denoise and peak.
   - Pick the winner by process wall.
   - Reject (b) if it moves cost into denoise.
3. **Implement** the chosen lever cleanly. Keep the `h3 profile:` format. Footprint ≤ 84 GB.
4. **Per-stage A/B.** `s1-establish` and `s2-conflict`, base vs candidate, order A B B A. Every run must be exact.
5. **End to end.** `fast`, then `full`, under §0.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store.
- Edit only `source_change_paths`. A new source file cannot be added.
- Do not change the prepared file format or what prepare writes.
- **GPU lock:** run models only through `runner.py`.
- No schedule shortcuts. No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills to load and cite

- `skills/enginetailor-profiling/SKILL.md`
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`
- `skills/metal-profile-report/SKILL.md`
- the Metal KernelWiki: `mwiki query 'buffer reuse allocation zero fill newBufferWithLength'`; cite the page ids
- recipe `text-encoder-layer-prefetch-overlap`

## 5. RESULT.md

Write `runs/text-encoder-buffers-a/RESULT.md` with:
- the step-1 attribution, including every stage's `h3_gpu_create`;
- the step-2 table;
- the A/B samples;
- every ledger trial with pair-0/pair-1 values and text walls;
- inc and the per-cell ratios vs R;
- the exact commit;
- the skills and wiki ids;
- the verdict, and what would reopen a STOP.

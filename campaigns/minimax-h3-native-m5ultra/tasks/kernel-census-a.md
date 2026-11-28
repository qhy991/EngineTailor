---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 15
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python -m enginetailor.models.minimax_h3.runner --build runs/kernel-census-a/build-diag --cell s2-conflict --out runs/kernel-census-a/runs/<tag>"
benchmark_repeats: 3
noise_budget: "not a latency task: deliverable is per-kernel-name GPU time and inter-dispatch idle for one s2-conflict denoise and video VAE decode, from per-encoder GPU timestamps"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.5"
recipe_ids: "none"
direction_id: "denoise-exact-kernels"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only diagnostic (archive_only, verdict STOP, no judge request): deliverable = per-kernel-name GPU time + inter-dispatch idle census of one s2-conflict denoise and video VAE decode on the tip; decision anchor: a follow-up exact-glue candidate is justified only if (glue kernels + idle) that an exact fusion could remove is >= 3% of the 242.2 s suite; GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra/evidence/denoise-roofline.md: denoise = 68.2% of the 242.2 s tip suite (judge trial 20) at ~86% of the mixed int8/BF16 Neural Accelerator roofline (s1 floor 13.67 s vs 15.95 s; s2 18.60 vs 21.51), so the admissible (byte-exact) remainder is glue kernels and inter-dispatch idle, unpriced; video VAE decode = 14.9% (5.13 s per 896x512 cell, GPU wait 3.85 s), unpriced"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 100
---

# TASK kernel-census-a: per-kernel GPU time of denoise and video VAE decode on the campaign tip

**Read-only diagnostic** (`change_class: measurement`, `integration_policy: archive_only`, `ralph_loop`).
- You commit nothing. Your instrumentation lives only as a patch file under `runs/kernel-census-a/`, and the vendored
  tree is restored before handoff.
- Do not request any judge trial.

**Done only when:**
1. the census tables below exist for `s2-conflict` (denoise + video VAE decode);
2. `runs/kernel-census-a/RESULT.md` exists with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`) and ends with `TASK-DONE kernel-census-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug kernel-census-a` prints `HANDOFF READY`.

**Hard time box: 100 min.** Write RESULT by dispatch + 90 min.

## 0. Why

Read `campaigns/minimax-h3-native-m5ultra/evidence/denoise-roofline.md`.
- Denoise is 68% of the tip suite and runs at about 86% of the mixed int8/BF16 Neural Accelerator roofline. Under
  byte-exact admission, the GEMM and attention kernels cannot be re-tiled.
- The admissible remainder is:
  - exact fusion of glue kernels (norm, AdaLN, gate, RoPE, activation quantize, cast, copy);
  - removal of idle gaps between dependent dispatches.
- Nobody has measured how large that remainder is. Your census decides whether one more task is worth running.

## 1. Method: per-encoder GPU timestamps (no reordering)

`h3_gpu.m` opens one `computeCommandEncoder` per dispatch (`h3_gpu_dispatch_1d` and the other dispatch helpers), so
timestamps at encoder boundaries give per-dispatch GPU time without changing what runs or in what order.

1. Diagnostic patch (never committed), active only when `H3_DIAG_CENSUS=1`:
   - Create one `MTLCounterSampleBuffer` for the device's `MTLCommonCounterSetTimestamp`.
   - Size it for all of denoise step 10 (410 direct + 50 attention dispatches per step) and the video VAE decode.
     Use several buffers if the sample count limit requires it.
   - Where the device supports `MTLCounterSamplingPointAtStageBoundary`, create the census encoders via
     `computeCommandEncoderWithDescriptor:` with `sampleBufferAttachments[0]` set (`startOfEncoderSampleIndex`,
     `endOfEncoderSampleIndex`). Record the kernel (pipeline) name for each sample pair.
   - If stage-boundary sampling is not supported, use `sampleCountersInBuffer:atSampleIndex:withBarrier:` at
     dispatch boundaries instead. Say which method you used.
   - Only for step 10 of 20, and the whole video VAE decode, to bound the overhead.
   - MPSGraph-encoded ops (attention or SDPA graphs, linear/MLP graphs if any) cannot be instrumented this way. Time
     them as the span between the surrounding sampled encoders, and label the span.
   - Resolve the timestamps with `resolveCounterRange:` after the command buffer completes. Convert with
     `sampleTimestamps:gpuTimestamp:` (CPU/GPU timestamp correlation) to nanoseconds.
   - Write a JSON file per run (`H3_DIAG_CENSUS_OUT=<path>`): one row per dispatch with index, kernel name, GPU start,
     GPU end, and the grid/threadgroup sizes.
   - Stderr: one `h3 diag: census <n> rows` line only. Never print the words error, failed, cannot, fatal or abort,
     and add no `h3 profile:` lines.
2. Build: `python -m enginetailor.models.minimax_h3.build --out runs/kernel-census-a/build-diag`.
3. Prepare: `runs/kernel-census-a/build-diag/src/h3 --enginetailor-prepare -d /Users/infini-studio/ApxInf-Model/MiniMax-H3`
   with cwd = `runs/kernel-census-a/build-diag/src`. **One prepared set only.**
4. Runs, through `runner.run_cell(record, "s2-conflict", out, env_overrides={"H3_DIAG_CENSUS": "1",
   "H3_DIAG_CENSUS_OUT": "<abs path>"})`:
   - three census runs;
   - one run with census off.

   Check every run against the frozen capture (it must be exact). Report the census-off vs census-on process wall to
   bound the probe effect.

## 2. Deliverables (RESULT)

For denoise step 10 and for the whole video VAE decode, report:

1. A table per **kernel name**: count, total GPU ms, share of the step's wall (first start to last end), and median
   µs per dispatch. Take the median over the 3 runs.
2. Classes:
   - **GEMM** (int8 NAX linear/MLP);
   - **attention** (GQA/SDPA, including MPSGraph spans);
   - **glue**, split by kind: norm, AdaLN, gate, RoPE, quantize, cast, copy, patch;
   - **idle**: the sum of gaps between one dispatch's end and the next one's start.
3. **Exact-fusion ceiling.**
   - For each adjacent glue chain (for example gate → AdaLN → quantize), the GPU time a single exact fusion could save.
     Estimate it as the chain's time minus the largest member's time, plus the gaps inside the chain.
   - Name the chains. Then give the total × 20 steps, summed over the six cells by scaling with each cell's measured
     denoise wall.
   - Express it as a percentage of the 242.2 s suite.
4. The same for the video VAE decode: conv vs linear vs attention vs glue vs idle.
5. Recommendation against the decision anchor: worth a candidate (≥ 3% of the suite) or not.
   - If yes, name the top chain, its kernels (in `h3_shaders.metal`) and why fusing it keeps the reduction order.
   - Do not implement it.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - the judge, its config, the reference store.
- Restore `vendor/h3c` to the dispatch base before handoff.
- **GPU lock.** Run models only through `runner.py`. Footprint ≤ 84 GB.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills

Load and cite:
- `skills/metal-profile-report/SKILL.md`, including the counter-sampling reference if present;
- `skills/enginetailor-profiling/SKILL.md`;
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`;
- the Metal KernelWiki: `mwiki query 'MTLCounterSampleBuffer timestamp stage boundary compute encoder'` (cite page ids).

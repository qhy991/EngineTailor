---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 20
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
benchmark_command: "python -m enginetailor.models.minimax_h3.runner --build runs/layer-t-calibration-a/build-diag --cell s2-conflict --out runs/layer-t-calibration-a/runs/<tag>"
benchmark_repeats: 3
noise_budget: "not a latency task: the measured quantity is the per-step teacher-forced DiT velocity error (rel L2, cosine) of positive and negative numerics controls against the stock tip, and their separation"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.7"
recipe_ids: "sdpa-relerr-acceptance-bar-vla,autoregressive-rollout-compounds-fusion-drift,teacher-forced-tokens-do-not-freeze-stage-conditioning,feedback-rollout-gate-length-must-match-production"
direction_id: "layer-t-gate"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only calibration study (archive_only, verdict STOP, no judge request, no judge change): decision anchor: Layer T is reported calibratable only if, on both cells, the worst positive control's per-step teacher-forced velocity rel-L2 (max over steps) is at least 3x below the best negative control's (min over steps), with the stock tip repeated against itself at exactly 0; GATE is not applicable (no candidate)"
headroom_citation: "final qualification trials 23/24 on tip fa12c653: suite -28.66% but the production-shape milestone m4-water-107 only -2.92% (538.19 vs 554.35 s), because all integrated levers are fixed per-process costs; kernel-census-a: denoise = 73.7% int8 NAX GEMM + 23.7% MPSGraph SDPA and the byte-exact fusion ceiling is 0.005% of the suite, video VAE decode 95.8% MPSGraph -> every remaining large lever changes numerics and needs a calibrated Layer T (runs/minimax-h3-native-engine/RESULT.md: Layer N unusable, ~25 dB for faithful changes)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 160
---

# TASK layer-t-calibration-a: can a teacher-forced per-step DiT error separate faithful from harmful numerics changes?

This is a **read-only calibration study**: `change_class: measurement`, `integration_policy: archive_only`, flow
`rlar` (actor flash, reviewer opus-high).
- You commit nothing. The diagnostic patch lives only as a file under `runs/layer-t-calibration-a/`, and you restore
  the vendored tree before handoff.
- You request no judge trial and change no judge or gate.

**Done only when:**
1. the calibration table below exists for `s1-establish` and `s2-conflict`;
2. `runs/layer-t-calibration-a/RESULT.md` exists with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`) and ends with `TASK-DONE layer-t-calibration-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug layer-t-calibration-a` prints `HANDOFF READY`.

**Hard time box:** 160 min. Write RESULT by dispatch + 150 min with whatever you have measured.

## 0. Why

- The campaign tip `fa12c653` is −28.66% on the 22-frame judged suite (trial 23) but only **−2.92%** on the
  production-shape milestone (107 frames, trial 24). Every integrated lever is a fixed per-process cost.
- At production length, denoise dominates. Per `campaigns/minimax-h3-native-m5ultra/evidence/kernel-census-a/worker-RESULT.md`,
  a denoise step is 73.7% int8 NAX GEMM and 23.7% MPSGraph SDPA. The byte-exact headroom is 0.005%.
- Every remaining large lever changes arithmetic: a faster attention kernel, W8A8 beyond FC2, VAE kernels.
- Those levers need a **Layer T**: a teacher-forced, per-step DiT error bar with positive and negative controls in
  the style of `docs/CALIBRATION.md` (owner note §2). The free-running Layer N was found unusable, because 20-step
  diffusion turns any change into a different valid sample of about 25 dB (`runs/minimax-h3-native-engine/RESULT.md`).
- This study answers one question only: **does a per-step bar separate faithful from harmful changes, and by how
  much?** It decides whether a continuation should build Layer T into the judge.

## 1. Instrumentation (diagnostic patch, never committed)

Work at base `fa12c653`. Read the denoise sampler in `h3_dit.c`:
- `h3_dit_denoise`, `h3_dit_denoise_euler_preview` and `h3_dit_denoise_euler`;
- the GPU sampler (`gpu_sampler_requested`) and the CPU sampler path, which calls
  `h3_dit_forward(dit, step, video_latent, audio_latent, video_velocity, audio_velocity)` on host arrays.

Use **`H3_CPU_SAMPLER=1`** for every run in this study: reference and variants alike, so the sampler arithmetic is
identical across arms. First confirm that the CPU sampler runs the same `encode_forward` DiT path as the GPU sampler.
State how you confirmed it.

Add, behind env knobs read once:
- `H3_DIAG_TF_DUMP=<dir>`: before step *k*'s `h3_dit_forward`, write the host `video_latent` and `audio_latent` as
  raw f32 to `<dir>/in-<k>.v` / `.a`. After it, write `video_velocity` and `audio_velocity` to `<dir>/out-<k>.v` /
  `.a`.
- `H3_DIAG_TF_LOAD=<dir>`: before step *k*'s `h3_dit_forward`, **overwrite** the host latents with
  `<dir>/in-<k>.*`. This is teacher forcing: every step sees the reference's input. Combine it with
  `H3_DIAG_TF_DUMP=<other dir>` to record the variant's velocities.
- `H3_DIAG_TF_PERTURB=<block>:<scale>` (negative control only): multiply the output of DiT block `<block>`'s
  attention-output projection by `<scale>` (for example `20:1.02`) inside the forward. Implement it in the cheapest
  exact way and say how.

Emit one `h3 diag: tf <mode> <steps>` stderr line. Never print the words error, failed, cannot, fatal or abort, and
add no `h3 profile:` lines.

Build it with `python -m enginetailor.models.minimax_h3.build --out runs/layer-t-calibration-a/build-diag`. Prepare
it with `runs/layer-t-calibration-a/build-diag/src/h3 --enginetailor-prepare -d /Users/infini-studio/ApxInf-Model/MiniMax-H3`,
cwd = `.../build-diag/src`. Keep **one prepared set only**.

## 2. Runs

Run everything through `runner.run_cell(record, cell, out, extra_flags=(...), env_overrides={...})` from a driver
script under `runs/layer-t-calibration-a/`. Only `H3_*` env keys are allowed. Cells are `s1-establish` (t2v) and
`s2-conflict` (fl2va). On each cell:

1. **Reference R0:** no flags, `H3_CPU_SAMPLER=1`, `H3_DIAG_TF_DUMP=ref`.
2. **Repeat R1:** same as R0, plus `H3_DIAG_TF_LOAD=ref`. Every step's velocity must equal R0's **bit for bit**: that
   is the zero floor. If it does not, STOP and report it.
3. **Positive controls** (faithful arithmetic changes), each with `H3_DIAG_TF_LOAD=ref`:
   - `--use-slower-bf16-mlp`;
   - `--use-slower-bf16-qkv`;
   - `--use-slower-bf16-attention-output`;
   - `--use-slower-unfused-qkv-rope`;
   - env `H3_NAX=0` (no tensor ops; different matmul kernels);
   - env `H3_MPS_GQA=1`, if it changes the attention kernel. Check the source first; if it does not, use another
     upstream alternative attention or GEMM route and name it.
4. **Negative controls** (harmful changes), each with `H3_DIAG_TF_LOAD=ref`:
   - `--layers 46`;
   - `--layers 40`;
   - `--core-reuse 2`;
   - `H3_DIAG_TF_PERTURB=20:1.02`;
   - `H3_DIAG_TF_PERTURB=20:1.10`.
5. **Free-running** (no LOAD), for the PSNR comparison only: one positive control (`--use-slower-bf16-mlp`) and one
   negative (`--layers 46`). Report the final-frame PSNR against R0's frames.

Every R0 and R1 run must also be byte-exact against `testdata/h3-baseline-capture.json`, or exact relative to each
other if the CPU sampler differs from the default GPU sampler. State which.

## 3. Metrics and deliverable

For each control, cell, step *k* and modality (video, audio), compute from the dumps:
- `rel_l2 = ||v_var − v_ref|| / ||v_ref||`;
- cosine;
- `max |Δ|`.

**RESULT must contain:**
1. A table per cell: control → max over steps, median over steps and the step of the maximum, for video and audio
   `rel_l2`.
2. **The separation:** the worst positive (largest max-over-steps `rel_l2`) against the best negative (smallest
   min-over-steps `rel_l2`), the ratio between them, and whether it is ≥ 3×, which is the decision anchor.
3. A proposed bar with its margin both ways, if separable. Name which controls bracket it.
4. The free-running PSNR pair, to show what Layer T resolves that Layer N could not.
5. The per-step curve shape: does error grow with step, peak early, or stay flat?
6. Open problems for a judge integration:
   - how a judge would run teacher forcing on the pinned baseline binary, which cannot be instrumented;
   - storage size of a frozen reference dump per cell;
   - cost per cell.
7. Verdict `STOP` with what you found. Whether Layer T is admissible is decided later by the manager, a fresh opus
   reviewer and the owner.

## 4. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - the judge, its config, the reference store.
- Restore `vendor/h3c` before handoff.
- **GPU lock:** run models only through `runner.py`. Never run beside another model process. Footprint ≤ 84 GB.
- No schedule shortcut is ever enabled by default; here the knobs are used only as labelled controls.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

## 5. Skills

Load and cite:
- `skills/enginetailor-acceptance/SKILL.md` (continuous-output relerr bars);
- `skills/enginetailor-measurement-design/SKILL.md`;
- `docs/CALIBRATION.md`;
- recipes `sdpa-relerr-acceptance-bar-vla`, `autoregressive-rollout-compounds-fusion-drift`,
  `teacher-forced-tokens-do-not-freeze-stage-conditioning` and `feedback-rollout-gate-length-must-match-production`.

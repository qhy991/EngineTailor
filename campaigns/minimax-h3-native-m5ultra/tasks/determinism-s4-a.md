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
benchmark_command: "python -m enginetailor.models.minimax_h3.runner --build runs/determinism-s4-a/build-diag --cell s4-water --out runs/determinism-s4-a/runs/<tag>"
benchmark_repeats: 3
noise_budget: "not a latency task: the measured quantity is the count of byte-exact s4-water runs per arm (frames + PCM vs testdata/h3-baseline-capture.json) and the first diverging stage hash"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.8"
recipe_ids: "none"
direction_id: "determinism-s4"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only diagnostic (archive_only, verdict STOP, no judge request): deliverable = per-arm exact-run counts for s4-water with the fl2va VAE-encode overlap on vs serialized in one instrumented binary, and the first diverging stage hash of every non-exact run; decision anchor: H1 is supported only if every non-exact run first diverges at an encoder-stage hash and the serialized arm has 0 non-exact runs over >= 12 runs while the overlap arm has >= 1; GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra/evidence/s4-nondeterminism-20261127.md: 2 of 12 s4-water candidate runs non-exact since the fl2va VAE-encode overlap landed (tip 31091cb9; judge trials 15 and 18, two different candidates, outputs differ from each other) vs 0 of 16 before; final qualification at risk (P(REJECTED) ~30%)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 110
---

# TASK determinism-s4-a: find where the rare non-exact s4-water runs diverge, and whether the fl2va VAE overlap causes them

**Read-only diagnostic** (`change_class: measurement`, `integration_policy: archive_only`, `ralph_loop`).
- You commit nothing. The handoff checks that your tree equals the dispatch base.
- Keep your instrumentation as a patch file under `runs/determinism-s4-a/`, and restore the vendored tree before you
  hand off.
- Do not request any judge trial.

**Done only when all hold:**
1. at least 16 instrumented s4-water runs with the overlap **on** and 12 with it **serialized** have completed (or the
   time box forced fewer; say so);
2. `runs/determinism-s4-a/RESULT.md` exists with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`) and ends with `TASK-DONE determinism-s4-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug determinism-s4-a` prints `HANDOFF READY`.

**Hard time box:** 110 min. Write RESULT by dispatch + 100 min with what you have.

## 0. What is known

Read `campaigns/minimax-h3-native-m5ultra/evidence/s4-nondeterminism-20261127.md` first.

- Two judge trials each had one non-exact `s4-water` candidate run: all 22 frames and the PCM differ from the frozen
  capture, and the two outputs differ from each other.
- Both runs came from different candidates. Both candidates share the campaign tip's fl2va VAE-encode overlap: the
  condition VAE encode runs on a background thread beside the Qwen vision and text encoders, on separate `h3_gpu`
  contexts. See `h3.c` `h3_condition_encode_main` / `h3_condition_encode_join`.
- Both were the pair-1 candidate run, which follows a baseline run.
- Their profiles equal the exact runs'.
- Upstream already had one such race, D1: a missing threadgroup barrier in `h3_gqa_causal_bf16`
  (`enginetailor/models/minimax_h3/vendor/VENDOR.md`).

## 1. Build (one instrumented binary, both arms)

1. Apply a diagnostic patch to your worktree's `vendor/h3c` (never committed):
   - **Stage hashes.** Print one stderr line per stage: `h3 diag: hash <stage> <first 16 hex of sha256>`. Compute
     each with CommonCrypto `CC_SHA256` over the exact bytes, at these points:
     - `cond_rows`: `condition_video_rows`, after `h3_condition_encode_join`;
     - `vision`: each `vision_outputs[i]` embedding buffer, after the vision loop;
     - `text`: `text.values` (`text.tokens × text.width` uint16) and `text.tags`, after the text encode;
     - `dit_in`: the DiT's video and audio input rows after the DiT finish step (`h3_dit_core_finish`), if
       reachable cheaply;
     - `latent_v` / `latent_a`: the denoised `video` / `audio` float arrays, just before the audio VAE decode;
     - `frames`: the RGB float output of the video VAE decode.
   - Do not print the words error, failed, cannot, fatal or abort, and add no new `h3 profile:` lines.
   - **Knob.** `H3_DIAG_SERIAL_VAE=1` makes the fl2va condition VAE encode run inline, before the vision loop, exactly
     as the pre-overlap code (`8b91ba56`) did. That uses the existing inline fallback `h3_condition_encode_main`. Any
     other value, or unset, keeps the overlap.
2. Build it: `python -m enginetailor.models.minimax_h3.build --out runs/determinism-s4-a/build-diag`.
3. Create the prepared set the judge would create: run `runs/determinism-s4-a/build-diag/src/h3 --enginetailor-prepare
   -d $ENGINETAILOR_MODEL_DIR` with cwd = `runs/determinism-s4-a/build-diag/src`. **One prepared set only.**
4. Check that one uninstrumented-equivalent run is exact. Run s4-water once with the overlap on through `runner.py`,
   and compare the frames/PCM digests to the capture.

## 2. Runs (the measurement)

Each run goes through the runner:

```bash
python -m enginetailor.models.minimax_h3.runner --build runs/determinism-s4-a/build-diag \
  --cell s4-water --out runs/determinism-s4-a/runs/<arm>-<n>
```

- For the serialized arm, pass the knob through the runner's `env_overrides`. Call `runner.run_cell(record, "s4-water",
  out, env_overrides={"H3_DIAG_SERIAL_VAE": "1"})` from a small driver script under `runs/determinism-s4-a/`. Only
  `H3_*` keys are accepted.
- **Reproduce the judge's pair-1 state.** Before every run, evict the prepared set from the page cache the way a
  baseline run does: read every `*.safetensors` under `$ENGINETAILOR_MODEL_DIR/MiniMax-H3/FL2VA/transformer` and
  `.../text_encoder` to `/dev/null` with large sequential reads (for example `cat`). This reads about 124 GB, roughly
  10 s. Record its time.
- Alternate the arms: ON, SERIAL, ON, ON, SERIAL, ON, … until at least 16 ON and 12 SERIAL runs are done. Stop early
  at 110 min.
- For each run, record:
  - exact (frames digest and PCM sha vs `testdata/h3-baseline-capture.json` cell `s4-water`);
  - every stage hash;
  - `real_s` and the major page faults from `time -l`.

## 3. Analysis (RESULT)

- **Reference.** The reference stage hashes come from the exact runs. Confirm they agree across all exact runs of
  both arms.
- **Per non-exact run.** Name the **first** stage whose hash differs from the reference.
- **Exact counts per arm.** Give each arm's exact count with a two-sided Fisher exact p. With overlap = k1/n1 and
  serial = k2/n2, state what the data supports:
  - H1: the encoder-stage hash differs, and serial is clean;
  - H2: the first difference is `dit_in` or later;
  - inconclusive.
- **If no failure reproduced in either arm,** say so plainly. Also state the 95% upper bound on the per-run failure
  rate for the ON arm (3/n rule).
- **If H1:** name the encoder stage. Point to the kernels it runs on its context and to any shared state with the
  concurrent context. Do not fix it; propose the minimal fix as a discovery.

## 4. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - the judge, its config, the reference store.
- Restore `vendor/h3c` to the dispatch base before handoff.
- **GPU lock.** Run models only through `runner.py`. Never run beside another model process. Footprint ≤ 84 GB.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

## 5. Skills

`skills/enginetailor-profiling/SKILL.md`, `skills/enginetailor-measurement-design/SKILL.md` (with `references/metal.md`),
and `skills/metal-profile-report/SKILL.md`.

---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3_video_vae.c,enginetailor/models/minimax_h3/vendor/h3c/h3_video_vae.h,enginetailor/models/minimax_h3/vendor/h3c/h3_audio_vae.c,enginetailor/models/minimax_h3/vendor/h3c/h3_audio_vae.h,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.c,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.h,runs/video-vae-decode-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id video-vae-decode-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 14 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "vae-tile-removal-saves-little-at-image-scale-while-tripling-peak,growing-window-ramp-cost-is-first-touch"
direction_id: "video-vae-decode"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "judge ledger trial 14 run records (tip 31091cb9): video VAE decoder 5.12-5.18 s per 896x512 cell and 10.33 s at s4 = 36.1 s = 14.6% of the 247.9 s tip suite; encode 0.06-0.11 s, wait 3.85-8.88 s, alloc 9.46 GiB fresh; the decoder (h3_gpu_create compiling h3_shaders.metal, weight store, load_resident_weights, prepare_rope, allocate_activations; h3_video_vae.c decode_chunked prefix) is built only after denoise, although none of it reads the latents; denoise (16.9-58.2 s, GPU-bound, host idle) is the window to hide it in"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 190
---

# TASK video-vae-decode-a: build the video VAE decoder during denoise, so only its arithmetic stays on the critical path

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `31091cb98df0bf25910ee0aee7d3104469f8ebf0`. Flow `rlar`: you (actor) execute the plan below; the reviewer reads your diff and evidence every round.

## 0. Engine, baseline, acceptance

- **Engine.** The lane's vendored h3.c (`enginetailor/models/minimax_h3/vendor/h3c/`), as integrated at your base. All
  inference goes through `build.py` → `runner.py`. **Never** run the scratch clone in `~/Research/h3c`.
- **Baseline.** The judge pairs every candidate against the pinned baseline build (D1 commit `9fd52a1e`). Never
  re-measure it yourself as a claim.
- **Acceptance.** Only the trusted judge decides:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id video-vae-decode-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait
```

  - `fast` (s1 + s3 + s4, ~14 min) screens. `full` (six shots, ~24 min) admits. Never request `milestone`.
  - **Byte-identical output is required on every run.** This task moves *when* the decoder is built. It never changes
    *what* the decoder computes: same tiles, same chunk loop, same kernels, same order.
- **Your base is not the baseline.** Your base already carries integrated gains. The claim is the **increment over
  reference R = judge ledger trial 14 (`fl2va-encoder-overlap-a-full-1`, candidate `05349f46`, whose vendored tree equals your base; suite_change -26.3640%; cells s1 -30.512%, s2 -29.590%, s3 -29.632%, s4 -17.668%, s5 -29.243%, s6 -29.905%)** (full, ADMITTED, the base tree), with the rule in
  `campaigns/minimax-h3-native-m5ultra/PLAN.md` § Integration rule:
  - `inc = (1 + suite_change_candidate) / (1 + suite_change_R) − 1 ≤ −0.5%`;
  - every cell's ratio ≤ +1.5%;
  - the candidate's own full trial ADMITTED.
  Compute and report `inc` and the per-cell ratios yourself, from the two ledger rows.
- **Pre-registered judge use:**
  - At most two `fast` trials and one `full`.
  - Request `full` only after a `fast` trial on the same commit is `SCREENED`, every run exact, and its fast-suite
    change is better than R's fast-tier-equivalent cells by ≥ 0.5%. Compare the s1 + s3 + s4 cells of R's full row.
  - Start `full` by dispatch + 160 min. Write RESULT.md by dispatch + 190 min.

## 1. Hypothesis

**Measured** (`campaigns/minimax-h3-native-m5ultra/evidence/phase0-baseline.md`, A/A trial 1):
- the `video VAE decoder` stage is 5.15 s per 896×512 cell and 10.28 s at 1344×768: 36.1 s, **10.5% of the suite**;
- the host waits 3.86 s of the 5.15 s;
- the stage allocates 9.46 GiB of fresh buffers, which equals its peak.

**Mechanism (source).**
- At 22 frames the cells decode through `decode_chunked` (`h3_video_vae.c`; tiles ≤ 320 px). Its prefix is
  latent-independent: tile axes, `h3_weight_store_open`, `h3_gpu_create` (which compiles `h3_shaders.metal`),
  `load_resident_weights`, `prepare_rope`, `allocate_activations`. Only the chunk/tile loop reads the latents.
- `h3.c:~1595-1625` runs this prefix after denoise and after `h3_dit_free`, strictly serially, and the audio VAE
  decode (0.37 s) sits in front of it.
- Every input of the prefix (weight directory, latent height/width, the tile size from
  `configured_tile_pixels`) is known before denoise starts.

**Lever.**
- Split `decode_chunked` into:
  - `prepare`: the prefix, on a background `pthread` started when denoise starts;
  - `run`: the unchanged loop plus the cleanup, after denoise.
- Optionally, inside the background prepare, touch (write zero to) each freshly allocated activation buffer once.
  That moves first-touch page population off the critical path. A fresh Metal buffer already reads as zeros, so the
  values are unchanged.
- The audio VAE decoder may be prepared the same way. It is small (0.37 s), so do it only if it is a few lines.

**Expected gain.**
- −1 to −3 s per cell: the prefix plus first touch, minus any slowdown of denoise.
- −3% to −6% suite (forecast, not a claim).

**Falsifiers.**
- Step 1 shows the prefix (+ first touch) < 1.0 s of the 5.15 s stage on `s2-conflict`.
- The background prepare slows denoise by as much as it saves. Check the same-run denoise wall against your own
  baseline runs.
- Any run is not byte-identical.
- `inc` > −0.5%.

## 2. Method — mandatory order

Load and cite:
- `skills/enginetailor-profiling/SKILL.md`
- `skills/enginetailor-launch-graph/SKILL.md`
- `skills/metal-profile-report/SKILL.md`
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query 'Metal buffer first touch allocation background thread' --limit 5`; cite the page ids

Build with `python -m enginetailor.models.minimax_h3.build` into `runs/video-vae-decode-a/build-<n>`. Run cells only with
`python -m enginetailor.models.minimax_h3.runner --build <dir> --cell <id> --out <dir>`. Check every cited run's
frame/PCM digests against `enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json`.

1. **Attribution (≤ 30 min, a diagnostic commit you never submit).**
   - Time the `decode_chunked` prefix pieces and the loop on `s2-conflict` and `s4-water`.
   - Print them as `h3 diag:` stderr lines. Never use the words error, failed, cannot, fatal or abort, and never
     print new `h3 profile:` lines.
2. **Implement.** Prepare/run split, background thread, join on every path (errors included).
   - Memory: the DiT (~19 GiB) and the decoder (~9.5 GiB + weights) now coexist. Stay far below 84 GB and report
     the peak footprint.
   - Keep the `h3 profile:` line format parseable.
   - Keep the stock path for every case the split does not cover: the cached/preview decoder path, latent_time == 2,
     the single-tile path. Recipe `shape-scoped-fast-path-ships-stock-fallback`.
3. **Per-stage A/B.** Run `s2-conflict` and `s4-water` twice each, alternating base build and candidate build
   (A B B A). Report process wall, denoise wall and VAE stage wall. Every run must be exact.
4. **End to end.** A `fast` trial, then a `full` trial under §0.

## 2b. Tip context (manager, 2026-11-27T18:45Z)

- **Prepared files.** The tip loads prepared AdaLN tables and int8 weights from the build tree, and warms them with a
  background `pread` walk.
  - Every build you run must hold the prepared set. Create it with
    `<build>/src/h3 --enginetailor-prepare -d $ENGINETAILOR_MODEL_DIR`, run with cwd = `<build>/src`, as the judge
    does.
  - Keep at most two prepared sets (2 × 20.8 GB) on disk, and delete scratch sets when you are done.
- **Absolute A/B times will not match the judge.** With two prepared trees resident, a base build ran s2 at
  48.6–49.6 s where the judge measured 37.5 s (`fl2va-encoder-overlap-a` RESULT §4). Read only paired deltas inside one
  pass. The judge is the authority.
- **Context creation contends.** Two `h3_gpu_create` calls running at once contend: the Qwen vision encoder's setup
  grew from 1.0 s to 3.9 s when it ran beside the VAE encoder (`fl2va-encoder-overlap-a` §4).
  - In step 1, time the decoder's `h3_gpu_create` separately: it compiles `h3_shaders.metal` from source.
  - If it dominates, building the decoder during denoise still helps, because denoise is GPU-bound and the host is
    idle.
- **Gate.** Record `gate:` from the **controller's** gate copy, as `tasks/TEMPLATE-native.md` § 4b says:

  ```bash
  /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --runtime-worktree "$(pwd)"
  ```

## 3. Starting facts

Tip (judge trial 14, candidate medians): video VAE decoder 5.12–5.18 s per 896×512 cell, 10.33 s on s4 (encode
0.06–0.11 s, wait 3.85–8.88 s). Denoise is 16.9 s (s1), 22.1–22.5 s (fl2va 896×512) and 58.2 s (s4). Earlier v2
medians (A/A trial 1):

| cell | denoise s | video VAE dec s | process s |
|---|---:|---:|---:|
| `s1-establish` | 15.96 | 5.16 | 42.98 |
| `s2-conflict` | 21.54 | 5.15 | 51.62 |
| `s4-water` | 58.23 | 10.28 | 95.66 |

One `s2-conflict` VAE stage: wall 5.15 s, encode 0.050 s, wait 3.86 s, 8 submissions, 1752 direct dispatches, alloc
9.46 GiB. Your base's own numbers differ. Measure them in step 1.

## 4. Boundaries

- **Never edit** `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
  `vendor/h3c/tests/`, `orchestrate/minimax_h3_judge.py`, the judge config, or the reference store under
  `~/.config/enginetailor/minimax-h3-baselines/`. Edit only `source_change_paths`. A new source file cannot be added.
- **GPU lock.** Run models only through `runner.py`, which holds `/tmp/enginetailor-metal.lock`. Never run beside
  another model process, and never wrap a judge request in a lock. Footprint ≤ 84 GB.
- **No schedule shortcuts:** `--layers`, `--reuse`, `--core-reuse`, `--token-reduction`, `--ssd-streaming`,
  `--use-int8-row-fc2` stay off. Do not change the tile size or the VAE arithmetic.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

## 5. RESULT.md

Write `runs/video-vae-decode-a/RESULT.md` with:
- the step-1 attribution;
- the A/B samples;
- every judge ledger trial number with its per-cell numbers;
- `inc` and the per-cell ratios against R;
- the exact candidate commit;
- the skills and wiki ids you used;
- the verdict (ENABLE / WIN / STOP per §0), and what would reopen a STOP.

Report any other lever you saw as a discovery. Do not start it.

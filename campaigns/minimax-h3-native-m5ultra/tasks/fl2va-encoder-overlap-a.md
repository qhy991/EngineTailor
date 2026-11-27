---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3_video_encoder.c,enginetailor/models/minimax_h3/vendor/h3c/h3_video_encoder.h,enginetailor/models/minimax_h3/vendor/h3c/h3_vision_encoder.c,enginetailor/models/minimax_h3/vendor/h3c/h3_vision_encoder.h,enginetailor/models/minimax_h3/vendor/h3c/h3_multimodal.c,enginetailor/models/minimax_h3/vendor/h3c/h3_multimodal.h,runs/fl2va-encoder-overlap-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id fl2va-encoder-overlap-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 12 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "text-encoder-layer-prefetch-overlap,dispatch-removal-pays-only-on-the-critical-path"
direction_id: "fl2va-encoder-overlap"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "judge ledger trial 12 run records (tip 8b91ba56): in every fl2va cell the DiT load window (8.6-9.1 s at 896x512, 10.7-11.2 s at 1344x768) equals the serial encoder chain video VAE encoder (2.7-3.1 s; 4.8-5.1 s at s4) + Qwen vision (0.26-0.34 s) + Qwen text (5.3-5.5 s), while in the t2v cell the window is text + ~0.2-1.0 s, so the DiT core is shorter than the chain; the text encoder consumes the vision outputs (h3.c fl2va path: h3_multimodal_encode_fl2va_bf16(..., vision_outputs, ...)) but the video VAE condition encode is independent of both; ceiling ~2.5-3 s per 896x512 fl2va cell and ~4.5 s at s4 (~14 s, ~5.5% of the 257.8 s tip suite)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 180
---

# TASK fl2va-encoder-overlap-a: run the video-VAE condition encode beside the vision + text encoders

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `8b91ba561d472b973d3cad7d3385438da279e9b5`.
>
> That tip already does three things:
> - runs the DiT core on a background thread started before the encoders;
> - loads the prepared AdaLN tables and int8 weights;
> - warms the prepared files with a background `pread` walk.
>
> Flow `rlar`: you (actor) execute the plan; the reviewer (`opus-high`) reads your diff and evidence every round.

## 0. Engine, baseline, acceptance

- **Engine and runs.** Build and run only through `build.py` / `runner.py`.
  - Every build tree you run must hold the prepared files.
  - Create them with `<build>/src/h3 --enginetailor-prepare -d $ENGINETAILOR_MODEL_DIR`, run with cwd = `<build>/src`,
    exactly as the judge does.
  - **Disk:** keep at most one prepared set (20.8 GB) per build tree, and at most two build trees with prepared sets.
    Delete scratch sets when you are done with them.
- **Acceptance.** Only the trusted judge decides:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id fl2va-encoder-overlap-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait --timeout 5400
```

- **Byte-identical output on every run.** This task changes only *when* the VAE encoder runs, never its inputs or its
  arithmetic. It keeps its own `h3_gpu` and the same kernels.
- **Your base is not the baseline.** The claim is the increment over reference R = **judge ledger trial 12**
  (`int8-residency-prefetch-a-full-1`, candidate `d6e9692f`, whose vendored tree equals your base). R has suite_change
  -23.2245% and cells s1 -30.596%, s2 -25.517%, s3 -25.958%, s4 -14.613%, s5 -25.671%, s6 -25.894%.
  - The rule (pre-registered in `campaigns/minimax-h3-native-m5ultra/PLAN.md` § Integration rule): inc ≤ −0.5%, every
    cell ratio ≤ +1.5%, and your own full trial ADMITTED.
  - Report inc and the per-cell ratios. Report pair-0 and pair-1 candidate runs for every cell.
  - s1 is t2v and should not change; its ratio is pure noise. s1's A/A change has reached the 1.5% cell bar
    (trial 5). If `full` is REJECTED by s1 alone, report that and do not re-run.
- **Pre-registered judge use.**
  - At most two `fast` trials and one `full`.
  - Request `full` only after a `fast` trial on the same commit is `SCREENED`, all exact, `prepare.status ==
    "prepared"`, and the s3 + s4 cells are ≥ 0.5% better than R's same cells.
  - Start `full` by dispatch + 150 min. Write RESULT by dispatch + 175 min.

## 1. Hypothesis

**Measured** (trial 12 run records).
- In every fl2va cell the `H3 DiT load` window equals the **serial encoder chain**:
  - window 8.6–9.1 s at 896×512 and 10.7–11.2 s at s4;
  - chain: video VAE encoder 2.7–3.1 s (s4: 4.8–5.1 s), then Qwen vision 0.26–0.34 s, then Qwen text 5.3–5.5 s.
- In the t2v cell (s1) the window is only text + about 0.2–1.0 s.
- So the background DiT core is shorter than the chain, and **the encoder chain is the fixed critical path**.

**Dependency (source, `h3.c` fl2va path).**
- The text encoder consumes the vision outputs: `h3_multimodal_encode_fl2va_bf16(…, vision_outputs, …)`.
- The **video VAE encode** consumes only `condition_pixels[image]` and writes `condition_video_rows`. Nothing reads
  those rows before the DiT finish step (after `h3_dit_prefetch_join`).
- `h3_video_vae_encode` creates and frees its own `h3_gpu`.

**Lever.**
- Move the VAE-encode loop and its patchify into a background `pthread`. Start it where the loop starts today.
- The vision → text encoders run on the calling thread at the same time.
- Join it before the DiT finish step, i.e. before `condition_video_rows` is first read. Join on **every** path,
  errors and cancellation included.
- `condition_pixels[image]` is read by both; today the vision loop frees it. **Free it only after both are done.**
- Do not call `h3_progress_emit` from the background thread. Report its progress after the join, or not at all.
- Preserve the error text and behaviour of a VAE-encode failure; report it after the join.

**Expected gain.**
- About 2.5–3 s per 896×512 fl2va cell and about 4.5 s at s4, bounded by the DiT core.
- About 14 s, or −4% to −6% increment (forecast, not a claim).
- GPU contention between the VAE encoder (about 1.5 s GPU) and the text encoder (about 1 s GPU) on separate queues
  is the main risk.

**Falsifiers.**
- Your own A/B shows < 1.5 s per 896×512 fl2va cell.
- The text or vision encoder slows by as much as the overlap saves.
- Any run is not exact.
- inc > −0.5%.

## 2. Plan (the reviewer checks each point)

1. **Attribution, ≤ 20 min, diagnostic build that is never submitted.** On `s2-conflict` and `s4-water`, time:
   - the VAE-encode loop, the vision loop and the text encode;
   - the DiT core alone: the time from thread start to `h3_dit_core_start` returning;
   - `h3_dit_prefetch_join`'s wait.

   Use `h3 diag:` lines only, never the words error/failed/cannot/fatal/abort, and no new `h3 profile:` lines. This
   gives the real ceiling: min(VAE encode, vision + text − core).
2. **Implement.** In `h3.c`; touch the encoder sources only if a thread-safety fix is required, and explain it.
   - Keep the `h3 profile:` lines parseable by the lane's `profile_parse.py`. The video VAE encoder's own profile line
     may now overlap the others, which is fine.
   - Keep the stock serial path when `ref2va` or any reference is a video. Overlap only the fl2va image-anchor case
     the workload uses.
3. **Per-stage A/B.** `s2-conflict` and `s4-water`, base vs candidate, order A B B A. Both builds carry their prepared
   sets. Every run must be exact. Report:
   - process wall;
   - each encoder's wall;
   - the DiT load window;
   - denoise.
4. **End to end.** A `fast` trial, then `full`, under §0.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store.
- Edit only `source_change_paths`. A new source file cannot be added.
- Do not change the prepared file format or what prepare writes.
- **GPU lock.** Run models only through `runner.py`. Footprint ≤ 84 GB.
- No schedule shortcuts. No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills to load and cite

- `skills/enginetailor-profiling/SKILL.md`
- `skills/enginetailor-launch-graph/SKILL.md`
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`
- the Metal KernelWiki: `mwiki query 'concurrent command queues two contexts overlap'` (cite page ids)
- recipes `text-encoder-layer-prefetch-overlap` and `dispatch-removal-pays-only-on-the-critical-path`

## 5. RESULT.md

Write `runs/fl2va-encoder-overlap-a/RESULT.md` with:
- the step-1 attribution and ceiling;
- the A/B samples;
- every ledger trial with per-cell pair-0/pair-1 values;
- inc and the per-cell ratios vs R;
- the exact commit;
- the skills and wiki ids;
- the verdict, and what would reopen a STOP.

---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.h,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.h,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,runs/int8-residency-prefetch-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id int8-residency-prefetch-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 9 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "growing-window-ramp-cost-is-first-touch,text-encoder-layer-prefetch-overlap"
direction_id: "int8-residency-prefetch"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "campaigns/minimax-h3-native-m5ultra/evidence/int8-denoise-first-touch.md: at tip 460790e2 (judge trial 9) candidate denoise is +2.3-3.3 s per 896x512 cell vs the same-trial baseline (s1 18.77-19.27 vs 15.96 s, root GPU +2.8 s; fl2va 23.85-24.27 vs 21.1-21.5 s), with ~1.27 M major faults = the 19.4 GiB prepared int8/AdaLN set; the s4 run with 945 major faults shows no penalty; ~13 s (~5%) of the 264.9 s tip suite"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 180
---

# TASK int8-residency-prefetch-a: make the prepared weights resident before denoise, behind the encoders

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `460790e2cf40c6f52cf1066a13f789d9729a03d6`. That tip runs the DiT core on a background thread behind the encoders;
> loads the prepared AdaLN tables; and maps the prepared int8 weights (`h3_prep_int8_v1_bNN`) no-copy.
> Flow `rlar`: you (actor) execute the plan; the reviewer (`opus-high`) reads your diff and evidence every round.

## 0. Engine, baseline, acceptance

- **Engine and runs.** Build and run only through `build.py` / `runner.py`.
  - Your build tree must contain the prepared files. Create them by running `<your build>/src/h3
    --enginetailor-prepare -d $ENGINETAILOR_MODEL_DIR` with cwd = `<your build>/src`, exactly as the judge does.
    Read the infra record `campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-prepare-step.md`.
- **Acceptance.** Only the trusted judge decides:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id int8-residency-prefetch-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait --timeout 5400
```

- **Byte-identical output on every run.** This task changes when and how bytes become resident, never their values.
- **Your base is not the baseline.** The claim is the increment over reference R = judge ledger trial 9
  (`dit-int8-offline-a-full-1`, candidate `f0f30048`, whose vendored tree equals your base: suite_change
  -21.6438%; cells s1 -28.602%, s2 -23.368%, s3 -23.368%, s4 -14.364%, s5 -24.083%, s6 -23.594%).
  - The rule is pre-registered in `campaigns/minimax-h3-native-m5ultra/PLAN.md` § Integration rule: inc ≤ −0.5%,
    every cell ratio ≤ +1.5%, and your own full trial ADMITTED.
  - Report inc and the per-cell ratios.
  - For every trial, report each cell's pair-0 and pair-1 candidate runs, and their denoise walls from the receipt's
    run records.
- **Pre-registered judge use.**
  - At most two `fast` trials and one `full` trial.
  - Run `full` only after a `fast` trial of the same commit is `SCREENED`, all exact, `prepare.status == "prepared"`,
    and its fast cells are ≥ 0.5% better than R's same cells.
  - Start `full` by dispatch + 150 min. Write RESULT by dispatch + 175 min.
- **s1 noise.** s1's A/A change reached the 1.5% cell bar in trial 5. If `full` is REJECTED by s1 alone, report it
  as such and do not re-run.

## 1. Hypothesis

**Measured** (`campaigns/minimax-h3-native-m5ultra/evidence/int8-denoise-first-touch.md`, judge trials 7 and 9):

| cell | candidate denoise s | baseline denoise s | before the int8 change |
|---|---:|---:|---|
| s1 | 18.77–19.27 | 15.96 | equal |
| fl2va 896×512 | 23.85–24.27 | 21.1–21.5 | equal |

- s1 root GPU time rises by 2.8 s, so the GPU itself runs longer.
- Every candidate process takes about 1.27 M major page faults. At 16 KiB a page that is 19.4 GiB, the prepared set.
- The one run with 945 major faults (s4 candidate0) shows no penalty.

**Mechanism (inference).**
- The prepared files are evicted from the page cache between processes.
- On M5, `h3_gpu_tensor_map_region` (`h3_gpu.m`) maps them with `mmap(MAP_PRIVATE)` + `newBufferWithBytesNoCopy`.
- So the GPU's first use in denoise step 1 pulls 19 GiB from SSD through 16 KiB page faults.

**Lever.**
- Start a **background prefetch** of every prepared file at the earliest point:
  - in the DiT core thread, right after the probe, or on its own thread started at the same time;
  - with large sequential reads that run concurrently with the VAE/vision/text encoders.
- Make the pages resident before denoise. Candidate mechanisms, to be compared in step 2:
  - **(a)** `F_RDADVISE` / `fcntl(F_RDAHEAD)` + `madvise(MADV_WILLNEED)` on each mapping;
  - **(b)** a reader thread `pread`-ing each file in 4–16 MiB chunks into a scratch buffer (it only warms the page
    cache);
  - **(c)** `pread` straight into freshly allocated shared Metal buffers instead of mapping. This costs a copy, but
    the buffers become ordinary resident memory.
- Whichever you choose must not delay the join beyond today's encoder window. Join or abandon the prefetch on every
  path, including errors and cancel.

**Expected gain.** Denoise returns to the baseline wall: about −2.4 to −3 s per 896×512 cell, about −13 s over the
suite. Increment −3% to −5% (forecast, not a claim).

**Falsifiers.**
- On `s2-conflict` the prefetched run's denoise does not drop by ≥ 1.5 s.
- The DiT load window grows past the encoder window by as much as denoise saves.
- Any run is not exact.
- inc > −0.5%.

## 2. Plan (the reviewer checks each point)

1. **Reproduce (≤ 25 min).** On your base build with prepared files:
   - make the page cache cold for those files by running one baseline-sources `s2-conflict` first (the judge's
     baseline arm does this naturally);
   - then run the base `s2-conflict` and record denoise wall and `time -l` major faults;
   - then run it again immediately (warm) and record the same.

   The cold-vs-warm denoise difference is the ceiling. If it is < 1.5 s, STOP with the evidence.
2. **Mechanism screen** (diagnostic builds, never submitted). Implement (a) and (b), and (c) if (a)/(b) leave denoise
   above baseline. Measure each in the cold condition from step 1, two runs each:
   - denoise wall;
   - DiT load window;
   - process wall;
   - major faults.

   Pick the best by process wall.
3. **Implement the chosen one** cleanly in the source files listed in front matter.
   - Keep the stock path when no prepared files exist.
   - Keep the `h3 profile:` format.
   - Follow the stderr word rules: one `h3 diag:` line, never error/failed/cannot/fatal/abort.
4. **Per-stage A/B.** Run `s1-establish` and `s2-conflict`, base vs candidate.
   - Use the order B A A B, with a baseline-sources run in front of each pair, so that both arms start cold.
   - Every run must be exact.
   - Report process wall, denoise, DiT load window and encoder stages.
5. **End to end.** `fast` then `full`, under §0.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py` and the judge config;
  - the reference store.
- Edit only `source_change_paths`. A new source file cannot be added. Do not change the prepared file format or what
  prepare writes.
- **GPU lock.** Run models only through `runner.py`. Footprint ≤ 84 GB. Do not use `mlock`/wired memory beyond what
  Metal itself does.
- No schedule shortcuts. No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills to load and cite

- `skills/enginetailor-profiling/SKILL.md`
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`
- `skills/metal-profile-report/SKILL.md`
- `skills/enginetailor-launch-graph/SKILL.md`
- the Metal KernelWiki: `mwiki query 'newBufferWithBytesNoCopy page fault residency prefetch'` (cite page ids)
- recipes `growing-window-ramp-cost-is-first-touch` and `text-encoder-layer-prefetch-overlap`

## 5. RESULT.md

Write `runs/int8-residency-prefetch-a/RESULT.md` with:
- the step-1 ceiling;
- the step-2 mechanism table;
- the chosen mechanism and why;
- the A/B samples;
- every ledger trial with per-cell pair-0/pair-1 values and denoise walls;
- inc and per-cell ratios vs R;
- the exact commit;
- the skills and wiki ids used;
- the verdict, and what would reopen a STOP.

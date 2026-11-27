---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/main.c,enginetailor/models/minimax_h3/vendor/h3c/h3_cli.c,enginetailor/models/minimax_h3/vendor/h3c/h3_cli.h,enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3.h,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.h,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.h,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.c,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.h,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,enginetailor/models/minimax_h3/vendor/h3c/h3_safetensors.c,enginetailor/models/minimax_h3/vendor/h3c/h3_safetensors.h,runs/dit-adaln-offline-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id dit-adaln-offline-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 4 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "disk-cache-derived-read-only-tensors,affine-q4-dense-preparation-preserves-loader-cast,ane-program-cache-content-addressed-and-sealed"
direction_id: "dit-adaln-schedule-offline"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "campaigns/minimax-h3-native-m5ultra/evidence/dit-weight-census.md: adaln_proj.linear.weight = 24.22 of 61.73 GiB DiT, consumed only by h3_dit_schedule_precompute (tables <= 42 x 96768 BF16 per block, ~0.4 GB per condition-flag combination); evidence/dit-load-prep-b/worker-RESULT.md s1: schedule precompute 4.87-5.82 s per cell; evidence/order-effect-trial4.md: at the tip the DiT core is page-cache/SSD bound (candidate-after-candidate runs fault all 4.04 M DiT pages, load window 19-21 s vs encoders ~5-8 s)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 210
---

# TASK dit-adaln-offline-a: prepare the AdaLN schedule tables once, so no process reads 24 GiB of AdaLN weights

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `1dd32770fa97b713535486cde4cb159e00f7caf2`. That tip already runs the text-independent DiT core on a background thread (`dit-load-prep-c`).
> Flow `rlar`: you (actor) execute the plan below; the reviewer (`opus-high`) reads your diff and evidence every round,
> **including the prepare code path**.

## 0. Engine, baseline, acceptance

- **Engine.** The lane's vendored h3.c at your base. Build with `python -m enginetailor.models.minimax_h3.build`. Run
  cells only with `python -m enginetailor.models.minimax_h3.runner`. Never run `~/Research/h3c`.
- **Acceptance.** Only the trusted judge decides. It pairs every candidate against the pinned baseline (`9fd52a1e`):

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id dit-adaln-offline-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait --timeout 4800
```

- **The judge's prepare step** (infra record
  `campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-prepare-step.md`; read it whole):
  - Once per trial, before any measured run, the judge runs `<your h3> --enginetailor-prepare -d <MODEL_DIR>` in your
    candidate's build tree (cwd), under the Metal lock.
  - It deletes the output and runs the command a second time; every byte must be reproduced.
  - Allowed output: top-level regular files named `h3_prep_*` (no dot) in the cwd. Anything else refuses the trial:
    other names, subdirectories, links, writes to the model directory, edits to existing files, a non-zero exit,
    more than 40 GiB, or more than 15 min per run.
  - Every measured run then has cwd = that build tree, and must leave the tree and the model directory unchanged.
  - Prepare wall time and bytes go into the receipt, never into a cell's time.
- **Byte-identical output is required on every run.**
- **Your base is not the baseline.** The claim is the **increment over reference R = judge ledger trial
  4 (`dit-load-prep-c-full-1`, candidate `75ca31cf`, whose vendored tree equals your base: suite_change −7.6275%, per-cell s1 −1.644%, s2 −10.901%, s3 −9.036%, s4 −6.652%, s5 −8.645%, s6 −8.794%)** (full, ADMITTED, the base tree), under the rule pre-registered in
  `campaigns/minimax-h3-native-m5ultra/PLAN.md` § Integration rule:
  - `inc = (1 + suite_change_candidate) / (1 + suite_change_R) − 1 ≤ −0.5%`;
  - every cell's ratio ≤ +1.5%;
  - the candidate's own full trial must be ADMITTED.

  Report `inc` and the per-cell ratios from the two ledger rows.
- **Report the order effect.** In every judge trial, give the pair-0 candidate run (it follows a candidate run) and
  the pair-1 candidate run (it follows a baseline run) separately, for each cell, from the receipt's `runs` (see
  `campaigns/minimax-h3-native-m5ultra/evidence/order-effect-trial4.md`).
- **Pre-registered judge use:**
  - At most two `fast` trials and one `full` trial.
  - `full` only after a `fast` trial of the same commit comes back `SCREENED`, with every run exact, `prepare.status
    == "prepared"`, and the fast cells better than R's same cells by ≥ 0.5%.
  - Start `full` by dispatch + 170 min. Write RESULT by dispatch + 200 min.

## 1. Hypothesis

**Measured:**
- `adaln_proj.linear.weight` is **24.22 of the 61.73 GiB** DiT (`campaigns/minimax-h3-native-m5ultra/evidence/dit-weight-census.md`).
  Its only consumer is `h3_dit_schedule_precompute` (`h3_dit_schedule.c:237-335`), which runs one linear per block
  with M = `time_rows` ≤ 42.
- The output is a table of `time_rows` × 96768 BF16 per block (≈ 8 MB) plus the final-layer table. That is
  **≈ 0.4 GB per condition-flag combination**, and it depends only on the weights, the sigma schedule (steps = 20) and
  `(visual_condition, audio_condition)`.
- The precompute took **4.9–5.8 s per cell** (`evidence/dit-load-prep-b/worker-RESULT.md` §1). At your base it runs
  inside the background DiT core, and the core is still about 7–8 s longer than the encoders it hides behind
  (manager inference from `dit-load-prep-b` s2 records).

**Lever:**
- `h3 --enginetailor-prepare -d MODEL_DIR` computes the tables with the **same** code path and writes them to cwd.
- Then `h3_dit_schedule_precompute` loads a matching table from cwd instead of reading the 24 GiB of weights.
- It falls back to computing in process when no matching file exists.

**Why it is byte-identical:**
- The loaded bytes are bytes that the same kernel produced, with the same `time_rows`, the same `time` input and the
  same weights.
- `h3_gpu_linear_bf16` may choose kernels by shape, so the prepare must call it with exactly the runtime's
  `time_rows` for each flag combination. Do not batch combinations into one bigger M.

**Expected gain:**
- About −4 to −5 s per cell, on the exposed part of the core.
- Lower page-cache pressure: 24 GiB less read per process.
- Increment over R: −6% to −10% (forecast, not a claim).

**Falsifiers:**
- Any run not exact.
- `prepare.status` not `prepared`.
- Your own A/B (step 3) shows < 2 s per cell.
- `inc` > −0.5%.

## 2. Plan (follow it; the reviewer checks each point)

1. **CLI** (`main.c`, plus the declarations you need).
   - Add a long option `--enginetailor-prepare` (no argument). It needs `-d`.
   - It must not need `-p`.
   - When given, call one new function that writes the tables and returns 0 or 1. Then exit with that status.
   - It must produce no video and touch nothing else.
2. **What is prepared.** All four combinations `(visual_condition, audio_condition) ∈ {0,1}²` at `steps = 20` with
   `h3_serving_schedule_build(20, &sigmas)`.
   - Build each one by calling the existing precompute internals with `time_rows` exactly as at runtime.
   - Read each block's AdaLN weight **once** and run the four linears from it: same kernel, same M per combination.
   - Write one file per combination: `h3_prep_adaln_s20_v<0|1>a<0|1>` in cwd.
   - Each file is: a fixed header (magic, format version, steps, the two flags, `time_rows`, `BLOCK_OUTPUT`,
     `FINAL_OUTPUT`, `H3_DIT_BLOCKS`, a **model fingerprint**), then the 50 block tables, then the final table, as raw
     BF16.
   - Model fingerprint = sha256 over:
     - the transformer's `config.json` bytes;
     - every safetensors file's JSON header bytes;
     - the 2688-dimension time-embedder bias and the block 0 AdaLN bias values.

     Cheap; no full-weight read.
   - Write to a temporary name that also starts with `h3_prep_` and has no dot. Rename it atomically at the end.
   - No other files.
3. **Runtime load** (`h3_dit_schedule_precompute`).
   - Open `h3_prep_adaln_s<steps>_v<vc>a<ac>` in cwd. If it is present and every header field matches (fingerprint
     included):
     - allocate `schedule->blocks[b]` and `schedule->final` exactly as now;
     - fill them from the file with `pread` into the buffers' contents;
     - fill `prepare_rows`' row maps exactly as now: they come from the sigmas, not from the file;
     - skip `time_embeddings` and the weight reads.
   - Otherwise compute exactly as now.
   - Print one `h3 diag: adaln tables prepared|computed` line on stderr. Never print the words error, failed, cannot,
     fatal or abort, and never print a new `h3 profile:` line.
4. **Determinism.**
   - Run the prepare twice in a scratch copy of your build tree. Show identical sha256 for all four files.
   - Show that each file's tables equal, byte for byte, the tables the unchanged runtime computes in process for that
     combination. Dump them in a diagnostic build you never submit.
5. **Per-stage A/B** (A B B A, `s1-establish` and `s2-conflict`).
   - Arms: the candidate build with the four files present in its build tree, and your base built unchanged.
   - Copy the prepared files into the candidate build tree the way the judge would: run `--enginetailor-prepare` in
     that tree.
   - Every run must be exact. Report process wall and the DiT load and encoder stages.
6. **End to end:** `fast`, then `full`, under §0.

**Allowed artifacts only** (owner admissibility, infra record item 9). The tables are a pure function of the pinned
checkpoint, your committed sources and the common settings (steps, flags). Never prepare anything that depends on a
cell's own inputs: prompt, anchor, seed draw, shape, text embeddings, latents, frames, PCM.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config;
  - the reference store `~/.config/enginetailor/minimax-h3-baselines/`.
- Edit only `source_change_paths`. A new source file cannot be added.
- Never write into the model directory. Prepare writes only to its cwd.
- **GPU lock:** run models only through `runner.py`. Footprint ≤ 84 GB.
- No schedule shortcuts: `--layers`, `--reuse`, `--core-reuse`, `--token-reduction`, `--ssd-streaming` and
  `--use-int8-row-fc2` stay off.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills to load and cite

- `skills/enginetailor-profiling/SKILL.md`
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`
- `skills/metal-profile-report/SKILL.md`
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query 'precomputed weights offline preparation cache' --limit 5`. Cite the page ids.

## 5. RESULT.md

Write `runs/dit-adaln-offline-a/RESULT.md` with:
- the file format;
- the fingerprint inputs;
- the determinism and table-equality evidence;
- the prepare wall time and bytes, from your own runs and from each judge receipt's `prepare` field;
- the A/B samples;
- every ledger trial with its per-cell numbers and `baseline_vs_reference`;
- `inc` and the per-cell ratios against R;
- the exact commit;
- the skills and wiki ids you used;
- the verdict: ENABLE / WIN / STOP per §0, with what would reopen a STOP.

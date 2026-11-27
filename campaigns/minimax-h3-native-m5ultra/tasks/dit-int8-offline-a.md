---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/main.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.h,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.h,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.c,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.h,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,enginetailor/models/minimax_h3/vendor/h3c/h3_safetensors.c,enginetailor/models/minimax_h3/vendor/h3c/h3_safetensors.h,runs/dit-int8-offline-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id dit-int8-offline-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 7 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md (inc <= -0.5%, every cell ratio <= +1.5%, candidate full trial ADMITTED)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "disk-cache-derived-read-only-tensors,affine-q4-dense-preparation-preserves-loader-cast,ane-program-cache-content-addressed-and-sealed"
direction_id: "dit-int8-offline-prep"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "judge ledger trial 7 run records (tip 509745d5): the candidate DiT load window (which now spans the encoders) is 12.2-15.3 s against 5.3 s (t2v) to ~10.8 s (s4) of encoders, i.e. 4-7 s of the background core still exposed per cell; candidate page faults 1.6-2.5 M; the core is the int8 quantization of 35.9 GiB BF16 qkv/out/fc1/fc2 (6.5-7.9 s of quantize submits, dit-load-prep-b attribution) -- campaigns/minimax-h3-native-m5ultra/evidence/dit-weight-census.md"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 210
---

# TASK dit-int8-offline-a: prepare the DiT int8 weights once, so no process reads 36 GiB of BF16 to quantize them

> **Campaign task** (`minimax-h3-native-m5ultra`). Your worktree is branched from the campaign integration tip
> `509745d5d0f77ad63fc40d74ef97cda14b3a3f7f (it already runs the background DiT core and loads prepared AdaLN tables)`. Flow `rlar`: you (actor) execute the plan below; the reviewer (`opus-high`) reads your diff and
> evidence every round, **including the prepare code path**.

## 0. Engine, baseline, acceptance

Read these two first, completely:
- the infra record of the judge's prepare step, `campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-prepare-step.md`;
- `campaigns/minimax-h3-native-m5ultra/tasks/dit-adaln-offline-a.md` (§0 and §2). That task already established the
  CLI option, the file conventions and the fingerprint at your base; reuse them.

**Engine.** Build and run only through `build.py` and `runner.py`.

**Acceptance.** Only the trusted judge decides:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id dit-int8-offline-a-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait --timeout 5400
```

- **Byte-identical output on every run.**
- **Your base is not the baseline.** The claim is the increment over reference R = judge ledger trial 7 (`dit-adaln-offline-a-full-1`, candidate `9b779bd1`, whose vendored tree equals your base: suite_change -16.4610%; cells s1 -19.005%, s2 -19.121%, s3 -18.950%, s4 -10.795%, s5 -18.172%, s6 -18.026%),
  under the PLAN § Integration rule:
  - inc ≤ −0.5%;
  - every cell's ratio ≤ +1.5%;
  - your own full trial ADMITTED.
- **Report the order effect.** For every judge trial, give each cell's pair-0 and pair-1 candidate runs separately
  (`evidence/order-effect-trial4.md`).
- **Pre-registered judge use.**
  - At most two `fast` trials and one `full` trial.
  - Run `full` only after a `fast` trial on the same commit that is `SCREENED`, all runs exact,
    `prepare.status == "prepared"`, and fast cells ≥ 0.5% better than the same cells in R.
  - Start `full` by dispatch + 170 min. Write RESULT by dispatch + 200 min.
- **Prepare must extend, not replace, the AdaLN tables.** Your base's `--enginetailor-prepare` already writes
  `h3_prep_adaln_s20_v*a*` (1.55 GB). Keep writing them unchanged, and add the int8 files in the same run. The judge
  measures total prepare wall time and bytes. The cap is 40 GiB and 15 min per run, twice per trial. Report the
  prepare peak footprint and keep it ≤ 84 GB.
- **Baseline drift.** The int8 artifacts (about 18 GiB) sit in the page cache next to the baseline's BF16 reads.
  Report every trial's `baseline_vs_reference`. If any baseline cell is more than 1.5% slower than the trial-1
  reference, say so in RESULT; that is a cache-pressure effect on the baseline arm.
- **s1 noise.** s1's A/A change has reached the 1.5% cell bar (trial 5). If a full trial is REJECTED by s1 alone,
  report it as that and do not re-run it.

## 1. Hypothesis

**Measured.**
- `load_core` quantizes the BF16 `qkv`, `out`, `fc1` and `fc2` matrices of all 50 blocks in every process. That is
  35.9 GiB of BF16 (`evidence/dit-weight-census.md`) feeding `h3_gpu_quantize_weight_int8`, i.e.
  `h3_gpu_quantize_bf16_int8_rows(…, rows, rows, columns, 1.0f)` in `h3_gpu.m`.
- The output is int8 [rows × columns] plus f32 scales [rows] per matrix, about 18 GiB in total, and it is a pure
  function of the BF16 bytes. The BF16 copies are freed by default (`keep_bf16_*` false).
- The three quantize submits per block cost 6.5–7.9 s of the 15 s load. A candidate run that follows a candidate run
  faults all 4.04 M DiT pages (`evidence/order-effect-trial4.md`).

**Lever.**
- `--enginetailor-prepare` additionally runs the **same** quantizer calls, the same function with the same arguments,
  on the same GPU type, for every block.
- It writes each block's four int8 matrices and four scale vectors to one file per block, `h3_prep_int8_v1_b<NN>`.
  Each file has a header and page-aligned payloads.
- At runtime, `load_core` maps the matching file (`mmap` plus `newBufferWithBytesNoCopy`, as the BF16 path does on
  M5). It then skips both `load_block` for those four matrices and the quantize submits.
- Norms and biases load as now. When a file is missing or its header does not match, the stock path runs unchanged.

**Why the output is byte-identical.** The int8 bytes and scales the kernels consume are the bytes the same quantizer
produced from the same input.

**Expected gain.**
- The process reads about 18 GiB of int8 instead of 35.9 GiB of BF16, and does no quantize work.
- The background core shrinks by about 6–9 s, and the per-process read set falls by about 18 GiB.
- Increment over R: −5% to −12%. This is a forecast, not a claim.

**Falsifiers.**
- Any run is not exact.
- The artifact is not bit-equal to the in-process quantizer output.
- Prepare is refused or not deterministic.
- Your own A/B shows < 2 s per cell.
- inc > −0.5%.

## 2. Plan (the reviewer checks each point)

1. **Census of consumers.** Before coding, list every read of `block->{qkv,out,fc1,fc2}` (BF16) and
   `*_int8/*_scales` on the default path (`dit_layers 50`, no `--use-slower-*`, no `H3_*` env), with file:line.
   Confirm that the default path reads only the int8 and scales after load. `h3_gpu_mlp_int8_bf16` receives
   `weight->fc1/fc2`; show that they are NULL in the default path and that this is the code path taken today.
2. **Prepare.**
   - Extend the existing `--enginetailor-prepare` function. For each block: load its BF16 matrices exactly as
     `load_block` does, run the three `quantize_block_*` calls unchanged, copy the int8 and scales out, and write the
     file.
   - Header: magic, format version, block index, each matrix's rows/columns, the payload offsets, and the same model
     fingerprint used for the AdaLN tables, **plus the sha256 of the build's `h3_shaders.metal`** (the quantizer
     kernel).
   - Payloads aligned to 16 KiB.
   - Write under a temporary `h3_prep_` name with no dot, then rename.
   - Memory: free each block's BF16 and int8 buffers before the next block. Report the prepare peak footprint.
3. **Runtime.**
   - In `load_core`, if `h3_prep_int8_v1_b<NN>` matches, create the eight tensors as no-copy buffers over a
     `MAP_PRIVATE` read mapping of the file at the payload offsets, and set `block->*_int8/*_scales`.
   - Do not load the four BF16 matrices for that block, and do not quantize it.
   - Everything else is unchanged: the norms, `allocate_activations`, and the background-core thread from your base.
   - Print one `h3 diag: int8 weights prepared|quantized` line. Follow the stderr word rules from the AdaLN task.
4. **Bit-equality proof.**
   - Use a diagnostic build that you never submit. For blocks 0, 24 and 49, compare the mapped int8 and scales
     byte-for-byte with what the stock in-process quantizer produces in the same process.
   - Run prepare twice in a scratch copy and show identical sha256 for all 50 files.
5. **Per-stage A/B** on `s1-establish` and `s2-conflict`, in the order A B B A **and** A A B B, so that the "after
   candidate" condition is sampled.
   - Arms: the candidate build with the prepared files, and your base.
   - Every run must be exact. Report process wall, DiT load window and page faults.
6. **End to end.** A `fast` trial, then a `full` trial, under §0.

**Allowed artifacts only** (infra record item 9): a pure function of the pinned checkpoint, your committed sources and
the GPU's quantizer kernel. Never prepare anything that depends on a cell's inputs.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`;
  - `vendor/h3c/Makefile`, `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py` and the judge config;
  - the reference store.
- Edit only `source_change_paths`. A new source file cannot be added.
- Never write into the model directory.
- **GPU lock.** Run models only through `runner.py`. Footprint ≤ 84 GB.
- No schedule shortcuts.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

## 4. Skills to load and cite

- `skills/enginetailor-profiling/SKILL.md`
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`
- `skills/metal-profile-report/SKILL.md`
- the Metal KernelWiki: `mwiki query 'newBufferWithBytesNoCopy mmap residency'` (cite the page ids).

## 5. RESULT.md

Write `runs/dit-int8-offline-a/RESULT.md` with:
- the consumer census;
- the file format;
- the bit-equality and determinism evidence;
- the prepare wall time, bytes and peak (from your runs and from each receipt);
- the A/B samples, both orders;
- every ledger trial with per-cell pair-0/pair-1 values and `baseline_vs_reference`;
- inc and the per-cell ratios against R;
- the exact commit;
- the skills and wiki ids used;
- the verdict, and what would reopen a STOP.

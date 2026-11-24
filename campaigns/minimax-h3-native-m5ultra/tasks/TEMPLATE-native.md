---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "{SOURCE_FILES}"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "RSI-story video+audio: t2v-512 (512x512x22), t2v-864 (864x480x56), fl2va-512 (512x512x22, frozen anchors), t2v-768 (768x768x56), t2v-1344 (1344x768x107); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's five-beat RSI story, one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-24): the RSI story prompts frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json; three development cells plus two 768p-class cells; owner chose wall-time weighting (suite = sum of per-cell medians), so weights below are each cell's share of the measured baseline suite", "non_text_reason": "a video generator: the request is one prompt plus optional anchor frames and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first/last anchors)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"}}, "cases": [{"id": "t2v-512", "role": "primary", "weight": 0.042635, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell t2v-512 (the researcher-with-agents beat; smallest token count)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 3 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "512x512", "frames": 22, "mode": "t2v"}}, {"id": "t2v-864", "role": "primary", "weight": 0.095159, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell t2v-864 (the starship beat; the h3.c CLI default shape, ~3x the video tokens)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 3 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "864x480", "frames": 56, "mode": "t2v"}}, {"id": "fl2va-512", "role": "primary", "weight": 0.054064, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell fl2va-512 (the window beat; exercises the Qwen vision encoder and FL2VA conditioning)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 3 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "512x512", "frames": 22, "mode": "fl2va"}}, {"id": "t2v-768", "role": "primary", "weight": 0.138307, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell t2v-768 (the inside-the-chip beat; validated 768x768 square, 56 frames)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 3 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "768x768", "frames": 56, "mode": "t2v"}}, {"id": "t2v-1344", "role": "primary", "weight": 0.669835, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell t2v-1344 (the ocean-planet beat; the released 768p landscape limit, 107 frames (4.5 s))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 3 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 107, "mode": "t2v"}}]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id {SLUG}-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "{NOISE_BUDGET}"
metric_level: L2
campaign_phase: {PHASE}
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "{FLOOR_ITEM}"
recipe_ids: "{RECIPE_IDS}"
direction_id: "{DIRECTION_ID}"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "{HEADROOM}"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 210
---

# TASK {SLUG}: <one falsifiable hypothesis about suite_generate_s>

> Manager: copy this file to `campaigns/minimax-h3-native-m5ultra/tasks/<slug>.md` and fill in every `{...}` and `<...>`.
> - `source_change_paths` is an **exact file list** under `enginetailor/models/minimax_h3/vendor/h3c/` (C, ObjC, Metal).
>   It never lists the Makefile, `tests/`, `VENDOR.md` or any lane Python file: those are protected and the judge
>   refuses a candidate that changes them. A new source file therefore cannot be added; put new kernels in
>   `h3_shaders.metal` and new host code in an existing `.c`/`.m`.
> - Validate: `python -m orchestrate.task_contract campaigns/minimax-h3-native-m5ultra/tasks/<slug>.md --strict --require-workload-coverage`.

## 0. Engine, baseline, acceptance

- **Engine.** The lane's vendored h3.c (`enginetailor/models/minimax_h3/vendor/h3c/`): upstream `8974cc05` + D1.
  All inference goes through `build.py` → `runner.py`. **Never** run the scratch clone in `~/Research/h3c`.
- **Baseline.** The pinned baseline build (D1 commit), measured **paired** in every judge trial. Never re-measure it
  yourself as a claim. Never edit it.
- **Acceptance.** Only the trusted judge decides. Submit your committed candidate from inside your fence:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id <slug>-<n> --candidate <full 40-hex commit> --tier fast|full --wait
```

  - `fast`: `t2v-512` + `t2v-768`, 2 pairs each, about 13 minutes. Screening only.
  - `full`: all five cells × 3 pairs, about 80 minutes (`t2v-1344` is ~520 s per run). Admission.
  - **Byte-identical output is required on every run** (Layer N is not enabled). A change that alters arithmetic
    order — a different reduction tree, fused accumulation, int8 — will be REJECTED even if it looks right. Prefer
    changes that keep the arithmetic: scheduling, IO overlap, dispatch and encoding, memory placement, kernels that
    compute the same sums in the same order.

## 1. Hypothesis (manager fills)

<mechanism, the attribution rows it rests on (stage split / gputrace), expected gain per cell, falsifier>

## 2. Method — mandatory order

Load and cite:
- `skills/enginetailor-profiling/SKILL.md`
- `skills/metal-profile-report/SKILL.md` with `~/.claude/skills/metal-profile-report/references/m5-neural-accelerators.md`
- `skills/enginetailor-measurement-design/SKILL.md` with `references/metal.md`
- `skills/enginetailor-launch-graph/SKILL.md` for host-bound phases
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query '<symptom>' --limit 5` (cite page ids)

Then:
1. **Stage split** from `--profile` via `runner.py` (text encoder / DiT load / denoise / audio VAE / video VAE).
2. **Bottleneck op** inside that stage: a `.gputrace` or Metal System Trace; h3.c's `--use-slower-*` fallbacks
   and `H3_DISABLE_*` switches are ready-made per-op A/B controls (read-only use; never ship one changed by default).
3. **Per-op** check at the shapes the trace showed, byte-identical against the unchanged path.
4. **Per-stage**: the stage must get faster and no other stage slower.
5. **End to end**: a `full` judge trial. This is the only claim.

## 3. Starting facts

From `runs/minimax-h3-native-engine/RESULT.md` (bring-up): {STARTING_FACTS}

## 4. Boundaries

- **Never edit** `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
  `vendor/h3c/tests/`, `orchestrate/minimax_h3_judge.py`, the judge config, or the reference store under
  `~/.config/enginetailor/minimax-h3-baselines/`.
- **GPU lock.** Any run you start yourself goes through `runner.py`, which holds `/tmp/enginetailor-metal.lock`.
  Never run beside another model process. Footprint ≤ 84 GB.
- **No schedule shortcuts.** `--layers`, `--reuse`, `--core-reuse`, `--token-reduction`, `--ssd-streaming`,
  `--use-int8-row-fc2` stay off by default; they compute less of the model or change numerics.
- No package installs. Do not push remote refs. Do not request sudo. Never print credentials.

## 5. RESULT.md

Report the stage split, the trace attribution, the per-op and per-stage evidence, every judge ledger trial number
with its verdict and per-cell numbers, the exact candidate commit, the skills and wiki pages used, and the verdict
with what would reopen a STOP.

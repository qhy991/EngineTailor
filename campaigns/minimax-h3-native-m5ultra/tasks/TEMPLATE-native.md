---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "{SOURCE_FILES}"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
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
> - Flow and models: default `rlar` with a cheap actor and an `opus-high` reviewer, cap set; see
>   `OWNER-NOTE-20261127-manager-autonomy-economics.md` §3 for when to change members or caps.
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

  - `fast`: `s1-establish` + `s3-intervene` + `s4-water`, 2 pairs each, about {FAST_MIN} minutes (budget ≤ 20).
    Screening only.
  - `full`: all six drama shots × 2 pairs (AB/BA), about {FULL_MIN} minutes (budget ≤ 30). Admission.
  - `milestone` (`m4-water-107`, 1344x768x107, 1 pair) is the manager's; never request it yourself.
  - **GPU time is the scarce resource.** Request `full` only after a `fast` trial on the same commit came back
    SCREENED with every run exact and a suite gain; start it no later than the deadline in §1.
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

## 4b. The gate line in RESULT (read this; it decides whether a verified result can merge)

Record `gate:` from the **controller's** copy of the campaign gate, which is the copy the independent verifier runs:

```bash
/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python \
  /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --runtime-worktree "$(pwd)"
```

Do **not** run `python -m enginetailor.models.minimax_h3.gate_judge` from inside your worktree. That loads the lane
branch's copy, which pins a superseded judge-config hash and fails closed for every commit
(`campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md` § Standing rule).

## 5. RESULT.md

Report the stage split, the trace attribution, the per-op and per-stage evidence, every judge ledger trial number
with its verdict and per-cell numbers, the exact candidate commit, the skills and wiki pages used, and the verdict
with what would reopen a STOP.

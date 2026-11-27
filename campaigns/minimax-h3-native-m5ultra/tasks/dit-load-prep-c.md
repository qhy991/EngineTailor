---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 15
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.h,runs/dit-load-prep-c/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id dit-load-prep-c-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1 aa-v2-full-1): noise.suite = 3% (suite gain must exceed it), noise.cell = 1.5% (no cell slower than its paired baseline by more)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "text-encoder-layer-prefetch-overlap"
direction_id: "dit-load-weight-prep"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "dit-load-prep-b (campaigns/minimax-h3-native-m5ultra/evidence/dit-load-prep-b/worker-RESULT.md, raw records re-derived by the manager): candidate 75ca31cf paired A B B A vs the pinned baseline sources, 12/12 runs byte-identical to the frozen capture, s1-establish -6.39%, s2-conflict -16.61%, s4-water -12.86% (three-cell sum 237.99 -> 208.33 s, -12.46%); DiT load = 27.3% of the v2 suite (evidence/phase0-baseline.md). Its judge trial (ledger 2) never ran because of the judge defect fixed by infra commit dc3eb15a"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 80
---

# TASK dit-load-prep-c: judge the unchanged DiT-core-overlap candidate `75ca31cf` at full tier

**Bounded confirmation task** (`ralph_loop`). You write no engine code and run no model yourself. The candidate is
already written and screened. Your job is to put that exact commit on your branch, have the trusted judge measure it
once at full tier, and report what the judge said.

**This task is done only when all of these hold:**
1. Your branch HEAD is exactly `75ca31cf1cebe22df1145996759b87dda98ad5d3`.
2. The full judge trial `dit-load-prep-c-full-1` has a receipt.
3. `runs/dit-load-prep-c/RESULT.md` exists with valid front matter and ends with `TASK-DONE dit-load-prep-c`.
4. `python -m orchestrate.campaign.worker_handoff --slug dit-load-prep-c` prints `HANDOFF READY`.

**Hard time box:** 80 min wall. If the judge has not answered by dispatch + 65 min, write RESULT.md with what you have,
verdict STOP and the receipt state.

## 0. Why this task exists

- Task `dit-load-prep-b` produced candidate `75ca31cf`. That candidate moves the text-independent DiT core load (int8
  weight preparation plus the AdaLN schedule precompute) onto a background thread, behind the VAE/vision/text
  encoders. Its byte-identity and paired gain were measured locally:
  - 12/12 runs exact;
  - s1 −6.4%, s2 −16.6%, s4 −12.9%;
  - evidence `campaigns/minimax-h3-native-m5ultra/evidence/dit-load-prep-b/worker-RESULT.md`.
- Its judge trial (ledger trial 2) never ran. The judge checked the candidate build against the wrong vendored tree.
  That defect is fixed by the owner-delegated infra commit `dc3eb15a`
  (`campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md`). The judge was re-pinned, and an A/A
  `fast` trial passed after it.
- **Pre-registered (manager, before this dispatch):** no `fast` trial for this task. The screening evidence is the
  12-run paired local A/B plus the post-infra A/A. One `full` trial is the claim.

## 1. Steps (exact)

```bash
cd <your worktree>                       # branch task/dit-load-prep-c at 507f744e
git merge --ff-only 75ca31cf1cebe22df1145996759b87dda98ad5d3
git rev-parse HEAD                       # must print 75ca31cf1cebe22df1145996759b87dda98ad5d3
git diff --stat 507f744ec4e4c70176e2ef17c70e3c33636d7e51 HEAD
# must list exactly vendor/h3c/h3.c, h3_dit.c, h3_dit.h
python3 -c "import json;print(json.load(open('/tmp/enginetailor-minimax-h3-judge-501/status.json')))"
# status must be running
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id dit-load-prep-c-full-1 --candidate 75ca31cf1cebe22df1145996759b87dda98ad5d3 --tier full --wait --timeout 3600
python -m enginetailor.models.minimax_h3.gate_judge --runtime-worktree "$(pwd)"
```

- If the fast-forward fails or the diff lists any other file, STOP. Do not commit anything else.
- If `request` prints `duplicate_id`, the manager already queued it. Wait for
  `/tmp/enginetailor-minimax-h3-judge-501/receipts/dit-load-prep-c-full-1.json` instead (poll every 60 s).
- Never request any other trial, tier or id. Never wrap the request in a lock. Never run `runner.py`, `build.py`
  or `h3` yourself.

## 2. Verdict (pre-registered; the base is the unmoved campaign base, so the judge verdict applies directly)

- **WIN:** the full trial is `ADMITTED` with suite change ≤ −5%, and `gate_judge` prints `GATE PASS`.
- **ENABLE:** the full trial is `ADMITTED` with suite change between −3% and −5%, and `GATE PASS`.
- **STOP:** anything else. That includes `NOT_SIGNIFICANT`, `REJECTED`, `NO_RESULT` and a timeout. State which.

Set front matter `default_on: true`. Set `win_bar_met: true` only for WIN, and `strategic_merge: false`.

## 3. RESULT.md

Write `runs/dit-load-prep-c/RESULT.md`, untracked. Like `dit-load-prep-b`, it carries the same front-matter keys as
`campaigns/minimax-h3-native-m5ultra/evidence/dit-load-prep-b/worker-RESULT.md`. Include:
- `metric_before`/`metric_after` = the judge's `suite_baseline_s`/`suite_candidate_s`;
- the ledger trial number, verdict and reason;
- every per-cell candidate and baseline median, change and `exact_runs`, copied from the receipt;
- the trial wall time and `over_budget`;
- the `gate_judge` output line;
- `direction_id: dit-load-weight-prep`, with `direction_outcome` TESTED_WIN / TESTED_ENABLE / TESTED_STOP to match.

## 4. Boundaries

- **Never edit** `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
  `vendor/h3c/tests/`, `orchestrate/minimax_h3_judge.py`, the judge config, or the reference store under
  `~/.config/enginetailor/minimax-h3-baselines/`.
- **No schedule shortcuts:** `--layers`, `--reuse`, `--core-reuse`, `--token-reduction`, `--ssd-streaming` and
  `--use-int8-row-fc2` stay off.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

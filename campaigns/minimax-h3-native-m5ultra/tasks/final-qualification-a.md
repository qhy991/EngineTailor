---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 12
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
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id final-qualification-a-full-1 --candidate fa12c6537a0f869d124ac2a5e0709b0722415596 --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "final-qualification"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Final qualification (read-only, archive_only, verdict STOP): GATE PASS = an ADMITTED full-tier minimax_h3_judge trial on the exact integration tip (every run byte-identical, no cell slower than its paired baseline by > noise.cell, suite gain > 3% vs the pinned baseline) restated by the controller gate_judge plus CONTROL PASS; plus one milestone trial (m4-water-107) reported, never admission; at most one retry per tier and only on NO_RESULT"
headroom_citation: "read-only exact-tip qualification of the integrated campaign tip fa12c6537a0f869d124ac2a5e0709b0722415596 (vendored tree equal to the candidate of judge ledger trial 20)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 90
---

# TASK final-qualification-a: read-only qualification of the exact campaign tip `fa12c6537a0f869d124ac2a5e0709b0722415596`

This is a **read-only measurement task**:
- `change_class: measurement`, `integration_policy: archive_only`, flow `ralph_loop`;
- you write no source, make no commit and run no model yourself;
- you request two judge trials on the exact integration tip and report them.

**Hard time box: 90 min.**
- Submit the first request within 5 min of dispatch.
- A `full` trial takes about 22 min; a `milestone` trial about 20 min.

## 0. Why

The campaign closes with an exact-tip qualification:
- **`full`**: admission. Every run byte-identical to the frozen capture, and a suite gain over the pinned baseline.
- **`milestone`**: `m4-water-107`, a 1344×768×107 production-shape check where denoise dominates. Never admission.

The tip `fa12c6537a0f869d124ac2a5e0709b0722415596` has the same vendored tree as the candidate admitted by judge ledger trial 20.
- **Retry rule.** Retry a tier **only** if its first request returns no measurement (receipt not `done`, or ledger
  `status` not `measured`).
- **Never** re-request after a measured verdict, whatever it is. A measured REJECTED stands as a finding, with gate
  FAIL.

## 1. Steps

1. **Check the base:** `git rev-parse HEAD` must print `fa12c6537a0f869d124ac2a5e0709b0722415596`. Merge nothing, commit nothing, edit no tracked
   file.
2. **Host precheck** (no lock).
   - Record `vm_stat`, `sysctl vm.swapusage`, `memory_pressure | tail -1` and `df -h ~` to
     `runs/final-qualification-a/host-precheck.txt`.
   - No model process may be alive (`h3 --profile`, `minimax_h3.runner`). If one is, wait in 60 s steps, at most
     10 min. Never kill a process.
3. **Full trial** (foreground):

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id final-qualification-a-full-1 --candidate fa12c6537a0f869d124ac2a5e0709b0722415596 --tier full --wait --timeout 3600
```

4. **Milestone trial** (foreground), after the full trial returns:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id final-qualification-a-milestone-1 --candidate fa12c6537a0f869d124ac2a5e0709b0722415596 --tier milestone --wait --timeout 3600
```

5. **Ledger rows.**
   - Copy this task's ledger rows, plus trial 20's row and trial 1's (the A/A), into
     `runs/final-qualification-a/judge-rows.json`.
   - In `runs/final-qualification-a/drift.txt`, tabulate per cell:
     - the full trial's candidate and baseline medians and change;
     - its candidate median against trial 20's candidate median (same tree; drift, %);
     - its baseline median against trial 1's baseline median (drift, %);
     - each cell's pair-0 and pair-1 candidate runs.
6. **Gate.** Run the controller copy and save its output to `runs/final-qualification-a/gate.txt`:

```bash
/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --runtime-worktree "$(pwd)"
/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --commit fa12c6537a0f869d124ac2a5e0709b0722415596 --negative-control
```

## 2. RESULT.md front matter, exactly

- `slug: final-qualification-a`
- `verdict: STOP` (read-only)
- `gate:` PASS only if the full trial is ADMITTED **and** GATE PASS **and** CONTROL PASS; otherwise FAIL
- `default_on: false`, `win_bar_met: false`, `strategic_merge: false`
- `regressions: none`, or the cells slower than their paired baseline
- `metric_name: suite_generate_s`, `metric_before:` the full trial's `suite_baseline_s`, `metric_after:` its
  `suite_candidate_s`, `metric_direction: lower`, `metric_level: L2`
- `recipe_outcomes: none`
- `direction_id: final-qualification`, `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`
- `direction_reason:` one sentence: the verdict, the suite change, the milestone change, and the drift vs trial
  20
- `direction_evidence: RESULT.md,runs/final-qualification-a/judge-rows.json,runs/final-qualification-a/gate.txt`
- `summary:` one line

**Body:**
- the host precheck;
- both receipts;
- the per-cell table, with exact runs and pair-0/pair-1 values;
- the milestone result (candidate and baseline wall, change, exactness);
- the drift table;
- the gate and control output.

Then append `TASK-DONE final-qualification-a` and run `python -m orchestrate.campaign.worker_handoff --slug
final-qualification-a`. Leave `RESULT.md` and `runs/**` untracked.

## 3. Boundaries

- No source edits, no commits, no model runs outside the judge. No judge request beyond §0.
- No installs, no pushes, no sudo. Never print credentials. Never edit protected files.

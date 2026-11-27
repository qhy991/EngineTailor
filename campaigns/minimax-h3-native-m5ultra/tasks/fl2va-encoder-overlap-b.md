---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 8
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,runs/fl2va-encoder-overlap-b/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id fl2va-encoder-overlap-b-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1): noise.suite = 3%, noise.cell = 1.5%; increment rule vs reference R = ledger trial 12 pre-registered in campaigns/minimax-h3-native-m5ultra/PLAN.md"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "text-encoder-layer-prefetch-overlap"
direction_id: "fl2va-encoder-overlap"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "judge ledger trial 14 (fl2va-encoder-overlap-a-full-1, candidate 05349f46acd86cf707666044d8530372fa8240f8): full tier ADMITTED, suite 247.855 s vs paired baseline 336.595 s (-26.364%), all runs exact; increment vs R = trial 12 -4.089% (normalized); independent verification of task fl2va-encoder-overlap-a was GREEN; the task was not merged only because its worker recorded gate FAIL from the lane copy of gate_judge.py (stale config pin)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 40
---

# TASK fl2va-encoder-overlap-b: record the admitted fl2va-overlap candidate `05349f46` under the controller's gate

**Bounded confirmation task** (`ralph_loop`, no GPU, no judge request). You write no engine code and run no model.

**Done only when:**
1. Your branch HEAD is exactly `05349f46acd86cf707666044d8530372fa8240f8`.
2. `runs/fl2va-encoder-overlap-b/RESULT.md` exists with valid front matter and ends with `TASK-DONE fl2va-encoder-overlap-b`.
3. `python -m orchestrate.campaign.worker_handoff --slug fl2va-encoder-overlap-b` prints `HANDOFF READY`.

Hard time box: 40 min.

## 0. Why

- Task `fl2va-encoder-overlap-a` produced candidate `05349f46`. It moves the fl2va video-VAE condition encode onto a
  thread beside the vision and text encoders.
- Judge **ledger trial 14** admitted it: full tier, ADMITTED, every run byte-identical. The independent verifier's
  gate was green.
- The task could not merge because its worker ran `python -m enginetailor.models.minimax_h3.gate_judge` from inside
  its worktree. That loads the lane branch's copy of `gate_judge.py`, which still pins the superseded judge-config
  hash (`22550557…`).
- The judge config was re-pinned after two reviewed infra changes. The re-pin lives in the **controller's** copy
  (`/Users/infini-studio/Research/EngineTailor-internal`), and that copy is what the independent verifier runs.
- Record: `campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md` § "Standing rule".

## 1. Steps (exact)

```bash
cd <your worktree>              # branch task/fl2va-encoder-overlap-b at 8b91ba56
git merge --ff-only 05349f46acd86cf707666044d8530372fa8240f8
git rev-parse HEAD              # must print 05349f46acd86cf707666044d8530372fa8240f8
git diff --stat 8b91ba561d472b973d3cad7d3385438da279e9b5 HEAD   # must list only vendor/h3c/h3.c
/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python \
  /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --runtime-worktree "$(pwd)"
/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python \
  /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --commit 05349f46acd86cf707666044d8530372fa8240f8 --negative-control
```

- These are the **controller's** gate copies. Do not run the in-worktree `python -m …gate_judge`; it fails closed on
  the stale pin, and that failure says nothing about this candidate.
- If the fast-forward fails, the diff lists any other file, or the first command does not print `GATE PASS`, STOP and
  report verbatim.
- Do not request any judge trial.

## 2. Verdict (pre-registered by the manager)

- **ENABLE** if `GATE PASS` and `CONTROL PASS`. The increment vs R (trial 12) is -4.089%: it meets the PLAN
  rule (≤ −0.5%) but not the WIN bar (≤ −5%).
- **STOP** otherwise.

Front matter:
- `verdict: ENABLE` or `STOP`;
- `gate`: the first command's verdict word, `PASS` or `FAIL`;
- `default_on: true`, `win_bar_met: false`, `strategic_merge: true`, `regressions: none`;
- `metric_name: suite_generate_s`, `metric_before: 257.835` (R's candidate suite),
  `metric_after: 247.855`, `metric_direction: lower`, `metric_level: L2`;
- `gate_module: enginetailor.models.minimax_h3.gate_judge`, `precision: bf16`;
- `direction_id: fl2va-encoder-overlap`;
- `direction_outcome: TESTED_ENABLE`, or `TESTED_STOP` on STOP;
- `direction_reason_code: MEASURED_WIN`, or `VERIFIER_REJECTED` on STOP.

Copy the front-matter key set from `campaigns/minimax-h3-native-m5ultra/evidence/dit-load-prep-b/worker-RESULT.md`.

## 3. RESULT body

Include the two gate output lines verbatim, plus this table, copied from the judge ledger:

| cell | candidate median s | baseline median s | change | ratio vs R | exact |
|---|---:|---:|---:|---:|---:|
| s1-establish | 28.935 | 41.640 | -30.512% | +0.121% | 2/2 |
| s2-conflict | 35.515 | 50.440 | -29.590% | -5.468% | 2/2 |
| s3-intervene | 35.205 | 50.030 | -29.632% | -4.962% | 2/2 |
| s4-water | 77.680 | 94.350 | -17.668% | -3.578% | 2/2 |
| s5-realize | 35.315 | 49.910 | -29.243% | -4.805% | 2/2 |
| s6-night | 35.205 | 50.225 | -29.905% | -5.413% | 2/2 |

Also include:
- suite 247.855 vs 336.595 s (-26.364%);
- increment vs R -4.089% (normalized), and raw -3.871%;
- the trial-14 evidence path `/Users/infini-studio/Research/minimax-h3-judge/trials/fl2va-encoder-overlap-a-full-1/receipt.json`;
- the archived analysis of the original task: `runs/fl2va-encoder-overlap-a/RESULT.md` on main, once archived.

## 4. Boundaries

- **Never edit** `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/`, the judge, the judge config or the
  reference store.
- Commit nothing beyond the fast-forward.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

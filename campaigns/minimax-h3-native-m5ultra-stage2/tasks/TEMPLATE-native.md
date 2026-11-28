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
workload: "micro-drama 第十七层晴光 ep.2 at production resolution, two-stage gate: screen m4-water-107 (1344x768x107 fl2va) x 3 pairs, guard the six 22-frame shots x 2 pairs, confirm p4-water-362 (1344x768x362 fl2va) x 1 pair; 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight at production resolution, one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner decisions 2026-11-28 (two-stage production gate): one admission trial runs m4-water-107 (s4-water at the production canvas 1344x768x107, frozen) x 3 pairs as the per-candidate screen, the six 22-frame shots of h3-cases.json x 2 pairs as a no-regression guard, then p4-water-362 (s4-water at production length 1344x768x362, frozen once by the owner) x 1 pair as the production-shape confirmation, sequentially with early stopping; every number is an increment over the incumbent lane tip", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric m4_generate_s = median of 3 paired pairs on m4-water-107, judged as an increment over the incumbent"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "m4-water-107", "role": "primary", "weight": 1.0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json milestone cell m4-water-107 (shot 4 at the production canvas, 107 frames; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 3 AB/BA/AB pairs, as an increment over the incumbent (median of pair changes): every pair below 0 and the median below -noise.m4 to continue; above +noise.m4 is REJECTED", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 107, "mode": "fl2va"} }, {"id": "s1-establish", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "p4-water-362", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json milestone cell p4-water-362 (shot 4 at production length; owner freeze pending)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 1 pair after the screen and guard pass, as an increment over the incumbent: below 0 confirms (ADMITTED); above +noise.p362 is REJECTED (production regression)", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 362, "mode": "fl2va"} }]}'
primary_metric: "m4_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id {SLUG}-admission-1 --candidate <commit> --tier admission --wait --timeout 21600"
benchmark_repeats: 3
noise_budget: "{NOISE_BUDGET}"
metric_level: L2
campaign_phase: {PHASE}
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-stage2-production-latency"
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
win_bar: "ENABLE = an admission-tier minimax_h3_judge trial on the exact candidate commit that is ADMITTED: complete (screen, guard and production confirmation all ran), every candidate run byte-identical to the frozen capture, m4-water-107 increment over the incumbent below -noise.m4 with a stable paired gain (all 3 pairs faster), every 22-frame guard within +sqrt(2)*noise.cell, and p4-water-362 faster than the incumbent by more than noise.p362 (production gain confirmed); paired AB/BA against the pinned baseline build, increments over the lane tip's incumbent row; cite the ledger trial number. WIN = the same with an m4 gain over the incumbent >= 3%"
headroom_citation: "{HEADROOM}"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 420
---

# TASK {SLUG}: <one falsifiable hypothesis about m4_generate_s at production shape>

> Manager: copy this file to `campaigns/minimax-h3-native-m5ultra-stage2/tasks/<slug>.md` and fill in every `{...}` and `<...>`.
> - `source_change_paths` is an **exact file list** under `enginetailor/models/minimax_h3/vendor/h3c/` (C, ObjC, Metal).
>   It never lists the Makefile, `tests/`, `VENDOR.md` or any lane Python file: those are protected and the judge
>   refuses a candidate that changes them. A new source file therefore cannot be added; put new kernels in
>   `h3_shaders.metal` and new host code in an existing `.c`/`.m`.
> - Flow and models: default `rlar` with a cheap actor and an `opus-high` reviewer, cap set; see
>   `OWNER-NOTE-20261127-manager-autonomy-economics.md` §3 for when to change members or caps.
> - Validate: `python -m orchestrate.task_contract campaigns/minimax-h3-native-m5ultra-stage2/tasks/<slug>.md --strict --require-workload-coverage`.

## 0. Engine, baseline, acceptance

- **Engine.** The lane's vendored h3.c (`enginetailor/models/minimax_h3/vendor/h3c/`): upstream `8974cc05` + D1.
  All inference goes through `build.py` → `runner.py`. **Never** run the scratch clone in `~/Research/h3c`.
- **Baseline.** The pinned baseline build (D1 commit), measured **paired** in every judge trial. Never re-measure it
  yourself as a claim. Never edit it.
- **Acceptance.** Only the trusted judge decides. Submit your committed candidate from inside your fence:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id <slug>-<tier>-<n> --candidate <full 40-hex commit> --tier milestone|admission --wait --timeout 14400
```

  - `milestone`: `m4-water-107` (1344x768x107), 1 pair, about 20 minutes. **Your exploration screen**; its
    receipt shows the m4 change over the incumbent (`increments`). Use it while iterating.
  - `admission`: **one sequential trial with early stopping** (owner two-stage production gate):
    1. `m4-water-107` x 3 pairs. It stops at the first pair that is not faster than the incumbent (≈ 20 min for a
       loser), or after 3 pairs if the median is not below `-noise.m4`.
    2. The six 22-frame shots x 2 pairs (guard, ≈ 20 min).
    3. **`p4-water-362` (1344x768x362, production length) x 1 pair**, the production-shape confirmation. About
       2.6 h (a stock run is 78.5 min, measured); only screen winners reach it.
    ADMITTED needs all three, and p362 faster than the incumbent by more than `noise.p362` (≈1%). Submit `admission` **once**, at the end, after a
    `milestone` screen showed an m4 gain beyond `noise.m4` over the incumbent. **Every submission counts:** a
    stopped or failed admission of the same engine (vendored tree) blocks that engine's gate against this
    incumbent, so do not resubmit an unchanged engine under a new commit.
  - Numbers are **increments over the incumbent** (the lane tip's own judged position), not over stock: the seed is
    already −2.9% vs stock on m4 and that is not yours. Your candidate must descend from the current lane tip;
    rebase if the manager merged something meanwhile.
  - `anchor` (`p4-water-362`) and `fast`/`full` are the manager's; never request them yourself.
  - **GPU time is the scarce resource.** Every trial is serialized behind the manager's and other workers' trials.
  - **Byte-identical output is required on every run** until the oracle-referenced gate (phase G) is approved and
    wired in. Until then a change that alters arithmetic order — a different reduction tree, fused accumulation,
    int8 — will be REJECTED. The manager will say in §1 when a task may use Layer O.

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
5. **End to end**: `milestone` screens, then one `admission` judge trial (screen → guard → p362). This is the only claim.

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
- **No process creation.** Do not edit `h3_cli.c`, `h3_ffmpeg.c` or `h3_terminal.c`. Add no `fork`, `exec*`,
  `posix_spawn*`, `system`, `popen`, `setsid`, `dlopen`, `dlsym`, `syscall`, `NSTask`, ObjC reflection
  (`NSClassFromString`, `objc_msgSend`, `performSelector`), inline `asm`, `##` token pasting, or `/bin/` or `.app/`
  paths anywhere in the vendored tree. The judge refuses such a candidate before building it.
- **Sandbox.** Judged runs are OS-sandboxed:
  - no network, and no exec except your binary and the pinned ffmpeg;
  - no reads under `$HOME` except the model, your build tree, the lane testdata and `~/Library`;
  - writes only to the run's own output directory (with `TMPDIR` inside it);
  - mach services only from the list traced from the stock engine.
  A candidate that newly needs another framework service (for example a different MPS/ANE path) fails its lookup
  and is REJECTED. Ask the manager to re-trace first; do not discover this at admission.
- No package installs. Do not push remote refs. Do not request sudo. Never print credentials.

## 4b. The gate line in RESULT (read this; it decides whether a verified result can merge)

Record `gate:` from the **controller's** copy of the campaign gate, which is the copy the independent verifier runs:

```bash
/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python \
  /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py --runtime-worktree "$(pwd)"
```

Always use the controller's copy above (it is the one the independent verifier runs). Add `--accept-neutral` only
when §1 says this task is a lane-tip re-score or qualification. The gate re-derives every number, the incumbent and the verdict from the
judge ledger; it measures nothing.

## 5. RESULT.md

Report the stage split, the trace attribution, the per-op and per-stage evidence, every judge ledger trial number
with its verdict and per-cell numbers, the exact candidate commit, the skills and wiki pages used, and the verdict
with what would reopen a STOP.

---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_max_cost: 15
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: measurement
source_change_paths: ""
integration_policy: archive_only
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2 at production resolution, two-stage gate: screen m4-water-107 (1344x768x107 fl2va) x 3 pairs, guard the six 22-frame shots x 2 pairs, confirm p4-water-362 (1344x768x362 fl2va) x 1 pair; 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight at production resolution, one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner decisions 2026-11-28 (two-stage production gate): one admission trial runs m4-water-107 (s4-water at the production canvas 1344x768x107, frozen) x 3 pairs as the per-candidate screen, the six 22-frame shots of h3-cases.json x 2 pairs as a no-regression guard, then p4-water-362 (s4-water at production length 1344x768x362, frozen once by the owner) x 1 pair as the production-shape confirmation, sequentially with early stopping; every number is an increment over the incumbent lane tip", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric m4_generate_s = median of 3 paired pairs on m4-water-107, judged as an increment over the incumbent"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "m4-water-107", "role": "primary", "weight": 1.0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json milestone cell m4-water-107 (shot 4 at the production canvas, 107 frames; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 3 AB/BA/AB pairs, as an increment over the incumbent (median of pair changes): every pair below 0 and the median below -noise.m4 to continue; above +noise.m4 is REJECTED", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 107, "mode": "fl2va"} }, {"id": "s1-establish", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 2 AB/BA pairs against the pinned baseline build, as an increment over the incumbent: no worse than +sqrt(2)*noise.cell; 22-frame suite no worse than +noise.cell", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "p4-water-362", "role": "guard", "weight": 0, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json milestone cell p4-water-362 (shot 4 at production length; owner freeze pending)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer O once calibrated", "regression_rule": "admission tier, 1 pair after the screen and guard pass, as an increment over the incumbent: below 0 confirms (ADMITTED); above +noise.p362 is REJECTED (production regression)", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 362, "mode": "fl2va"} }]}'
primary_metric: "m4_generate_s"
metric_direction: lower
benchmark_command: "python -m enginetailor.models.minimax_h3.runner --build runs/m4-kernel-census-a/build-diag --cell m4-water-107 --out runs/m4-kernel-census-a/runs/<tag>"
benchmark_repeats: 3
noise_budget: "not a latency task: the deliverable is per-kernel-name GPU time, class shares and effective throughput for one m4-water-107 denoise step from per-encoder GPU timestamps, plus a standalone MPSGraph SDPA throughput sweep vs N"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-stage2-production-latency"
backlog_status: ELIGIBLE
floor_item: "0.3"
recipe_ids: "none"
direction_id: "m4-kernel-census"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only diagnostic (archive_only, verdict STOP, no judge request, no candidate). Decision anchors applied by the manager: A1 attention >= 60% of m4 denoise GPU time confirms the stage-2 order and < 50% re-ranks O before phase G; A2 MPSGraph SDPA effective TF/s at production N >= 90% of the 125 TF BF16 peak closes the BF16-flash direction; A3 int8 NAX GEMM effective TOPS at production M prices the int8-attention ceiling. GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra/evidence/p362-pricing-20261128.md (stock p362 4711.6 s, denoise 95.4%, two-term fit puts attention at ~87%); campaigns/minimax-h3-native-m5ultra/evidence/kernel-census-a/worker-RESULT.md (s2 N=4358: GEMM 73.7%, MPSGraph SDPA 23.7% at ~107 TF/s, glue 2.8%, idle 0.001%)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 150
---

# TASK m4-kernel-census-a: per-kernel GPU census of denoise at the production canvas (m4-water-107), SDPA throughput vs N

**Read-only diagnostic.** `change_class: measurement`, `integration_policy: archive_only`, flow `ralph_loop`.
- You commit nothing. Instrumentation lives only as patch and script files under `runs/m4-kernel-census-a/`.
  Restore the vendored tree to the dispatch base before handoff.
- **Do not request any judge trial** (milestone, admission or otherwise).

**Done only when:**
1. the deliverables in §2 exist;
2. `runs/m4-kernel-census-a/RESULT.md` exists, with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`, `direction_id: m4-kernel-census`), and ends with `TASK-DONE m4-kernel-census-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug m4-kernel-census-a` prints `HANDOFF READY`.

**Hard time box: 150 min.** Write RESULT by dispatch + 140 min, with whatever is measured by then. Mark anything
missing as `not measured`; never guess a number.

## 0. Why (manager)

Stage 2's goal is the owner's production episode (1 × 243 + 5 × 362 frames at 1344×768).
- p362 pricing (`campaigns/minimax-h3-native-m5ultra/evidence/p362-pricing-20261128.md`): stock takes 4711.6 s,
  and the DiT denoise is 95.4% of that (4495.8 s over 20 steps).
- The only per-kernel census so far is stage 1's, at the 22-frame s2 cell with N = 4358 tokens
  (`campaigns/minimax-h3-native-m5ultra/evidence/kernel-census-a/worker-RESULT.md`). It found 73.7% int8 NAX GEMM,
  23.7% MPSGraph SDPA, 2.8% already-fused glue and 0.001% idle, over 1072 ms per step.
- A two-term model (GEMM ∝ N, attention ∝ N²) predicts attention at ≈ 70% of denoise at m4 (N ≈ 34.5k) and ≈ 87%
  at p362. **Nobody has measured it at production N.**

The stage-2 optimization order depends on the answer:
- O1: int8 attention;
- O2: a direct BF16 flash attention replacing MPSGraph SDPA;
- O3: VAE decode and glue.

Decision anchors (the manager applies them; you report the numbers):
- **A1.** Attention ≥ 60% of denoise GPU time at m4 confirms the plan. Below 50% means O is re-ranked before
  phase G spends its budget.
- **A2.** MPSGraph SDPA effective BF16 throughput at production N, against s2's ≈ 107 TF/s (≈ 86% of the 125 TF
  BF16 peak):
  - ≥ 90% of peak closes O2 (a BF16 flash kernel has < 10% headroom);
  - well below the s2 value makes O2 a large lever.
- **A3.** The int8 NAX GEMMs' effective TOPS at production M is the best available proxy for what an int8 attention
  matmul can reach on this chip (O1's ceiling).

## 1. Method

### 1a. Per-dispatch census at m4 (reuse stage 1's instrumentation)

Stage 1's diagnostic patch and scripts survive in `runs/kernel-census-a/evidence/`:
- `census.patch`, `patch_census.py`
- `run_census.py`, `analyze_census.py`
- `probe/`

Read them, and stage 1's RESULT §1 (method, the two defects it fixed, the MPSGraph-span labelling).

The seed's vendored `h3c` tree is byte-identical to stage 1's census base (`fa12c653`), so the patch should apply
as-is. If it does not, port it and say what changed.

1. **Probe** (`H3_DIAG_CENSUS=1` only). Per-encoder `MTLCounterSampleBuffer` stage-boundary timestamps.
   - MPSGraph `encodeToCommandBuffer:` spans are attributed as the gap between the surrounding sampled encoders,
     labelled `mpsgraph:<function>`.
   - Window: one denoise step (`H3_DIAG_CENSUS_STEP`, default 10).
   - No need to sample the video VAE decode this time. Its wall comes from `--profile` (1c).
   - Size the sample buffers for one step: about 410 dispatches and 50 SDPA spans, the same count as s2.
2. **Build.** `python -m enginetailor.models.minimax_h3.build --out runs/m4-kernel-census-a/build-diag`, with the
   patch applied to your worktree's vendored tree.
3. **Prepare.** In `runs/m4-kernel-census-a/build-diag/src`, run
   `./h3 --enginetailor-prepare -d /Users/infini-studio/ApxInf-Model/MiniMax-H3`. One prepared set only.
4. **Runs.** Through `runner.run_cell(record, "m4-water-107", out, env_overrides={...})`. Each takes ≈ 9 min.
   - **two** census-on runs with `H3_DIAG_CENSUS=1` and `H3_DIAG_CENSUS_OUT=<abs path>`;
   - **one** census-off run, to bound the probe effect.

   Check every run against the frozen capture (frames digest + PCM). Every run must be exact; an inexact run is a
   finding, so report it and stop instrumenting.
5. **Analyze.** Adapt `analyze_census.py`. For every kernel and SDPA span, record the shapes from the patch's
   grid/threadgroup rows and the engine's call arguments: rows M, K, N for the GEMMs; sequence, heads, head_dim
   for SDPA.

### 1b. MPSGraph SDPA throughput sweep (standalone probe, no model)

A small ObjC/Metal program under `runs/m4-kernel-census-a/sdpa-sweep/`, built with `clang` and run under the shared
lock (`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- <cmd>`).
- It builds the **same graph** as `h3_gpu_sdpa` for the DiT call: BF16, head-major `[1, heads, N, head_dim]` inputs,
  no mask, the engine's scale and the engine's output layout. Read `h3_gpu.m:1500-1700` and the DiT call site in
  `h3_dit.c`. Take heads and head_dim from the engine, not from this text.
- Random BF16 inputs (fixed seed).
- N ∈ {4358 (s2), the census's m4 N, the p362 N, two values in between}. Compute p362's N from the engine's token
  formula and show the derivation.
- Per N: 2 warm-ups, then 5 timed `commandBuffer` waits (GPU start/end times). Report the median ms, the effective
  TF/s at 4·N²·heads·head_dim FLOPs, and the fraction of 125 TF.
- **Cross-check.** The probe's ms at the m4 N must agree with the census's per-block SDPA span within 10%. If it
  does not, say so and trust the census.
- Memory: Q/K/V/O at the p362 N are ≈ 1.7 GB each in BF16, which is fine. If MPSGraph allocates an N×N
  intermediate, report the footprint (`/usr/bin/time -l`) and the largest N that runs.

### 1c. Stage split at m4

From the census-off run's `h3 profile:` lines: DiT load, denoise (total and per step), video VAE decode, audio VAE,
and encoders, in seconds and as a share of process wall.

## 2. Deliverables (RESULT, answer first)

1. **Answer table.**
   - m4 denoise step wall;
   - GEMM / SDPA / glue / idle as ms and % of the step;
   - attention share of denoise (anchor A1);
   - SDPA effective TF/s at m4 and % of 125 TF (anchor A2);
   - per-GEMM effective TOPS at m4 M and % of 236 TOPS (anchor A3);
   - m4 video VAE decode as % of process.
2. **Per-kernel-name table** for m4 step 10: count, total ms, share and median µs, as in stage 1's §2, plus the shape
   columns.
3. **Two-term fit.** step_ms = a·N + b·N² + c, from stage 1's s2 point (1072.09 ms, N = 4358) and your m4 point, with
   the SDPA part fitted separately from the sweep.
   - Predict the p362 denoise per-step ms and compare it with the measured 4495.83 s / 20 = 224.8 s.
   - Give the attention share at p362 and the error of the prediction.
4. **SDPA sweep table:** N, median ms, TF/s, % of peak, footprint.
5. **Ranking input for O.** For each of O1, O2 and O3, give the measured share at m4 and at p362, and the ceiling
   implied by A2/A3, as a process-level % for m4 and p362. Facts and arithmetic only: the manager ranks.
6. Probe effect: census-on vs census-off process wall.

## 3. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
    `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store under
    `~/.config/enginetailor/minimax-h3-baselines/`.
- Restore `vendor/h3c` to the dispatch base before handoff.
- **GPU lock.** Run the model only through `runner.py`. Run the probe only under `orchestrate.lock_run` with
  `/tmp/enginetailor-metal.lock`. Never run beside another model process. Footprint ≤ 84 GB.
- Stderr of instrumented runs: one `h3 diag: census <n> rows` line only. Never print the words error, failed,
  cannot, fatal or abort, and add no `h3 profile:` lines.
- No package installs. Do not push remote refs. No sudo. Never print credentials.
- Delete the census build's prepared set (≈ 21 GB) at the end, after RESULT is written. Keep the JSON, scripts and
  patch.

## 4. Skills

Load and cite:
- `skills/metal-profile-report/SKILL.md`, with `~/.claude/skills/metal-profile-report/references/m5-neural-accelerators.md`;
- `skills/enginetailor-profiling/SKILL.md`;
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`;
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query 'MPSGraph scaledDotProductAttention throughput long sequence' --limit 5`
  and `mwiki query 'MTLCounterSampleBuffer stage boundary timestamp' --limit 5`. Cite the page ids.

<!-- WORKER_ADDENDUM -->

<!-- Appended to every campaign TASK.md by dispatch.py. Worker-facing. -->
## Campaign addendum — verdict contract, vendor rights, RESULT front-matter

You are a worker in a bounded campaign. A deterministic supervisor collects
your `RESULT.md` and performs the task's independent verification. The compiled
contract's `integration_policy` controls source admission: an `archive_only`
task cannot promote source, and `owner_review` does not grant automatic merging.
An eligible automated result enters the campaign integration lane; final
qualification and promotion to `main` are separate. Make your RESULT
machine-collectable.

Read `.task-contract.json` before this prose. Its exact target, benchmark,
metric direction/repeats, budget, and gate are the dispatch-time authority.
When it contains `optimization_intake`, its `selected_candidate_ids` are the
only pre-reviewed third-party candidates granted to this task. Admission means
"measure this bounded trial," not "use by default." Do not silently add a new
network-discovered dependency; report it for the manager's next focused
snapshot/intake revision.

### Current evidence and handoff

At each turn, reconcile the task's pinned inputs and dated amendments with the
latest trusted request/terminal receipts before acting on a prior handoff.
Follow `docs/AGENT-OPTIMIZATION.md#current-state-and-handoff` from the repository root:
keep measured facts, inferred causes, conditional forecasts and unknowns
distinct. Report coverage by exact candidate commit and workload case; do not
combine another commit's best size or shape result into this candidate's record.
Record the next decision and missing evidence without authorizing a new request
or overwriting historical outcomes. A handoff summary is a reading aid, not
the authority for request completion, remaining budget or source qualification.

### Skills and knowledge libraries

Before choosing a lever, open the repository skills that fit this task, and
query the knowledge library for this task's backend. `AGENTS.md` lists both
under "Knowledge sources every optimization agent uses". Use only the rows for
the backend this task targets, which its contract's `execution_platform` or
the `hardware` in `TASK.md` names. A skill name in your session listing is not
a reading. Wiki pages and recipes are hypotheses for this target, never
acceptance. List the skills, recipe ids and wiki page ids you used in
RESULT.md. Report a missing skill or library checkout as a missing capability.

### Machine-enforced delivery boundary

- Commit worker-owned source, tests, recipes, and reproducible vendored code.
- Keep root `RESULT.md` and all `runs/**` evidence present but
  **untracked/ignored**. Never use `git add -f` on them. The orchestrator
  archives both after independent verification.
- For a local CUDA allocator, use only the dispatch-owned `CUDA_VISIBLE_DEVICES`
  recorded in `.gpu-lease`. Do not probe for a “better” GPU or override it.
- On a broker-managed campaign, the worker shell is CPU-shielded at `-1`.
  Use `python -m orchestrate.campaign.broker --mode shared|exclusive
  --label <slug>-<phase> -- <exact command>` for every model load, CUDA gate,
  benchmark or profiler. Use `exclusive` for timing/profile; record each
  `gpuq-*` job id and terminal state. Only `gpu-run` grants device visibility.
  The `.gpu-lease` value `-1` is the CPU shield, not a GPU allocation.
  The broker wrapper forwards the pinned model path and the activated Python
  `PATH` explicitly. For task-local candidate flags, put `env KEY=VALUE`
  after the wrapper's `--`, inside the broker child command.
- After preparing the contract's required source/evidence state and final RESULT
  marker, run
  `python -m orchestrate.campaign.worker_handoff --slug <this-slug>`. Do not
  print completion in the TUI until it reports `HANDOFF READY`. Candidate tasks
  commit their source; read-only measurement tasks retain their dispatch HEAD.

### Verdict classes (put one in RESULT front-matter)

When `ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`, every terminal candidate must
also retain an original-versus-candidate output review. After committing the
candidate, run the trusted semantic comparison entry documented in
`docs/reproduction/MAC-SEMANTIC-COMPARE.md`, using
`ENGINETAILOR_SEMANTIC_BASELINE` as the frozen original,
`ENGINETAILOR_SEMANTIC_BASELINE_VARIANT` (default `public`) as its variant,
and `ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT` as the candidate variant. Store
evidence under `runs/<slug>/semantic/`. Read every answer pair and complete the
generated `review.json`: unchanged factual mistakes in the original are not
optimization regressions; changes in meaning, dropped material, new nonsense
or truncation require explanation and fail unless resolved. An uncertain pair
blocks acceptance. Quote differences and your reasoning in RESULT.md. Rerun
after any further source commit; stale evidence is rejected. The supervisor
checks the evidence binding and review completion before the unchanged numeric
gate; the review is the agent's judgment, not an independent semantic oracle.

- **WIN** — measured e2e clears the win bar on the default path. Requires a
  same-session paired A/B and `GATE PASS`. Set `default_on: true`,
  `win_bar_met: true`.
- **ENABLE** — either (a) a task-qualified stable paired positive E2E gain that
  misses the optional major-WIN bar, or (b) durable substrate (op-fusion
  scaffolding, an env-gated fuse, a vendor hook that unblocks a later role).
  Both require `GATE PASS`, smoke PASS, no oracle edits, no regression beyond
  noise, `strategic_merge: true`, and one sentence explaining the integration
  value. For (a), preserve every paired sample and apply the TASK's prospective
  stability rule; the path may be default-ON with explicit rollback. For (b),
  prefer a default-OFF kill switch and name its concrete consumer.
- **STOP** — the bounded task did not meet its acceptance rule. Distinguish a
  falsified mechanism from an inconclusive measurement or implementation block,
  and say what evidence would reopen it. Preserve the exact diff and evidence
  for archival. Routine rejects do not become permanent runtime variants.
- **FAIL** — gate/smoke/guard red. Do not claim a merge.

### Vendor / dependency source edits are ALLOWED and encouraged

If measurement shows the installed binary/API leaves headroom or blocks a
correct fuse, a task may allow patches to **DeepGEMM / FlashInfer / sgl-kernel /
Triton** and similar tip-path libraries. This addendum does not expand the
compiled `source_change_paths` allowlist. Report a needed out-of-scope edit for
a subsequent bounded task. Within the allowed paths, prefer a vendored/editable
pin under repo control so the merge is reproducible.
**Record the exact package + commit/hash in RESULT.** Upstream PR is optional.
The enginetailor **oracle / gate / harness** semantics remain protected, together
with every other path and input frozen by the task.

**Do not** `pip install` / upgrade tip packages in-session — the shared env is
pinned in Phase 0 (`python scripts/probe_vendor_env.py --require`). Missing
imports → STOP and escalate. Never mutate stock `site-packages`; deepen under
`vendor/` (see `docs/library-source-fusion.md`).

This also applies to a shared portable `ENGINETAILOR_VENV`: no worker may install,
uninstall, or upgrade even a small runtime dependency. Environment repair is a
single-owner Phase-0 action performed before parallel dispatch; after that the
manager re-freezes the package inventory and workers only consume it.

### Required RESULT.md front-matter (collected by the supervisor)

```
---
slug: <this-slug>
verdict: WIN | ENABLE | STOP | FAIL
gate: PASS | FAIL | n/a
default_on: true | false          # did you change the tip default path?
win_bar_met: true | false         # WIN only: measured bar cleared?
strategic_merge: true | false     # ENABLE only: durable substrate?
regressions: none                 # or a short description if any guardrail moved
metric_name: pp8k_ms              # the one headline metric you moved (optional)
metric_before: 52.95
metric_after: 51.40
metric_direction: lower            # lower latency | higher throughput
sla_target:                         # numeric absolute target, if TASK uses an SLA
metric_level: L2                    # default-ON WIN requires L2 or L3
cell: 2
gate_module: enginetailor.models.qwen3.gate              # copy the model-specific TASK authority
precision: bf16                     # fp8 requires fp8_baseline_attr below
fp8_baseline_attr:
recipe_outcomes: recipe-a=HELD;recipe-b=DID_NOT_HOLD
direction_id: native-gqa-attention
direction_outcome: TESTED_WIN | TESTED_STOP | TESTED_FAIL | PARKED | BLOCKED
direction_reason_code: MEASURED_WIN | MEASURED_STOP | CORRECTNESS_FAIL | IMPLEMENTATION_BLOCKED
direction_reason: one falsifiable, target-specific conclusion
direction_evidence: RESULT.md,runs/<slug>/paired-ab.json
direction_reopen_trigger:                 # required for PARKED/BLOCKED
summary: one-line observed outcome (no next-candidate recommendation)
---
```

Then the usual body: evidence (top kernels / wall share), hypothesis, the
paired A/B numbers, the concrete recommendation each consulted recipe changed,
and the `VERDICT` docstring for every variant. `recipe_outcomes` must classify
every id in TASK `recipe_ids` exactly once as `HELD`, `DID_NOT_HOLD`, or
`NOT_APPLICABLE`; worker handoff and the supervisor both enforce this before
verification. Finish with `TASK-DONE <slug>` as the exact final non-empty line
in `RESULT.md`.

The direction fields are mandatory when `.task-contract.json` declares
`direction_policy_version: 1`. They bind your conclusion to the exact
dispatch-time direction snapshot. A worker may report newly discovered ideas
in the body, but must not self-dispatch them; the manager decides whether to
register them as new autonomous directions.

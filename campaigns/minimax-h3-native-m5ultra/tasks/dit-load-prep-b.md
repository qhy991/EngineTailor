---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.h,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.c,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.c,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.h,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.h,enginetailor/models/minimax_h3/vendor/h3c/h3_shaders.metal,runs/dit-load-prep-b/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"} }, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"} }, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"} }, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"} }]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id dit-load-prep-b-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "judge config (A/A ledger trial 1 aa-v2-full-1): noise.suite = 3% (suite gain must exceed it), noise.cell = 1.5% (no cell slower than its paired baseline by more)"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.1"
recipe_ids: "none"
direction_id: "dit-load-weight-prep"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "ENABLE = an ADMITTED full-tier minimax_h3_judge trial on the exact candidate commit: every candidate run byte-identical to the frozen capture, no cell slower than its paired baseline by more than noise.cell, suite gain > noise.suite (paired AB/BA against the pinned baseline build); cite the ledger trial number. WIN = the same with >= 5% suite gain"
headroom_citation: "v2 A/A trial 1 run records (campaigns/minimax-h3-native-m5ultra/evidence/phase0-baseline.md): H3 DiT load 15.47-15.71 s in all six cells = 93.8 s = 27.3% of the 343.7 s suite, host wait 13.70-13.75 s, alloc 80.6-81.8 GiB vs peak 18.9-19.8 GiB; text encoder 5.1-5.5 s, fl2va VAE encoder 2.5 s (4.5 s at 1344x768) and vision encoder 0.26 s all run strictly before the load. Earlier bring-up profile: (warm, fresh process): DiT load is 12.2-14.9 s in every cell and stage, essentially independent of resolution (1344x768x243 long-take probe: 12.68 s; old 512-1344 cells: 12.19-14.52 s), because load_core re-quantizes every block to int8 on the GPU in every process (h3_dit.c quantize_block_* -> h3_gpu_quantize_weight_int8) after mapping the weights; inside it wait is 11.5-12.7 s against encode 0.04-0.28 s and root-gpu 0.25-0.27 s. The Qwen text encoder (4.8-5.1 s per cell) runs strictly before it although only refine_text consumes its output."
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 210
---

# TASK dit-load-prep-b: take the text-independent DiT core load off the critical path, byte for byte

> **Campaign task** (`minimax-h3-native-m5ultra`, manager-dispatched). Your worktree is branched from the campaign
> integration branch `campaign/minimax-h3-native-m5ultra` (main `507f744e`, which contains the lane
> `owner/minimax-h3-native-engine`). The judge accepts any commit that shares history with the lane.
> Flow `rlar`: you (actor) execute the plan below; the reviewer reads your diff and evidence every round.

## 0. Engine, baseline, acceptance

- **Engine.** The lane's vendored h3.c (`enginetailor/models/minimax_h3/vendor/h3c/`): upstream `8974cc05` + D1.
  All inference goes through `build.py` → `runner.py`. **Never** run the scratch clone in `~/Research/h3c`.
- **Baseline.** The pinned baseline build (D1 commit `9fd52a1e`), measured **paired** in every judge trial. Never
  re-measure it yourself as a claim. Never edit it.
- **Acceptance.** Only the trusted judge decides. Submit your committed candidate from inside your fence:

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id dit-load-prep-b-<tier>-<n> --candidate <full 40-hex commit> --tier fast|full --wait
```

  - `fast`: `s1-establish` + `s3-intervene` + `s4-water` × 2 pairs, about 14 minutes. Screening only.
  - `full`: all six shots × 2 pairs, about 24 minutes. Admission.
  - `milestone` is the manager's; never request it.
  - **Byte-identical output is required on every run** (Layer N is not enabled). Everything in this task keeps
    the arithmetic: the same kernels on the same inputs, only *when* and *on which thread* they run changes.
- **Pre-registered judge use (GPU time is the scarce resource):**
  1. At most **two** `fast` trials and **one** `full` trial in this task.
  2. Request `full` only on a commit whose `fast` trial came back `SCREENED` with every run exact **and** a fast-suite
     change ≤ −3.0%. Otherwise STOP with the evidence.
  3. Start the `full` trial no later than **dispatch + 170 min**. Write RESULT.md by dispatch + 200 min whatever happened.
  4. Never submit a commit that still contains diagnostic-only instrumentation (see §2 step 1).

## 1. Hypothesis

**Measured (v2 A/A trial 1, `campaigns/minimax-h3-native-m5ultra/evidence/phase0-baseline.md`).** In every cell the
`H3 DiT load` phase is 15.5–15.7 s (93.8 s = **27.3% of the 343.7 s suite**), of which the host waits 13.7 s on GPU
completion. Before it, strictly serially, run the fl2va video VAE encoder (2.5 s; 4.5 s at 1344×768), the Qwen vision
encoder (0.26 s) and the Qwen text encoder (5.1–5.5 s). Per cell that is ~5 s (t2v) to ~8 s (fl2va) of stage time
that the DiT core load could hide behind.

**Mechanism (source).**
- `h3.c:1478-1510` calls `h3_dit_load_conditioned` / `h3_dit_load_t2va` only after the text embedding exists.
- Inside (`h3_dit.c:~1600-1690`), the order is `refine_text` → schedule precompute → `prepare_rope/maps/projection_maps/
  token_reduction_maps` → **`load_core`** → `allocate_activations`.
- `load_core` (`h3_dit.c:1241`) is text-independent under the default schedule: with `--layers 50`
  `configure_gate_ranked_blocks` returns at once and every block is active. For each of the 50 blocks it maps the BF16
  matrices and runs three **synchronous** int8 quantize submissions (`quantize_block_mlp/qkv/attention_out`,
  `h3_dit.c:692-760`; each `h3_gpu_begin` … `h3_gpu_submit` ends in `waitUntilCompleted`, `h3_gpu.m:913`).
- On M5 the transformer weights are `mmap(MAP_PRIVATE)` + `newBufferWithBytesNoCopy` (`h3_gpu.m:604-680`). So the
  61.7 GiB of BF16 pages are first touched by the GPU quantizer in every fresh process, and that is the leading suspect
  for the 13.7 s of wait.
- Each stage owns a separate `h3_gpu` (its own command queue), so a DiT core load on another thread does not share a
  command buffer with the encoders. The int8 weights are a pure function of the BF16 bytes, so running the same
  quantizer earlier or on another thread leaves every int8 byte, and therefore every frame, unchanged.

**Levers, in order (all byte-preserving):**
1. **Overlap (main lever).** Start the DiT core load (create the DiT context, open the weights, run `load_core`) on a
   background pthread at the start of generation, before the VAE/vision/text encoders. Join it where the DiT load is
   today, then run the text-dependent remainder (`refine_text`, schedule, `prepare_*`, `allocate_activations`).
   Ceiling ≈ 5 s (t2v) to 8 s (fl2va) per cell ≈ 44 s ≈ **13% of the suite**, minus contention.
2. **A faster core load in place.** Either or both of these, if step 1 of §2 shows they pay:
   - batch the quantize submissions: one begin/submit per block, or per several blocks, instead of three;
   - prefault the mapped pages on parallel CPU threads, through the *same* mapping, before the GPU touches them.
3. **Not in this task:** offline pre-quantized weights (needs a judge `prepare` step, which is manager infra), turning
   int8 off, schedule knobs, any numerics change.

**Expected gain.** −4 to −8 s per cell; suite −8% to −13% (forecast, not a claim).

**Falsifiers:**
- Step 1 attribution shows `load_core` < 50% of the DiT load phase.
- The overlapped run's process wall does not drop by ≥ 2 s on `s2-conflict` in your own `runner.py` A/B, because
  the encoders and the core load contend for the GPU, page-fault handling or memory bandwidth.
- Any run is not byte-identical, or the full judge trial's suite gain is ≤ 3%.

## 2. Method — mandatory order

Load and cite: `skills/enginetailor-profiling/SKILL.md`, `skills/metal-profile-report/SKILL.md` (with
`~/.claude/skills/metal-profile-report/references/m5-neural-accelerators.md`), `skills/enginetailor-launch-graph/SKILL.md`
(host-bound phases), and the Metal KernelWiki (`$ENGINETAILOR_METAL_KERNELWIKI/mwiki query 'newBufferWithBytesNoCopy first touch page fault residency' --limit 5`;
cite page ids). Build with `python -m enginetailor.models.minimax_h3.build` into `runs/dit-load-prep-b/build-<n>` and
run cells only with `python -m enginetailor.models.minimax_h3.runner --build <dir> --cell <id> --out <dir>` (it holds
the Metal lock and checks the frames). Compare frame/PCM digests in `record.json` against
`enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json` on every run you cite.

1. **Attribution (≤ 40 min, one diagnostic commit you never submit).** Add temporary timing around each sub-phase
   of the DiT load: `refine_text`, schedule precompute, the `prepare_*` group, `load_core` split into its mapping
   part (`load_block`) and its quantize part (the three `quantize_block_*` calls), and `allocate_activations`.
   Print each value as one stderr line starting with `h3 diag:`. Do **not** use the words error, failed, cannot,
   fatal or abort (the runner flags them), and do **not** print new `h3 profile:` lines (the trusted parser reads them).
   Run `s1-establish` and `s2-conflict` once each. Add one variant that CPU-touches every 16 KiB page of each mapped
   transformer weight (one volatile read per page) right after `load_block`, timed separately, to learn whether the
   wait is page first-touch or quantize compute. Record a table in RESULT.md.
2. **Implement lever 1.** Recommended shape (adapt it to what step 1 shows):
   - Split the two loaders in `h3_dit.c` into
     - a text-independent **core** step that allocates the `h3_dit`, creates its `h3_gpu` with the same shader source
       path, opens the weights and runs `load_core` with progress = NULL;
     - a **finish** step that takes the core plus text/layout/sigmas and runs the remaining steps in today's order.
   - Keep the old entry points, implemented as core + finish, so every other caller behaves exactly as before.
   - Use the early core only when its preconditions hold: `dit_layers == 50`, `core_reuse == 1`, no token reduction,
     no `--ssd-streaming`, no prepared-DiT cache hit. In every other case run today's serial path.
   - In `h3.c`, start the core on a `pthread` at the start of the generation, before the VAE/vision/text encoders, and
     `pthread_join` it on **every** path, including errors and cancellation, before anything touches the DiT.
   - Keep the `h3 profile:` lines parseable by the lane's `profile_parse.py`: same labels and fields.
   - Keep peak footprint ≤ 84 GB (expected ~+4 GB of overlap).
3. **Per-stage check.** Run `s1-establish` and `s2-conflict` on the candidate build, twice each, alternating with the
   baseline build built from the dispatch base (A B B A). Every run must be byte-identical. Report process wall
   (`real_s`) and the per-stage split.
4. **Lever 2, only if step 1 says it pays** (for example the page-touch variant moves > 2 s out of the quantize wait).
   Make it a separate commit on top of lever 1, so each can be judged and reverted on its own.
5. **End to end.** A `fast` trial on the best commit, then a `full` trial under the §0 rules. Only the full trial is
   the claim.

## 3. Starting facts

v2 per-cell medians, seconds (A/A trial 1; text enc / DiT load / denoise / video VAE dec; process wall):
`s1-establish` 5.11 / 15.54 / 15.96 / 5.16; 42.98. `s2-conflict` 5.19 / 15.67 / 21.54 / 5.15; 51.62 (plus VAE enc 2.51,
vision 0.26). `s4-water` 5.26 / 15.71 / 58.23 / 10.28; 95.66 (plus VAE enc 4.51, vision 0.32). Peak footprint
19.2–20.3 GiB. One `s2-conflict` baseline run's DiT load: wall 15.61 s, encode 0.036 s, wait 13.75 s, 205 submissions,
alloc 80.86 GiB, peak 18.99 GiB. The 205 submissions are the 150 quantize submits plus the refine/schedule work.

## 4. Boundaries

- **Never edit** `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
  `vendor/h3c/tests/`, `orchestrate/minimax_h3_judge.py`, the judge config, or the reference store under
  `~/.config/enginetailor/minimax-h3-baselines/`. Edit only the files in `source_change_paths`; a new source file
  cannot be added, because the Makefile is frozen.
- **GPU lock.** Any run you start yourself goes through `runner.py`, which holds `/tmp/enginetailor-metal.lock`.
  Never run beside another model process. Footprint ≤ 84 GB.
- **No schedule shortcuts.** `--layers`, `--reuse`, `--core-reuse`, `--token-reduction`, `--ssd-streaming` and
  `--use-int8-row-fc2` stay off by default, because they compute less of the model or change numerics.
- No package installs. Do not push remote refs. Do not request sudo. Never print credentials.

## 5. RESULT.md

Report, at `runs/dit-load-prep-b/RESULT.md`:
- the step-1 attribution table;
- the per-stage A/B (step 3) with every sample;
- every judge ledger trial number with its verdict and per-cell numbers;
- the exact candidate commit(s);
- the skills and wiki page ids used;
- the verdict: **ENABLE** if the full trial is ADMITTED, **WIN** if it is ADMITTED with ≥ 5% suite gain, otherwise
  **STOP**, with what would reopen it.

Name any second lever you saw but did not do, with its measured evidence, as a discovery for the manager.
Do not start it.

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

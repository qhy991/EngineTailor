---
task_contract_version: 2
worker_executor: hmz
hmz_flow: ralph_loop
hmz_protect: "/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json"
change_class: candidate
source_change_paths: "enginetailor/models/minimax_h3/vendor/h3c/h3.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit.c,enginetailor/models/minimax_h3/vendor/h3c/h3_dit_schedule.c,enginetailor/models/minimax_h3/vendor/h3c/h3_weights.c,enginetailor/models/minimax_h3/vendor/h3c/h3_gpu.m,enginetailor/models/minimax_h3/vendor/h3c/h3_shaders.metal,runs/dit-load-prep-a/RESULT.md"
integration_policy: automated
model: "MiniMaxAI/MiniMax-H3, revision 1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317, variant FL2VA, original BF16 (~/ApxInf-Model/MiniMax-H3, 134 GB, 81/81 files sha-verified)"
hardware: "1x Apple M5 Ultra (Mac17,15, applegpu_g17d), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "micro-drama 第十七层晴光 ep.2, 6 shots: s1-establish (896x512x22 t2v), s2-conflict (896x512x22 fl2va), s3-intervene (896x512x22 fl2va), s4-water (1344x768x22 fl2va), s5-realize (896x512x22 fl2va), s6-night (896x512x22 fl2va); 20 steps, seed 42, h3.c exact schedule, one video per fresh process, warm page cache; long takes milestone-only"
workload_coverage_policy_version: 1
workload_coverage: '{"kind": "non_text", "scope": "MiniMax-H3 FL2VA BF16 video+audio generation of the owner's micro-drama 第十七层晴光 episode 2 highlight (6 shots), one video per fresh process, warm page cache, 20 steps, seed 42, h3.c exact schedule", "production_source": "Owner-specified workload (2026-11-26): the six storyboard shots frozen in enginetailor/models/minimax_h3/testdata/h3-cases.json (v2), judged as shortened cells (22 frames); FL2VA shots chain from frozen character references or the previous shot's frozen last frame; the script-length long takes are milestone-only and never judged per candidate; wall-time weighting (suite = sum of per-cell medians), weights = the v2 freeze's measured per-cell medians (2026-11-27, suite 345.9 s)", "non_text_reason": "a video generator: the request is one prompt plus an optional anchor frame and the cost is set by output resolution and frame count, not by input or output token lengths", "axes": {"resolution": "output width x height in pixels", "frames": "generated frames at 24 fps", "mode": "t2v (prompt only) or fl2va (frozen first-frame anchor)"}, "metrics": {"prefill": {"protocol": "Qwen text-encoder stage wall time from h3 --profile (recorded, not gated)"}, "ttft": {"not_applicable": "a video is delivered whole; there is no first token"}, "tpot": {"not_applicable": "no token decode loop; per-step denoise time is recorded from --profile instead"}, "request_latency": {"protocol": "fresh-process wall time (/usr/bin/time real) from process start to the last frame and MP4 written; primary metric suite_generate_s = sum over cells of the paired-trial median"}, "peak_memory": {"protocol": "/usr/bin/time -l peak memory footprint per run, ceiling 84 GB"}}, "cases": [{"id": "s1-establish", "role": "primary", "weight": 0.123338, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s1-establish (shot 1, empty mediation room at dusk, push-in to two steaming cups (t2v, no characters))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "t2v"}}, {"id": "s2-conflict", "role": "primary", "weight": 0.149587, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s2-conflict (shot 2, daughter confronts resident, 林知夏 tense; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"}}, {"id": "s3-intervene", "role": "primary", "weight": 0.148344, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s3-intervene (shot 3, 沈清禾's hand on the notebook, look exchanged; first frame = frozen 沈清禾 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"}}, {"id": "s4-water", "role": "primary", "weight": 0.28140800000000005, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s4-water (shot 4, the cup of water and the dialogue line, 1344x768; first frame = s3 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "1344x768", "frames": 22, "mode": "fl2va"}}, {"id": "s5-realize", "role": "primary", "weight": 0.148401, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s5-realize (shot 5, 林知夏's realization with inner monologue; first frame = frozen 林知夏 reference)", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"}}, {"id": "s6-night", "role": "primary", "weight": 0.148922, "input_suite": "enginetailor/models/minimax_h3/testdata/h3-cases.json cell s6-night (shot 6, dusk into night, two-shot at the window; first frame = s5 last frame (chained))", "correctness_protocol": "minimax_h3_judge: every frame sha256 and the decoded-PCM sha256 equal testdata/h3-baseline-capture.json (Layer E); Layer N not enabled", "regression_rule": "full tier, 2 AB/BA pairs against the pinned baseline build: cell median no slower than noise.cell; suite (sum of medians) gain beyond noise.suite", "batch": 1, "concurrency": 1, "cache_state": "warm page cache, fresh process, no prepared-model reuse", "shape": {"resolution": "896x512", "frames": 22, "mode": "fl2va"}}]}'
primary_metric: "suite_generate_s"
metric_direction: lower
benchmark_command: "python3 orchestrate/minimax_h3_judge.py request --id dit-load-prep-a-full-1 --candidate <commit> --tier full --wait"
benchmark_repeats: 3
noise_budget: "{NOISE_BUDGET}"
metric_level: L2
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-e2e-latency"
backlog_status: ELIGIBLE
floor_item: "1.2"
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
headroom_citation: "bring-up profile (warm, fresh process): DiT load is 12.2-14.9 s in every cell and stage, essentially independent of resolution (1344x768x243 long-take probe: 12.68 s; old 512-1344 cells: 12.19-14.52 s), because load_core re-quantizes every block to int8 on the GPU in every process (h3_dit.c quantize_block_* -> h3_gpu_quantize_weight_int8) after mapping the weights; inside it wait is 11.5-12.7 s against encode 0.04-0.28 s and root-gpu 0.25-0.27 s. The Qwen text encoder (4.8-5.1 s per cell) runs strictly before it although only refine_text consumes its output. At the frozen 22-frame shape a cell is expected to be ~35-45 s, so the ~18 s of per-process fixed cost is expected to be on the order of half of every cell -- the largest single measured lever in the suite. Share of the suite is unset until the freeze's per-cell medians exist (freeze paused at the owner's request, 2026-11-26)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 210
---

# TASK dit-load-prep-a: the DiT load phase is load-time int8 weight preparation, and most of it can leave the critical path without changing a byte

> **Base and lane.** No campaign `init` (the lifecycle requires a substrate on main, and the owner chose on
> 2026-11-24 not to merge yet). This task runs owner-dispatched on `task/dit-load-prep-a`, branched from
> `owner/minimax-h3-native-engine`; the judge's `lane_branch` is that owner branch.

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

  - `fast`: `s1-establish` + `s3-intervene` + `s4-water` × 2 pairs, about 14 minutes. Screening only.
  - `full`: all six shots × 2 pairs, about 24 minutes. Admission.
  - **Byte-identical output is required on every run** (Layer N is not enabled). A change that alters arithmetic
    order — a different reduction tree, fused accumulation, int8 — will be REJECTED even if it looks right. Prefer
    changes that keep the arithmetic: scheduling, IO overlap, dispatch and encoding, memory placement, kernels that
    compute the same sums in the same order.

## 1. Hypothesis

**Mechanism.** In every fresh process, `h3_dit_load_t2va` / `h3_dit_load_conditioned` (`h3_dit.c:~1600-1700`) runs
`refine_text` → `h3_dit_schedule_precompute` → `prepare_*` maps → `load_core` → `allocate_activations`. On M5,
`load_core` maps the 61.7 GiB of BF16 block weights and quantizes each block's MLP, QKV and attention-output matrices
to int8 (`quantize_block_mlp/qkv/attention_out` → `h3_gpu_quantize_weight_int8`). That work runs in MPS/MPSGraph
child command buffers, which is why the profile shows `wait` ≈ 11.5-12.7 s but `root-gpu` ≈ 0.27 s. Meanwhile
the Qwen text encoder (4.6-5.1 s per cell) runs strictly before the whole DiT load, although only `refine_text`
consumes its output.

**Attribution required first (§2 step 1).** Split the 12-14 s into `refine_text`, schedule precompute, map
preparation, weight mapping, int8 quantization and activation allocation, per cell, with per-phase wall and GPU
time (a Metal System Trace of the load phase names the quantizer kernels and their GPU share). The hypothesis
stands only if quantization plus mapping is the majority of the phase.

**Levers, all byte-preserving** (the judge requires every frame and the PCM to stay identical):
1. **Overlap.** Move the text-independent part of the DiT load (weight mapping, int8 quantization, schedule
   precompute if it does not need text) so it runs concurrently with the Qwen text encoder, and run
   `refine_text` after both. Ceiling ≈ min(text encoder, independent load) ≈ 4.6-5.1 s per cell.
   - Memory check: text-encoder peak 3.7 GiB plus DiT peak 19.4 GiB stays far under the 84 GB ceiling.
2. **A faster quantizer.** The int8 weights and scales must be **bit-identical** to the current ones: the same
   per-row scale arithmetic and the same rounding. A per-element map is order-independent, so a
   higher-bandwidth kernel (wider loads, one pass for scale and quantize, fewer dispatches) is admissible;
   a different scale reduction order is not, unless it is proven bit-equal.
3. **Less waste.** Remove redundant reads or copies, for example reading a block once for both the scale pass
   and the quantize pass, or freeing the BF16 copy as soon as it is quantized.

**Owner decision 2026-11-27:** a deterministic offline preparation of the int8 weights is admissible
(`OWNER-NOTE-20261127-manager-autonomy-economics.md` §1), but it needs judge support (a timed `prepare` step)
that the manager must land first. Until it lands, this task stays in-process.

**Explicitly out of scope:**
- Turning off int8 (`--use-slower-bf16-*`). That changes the output.

**Expected gain.** A combined 4-8 s per fresh process, and at the 22-frame shape that is on the order
of 10-20% of a single cell, so the suite-level gain is expected to be several times the 3% bar rather
than near it. The suite share is not stated as a number until the freeze's medians are in; state the
measured per-cell load time in the task's own stage split, not this estimate.

**Falsifiers:**
- The attribution shows quantization plus mapping below 50% of the load phase.
- Byte-identical output cannot be kept under the overlap; for example, a cross-queue ordering changes a result.
- A full judge trial shows a suite gain at or below `noise.suite`.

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

Stage splits measured through the lane (`--profile`), seconds as text encoder / DiT load / denoise /
audio VAE / video VAE:

  - `ref-lin`/`ref-shen` (1344x768x22, the anchor recipes): load 12.7, denoise ~45, process ~71;
  - 1344x768x243 (10 s long take): 4.87 / 12.68 / 2020.07 / 0.51 / 127.80 (process ~2169);
  - old 512-1344 cells at 22-107 frames: load 12.19-14.52 in every one, text encoder 4.59-5.12.

The per-cell numbers for the six frozen 22-frame shots, the suite median and the A/A noise are written
by the freeze and the A/A twin; read them from `RESULT.md` and `testdata/h3-baseline-capture.json`
before quoting any share. Peak footprint is about 20-21 GiB at 896x512x22 and 21-29 GiB at 1344x768.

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

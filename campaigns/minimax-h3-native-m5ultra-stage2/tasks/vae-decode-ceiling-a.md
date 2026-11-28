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
benchmark_command: "python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- runs/vae-decode-ceiling-a/probe/vae_probe --all"
benchmark_repeats: 3
noise_budget: "op-level probe, not a latency task: per-call device time of the video VAE decoder MPSGraph ops at exact production shapes in FP32 (incumbent) and BF16, median of >=5 after 2 warm-ups; the ceiling arithmetic and validity check are fixed in evidence/VAE-CEILING-RULE-20261128.md"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-stage2-production-latency"
backlog_status: ELIGIBLE
floor_item: "0.3"
recipe_ids: "none"
direction_id: "small-levers-bundle"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only diagnostic (archive_only, verdict STOP, no judge request, no candidate, no kernel). Decision anchor applied by the manager exactly as pre-registered in campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-CEILING-RULE-20261128.md: if the measured BF16 MPSGraph ceiling C_meas(m4) < 2.0% of the m4 run the campaign closes; if >= 2.0% the numbers go to the owner to discuss a gate; void if the FP32 reconstruction misses the measured m4 decoder GPU wait by more than 10%. GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-CEILING-RULE-20261128.md (video VAE decoder at m4: wall 58.208 s = 10.6% of the 549.17 s run, GPU wait 53.240 s, host 4.968 s; at p362: wall 190.648 s, GPU wait 186.545 s; every decoder op is FP32 MPSGraph; m4 census VAE window 95.7% MPSGraph linear+SDPA, idle ~0)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 120
---

# TASK vae-decode-ceiling-a: ceiling and attribution of the video VAE decode at production shapes, op-level FP32 vs BF16 MPSGraph, no kernel written

**Read-only diagnostic.** `change_class: measurement`, `integration_policy: archive_only`, flow `ralph_loop`.
- You commit nothing, edit nothing under `enginetailor/`, and write no kernel.
- **Do not request any judge trial.**
- **Apply no decision.** The rule is fixed in `campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-CEILING-RULE-20261128.md`;
  compute exactly the quantities it names and nothing else.

**Done only when:**
1. the deliverables in §3 exist;
2. `RESULT.md` exists at the worktree root, with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`, `direction_id: small-levers-bundle`), and ends with `TASK-DONE vae-decode-ceiling-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug vae-decode-ceiling-a` prints `HANDOFF READY`.

**Hard time box: 120 min. GPU budget: 45 min of lock-held time.** Log each GPU command's wall time in
`runs/vae-decode-ceiling-a/gpu-log.jsonl`. Stop launching GPU work at 40 min cumulative.

## 0. Read first

- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-CEILING-RULE-20261128.md`: the rule, the input facts
  (the decoder profile lines at s2, m4 and p362; the m4 census VAE window), the formulas and the validity check.
- `campaigns/minimax-h3-native-m5ultra/evidence/video-vae-decode-a/worker-RESULT.md` §1: stage 1's decoder
  attribution (prefix vs loop at 896×512; judge host share 1.29 s).
- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/sweep.m`: the MPSGraph SDPA probe
  template, including the timing method. `MTLCommandBuffer.GPUStartTime` reads 0 on this device, so time the wall
  clock around `commit` → `waitUntilCompleted` on an idle queue.
- Source:
  - `enginetailor/models/minimax_h3/vendor/h3c/h3_video_vae.c`: `run_block` (423-452), the tile and chunk plan,
    `vae->sequence`.
  - `h3_gpu.m`: `h3_gpu_linear_f32` (1102-1160), `h3_gpu_linear_mps` (≈ 2457), `h3_gpu_sdpa` / `h3_gpu_sdpa_f32`
    (≈ 1530-1700).

## 1. Method

1. **Shapes from the code.** Derive every distinct per-pass `rows` (= `vae->sequence`) and its pass count, at m4
   (1344×768×107) and p362 (1344×768×362). Cover the first chunk (22 frames), full chunks and any partial last chunk.
   - Check: pass counts × (36 × 4 + 1) must equal the profile's linear counts (13050 / 45675), and pass counts × 36
     must equal the attention counts (3240 / 11340).
   - List the 5 linear shapes (rows, K, N, bias) and the SDPA shape (rows, 32 heads, 64 dim, scale, input/output
     layout).
2. **Op probe** (ObjC + MPSGraph, `runs/vae-decode-ceiling-a/probe/`, built with `clang`, run only under
   `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- …`).
   - **FP32.** Rebuild the incumbent graphs as `h3_gpu_linear_mps` builds them: same ops (matmul, bias add, any
     transpose), same data layout, FP32 placeholders and weights. Do the same for `h3_gpu_sdpa` FP32. Read the code;
     do not approximate.
   - **BF16.** The same graphs with `MPSDataTypeBFloat16` inputs, weights and outputs.
   - **Points.** Each distinct rows value × 5 linears × {FP32, BF16}, and SDPA × {FP32, BF16}.
   - **Timing.** Random inputs from a fixed seed; 2 warm-ups, then median of ≥ 5 calls, one command buffer per call.
   - **Batched check.** Also time 36 × 4 linears encoded back to back in one command buffer, as the engine does,
     for one rows value in FP32. Report the per-call difference against the single-call median.
   - **Reference peaks.** FP32 MPSGraph matmul at 8192×8192×8192, and BF16 at the same shape.
   - **Error diagnostic** (not a gate): for each BF16 point, the output rel-L2 against the FP32 output.
3. **Reconstruction (validity V).** Compute Ĝ_m4 = Σ n·t32 + 2.303 s. Report it next to G_m4 = 53.240 s and its
   ratio. Do the same for p362 against 186.545 s, as a check only.
4. **Ceilings.** Compute S_meas, S_peak, C_meas and C_peak at m4 and p362, exactly per the rule. Use the rule's W
   values.
5. **Host share and trigger 2.** Copy the rule's H values. Add nothing new unless you ran a decoder; you need not.

## 2. Boundaries

- **Never edit:**
  - anything under `enginetailor/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store;
  - the oracle store;
  - the rule file.
- **No model runs are needed.** If you run one anyway, it goes through `runner.run_cell`, with the ps shim
  `sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a"); import ps_shim; ps_shim.install()`.
  Use absolute `H3_*` paths.
- **GPU lock** for every GPU program. Never run two GPU clients at once. Never kill a process you did not start.
- Writes outside the worktree and `/tmp` are denied.
- No package installs. Do not push remote refs. No sudo. Never print credentials.

## 3. Deliverables (RESULT, answer first)

1. **The rule table**, with every input and its source:
   - G_m4, Ĝ_m4, V;
   - S_meas, S_peak, C_meas and C_peak at m4 and p362;
   - the host share at m4 and p362;
   - trigger 2.
2. The shape table (rows values, pass counts, and the count checks).
3. The op table: FP32 and BF16 median ms, TF/s, the FP32 achieved/peak ratio, BF16/FP32 speedup, and BF16-vs-FP32
   rel-L2.
4. The reference peaks, and the batched-vs-single-call check.
5. Probe source, raw outputs, `results.json`, and `gpu-log.jsonl`.

## 4. Skills

Load and cite:
- `skills/metal-profile-report/SKILL.md`, with `~/.claude/skills/metal-profile-report/references/m5-neural-accelerators.md`
  (cite its FP32/BF16 peak figures if it has them);
- `skills/enginetailor-profiling/SKILL.md`;
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`.

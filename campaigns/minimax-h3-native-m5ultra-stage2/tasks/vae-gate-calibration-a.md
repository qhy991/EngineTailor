---
task_contract_version: 2
worker_executor: hmz
hmz_flow: rlar
hmz_agents: "actor=flash,reviewer=opus-high"
hmz_max_cost: 30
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
benchmark_command: "python runs/vae-gate-calibration-a/run_controls.py --cells m4-water-107,s1-establish,s2-conflict,s3-intervene,s4-water,s5-realize,s6-night --out runs/vae-gate-calibration-a/runs"
benchmark_repeats: 3
noise_budget: "deterministic decode-only measurement with a byte-exact zero floor (V0) and a determinism check (V4); frame statistics from the pinned evaluator evidence/vae_gate_eval.py; no latency claim; decision quantities fixed in evidence/VAE-GATE-RULE-20261129.md"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-stage2-production-latency"
backlog_status: ELIGIBLE
floor_item: "0.5"
recipe_ids: "none"
direction_id: "small-levers-bundle"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only calibration (archive_only, verdict STOP, no judge request, no candidate). Decision anchor applied by the manager exactly as frozen in campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-GATE-RULE-20261129.md (sha256 8467394c): V0-V5 validity; C1 N >= 100 x P on m4 for worst-frame and median-frame MSE; C2 K <= sqrt(P x N) on m4; C3 K <= B and N >= B on every judged 22-frame cell (p362 in a later task); any failed condition closes the campaign, a failed V voids with one plumbing-only re-run. GATE is not applicable (no candidate)"
headroom_citation: "runs/vae-decode-ceiling-a/RESULT.md (video VAE decoder FP32 MPSGraph at rows 2805; BF16 route ceiling C_meas 6.61% of m4 and 2.70% of p362; BF16 op rel-L2 0.57% linears / 0.45% SDPA)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 360
---

# TASK vae-gate-calibration-a: calibrate the post-DiT video VAE decode gate on m4 and the six 22-frame cells (VAE-GATE-RULE-20261129, part A)

**Read-only measurement.** `change_class: measurement`, `integration_policy: archive_only`, flow `rlar`: a flash
actor, with an opus-high reviewer.
- You commit nothing. Diagnostic patches and scripts live under `runs/vae-gate-calibration-a/`. Restore the
  vendored tree to the dispatch base before handoff.
- **Do not request any judge trial.**
- **Apply no decision.** The rule is frozen:
  `campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-GATE-RULE-20261129.md`
  (sha256 `8467394c506eba9c1f28503975f0b36f2484b534458b329f4a728e9e2ef9f6c1`; freeze record `VAE-GATE-RULE-20261129.FROZEN.md`).
  You produce exactly the measurements it names. The manager re-derives and applies it.

**Done only when:**
1. the deliverables in §4 exist;
2. `RESULT.md` exists at the worktree root, with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`, `direction_id: small-levers-bundle`), and ends with `TASK-DONE vae-gate-calibration-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug vae-gate-calibration-a` prints `HANDOFF READY`.

**Hard time box: 360 min. GPU budget: 90 min of lock-held time.** Log every GPU command's wall time to
`runs/vae-gate-calibration-a/gpu-log.jsonl`. Stop launching GPU work at 85 min cumulative; a partial run voids the
rule under V1, so plan the order in §3.

## 0. Read first (in this order)

1. The frozen rule, all of it: §2 (A1–A6), §3 (instrument, V0–V5, the controls table, the k2 details, the
   statistics, the conditions) and §5 (hook placement). This task is §3 for m4 and the six 22-frame cells.
   p4-water-362 (C3-p362) is a later, separate task. Do not run it.
2. `campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-GATE-RULE-20261129-REVIEW-opus.md` §a and §c, which
   explain why the controls are what they are.
3. `runs/vae-decode-ceiling-a/RESULT.md`: decoder shapes (rows 2805 at 1344×768; 15 tiles at 320 px; 36 layers;
   5 linear shapes; SDPA 32×64), and the op-level FP32 and BF16 MPSGraph probe (`runs/vae-decode-ceiling-a/evidence/probe/`).
4. Source:
   - `enginetailor/models/minimax_h3/vendor/h3c/h3_video_vae.c`: `run_block` (423-452), the decoder,
     `vae_context`, its own `h3_gpu`;
   - `h3_gpu.m`: `h3_gpu_linear_f32` (1102-1160) → `h3_gpu_linear_mps(…, MPSDataTypeFloat32)`, `h3_gpu_sdpa_f32` /
     `h3_gpu_sdpa_bf16`, `h3_gpu_linear_mps` with `MPSDataTypeBFloat16`;
   - `h3.c` around 1920-1995: latent generation, the audio and video decoder calls, PPM and PCM output.

## 1. Inputs prepared by the manager (read-only)

- **Reference latents** at `/Users/infini-studio/Research/minimax-h3-vae-gate/latents/<cell>/`, for m4-water-107 and
  s1–s6:
  - `video.f32` and `audio.f32` (raw f32, the exact buffers handed to the decoders);
  - `meta.json` (`video_count`, `audio_count`, `video_t`, `audio_t`, `latent_h`, `latent_w`).
  - The manager dumped them from **full runs** of the incumbent + §5 hook build whose frames and PCM equal the
    frozen capture. Their sha256 values equal the reference digest lines in
    `campaigns/minimax-h3-native-m5ultra-stage2/evidence/vae-gate-reference-digests.json`.
- **The hook**: `/Users/infini-studio/Research/minimax-h3-vae-gate/hook/h3c/h3.c`, the pinned §5 text.
- **The pinned evaluator**: `campaigns/minimax-h3-native-m5ultra-stage2/evidence/vae_gate_eval.py`
  (sha256 in `vae-gate-reference-digests.json`).
  - This is the rule's MSE_f / e_worst / e_med. **Use it, unmodified, for every number in the rule.** Its output
    carries its own sha256; check it.
  - Run it with `/Applications/Xcode.app/Contents/Developer/usr/bin/python3` (stdlib only), for example
    `python3 vae_gate_eval.py --cell m4-water-107 --frames <run>/frames --out <run>/eval.json`.

## 2. Instrument (diagnostic patch, env-gated, off by default)

1. **Decode-only.** `H3_DIAG_DECODE_ONLY=<absolute latent dir>`:
   - in `h3.c`, load `video.f32` and `audio.f32` into the `video` and `audio` buffers instead of running the DiT;
   - check `meta.json` against the run's own `video_count`, `audio_count`, `temporal.video_t`, `temporal.audio_t`,
     `latent_h` and `latent_w`; on any mismatch, stop before decoding;
   - skip the DiT load and denoise;
   - run the unchanged audio and video decoders and the normal output path (PPM frames, PCM, MP4).
   - Encoders may run if skipping them is not clean; say which.
   - **Fallback**, if decode-only cannot be made exact within 45 min: full runs, as the rule allows (§3,
     Instrument). Then every control run must print the §5 line, and its fields must equal the reference.
2. **Controls.** `H3_DIAG_VAE_MODE=<id>`, exactly as specified in the rule's controls table and k2 details.
   Every control is gated on the **video decoder's own `h3_gpu`** (its `vae_context`). No other module's numerics
   change: `h3_gpu_linear_f32` and the SDPA are shared with the DiT and the audio VAE, so gate by context, not by
   the shared function.
   - `p1`, `n1`, `n2`, `n3`, `k2`, `k1`: as the table says.
   - `p2` / `p3`: `H3_VAE_TILE_PIXELS=288` / `256`, an existing engine knob; no patch.
   - For n3, `decoder.transformer_blocks.18` is the 0-based index into the 36 decoder blocks. Cite the line.
   - k2 is **mandatory** (120-min time box from dispatch for building k2). If it is not built in time, write RESULT
     saying so. The rule then closes; that is a valid outcome, not a failure of yours.

Worker-host facts:
- `/bin/ps` is not executable in the worker confinement. Before the first `runner.run_cell`, do
  `sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a"); import ps_shim; ps_shim.install()`.
- Use absolute paths for every `H3_*` path, because relative ones resolve against the build tree.
- `runner`'s CLI `--cell` rejects milestone cells, so call `runner.run_cell(record, cell, out, env_overrides=…)` directly.
- A foreground command is capped at about 600 s. Launch long sequences detached (`nohup … &`) and poll their logs.
  Never run two GPU clients at once.
- Writes outside the worktree and `/tmp` are denied. The latent dir and the hook tree are readable.
- `python -m enginetailor.smoke` fails in this venv (no torch; pre-existing). The lane smoke
  `python -m enginetailor.models.minimax_h3.smoke` must pass.

## 3. Runs (in this order)

1. **V0, zero floor.**
   - Incumbent decode-only (no mode) on **m4 and every s-cell**.
   - Frames and PCM must equal the frozen capture byte for byte; `runner` reports `frames_digest` and the audio
     sha.
   - The hook-alone half of V0 is the manager's (already done).
2. **V5, class**, op level, at one real m4 tile. Reuse the ceiling probe, with the tile's real hidden states if you
   can dump them, otherwise random inputs scaled to the real RMS (say which).
   - p1's per-op rel-L2 against the incumbent FP32 op must be ≤ 1e-5.
   - k2's per-op rel-L2 must lie in [0.2%, 1.5%].
   - Report n1's and n2's per-tensor weight rel-L2.
3. **m4 controls, decode-only:** p1, n1, n2, n3, k2, k2 again (V4), k1, p2, p3.
4. **C3 controls, decode-only, on s1-establish, s2-conflict, s3-intervene, s4-water, s5-realize and s6-night:**
   n1, n2, n3, k2.
5. **For every control run:**
   - the evaluator JSON;
   - PCM byte-identical to the capture (V2);
   - frames digest;
   - wall time.
6. **D6 PNGs** (first, middle ⌊n/2⌋, last, and the worst-MSE frame), for stock, n1, n2 and k2 on m4, under
   `runs/vae-gate-calibration-a/frames/<id>/`. Use `sips` or any PPM→PNG conversion you have; if none is available,
   keep those 4 PPMs per id.

## 4. Deliverables (RESULT, answer first)

1. **Measurement table.** For every (control, cell): e_worst, e_med, psnr_min, worst_frame_index, PCM-identical,
   frames_digest, and the evaluator sha256.
2. **Rule inputs, printed verbatim** for m4:
   - P_b = max(e_b(p1), 0.065025);
   - N_b = min over {n1, n2, n3};
   - K_b = e_b(k2);
   - B_b = √(P_b·N_b);
   - N_b / P_b.

   For each s-cell: N_b and K_b against the m4 B_b. Then V0–V5 as true or false, each with its evidence. **Print
   these numbers; do not write C1/C2/C3 verdicts.**
3. Which decode-only route ran (or the fallback), the k2 and p1 implementation notes, the n3 line, and the V5 tile
   details.
4. Patches, scripts, `results.json`, `gpu-log.jsonl`, the PNGs, and a sha256 manifest of anything deleted.

## 5. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
    `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store;
  - the oracle store;
  - the latent dir;
  - the hook tree;
  - the rule file;
  - the evaluator.
- Restore `vendor/h3c` to the dispatch base.
- **GPU lock** for every GPU process. Footprint ≤ 84 GB. Never kill a process you did not start.
- No schedule knobs, no package installs, no remote pushes, no sudo, no credentials.
- At the end, delete the per-run frame directories, keeping the PNGs, evaluator JSONs, logs, patches and a sha256
  manifest of what was deleted.

## 6. Skills

Load and cite:
- `skills/enginetailor-acceptance/SKILL.md` (§3 and §4);
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`;
- `skills/metal-profile-report/SKILL.md`.

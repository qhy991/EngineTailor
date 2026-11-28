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
benchmark_command: "python runs/oracle-gate-calibration-a/run_controls.py --cell m4-water-107 --steps 0,6,13,19 --out runs/oracle-gate-calibration-a/runs"
benchmark_repeats: 3
noise_budget: "calibration study, not a latency task: per-control teacher-forced velocity error at 4 steps, op-level attention error vs an FP32 reference, and free-running frame PSNR at production length; the separation ratio worst-positive vs best-negative is the deliverable"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-stage2-production-latency"
backlog_status: ELIGIBLE
floor_item: "0.5"
recipe_ids: "none"
direction_id: "oracle-gate-calibration"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Read-only calibration study (archive_only, verdict STOP, no judge request, no candidate). Decision anchor applied by the manager: phase G continues to G2b (p362) only if at least one metric (M2 per modality, M4, or M1) separates the worst positive control from the best negative control by >= 3x on m4; otherwise the OBJECTIVE G STOP rule applies (byte-identical candidates only, early close). Thresholds are proposed here and decided only after a fresh opus review and owner notice. GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/worker-RESULT.md (attention 61.8% of m4 and 84.3% of p362; video VAE decode 10.6% of m4: both levers are non-byte-identical and admissible only through this gate); campaigns/minimax-h3-native-m5ultra-stage2/evidence/oracle-gate-determinism-a/worker-RESULT.md (deterministic oracle, d(stock,oracle) video 0.080 / audio 0.295 median)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 420
---

# TASK oracle-gate-calibration-a (G2a): calibrate the oracle-referenced gate on m4 — two references, per-modality, M2 / M4 / M1, positive and negative controls

**Read-only measurement.** `change_class: measurement`, `integration_policy: archive_only`, flow `rlar`: a flash
actor, with an opus-high reviewer who reads the diff and the numbers every round.
- Diagnostic patches and scripts live under `runs/oracle-gate-calibration-a/`. Nothing is committed. Restore the
  vendored tree to the dispatch base before handoff.
- **Do not request any judge trial.**
- **Do not choose or apply a gate threshold as acceptance.** You *propose* thresholds; a fresh reviewer and the
  owner decide.

**Done only when:**
1. the deliverables in §4 exist;
2. `RESULT.md` exists **at the worktree root**, with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`, `direction_id: oracle-gate-calibration`), and ends with `TASK-DONE oracle-gate-calibration-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug oracle-gate-calibration-a` prints `HANDOFF READY`.

**Hard time box: 420 min.** Write a first complete RESULT by dispatch + 330 min. Mark anything unfinished
`not measured`. Run order (§3) is priority order.

## 0. Why (manager)

Stage 2 can only admit non-byte-identical kernels (int8 attention, a BF16 VAE decode route) through a calibrated
**oracle-referenced gate**. The OBJECTIVE §G pass rule: at least one metric separates the worst positive control
from the best negative control by **≥ 3×**, on m4 and then on p362. This task does m4 (G2a); p362 follows (G2b).

Read first, in this order:
- `campaigns/minimax-h3-native-m5ultra/evidence/layer-t-calibration-a/worker-RESULT.md`. Stage 1's Layer T **failed**
  because the reference was the stock int8 path, so faithful BF16 swaps (0.08–0.10) looked worse than a 2% harm
  (0.06).
- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/oracle-gate-determinism-a/worker-RESULT.md` (G1).
  - The BF16-GEMM oracle is byte-deterministic.
  - Its store is `~/Research/minimax-h3-oracle/v1/` (read-only); the manifest is in that evidence directory.
  - d(stock, oracle) at m4: video velocity rel-L2 median 0.080; **audio median 0.295**, i.e. 3.5× more sensitive.
  - **The oracle's attention is the same MPSGraph BF16 SDPA as stock's** (G1 §8.2).
- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/attn-kernel-substrate-a/worker-RESULT.md` and
  **`MANAGER-LAYOUT-FINDING.md`** in that directory.
  - It provides the op harness, a CPU-double-validated FP32 reference, and the kernels K1 (faithful BF16 flash,
    slow), K2 (int8 QK, per-block, K-smoothed), N1 (per-tensor int8) and N2 (6/4-bit).
  - Its **real-point error numbers are invalid**: the oracle-run dumps are row-major `[N, 56, 128]` and were read as
    head-major.
- Recipes:
  - `recipes/teacher-forced-tokens-do-not-freeze-stage-conditioning.md`;
  - `recipes/feedback-rollout-gate-length-must-match-production.md`;
  - `recipes/autoregressive-rollout-compounds-fusion-drift.md`;
  - `recipes/sdpa-relerr-acceptance-bar-vla.md`;
  - `recipes/semantic-review-catches-what-numeric-gate-passes.md`;
  - `recipes/native-control-family-alarm-is-not-hardware-diagnosis.md`.

**The open question you must answer with evidence.** The OBJECTIVE lists *per-tensor int8 attention* as a
**negative** control. Stage 2's int8-attention candidate would use per-block int8 QK with K smoothing (K2
numerics). Whether those two are far apart downstream is unknown.
- If they are close and per-tensor int8 is clearly harmful at frame level, int8 attention is likely inadmissible.
- If per-tensor int8 is downstream-indistinguishable from the positives, the control list is miscalibrated.

Do not decide this by assumption. Report where each control sits relative to the unambiguous negatives (4-bit QK,
5% gain, `--layers 46`) and the positives, on every metric. **Never reclassify a control yourself**; that is an
owner decision.

## 1. References and inputs

- **Input trajectory.** The **stock** m4 trajectory: `~/Research/minimax-h3-oracle/v1/stock/m4-water-107/dumps/in-<k>.{v,a}`.
  Every M2 run is teacher-forced on these latents, so every control is evaluated on identical inputs.
  - **Zero floor.** A fresh stock teacher-forced forward must reproduce `stock/.../out-<k>.*` byte for byte. If it
    does not, stop and report.
- **R_gemm** = the G1 oracle flag set O (`--use-slower-bf16-qkv --use-slower-bf16-attention-output --use-slower-bf16-mlp`),
  teacher-forced on the stock inputs. It is the reference for GEMM-side controls.
- **R_attn** = stock GEMMs + **FP32 SDPA** at the DiT attention call.
  - Add a diag knob: cast Q/K/V BF16 → FP32 exactly, run MPSGraph SDPA in Float32 (the engine already has
    `h3_gpu_sdpa_f32` / `h3_gpu_sdpa` with `MPSDataTypeFloat32`), and cast the output back to BF16 at the same call
    site. Honour the engine's head-major / row-major input and output flags.
  - It isolates attention precision exactly, because only the attention call differs from stock. It is the
    reference for attention-side controls.
- **Excess** for control c against reference R, per step k and per modality m:
  `x_c = d(v_c, v_R) − d(v_stock, v_R)`, where d = rel-L2 of the velocity (`out-k`).
  - Also report raw d(v_c, v_stock), d(v_c, v_R) and per-row/per-frame worst cases, not only the aggregate.
  - Report each control against **both** references.

## 2. Instrument (diagnostic patches, env-gated, off by default)

Start from stage-1 `runs/layer-t-calibration-a/evidence/diag-tf.patch` (`H3_DIAG_TF_DUMP`/`LOAD`/`PERTURB`,
`H3_CPU_SAMPLER=1`) and the substrate's `diag-qkv.patch` (copy in its evidence directory). Add:

1. **`H3_DIAG_TF_STEPS=0,6,13,19`.**
   - Teacher-force only these steps: load `in-k`, run the forward, dump `out-k`.
   - For every other step, skip the DiT forward and use the reference `out-k` from the load directory as the
     velocity.
   - About 5× cheaper. Verify on stock that the k ∈ {0, 6, 13, 19} outputs equal a full 20-step teacher-forced
     run's.
   - Skip the video VAE decode in M2 runs if the code allows it cleanly (frames are not used by M2).
2. **`H3_DIAG_ATTN_MODE=<mode>`**, applied at the DiT SDPA call site only:
   - `fp32`: R_attn.
   - `qdq-tensor8`: N1 numerics. Per-tensor symmetric int8 on Q and on K (scale = amax/127, one scale each per
     call), no smoothing. Emulate it **exactly**: feed round(Q/sQ) and round(K/sK), which are exact in BF16 because
     |m| ≤ 127, and fold sQ·sK into the SDPA `scale` argument.
   - `qdq-block8`: K2 numerics. K smoothing (subtract each head's mean K over all tokens), then per-(head, 64-token)
     int8 on Q and K.
     - Use **power-of-two block scales**, so that m·2^e is exact in BF16 and the emulation equals a real int8
       QK^T with those scales.
     - State that this is a conservative proxy: a real kernel can use finer amax/127 scales.
     - Also run `qdq-block8-nosmooth`.
   - `qdq-block6`, `qdq-block4`: N2. As `qdq-block8`, with the integer range clamped to ±31 / ±7.
   - `k1`: the substrate's faithful BF16 flash kernel K1, linked from its `attn_dispatch.m` / `attn_nax.metal`.
     It is about 3.3× slower, which is fine for 4 steps. If it cannot be linked within 60 min, use an explicit
     MPSGraph per-head matmul → softMax → matmul in BF16 with FP32 softmax instead, and say which.
3. **Single-block gain perturbation** (`H3_DIAG_TF_PERTURB=<block>:<scale>`, stage-1 weight-side implementation).
4. **Q/K/V dump** (`H3_DIAG_QKV_DUMP`) at steps {0, 10, 19} × blocks {2, 25, 47}, from the **stock** trajectory
   (stock QKV is head-major; check `headMajorSDPAInputs`).
   - **Layout pin first.** A standalone MPSGraph BF16 SDPA (the substrate harness's K0) on the dumped Q/K/V, with the
     engine's flags, must reproduce the engine's attention output **byte for byte**. Record which output buffer
     and offset hold it.
   - Only then compute op errors.

Worker-host facts:
- `/bin/ps` is not executable in the worker confinement. Before any `runner.run_cell`, do
  `sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a"); import ps_shim; ps_shim.install()`.
- Call `runner.run_cell` directly for `m4-water-107`.
- Writes outside your worktree and `/tmp` are denied.
- `python -m enginetailor.smoke` fails in this venv (no torch; pre-existing). The lane smoke
  `python -m enginetailor.models.minimax_h3.smoke` must pass.

## 3. Controls and runs (priority order)

**A. M2, teacher-forced at k ∈ {0, 6, 13, 19} on the stock m4 inputs** (≈ 3 min each; FP32 runs longer):

| id | control | class (OBJECTIVE) | reference(s) |
|---|---|---|---|
| z0 | stock (zero floor) | — | both |
| R_gemm | oracle flags O | reference | — |
| R_attn | `fp32` | reference | — |
| p1–p3 | `--use-slower-bf16-qkv`, `--use-slower-bf16-attention-output`, `--use-slower-bf16-mlp` (each alone) | positive | R_gemm (+ R_attn) |
| p4 | `H3_NAX=0` | positive | both |
| p5 | `--use-slower-unfused-qkv-rope` (exact re-route; expect 0) | positive | both |
| p6 | `k1` BF16 flash | positive | R_attn (+ R_gemm) |
| n1 | `qdq-tensor8` (per-tensor int8 QK) | negative per OBJECTIVE; **classification under test** | R_attn (+ R_gemm) |
| n2, n3 | `qdq-block6`, `qdq-block4` | negative | R_attn |
| n4–n6 | gain ×1.02 on blocks 2, 25, 47 | negative | both |
| n7, n8 | gain ×1.01 and ×1.05 on block 25 | negative | both |
| n9 | `--layers 46` | negative (crude) | both |
| q1 | `qdq-block8` (K2 numerics, the candidate probe) | probe | R_attn |
| q2 | `qdq-block8-nosmooth` | probe | R_attn |

**B. M4, op level.** On the 9 correctly-laid-out stock dump points, using the substrate harness (fix its layout
handling):
- K0's own error vs FP32. This is the D5 reopen quantity.
- The op error and excess over K0 of K1, K2, N1 and N2 (the real kernels), and of the QDQ emulations above.
- The emulation-vs-kernel agreement for N1, which must be exact up to the reference noise.
- Report the A3 ratio, N1/K2, on every point.

**C. M1, free-running at production length** (20 steps, full m4, frames + PCM, ≈ 10–20 min each). Run in this
order and stop when the clock runs short:
1. `fp32` (R_attn free-running);
2. n1 `qdq-tensor8`;
3. q1 `qdq-block8`;
4. n7 gain ×1.05 at block 25;
5. p3 `--use-slower-bf16-mlp`;
6. n2 `qdq-block6`;
7. p6 `k1`, if time permits.

For each run, report against stock frames, oracle frames (G1 store) and R_attn frames:
- per-frame PSNR (min, median, first, middle, last);
- the audio PCM rel-L2 / SNR.

Save first/middle/last frame PNGs per run under `runs/oracle-gate-calibration-a/frames/<id>/`, for the later
agy + Gemini visual review (D6).

## 4. Deliverables (RESULT, answer first)

1. **Separation table.** One row per metric:
   - M2-video and M2-audio against each reference, as max over the 4 steps and as median;
   - M4;
   - M1-PSNR-min and M1-PSNR-median against each reference.

   Columns:
   - worst positive (value, id);
   - best negative, both **including** n1 and **excluding** n1 (value, id);
   - the two separation ratios;
   - where q1, q2 and n1 sit as fractions of the positive→negative interval.

   Mark which metrics reach ≥ 3× on m4.
2. **The n1 question.** On every metric, give n1 as a multiple of q1, of the worst positive, and of the smallest
   unambiguous negative (n3, n8, n9). Add one paragraph of facts: is per-tensor int8 downstream-closer to the
   positives or to the clear negatives? No reclassification.
3. **Proposed thresholds.** For each separating metric, a per-modality threshold, with the rule used to place it
   (for example the geometric mean of worst positive and best negative). Say whether each probe (q1, q2) would pass
   it. This is a proposal for review, not a decision.
4. **D5.** K0's op error vs FP32 on real points against the probe and negative deltas. Say whether the BF16
   reference error is "comparable to candidate deltas".
5. Every per-step table (M2) and per-point table (M4), the M1 table, and the cost of every run.
6. The layout pin result and the zero-floor result.
7. Patches, scripts and `results.json`.

## 5. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
    `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store under
    `~/.config/enginetailor/minimax-h3-baselines/`;
  - the oracle store `~/Research/minimax-h3-oracle/`, which is read-only.
- Restore `vendor/h3c` to the dispatch base before handoff.
- **GPU lock** for every GPU process: `runner.run_cell` or `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- …`.
  Footprint ≤ 84 GB. Never run beside another model process. Queue behind the judge service; never kill anything.
- No schedule knobs, except `--layers 46` as control n9 only.
- Diagnostic stderr: one `h3 diag:` line per process. Never print error, failed, cannot, fatal or abort.
- No package installs. Do not push remote refs. No sudo. Never print credentials.
- At the end, delete the prepared sets, large dumps and per-run frame directories, but keep the PNGs, every JSON and
  a sha256 manifest of what was deleted.

## 6. Skills

Load and cite:
- `skills/enginetailor-acceptance/SKILL.md` (§3 broken candidate vs miscalibrated bar; §4 two bounds for continuous
  outputs);
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`;
- `skills/metal-profile-report/SKILL.md`;
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query 'quantized attention error calibration' --limit 5`.
  Cite the page ids.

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

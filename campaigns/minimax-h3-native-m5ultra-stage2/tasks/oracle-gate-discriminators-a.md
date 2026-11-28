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
benchmark_command: "python runs/oracle-gate-discriminators-a/run_controls.py --cell m4-water-107 --steps 0,6,13,19 --out runs/oracle-gate-discriminators-a/runs"
benchmark_repeats: 3
noise_budget: "deterministic teacher-forced measurement (byte-exact zero floor and G2a reproduction checks); no latency claim; the decision quantities are fixed in evidence/G-DECISION-RULE-20261128.md"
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
win_bar: "Read-only measurement (archive_only, verdict STOP, no judge request, no candidate). Decision anchor applied by the manager exactly as pre-registered in campaigns/minimax-h3-native-m5ultra-stage2/evidence/G-DECISION-RULE-20261128.md: per modality, C1 N >= 3 x P (registered per-tensor int8 harm anchor vs the attention-side positive band p6/r0/hm) and C2 K <= sqrt(P x N) (real K2 numerics); phase G continues to p362 only if C1 and C2 hold on both video and audio and the owner withdraws the single-block gain controls as negatives, otherwise phase G STOPs. GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra-stage2/evidence/oracle-gate-calibration-a/REVIEW-opus-20261128.md (M2 int8-set separation audio 7.55x / video 2.56x; attention-side positive p6 never measured; candidate proxy q1 2.39x over the audio bar with pessimistic scales); campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/worker-RESULT.md (attention 61.8% of m4, 84.3% of p362)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 300
---

# TASK oracle-gate-discriminators-a: the two measurements that decide phase G — the attention-side positive and the real int8-QK numerics, on m4

**Read-only measurement.** `change_class: measurement`, `integration_policy: archive_only`, flow `rlar`: a flash
actor, with an opus-high reviewer.
- Diagnostic patches and scripts live under `runs/oracle-gate-discriminators-a/`. Nothing is committed. Restore the
  vendored tree to the dispatch base before handoff.
- **Do not request any judge trial.**
- **Apply no threshold and classify no control.** The decision rule is fixed in advance in
  `campaigns/minimax-h3-native-m5ultra-stage2/evidence/G-DECISION-RULE-20261128.md`. You report the numbers it
  names, exactly as defined there; the manager applies the rule.

**Done only when:**
1. the deliverables in §3 exist;
2. `RESULT.md` exists at the worktree root, with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`, `direction_id: oracle-gate-calibration`), and ends with `TASK-DONE oracle-gate-discriminators-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug oracle-gate-discriminators-a` prints `HANDOFF READY`.

**Hard time box: 300 min.** Write a complete RESULT for parts A and B by dispatch + 200 min. Part C is best-effort.

## 0. Read first

- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/G-DECISION-RULE-20261128.md`: the statistic, the controls
  and the rule.
- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/oracle-gate-calibration-a/REVIEW-opus-20261128.md`: why these
  measurements, especially §a, §b, §c, §e and §f.
- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/oracle-gate-calibration-a/worker-RESULT.md`: the G2a
  instrument (§1) and its numbers.
- The G2a instrument patch, scripts and results under `.../oracle-gate-calibration-a/{patches,scripts,results}/`.
  Start from `patches/g2a-instrument.patch`, not the superseded qsmooth patch.
- `campaigns/minimax-h3-native-m5ultra-stage2/evidence/attn-kernel-substrate-a/`, for K1 (`kernels/attn_nax.metal`,
  `kernels/attn_dispatch.m`) and the op harness (`harness/`). G2a's head-major engine-comparison fix
  (`--engine-head-major`) is described in its RESULT §3. Re-apply it to your copy of the harness.

**Inputs.**
- The stock m4 trajectory and stock dumps are in the read-only oracle store, `~/Research/minimax-h3-oracle/v1/stock/m4-water-107/dumps/`.
- Teacher-force on `in-k`, with `H3_DIAG_TF_STEPS=0,6,13,19`.
- Gate the instrument on a byte-exact zero floor first: stock must reproduce `out-k` byte for byte.

**Worker-host facts.**
- **Paths.** Every `H3_DIAG_*` path must be **absolute**, because relative paths resolve against the build tree and
  fail with "tf dump miss".
- **`/bin/ps`.** Before the first `runner.run_cell`, run
  `sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a"); import ps_shim; ps_shim.install()`.
- **Long runs.** A foreground command is capped at about 600 s. Launch every 20-step M1 run and any long sweep
  **detached** (for example `nohup … > log 2>&1 &`), then poll its log. Never leave two model processes running at
  once; `runner.run_cell` holds `/tmp/enginetailor-metal.lock`.
- **Writes** outside the worktree and `/tmp` are denied.
- **Smoke.** `python -m enginetailor.smoke` fails in this venv (no torch; pre-existing). The lane smoke
  `python -m enginetailor.models.minimax_h3.smoke` must pass.

## 1. Instrument additions (env-gated, off by default, on top of the G2a patch)

1. **`H3_DIAG_ATTN_MODE=r0`.** The G2a host round trip (read Q/K/V back after a submit, write them row-major into
   scratch, tell the SDPA to read row-major) with **no quantization**. If it is byte-identical to stock, say so.
2. **`H3_DIAG_ATTN_MODE=k1`: the faithful BF16 flash attention (p6).**
   - Preferred: link the substrate's K1 (`attn_nax_bf16`) at the DiT SDPA call site, through its `attn_dispatch.m`,
     honouring the engine's head-major input and output flags.
   - Fallback, if K1 cannot be linked and verified within 60 min: an explicit MPSGraph per-head BF16 Q·K^T →
     FP32 `softMax` → cast to BF16 → BF16 matmul with V.
   - Record which one ran. Run the op harness once on one dump point to show it matches K0 to the BF16 class
     (rel-L2 vs FP32 within ±1e-4 of K0's).
3. **`H3_DIAG_ATTN_MODE=k2f`: the real K2 numerics.**
   - Smooth K only: for each head and channel, subtract the mean over tokens.
   - Then symmetric int8 per (head, 64-token block) for Q and for K, with scale = amax/127, round half away from
     zero, clamp to ±127.
   - Dequantize to **FP32**, compute the SDPA in **FP32**, and cast the output to BF16 at the same site. This is
     route-matched to R_attn (`fp32`), so the excess isolates the QK quantization.
   - Define the block boundaries exactly as the substrate's K2 kernel does (`kernels/attn_nax.metal`), and cite the
     lines.
4. **`H3_DISABLE_HEAD_MAJOR_SDPA=1` (hm).** This is an existing engine switch (`h3_gpu.m:3900`); no patch is needed.

## 2. Runs

**A. M2, teacher-forced at k ∈ {0, 6, 13, 19} on the stock m4 inputs.** Run these first, in this order:

| id | control | why |
|---|---|---|
| z0 | stock | zero floor (byte-exact vs the store) |
| R_attn | `fp32` | reference; must reproduce G2a's d(stock, R_attn) per step |
| n1 | `qdq-tensor8` | harm anchor; must reproduce G2a: video 8.088e-2, audio 1.337e-1 |
| p6 | `k1` | attention-side positive |
| r0 | `r0` | attention-side positive / route identity |
| hm | `H3_DISABLE_HEAD_MAJOR_SDPA=1` | attention-side positive / route identity |
| k2f | `k2f` | candidate numerics |
| q1 | `qdq-block8` | must reproduce G2a |
| g0 | `H3_DIAG_TF_PERTURB=25:1.0001` | floor probe (reported only) |

**For each control, report:**
- the per-step and max-over-4 excess against R_attn, per modality;
- the same against R_gemm (the G1 oracle store's `out-k` is **not** a teacher-forced R_gemm. Use G2a's
  teacher-forced R_gemm outputs if they survive; otherwise state that the R_gemm column is not measured. It is not in
  the rule);
- raw d(c, stock) and d(c, R_attn).

**Then compute and print the rule's quantities verbatim from `G-DECISION-RULE-20261128.md`, per modality:**
- P_m, with each member's value;
- N_m;
- K_m;
- 3·P_m;
- √(P_m·N_m);
- C1 and C2 as true/false.

Do not interpret beyond that.

**B. M4 bridge (op level).**
1. Re-dump the 9 stock points: steps {0, 6, 19} × blocks {2, 25, 47}. Verify the G2a layout pin byte-exact on each.
2. Through K0 in the harness, run the **QDQ emulations** n1, q1 and k2f. For k2f, use FP32 SDPA as in the engine
   mode.
3. Report m4 per point, and **split by sequence segment**: text/condition rows, video rows and audio rows. Take the
   segment boundaries from `h3_dit.c` (packed sequence, about lines 316–379) and cite them.
4. Report the emulation-vs-kernel agreement for N1 and K2 on the same points.

**C. Best effort, detached.**
- M1, free-running at production length (20 steps, full m4), for n1 and k2f.
- For each, report frames PSNR against stock (frozen capture) and against the G1 oracle frames (min, median, first,
  middle, last).
- Report PCM rel-L2 against stock, against the oracle, and the stock-vs-oracle PCM distance itself (G1 never reported
  it).
- Save **PNG** first, middle and last frames for stock, n1 and k2f under `runs/oracle-gate-discriminators-a/frames/<id>/`.
  These are for the agy + Gemini visual review (D6). G2a deleted its PPMs without making PNGs.

## 3. Deliverables (RESULT, answer first)

1. **The rule table** (§2A, last step), with every input value and its source run.
2. **The reproduction checks:** zero floor, R_attn, n1 and q1 against G2a.
3. The full M2 table (A), the M4 table (B, including per-segment values), and the M1 table with PNG paths (C).
4. Which p6 implementation ran, and its op-level BF16-class check.
5. Every deviation, and what was not measured.
6. Patches, scripts, `results.json` and a sha256 manifest of anything deleted.

## 4. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
    `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store under
    `~/.config/enginetailor/minimax-h3-baselines/`;
  - the read-only oracle store;
  - the decision-rule file.
- Restore `vendor/h3c` to the dispatch base.
- **GPU lock** for every GPU process. Footprint ≤ 84 GB. Never run two model processes. Never kill a process you
  did not start.
- No schedule knobs.
- Diagnostic stderr: one `h3 diag:` line per process. Never print error, failed, cannot, fatal or abort.
- No package installs. Do not push remote refs. No sudo. Never print credentials.
- At the end, delete the large dumps and frame directories, but keep the PNGs, JSON, logs, patches and a sha256
  manifest of what was deleted.

## 5. Skills

Load and cite:
- `skills/enginetailor-acceptance/SKILL.md`, §3 and §4;
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`;
- `skills/metal-profile-report/SKILL.md`.

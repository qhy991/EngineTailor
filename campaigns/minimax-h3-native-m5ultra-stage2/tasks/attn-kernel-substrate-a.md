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
benchmark_command: "python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- runs/attn-kernel-substrate-a/harness/attn_bench --all"
benchmark_repeats: 3
noise_budget: "op-level timing: median of >=5 after 2 warm-ups per kernel x point under the shared lock; error vs an FP32 reference on random and real m4 activations; no end-to-end claim"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "minimax-h3-native-stage2-production-latency"
backlog_status: ELIGIBLE
floor_item: "0.5"
recipe_ids: "none"
direction_id: "nax-flash-attention-kernel"
direction_policy_version: 1
lifecycle_policy_version: 1
target_id: "minimax-h3-native-m5ultra-v1"
ecosystem_policy_version: 1
optimization_intake_path: "targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json"
optimization_intake_sha256: "972c4cc80acc72c69e9136b4f336d821b4adbe648e8b042bcc478fe5d2e8c410"
ecosystem_candidate_ids: "h3c"
win_bar: "Measurement and kernel prototyping (archive_only, verdict STOP, no judge request, no candidate). Decision anchor applied by the manager, in three parts: A1 the BF16 NAX flash kernel K1 >= 100 TF/s at N=34900 and >= 95 TF/s at N=111350 keeps O2 alive; A2 the int8-QK kernel K2 >= 1.3x the MPSGraph incumbent at both N lets O1 proceed after phase G; A3 the per-tensor int8 negative control has >= 3x the op-level FP32-referenced excess error of K2 on every real point, giving G2 a usable M4 control pair. GATE is not applicable (no candidate)"
headroom_citation: "campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/worker-RESULT.md (attention 61.8% of an m4 run and 84.3% of a p362 run; MPSGraph SDPA 100.95 TF/s at N=34900 falling to 89.5 TF/s at N=110500 of a 125 TF BF16 peak; int8 NAX GEMMs 216.4 TOPS of 236)"
budget_limit: "one bounded hmz worker task; worker_wall_minutes as declared; no self-extension"
gate_module: enginetailor.models.minimax_h3.gate_judge
gate_command: "python -m enginetailor.models.minimax_h3.gate_judge"
precision: bf16
fp8_baseline_attr: ""
worker_wall_minutes: 420
---

# TASK attn-kernel-substrate-a: NAX flash-attention kernels (BF16, int8-QK, controls) and the op-level M4 harness at production N

**Measurement and kernel prototyping, not a candidate.** `change_class: measurement`, `integration_policy: archive_only`,
flow `rlar`: a flash actor, with an opus-high reviewer who reads the diff and the numbers every round.
- You commit nothing. Kernels, host code, diagnostic patches and the harness live under `runs/attn-kernel-substrate-a/`.
  Restore the vendored tree to the dispatch base before handoff.
- **Do not request any judge trial.**

**Done only when:**
1. the deliverables in §3 exist;
2. `RESULT.md` exists **at the worktree root**, with valid front matter (`verdict: STOP`, `gate: FAIL`,
   `default_on: false`, `direction_id: nax-flash-attention-kernel`), and ends with `TASK-DONE attn-kernel-substrate-a`;
3. `git status --porcelain -- enginetailor/` is empty;
4. `python -m orchestrate.campaign.worker_handoff --slug attn-kernel-substrate-a` prints `HANDOFF READY`.

**Hard time box: 420 min.** Write a first RESULT by dispatch + 300 min, then improve it. Anything not finished is
reported as `not measured`.

## 0. Why (manager)

Read `campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/worker-RESULT.md`.

**What the census measured.**
- DiT attention is MPSGraph BF16 SDPA on head-major `[1, 56, N, 128]`, unmasked, scale 1/√128, head-major output.
  The call site is `h3_dit.c:2113` → `h3_gpu_sdpa_bf16_head_major_output`.
- It takes 61.8% of an m4 run (N = 34900) and 84.3% of a p362 run (N = 111350).
- It runs at 100.95 TF/s at m4 and falls to 89.5 TF/s (71.6% of the 125 TF BF16 peak) at N = 110500.
- The int8 NAX GEMMs in `h3_shaders.metal` run at 216 TOPS (91.7% of 236).

**What stage 2 needs from this task:**
- **O1 (int8 attention).** int8 QK^T with BF16 PV is ≈ −14% of m4 and ≈ −28% of p362; with int8 PV too, ≈ −30%
  and ≈ −47%. MPSGraph cannot run int8, so O1 needs a custom NAX flash kernel.
- **O2 (BF16 flash).** It helps only if a custom kernel beats 101 TF/s at N = 34.9k (m4 is the admission screen) and
  holds its rate to N = 111k.
- **Phase G (oracle-referenced gate)** needs exactly these kernels as **controls**:
  - a BF16 flash attention (positive);
  - per-tensor int8 QK, and 6-bit and 4-bit QK (negatives);
  - an **op-level metric M4** with an FP32 reference on real production-N activations.

No kernel ships from this task. Its numbers decide whether O1/O2 are pursued and give G2 its controls.

## 1. Inputs

1. **Real activations.** Use a free-running oracle run.
   - The oracle is byte-deterministic (`campaigns/minimax-h3-native-m5ultra-stage2/evidence/oracle-gate-determinism-a/worker-RESULT.md`),
     so its own run *is* the oracle trajectory. No teacher forcing is needed.
   - Add a diagnostic knob `H3_DIAG_QKV_DUMP=<dir>` with a step/block selector, in a patch on `h3_dit.c`. It writes
     the exact Q, K, V tensors after `h3_gpu_grouped_qkv_linear_rope_bf16` (post-norm, post-RoPE) as BF16 bit
     patterns, plus the SDPA output, at the attention call site. Under the oracle flags that site is
     `h3_gpu_sdpa_bf16` (`h3_dit.c:~2280`); under stock it is `h3_gpu_sdpa_bf16_head_major_output` (`~2275`). The
     G1 RESULT §8.4 lists exactly what to dump. Record each tensor's layout.
   - Points: steps {0, 10, 19} × blocks {2, 25, 47}, from one `m4-water-107` run with the oracle flags
     (`--use-slower-bf16-qkv --use-slower-bf16-attention-output --use-slower-bf16-mlp`, `H3_CPU_SAMPLER=1`). Also set
     `H3_DIAG_TF_DUMP` (stage-1 `diag-tf.patch`).
   - **Cross-check** that the run's `in-{0,10,19}.v` files have the sha256 listed for `m4-water-107` in
     `campaigns/minimax-h3-native-m5ultra-stage2/evidence/oracle-gate-determinism-a/oracle-manifest.json`. That proves
     the dumped activations are on the frozen oracle trajectory. The read-only store copy is at
     `~/Research/minimax-h3-oracle/v1/`.
   - Expect ≈ 1.5 GB per point. Keep the dumps inside your worktree, because writes elsewhere are denied.
   - Build with `python -m enginetailor.models.minimax_h3.build --out runs/attn-kernel-substrate-a/build-diag`.
   - **The oracle's attention is the same MPSGraph BF16 SDPA as stock's** (G1 RESULT §8.2). The oracle therefore does
     not reference attention precision. Only the FP32 reference below does. K0's own error against FP32 is the
     D5 reopen quantity: report it prominently.
2. **Random inputs.** BF16 from a fixed seed, at N ∈ {4358, 34900, 111350}. Scale them to match the real points'
   per-head RMS.
3. **FP32 reference.**
   - MPSGraph SDPA in FP32 on the same inputs, cast up from BF16.
   - Spot-check it against a CPU double-precision attention on 64 random query rows per point. The GPU FP32
     reference must agree to ≤ 1e-5 relative.

## 2. Kernels and harness

Write them in Metal Shading Language in the style of `h3_shaders.metal`:
- MPP `matmul2d` tensor ops under `#ifdef H3_METAL_HAS_TENSOR`;
- compiled with `MTLMathModeSafe` and `H3_METAL_HAS_TENSOR=1`, exactly as `h3_gpu.m:355-395` does.

That way they can later move into `h3_shaders.metal` unchanged.

Reference implementation: MLX's NAX attention (MIT license). Read it and port what helps:
- `/Users/infini-studio/Research/ane-venv/lib/python3.11/site-packages/mlx/include/mlx/backend/metal/kernels/steel/attn/nax.h`
- `/Users/infini-studio/Research/ane-venv/lib/python3.11/site-packages/mlx/include/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h`

Record which parts you took. Recipes to read first:
- `recipes/nax-attention-jit-with-in-kernel-bias.md`;
- `recipes/simdgroup-flash-retile-is-mma-bound.md` (use the tensor units, not simdgroup MMA);
- `recipes/g17d-cross-die-handoff-needs-coherent-device.md`;
- `recipes/metal-mpp-cooperative-operand-contract.md`;
- `recipes/attention-effective-tflops-prices-the-kernel-route.md`.

| id | kernel | role |
|---|---|---|
| K0 | MPSGraph BF16 SDPA, the incumbent (reuse `evidence/m4-kernel-census-a/sweep.m`) | baseline |
| K1 | NAX BF16 flash attention: online softmax, FP32 row max/sum and FP32 O accumulator | O2 candidate; G positive control |
| K2 | int8 QK^T on NAX (int32 accumulation) → FP32 logits, softmax in FP32, P·V in BF16 on NAX. Per-block scales: Q per (head, 64-row block); K per (head, 64-key block) **after K smoothing** (subtract each head's mean K over all tokens; this is exact for softmax because it shifts each logit row by a constant) | O1 candidate; G probe |
| K3 | K2 plus int8 P·V. P is quantized per row-block after the max is subtracted (so P ∈ [0, 1], scale 1/127); V per (head, channel) or per block | O1 stretch |
| N1 | per-tensor int8 QK: one scale per tensor, no smoothing | G negative control |
| N2 | K2's blocking with QK clamped to 6-bit (±31) and 4-bit (±7) | G negative controls |

**Harness** (`runs/attn-kernel-substrate-a/harness/`, ObjC + Metal, built with `clang`):
- Run it only under `python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- <cmd>`.
- **Timing.** `MTLCommandBuffer.GPUStartTime` reads 0 on this device (census §1b). Time the wall clock around
  `commit` → `waitUntilCompleted` on an idle queue: 2 warm-ups, then the median of ≥ 5.
- **External anchor.** `mx.fast.scaled_dot_product_attention` at the same shapes and dtype, run by
  `/Users/infini-studio/Research/ane-venv/bin/python` under the lock. Read-only use: install nothing.

**Per kernel × point** (3 random N and the 9 real m4 points), report:
- median ms, TF/s (4·N²·56·128 FLOPs) and speedup vs K0;
- error vs the FP32 reference: global rel-L2, max-abs, and the minimum per-row cosine;
- **K0's own error** vs FP32. M4 is the excess of a kernel's error over K0's.

## 3. Deliverables (RESULT, answer first)

1. **Answer table.** For K1, K2, K3, N1 and N2, at N = 34900 and 111350:
   - TF/s, and speedup vs K0;
   - M4 = error vs FP32 minus K0's error, as max over the real points (rel-L2 and max-abs);
   - the ratio of N1's M4 to K2's M4.
2. The full timing table and the full error table, including the 9 real points and the MLX anchor.
3. Files:
   - `kernels/attn_nax.metal`, the kernels;
   - `kernels/attn_dispatch.m`, host functions with the signature and tensor conventions of
     `h3_gpu_sdpa_bf16_head_major_output`, ready to paste into `h3_gpu.m`;
   - `diag-qkv.patch`;
   - the harness;
   - `results.json`.
4. **Correctness evidence for every kernel.** No NaN or Inf at any point, the K1-vs-FP32 error on real points, and
   the attention-output dtype and layout identical to the incumbent.
5. **Against the manager's anchors** (report, do not decide):
   - **A1.** K1 ≥ 100 TF/s at N = 34900 and ≥ 95 at 111350.
   - **A2.** K2 ≥ 1.3× K0 at both N.
   - **A3.** N1's M4 ≥ 3× K2's M4 on every real point.

## 4. Boundaries

- **Never edit:**
  - `enginetailor/models/minimax_h3/*.py`, `testdata/`, `vendor/VENDOR.md`, `vendor/h3c/Makefile`,
    `vendor/h3c/tests/`;
  - `orchestrate/minimax_h3_judge.py`, the judge config, the reference store under
    `~/.config/enginetailor/minimax-h3-baselines/`;
  - the oracle store `~/Research/minimax-h3-oracle/`, which is read-only.
- **Worker confinement** denies writes outside your worktree and `/tmp` (G1 RESULT §8.1). Keep every artifact under
  `runs/attn-kernel-substrate-a/`. If a read path (for example the MLX headers or the venv) is denied, say so and
  skip that item. The MLX anchor is optional.
- Restore `vendor/h3c` to the dispatch base before handoff.
- **Worker-host facts** (census §7): `/bin/ps` cannot be executed here, so before any `runner.run_cell` call do
  `sys.path.insert(0, "/Users/infini-studio/Research/EngineTailor-internal/campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a"); import ps_shim; ps_shim.install()`.
  Call `runner.run_cell` directly for `m4-water-107`. `python -m enginetailor.smoke` fails in this venv (no torch,
  pre-existing). The lane smoke `python -m enginetailor.models.minimax_h3.smoke` must pass.
- **GPU lock** for every GPU program. Footprint ≤ 84 GB. Never run beside another model process. The judge
  service may be running long admission trials, so queue behind the lock and do not kill anything.
- The future vendored code must not create processes or use dynamic loading. Kernels and host code use
  only Metal/MPP APIs already used in `h3_gpu.m`; no `dlopen`, ObjC reflection or `##` token pasting.
- No package installs. Do not push remote refs. No sudo. Never print credentials.
- At the end, delete the activation dumps (keep a manifest with sha256) and the diag build's prepared set.

## 5. Skills

Load and cite:
- `skills/metal-profile-report/SKILL.md`, with `~/.claude/skills/metal-profile-report/references/m5-neural-accelerators.md`;
- `skills/enginetailor-engine-design/SKILL.md`;
- `skills/enginetailor-acceptance/SKILL.md` (continuous-output relerr; what makes a control);
- `skills/enginetailor-measurement-design/SKILL.md`, with `references/metal.md`;
- the Metal KernelWiki: `$ENGINETAILOR_METAL_KERNELWIKI/mwiki query 'NAX flash attention matmul2d online softmax' --limit 5`
  and `mwiki query 'int8 attention per-block scale smoothing' --limit 5`. Cite the page ids.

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

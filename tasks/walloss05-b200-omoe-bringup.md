---
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: WALLOSS05-B200-OMOE
backlog_status: ELIGIBLE
model: wall-oss-0.5 revision b7dc23a82dbf70a65859c9fdd596703234597028
hardware: 1x NVIDIA B200 sm_100
workload: B=1, two 448x448 cameras, action H=32 D=26, 10 flow steps, BF16
primary_metric: e2e_action_chunk_ms
metric_direction: lower
benchmark_command: python -m omoe.bench_walloss
benchmark_repeats: 5
noise_budget: 2% or 2 ms
win_bar: "ENABLE = exact checkpoint load + family gate PASS + median5 baseline + stage/kernel profile; stretch WIN = correctness-gated >=5% e2e_action_chunk_ms improvement over the frozen eager anchor"
headroom_citation: "new family bring-up: no OMoE tip exists; 36 action layers x 10 fixed steps imply about 253.7 GFLOP and at least 7.93 GB BF16 weight traffic plus many launches; profile must separate launch, thin-GEMM, and HBM headroom"
budget_limit: "one worker, <=8h wall, <=3 optimization candidates; finish ENABLE before any stretch optimization"
gate_module: omoe.gate_walloss
gate_command: python -m omoe.gate_walloss
precision: bf16
fp8_baseline_attr: ""
recipe_ids: iterative-denoise-graph-replay, fused-expert-glue-kernel-count-floor-sm87, adarms-modulation-table-precompute, per-call-orchestration-cache-fixed-contract, sdpa-relerr-acceptance-bar-vla
change_class: protected_infrastructure
source_change_paths: omoe/model_walloss.py, omoe/walloss_runtime.py, omoe/loader_walloss.py, omoe/gate_walloss.py, omoe/bench_walloss.py, omoe/profile_walloss.py, orchestrate/guard.py, orchestrate/gate_registry.py
integration_policy: owner_review
---

# TASK: Bring up and profile Wall-OSS-0.5 inside OMoE on B200

**Slug:** `walloss05-b200-omoe-bringup`
**Role:** new VLA-family substrate + correctness oracle + B200 baseline/profile, followed by at most one cheap profile-driven optimization
**Hardware lease:** exactly one NVIDIA B200 (`CUDA_VISIBLE_DEVICES` from dispatch)
**Weights:** `$ANE_MODEL_DIR`
**Exact weight revision:** `b7dc23a82dbf70a65859c9fdd596703234597028`
**Official Wall-X source (read-only):** `$HOME/walloss/wall-x`, commit `6764e8f`
**Pinned environment:** `$HOME/walloss/conda-envs/wallx`

This is a bootstrap exception to the v2 dispatcher: `omoe.gate_walloss` cannot
already be registered before the new model family exists. Treat the declared
change class and exact source paths as binding. The branch is
`owner_review` only; do not claim automatic integration.

## 0. Architecture facts to verify, not assume

The public checkpoint describes a 4B Qwen2.5-VL VLA with:

- 36 transformer layers, BF16, hidden size 2048.
- Two deterministic token-type experts, not a learned top-k sparse router:
  VL expert `2048 -> 11008 -> 2048`; action expert
  `1024 -> 2048 -> 1024`.
- Joint attention, MLP, and norm expert paths; `mot_opt=true`.
- Fixed flow-matching action suffix: horizon 32, action dimension 26, ten
  inference timesteps.
- Two 448×448 views in the target synthetic workload.

Read the actual config and code before relying on these facts. The main
hypothesis is that the repeated action suffix has many tiny fixed-shape launches;
profiling may falsify it.

Direct safetensors inspection also establishes the per-layer action projections:
QKV `(2560,1024)`, O `(1024,2048)`, gate-up `(4096,1024)`, and down
`(1024,2048)`, each repeated 36 times. This is about 396.36M core action
parameters (792.7 MB BF16) and about 253.7 GFLOP / 7.93 GB minimum BF16 weight
traffic across ten H=32 flow steps. Treat the action path as potentially
weight-bandwidth- **and** launch-bound; a whole-36-layer resident kernel cannot
retain all weights on chip.

## 1. Deliverable and verdicts

| Verdict | Required evidence |
|---|---|
| **ENABLE** | Exact checkpoint loads; official eager oracle produces a deterministic finite `(1,32,26)` action chunk; `python -m omoe.gate_walloss` prints `GATE PASS`; `python -m omoe.gate_walloss --negative-control` prints `CONTROL PASS`; `python -m omoe.bench_walloss` reports median-of-5; stage profile separates vision/prefix from the 10-step action suffix; profile names top kernels and total/per-stage launch counts. |
| **WIN** (stretch) | ENABLE plus a candidate that passes the same gate and improves frozen-anchor `e2e_action_chunk_ms` by at least 5% outside the stated noise budget. |
| **STOP** | A real environment/checkpoint blocker or profile proves no viable >=5% lever within three candidates. Preserve measurements and state the exact unblock/reopen evidence. |

ENABLE is a successful outcome. Do not invent a “megakernel” before measuring
the actual action-suffix kernel distribution.

## 2. Frozen workload and metric

- Seed: 0 for observation, noise, and all framework RNGs.
- Batch: 1.
- Cameras: `face_view` and `right_wrist_view`, each 448×448 RGB.
- Instruction: `pick up the object`.
- Action: horizon 32, dimension 26, flow steps 10.
- Precision: checkpoint-native BF16; TF32 settings must be stated and identical.
- Attention backend: use the official runnable path and report it explicitly
  (FlashAttention or PyTorch SDPA). Do not compare different attention backends
  as if they were a candidate kernel win.
- Primary interval: one full action-chunk model invocation from already
  constructed model inputs through final GPU action output; exclude checkpoint
  load, tokenizer construction, first-time JIT, and CPU adapter setup.
- Warmup: at least 2 complete invocations; measure 5 synchronized repeats and
  report all samples, median, min/max.
- Secondary decomposition:
  1. vision + VL prefix/prefill and KV creation;
  2. action initialization;
  3. each of 10 flow steps and the aggregate action suffix;
  4. final projection/unnormalization.

The benchmark command must default to exactly this workload and emit
machine-readable JSON under `runs/walloss05-b200-omoe-bringup/` in addition to
the terminal summary.

## 3. VLA acceptance gate

Teacher-forced LLM top-1 is not applicable. Implement one-load continuous-action
acceptance:

1. **Oracle self-consistency:** run the official eager oracle twice from
   identical seeded observation/noise and verify deterministic agreement.
2. **Candidate vs oracle:** compare final normalized actions from the candidate
   against the frozen oracle. Initial acceptance bar:
   normalized L2 relative error `<=8e-3`, cosine `>=0.999`, matching shape,
   all finite. Also print max absolute error.
3. **Negative control:** deliberately skip one flow update or perturb a copied
   action-expert weight in candidate-only state; the faithful criterion must
   reject it. Never mutate the live oracle.
4. Print exactly one terminal `GATE PASS`/`GATE FAIL`. With
   `--negative-control`, print terminal `CONTROL PASS`/`CONTROL FAIL`.

The oracle is the unmodified official Wall-X eager execution. Candidate hooks
must be separate and off by default. Record the external source commit and
checkpoint revision in gate output.

## 4. Allowed source and integration boundary

The exact intended paths are:

```text
omoe/model_walloss.py
omoe/walloss_runtime.py
omoe/loader_walloss.py
omoe/gate_walloss.py
omoe/bench_walloss.py
omoe/profile_walloss.py
orchestrate/guard.py
orchestrate/gate_registry.py
```

You may add a narrowly named candidate op under `omoe/ops/walloss_*.py` or
`omoe/ops/walloss_*.cu` only if a measured stretch candidate needs it; document
the extra path in RESULT. Do not edit:

- `$HOME/walloss/wall-x`;
- checkpoint files;
- existing Qwen/Llama/Pi05 oracle, gate, bench, or loader semantics;
- stock environment/site-packages;
- unrelated OMoE files.

Register `omoe.gate_walloss` as BF16-only and add the new oracle functions to
`orchestrate/guard.py`. Because those are protected infrastructure, the manager
must independently review them before landing. Do not weaken existing guard or
registry checks.

## 5. Work sequence

1. **MEMORY:** read `PHILOSOPHY.md`, `AGENTS.md`, Pi05 VLA bring-up, the five
   declared recipes, and the profiling skill. Note which transfer conditions
   do/do not hold on B200.
2. **SMOKE:** run `python -m omoe.smoke`; verify the exact checkpoint manifest,
   Wall-X commit, Torch/CUDA/GPU CC, and attention backend.
3. **ORACLE:** create the smallest legible Wall-X adapter. Import/reuse the
   official implementation rather than copying its 3k-line model. Keep the
   reference eager path immutable.
4. **GATE:** implement self-consistency, candidate comparison, finite/shape, and
   negative-control conviction.
5. **BASELINE:** median-of-5 frozen workload, then stage profile and kernel
   launch census. Use PyTorch profiler/nsys first; use NCU only for the top
   candidate kernel if needed.
6. **HYPOTHESIS:** rank these only after evidence:
   - fixed-shape CUDA Graph capture/replay of the action suffix;
   - hoist stable per-call orchestration/allocation/casts;
   - fuse action-expert norm/RoPE/residual/SwiGLU glue;
   - an M=32-specific action projection backend, including lower-bit weights
     only if the family gate preserves the declared action-error bar;
   - persistent per-layer or per-step action megakernel.
   Standard top-k grouped-MoE routing kernels are not automatically relevant:
   Wall uses two deterministic token types and unequal expert dimensions.
7. **TRY:** at most one cheap high-confidence stretch implementation in this
   bootstrap task. Keep it only with gate PASS and repeatable median evidence.
   Otherwise leave the profile ready for a separate strict candidate task.
8. **JUDGE:** run gate, negative control, smoke, benchmark, and source diff
   review; commit worker-owned source. Leave RESULT/runs uncommitted.

## 6. Required RESULT

- Exact hardware/software/checkpoint/source manifest.
- Oracle and candidate execution paths.
- Gate numbers, including negative-control rejection.
- Five raw baseline samples and median; candidate samples if attempted.
- Stage timings, top 20 kernels, kernel launches per action step and total.
- Whether bottleneck is launch-, compute-, memory-, or framework-bound, with
  evidence.
- A ranked next-candidate table containing expected mechanism, expected scope,
  correctness risk, and explicit stop condition.
- Explicit statement that Wall-X and checkpoint files were not modified.
- Commit hash and final non-empty line:

```text
TASK-DONE walloss05-b200-omoe-bringup
```

---
slug: walloss05-b200-fixed-index-vendor-r3
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 591.2895679939538
metric_after: 166.83029499836266
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-action-megakernel
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;fused-expert-glue-kernel-count-floor-sm87=HELD;sdpa-relerr-acceptance-bar-vla=HELD
summary: "A byte-identical port of the pinned fixed-index executor into the legal vendor boundary passes local guard/smoke/gate/control, captures once and replays exactly nine postfix steps per action, and lowers same-process opposite-order median-5 latency from explicit fused_rmsnorm 591.290 to 166.830 ms (-71.79%)."
---

# Wall-OSS-0.5 B200 legal-boundary fixed-index CUDA Graph

## Verdict

**WIN.** The pinned implementation from candidate commit
`cb2e3b38848738e4e09418487e407ead35b84a07` was surgically relocated from
the forbidden `omoe/ops` path into `vendor/walloss_fixed_index/__init__.py`
without changing its payload. The runtime imports that legal boundary and
retains the previously accepted fused action RMSNorm swap around the executor.

Local acceptance passed the unchanged family gate and negative control. In a
new r3 same-process, order-balanced A/B, `fixed_index_capture` lowered the
explicit `fused_rmsnorm` median from **591.290 ms to 166.830 ms
(-71.785%)**, far beyond both the 5% WIN bar and the 11.826 ms noise
threshold. The optimized candidate is default-on. Explicit rollback is:

```text
ANE_WALLOSS_VARIANT=fused_rmsnorm
```

The local run is ready for the deterministic campaign supervisor's independent
verification and automated integration; this RESULT does not claim that the
supervisor has already merged it.

## Contract and exact target

| Item | Value |
|---|---|
| Contract | `.task-contract.json` v2, no warnings |
| Lease | `.gpu-lease` = physical GPU `1`; all CUDA processes used `CUDA_VISIBLE_DEVICES=1` |
| GPU | NVIDIA B200, `sm_100`, 191,490,555,904 bytes |
| Model | `x-square-robot/wall-oss-0.5` |
| Checkpoint path | `$HOME/walloss/models/wall-oss-0.5` |
| Checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X path | `$HOME/walloss/wall-x` (read-only) |
| Wall-X revision | `6764e8f12f320819e86d5476b3ed68fb8f45b43c` |
| Conda | `$HOME/walloss/conda-envs/wallx` |
| Python / Torch / CUDA | 3.10.20 / 2.10.0+cu128 / 12.8 |
| Workload | B=1, face + right-wrist 448×448, H=32/D=26, ten Euler updates |
| Precision | checkpoint-native BF16; matmul/cudnn TF32 both false |
| Attention | text/action PyTorch SDPA; vision FlashAttention-2 |
| Worktree base | `080245edaa0d323179cfbc8feca0cd53cf107752` |
| Worker port commit | `ff2d313d48b43c9086f21936b28758a503cef884` |
| Final source commit | `bef61a421f412ea5de335306383d7ac47741395b` |

No package was installed or upgraded. No stock `site-packages`, checkpoint, or
external Wall-X file was changed.

## Provenance and legal implementation boundary

The worker inspected the source candidate using read-only `git show`; it did
not cherry-pick the rejected commit.

| Payload | SHA-256 |
|---|---|
| `cb2e3b3:omoe/ops/walloss_fixed_index.py` | `ae13bd0c85e1ac2a60bb6d724e07528d18e562cadebba0cdab153f90b3052700` |
| `vendor/walloss_fixed_index/__init__.py` | `ae13bd0c85e1ac2a60bb6d724e07528d18e562cadebba0cdab153f90b3052700` |

The two hashes are identical. The only source paths changed from the r3 base
are the four paths authorized by the contract:

- `omoe/walloss_runtime.py`
- `vendor/walloss_fixed_index/__init__.py`
- `vendor/walloss_fixed_index/README.md`
- `tests/test_walloss_fixed_index.py`

There is no `omoe/ops/**` change and no judge, oracle, gate, benchmark,
profiler, harness, fixture, external source, or environment change.

## Capture-invalidating operation inventory

The pinned official eager suffix is not directly capturable for several
distinct reasons. The legal adapter handles them before entering the graph.

| Official operation class | Example / consequence | Fixed-index handling |
|---|---|---|
| Host truth tests and scalar extraction | `prefix_length[0].item()`, tensor `.all()`/`.any()`, `assert action_mask.any()` | Validate the frozen contract before capture; store Python boundaries and device indices |
| Initial dynamic gather | `hidden_states[ctx["flow_action_mask"]]` | Precompute contiguous device `int64` indices and use `index_select` |
| Repeated dynamic gather/scatter | `temp_inputs_embeds[action_mask] = ...`, `hidden_states[action_mask]` | Fixed action indices plus preallocated `model_inputs_static` and fixed `index_select` |
| Dynamic expert routing | per-call token-type counts, CPU group-size loop, sort/permute/recover | Fingerprinted two-expert fixed permutation/inverse and fixed unequal-width boundaries `(11008, 2048)` |
| Per-step allocation | clone/repeat/concat/mask construction and solver temporaries | Persistent entry, scratch, time, concat, model-input, velocity-padding, and output buffers |
| Lazy backend/workspace selection | first SDPA/GEMM/cuBLAS execution on capture stream | Current-stream and side-stream warmup before one capture |
| Cache rebinding | prefix cache key/value slices and fresh cache objects | Pin persistent cache tensor addresses and refresh contents with `copy_` |
| Python ODE loop | nine repeated postfix calls after the first eager update | Capture one fixed postfix step and replay it nine times with new static contents |

The adapter fails closed on model/Wall-X revision, B/H/D/step count, dtype,
shape, stride, storage offset, mask fingerprint, schedule, token-map,
expert-width, position-id, attention-mask, cache, or pointer drift.

## Entry-buffer and rebind audit

`save_noisy_action_entry` stores both the exact Python tensor that entered as
`ctx["noisy_action"]` and an independent clone of its initial contents.
Evolving graph state lives only in the persistent `x_static` buffer.

Before first replay and again in `finally`, the implementation:

1. copies the saved initial contents back into the original entry tensor;
2. restores the exact original tensor object to `ctx["noisy_action"]`;
3. never copies captured final state into the entry tensor;
4. refreshes invariant inputs and prefix-cache contents without changing
   captured data pointers.

The local two-action probe independently checked both returns:

| Check | First action | Second action |
|---|---:|---:|
| Same Python object | true | true |
| Same entry data pointer | true | true |
| Initial entry contents exact | true | true |
| Finite `(1,32,26)` | true | true |
| Versus official eager rel-L2 | `2.772578e-3` | `2.772578e-3` |
| Versus official eager cosine | `0.999996781` | `0.999996781` |

The two outputs were bit-exact with each other. The executor reported
`capture_count=1` and `replay_count=18`, exactly two complete actions × nine
postfix replays.

Artifact:
`runs/walloss05-b200-fixed-index-vendor-r3/two_replay_capture_state.json`.

## Family correctness gate

Exact command:

```text
ANE_WALLOSS_VARIANT=fixed_index_capture python -m omoe.gate_walloss
```

| Check | Value |
|---|---:|
| Oracle self-consistency | exact |
| Candidate shape / finite | `(1,32,26)` / true |
| Candidate rel-L2 | `7.173054e-4` (bar `<=8e-3`) |
| Candidate cosine | `0.999999762` (bar `>=0.999`) |
| Candidate max abs | `1.307845e-3` |
| Result | **GATE PASS** |

Exact command:

```text
ANE_WALLOSS_VARIANT=fixed_index_capture python -m omoe.gate_walloss --negative-control
```

| Check | Value |
|---|---:|
| Broken rel-L2 | `2.172822e-1` |
| Broken cosine | `0.978198886` |
| Broken max abs | `3.764390e-1` |
| Fault rejected | true |
| Result | **CONTROL PASS** |

The negative control remains on the eager body with one Euler update removed;
it does not capture a second graph.

## Same-process opposite-order A/B

One model was loaded. Each arm received two alternating warmups, followed by
five complete synchronized action measurements in `AB/BA/AB/BA/AB` order.

| Arm | Raw samples (ms) | Median | Min / max |
|---|---|---:|---:|
| `fused_rmsnorm` | `569.131, 710.622, 613.750, 571.600, 591.290` | **591.290** | 569.131 / 710.622 |
| `fixed_index_capture` | `166.830, 148.215, 174.966, 191.620, 153.677` | **166.830** | 148.215 / 191.620 |

Candidate improvement: **424.459 ms / 71.785% lower**.

- 5% threshold: candidate must be `<=561.725 ms`.
- Noise threshold: `max(2 ms, 2%) = 11.826 ms`.
- Observed delta: 424.459 ms, outside noise.
- Candidate versus fused final normalized output: rel-L2 `0`, cosine `1`,
  max abs `0`.
- Seven candidate invocations produced replay counts
  `9,18,27,36,45,54,63` while capture count stayed exactly one.

Artifact:
`runs/walloss05-b200-fixed-index-vendor-r3/ab_fused_rmsnorm_vs_fixed_index_capture.json`.

## Canonical benchmark command

The contract's exact candidate command independently produced:

| Arm | Raw samples (ms) | Median | Min / max |
|---|---|---:|---:|
| explicit `fused_rmsnorm` | `659.353, 625.146, 658.137, 694.513, 669.620` | **659.353** | 625.146 / 694.513 |
| exact `fixed_index_capture` command | `189.721, 192.463, 201.959, 178.049, 183.027` | **189.721** | 178.049 / 201.959 |

Artifacts:

- `runs/walloss05-b200-fixed-index-vendor-r3/bench_walloss_fused_rmsnorm.json`
- `runs/walloss05-b200-fixed-index-vendor-r3/bench_walloss_fixed_index_capture.json`

The paired same-process result, not this two-process comparison, is the WIN
authority.

## Independent profile and launch census

The successful profile used one model load, two alternating warmups per arm,
three alternating wall samples per arm, and one CPU+CUDA Kineto pass per arm.
CUDA kernel correlation coverage was 100%.

| Measurement | `fused_rmsnorm` | `fixed_index_capture` | Change |
|---|---:|---:|---:|
| Wall median | 683.543 ms | 161.932 ms | -76.31% |
| Summed GPU kernel busy | 85.744 ms | 74.174 ms | -13.49% |
| Wall minus busy | 597.799 ms | 87.758 ms | -85.32% |
| Wall gap share | 87.46% | 54.19% | -33.27 pp |
| Executed CUDA child kernels | 22,246 | 20,087 | -9.71% |
| Host `cudaLaunchKernel` | 20,417 | 3,726 | -81.75% |
| Host `cudaGraphLaunch` | 0 | 9 | +9 |
| `cudaLaunchKernel` API time | 132.304 ms | 25.984 ms | |
| Graph-launch API time | 0 | 19.264 ms | |
| Direct+graph launch API time | 132.304 ms | 45.248 ms | -65.80% |

The child-kernel count is execution count inside graph nodes, not host
submission count. The host API census is the launch-collapse evidence.

### Per-flow-step evidence

- Eager step 0: 15.331 ms GPU busy / 2,931 launches.
- Graph candidate step 0: 15.351 ms GPU busy / 2,931 launches.
- Eager steps 1–9: 6.764–6.780 ms GPU busy and 1,984 child launches each.
- Graph steps 1–9: 5.535–5.543 ms summed busy, 5.498–5.507 ms GPU timeline
  span, 1,764 executed child kernels, and exactly one host
  `cudaGraphLaunch` each.
- The profiled candidate action advanced replay count by exactly nine.

### Top action roles

For `fused_rmsnorm`, the largest labeled roles were:

| Role | GPU busy | Launches |
|---|---:|---:|
| Unattributed transformer/glue | 61.738 ms | 18,636 |
| Action attention core | 15.644 ms | 2,160 |
| Action O projection | 2.319 ms | 360 |
| Action MLP down | 2.287 ms | 360 |
| Action MLP gate-up | 1.818 ms | 360 |
| Action QKV | 1.681 ms | 360 |

Graph replay is opaque to CPU module labels, so the candidate profile
attributes 71.118 ms / 19,726 child kernels to the graph/unattributed region;
the eager first step still exposes attention core 2.196 ms / 216 launches and
36 calls for each QKV/O/gate-up/down role. This limitation is why graph steps
are reported by `cudaGraphLaunch` correlation rather than by CPU module label.

Artifacts:

- `runs/walloss05-b200-fixed-index-vendor-r3/profile_pair.json`
- `runs/walloss05-b200-fixed-index-vendor-r3/profile_fused_rmsnorm_trace.json`
- `runs/walloss05-b200-fixed-index-vendor-r3/profile_fixed_index_capture_trace.json`

The first profile attempt produced no measurement because protected
`_Labels._simple` erased the inspectable Wall-X prepare signature, causing an
invalid `args=` keyword. The one permitted bounded compatibility fix was
confined to the untracked evidence helper: it attaches the original
`inspect.Signature` to the temporary wrapper. No protected profiler or source
file changed; the single rerun above succeeded.

## Variants retained and verdicts

- `official_eager` — **MERGED/ENABLE:** faithful candidate seam and negative
  control; not a speedup.
- `fused_rmsnorm` — **MERGED:** prior gate-safe 8.75% glue-fusion WIN; retained
  as the explicit rollback and comparison arm.
- `cuda_graph_replay` — **REJECTED/default-off:** official dynamic Wall-X
  execution remains directly uncapturable; retained with its original
  fail-closed VERDICT.
- `fixed_index_capture` — **WIN/default-on:** legal pinned vendor adapter,
  local gate/control green, 71.785% paired e2e improvement, capture once,
  exactly nine replays per complete action.

## Recipe outcomes

- `iterative-denoise-graph-replay`: **HELD.** The frozen suffix repeats one
  fixed-shape step nine times after an eager first update. Capturing once,
  preserving persistent addresses, and replaying the same graph removed the
  dominant host/launch gap.
- `fused-expert-glue-kernel-count-floor-sm87`: **HELD.** The precise sm_87
  floor is different, but the transferable condition held: retained fused
  RMSNorm plus graph replay reduced repeated tiny-kernel cost. Profiled GPU
  busy fell 13.49% in addition to the much larger host-gap reduction.
- `sdpa-relerr-acceptance-bar-vla`: **HELD.** The continuous-output rel-L2 and
  cosine bars were not changed. The SDPA-containing reordered path passed at
  rel-L2 `7.173054e-4`, while the skipped-update control still convicted.

No new recipe is drafted: this task confirms the existing graph-replay and VLA
acceptance mechanisms without introducing a new general mechanism.

## Validation and handoff hygiene

- Editing-before smoke in the fixed conda environment: PASS.
- Worker post-port smoke: PASS.
- Manager-local post-port smoke: PASS.
- Final default-selection edit smoke: PASS.
- `pytest -q tests/test_walloss_fixed_index.py`: 29 passed.
- Pre-GPU guard on port commit: PASS.
- Final guard on `bef61a421f412ea5de335306383d7ac47741395b`: PASS.
- `git diff --check`: PASS.
- Family gate: PASS.
- Negative control: PASS.
- Same-process paired benchmark: WIN.
- Exact contract candidate benchmark: complete.
- Profile/census: complete.
- Default selection without environment: `fixed_index_capture`.
- Rollback selection with `ANE_WALLOSS_VARIANT=fused_rmsnorm`:
  `fused_rmsnorm`.
- No `.pyc` or `__pycache__` exists in RESULT/run evidence.
- RESULT and all `runs/**` evidence remain untracked for supervisor archive.

Cost from `.task-started` to final source commit and report: about 28 minutes.
One worker session, one surgical port, no algorithm pivot, one bounded
profile-helper signature compatibility fix.

TASK-DONE walloss05-b200-fixed-index-vendor-r3

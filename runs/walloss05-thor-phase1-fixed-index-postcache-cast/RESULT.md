---
slug: walloss05-thor-phase1-fixed-index-postcache-cast
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 606.6930849992787
metric_after: 340.84518600138836
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD;iterative-denoise-graph-replay=HELD;sdpa-relerr-acceptance-bar-vla=HELD
direction_id: thor-fixed-graph-ladder
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Restoring first-party post-cache BF16 Q/K/V parity lets the named SDPA suffix graph capture once and cut the quiet same-process Thor action median from 606.693 to 340.845 ms while preserving the unchanged continuous-action gate."
direction_evidence: RESULT.md,runs/walloss05-thor-phase1-fixed-index-postcache-cast/paired-ab-fixed-index-capture-sdpa.json,runs/walloss05-thor-phase1-fixed-index-postcache-cast/two-call-fixed-index-sdpa.json,runs/walloss05-thor-phase1-fixed-index-postcache-cast/bench-walloss-fixed-index-capture-sdpa.json,runs/walloss05-thor-phase1-fixed-index-postcache-cast/profile-pair.json
direction_reopen_trigger:
summary: "The repaired fixed_index_capture_sdpa path passes gate/control and lowers Thor BF16 action latency by 43.82%, so it becomes the default with fused_rmsnorm retained as rollback."
---

# RESULT — Thor post-cache dtype parity and SDPA suffix graph

## Terminal verdict

**WIN / TESTED_WIN / MEASURED_WIN.** The sole authorized source-order repair
restores the qualified Wall-X attention contract: concatenate the live FP32
prefix cache with newly projected K/V first, repeat K/V only for SDPA, then
coerce query and the complete key/value tensors together to
`qkv_proj_experts[0].weight.dtype` immediately before the selected backend.

The named `fixed_index_capture_sdpa` composition selects repeated-K/V PyTorch
SDPA in source without mutating `os.environ`. Its executor is owned separately
from explicit `fixed_index_capture_native_gqa`, so a graph captured under one
attention mode cannot be reused by the other.

The exact gate and negative control pass. The quiet same-process paired A/B
measures `606.693084999 -> 340.845186001 ms`, a `265.847898998 ms`
(`43.819174%`) reduction, outside the `12.133861700 ms` noise threshold and
well above the 5% WIN bar. The absent-environment default is therefore
`fixed_index_capture_sdpa`; explicit rollback remains
`ANE_WALLOSS_VARIANT=fused_rmsnorm`.

## Five-step decision protocol

1. **MEMORY** — Read the task contract, philosophy, campaign OBJECTIVE/PLAN,
   both prior Thor Phase-1 FAILs, accepted Thor BF16 and role-profile results,
   the B200 fixed-index result, current and pre-`dde0a13` fixed-index sources,
   qualified Wall-X `joint.py`, `recipes/INDEX.md`, relevant `EXPERIENCE.md`
   entries, and all three declared recipes. The B200 result supplied the
   boundary ladder, not a transferred Thor performance claim.
2. **EVIDENCE** — The accepted Thor profile measured `631.259164 ms` official
   wall, `323.724331 ms` GPU busy, a `307.534833 ms` (`48.717682%`) wall gap,
   and 34,578 launches. The two prior gates isolated the exact live mismatch:
   BF16 query with cache-promoted FP32 key/value. The official `joint.py` hash
   recomputed as
   `1cd777d10d0c1647db96e93bc98083661705c578b2c8d75ba9e6332fdd342982`;
   it and pre-native-GQA commit `928b33f6ed803a9eeee9e2fad5c838a205f4442f`
   both cast only after cache concatenation.
3. **HYPOTHESIS** — Restoring that exact ordering would make the retained SDPA
   postfix executable without changing arithmetic; one graph replayed for the
   nine fixed postfix updates would recover a material part of the measured
   host/launch gap.
4. **TRY** — Implemented one post-cache triplet preparation seam for both SDPA
   and explicit native GQA, added named backend compositions and mode-owned
   executors, and added CPU dtype/order/ownership tests. Smoke ran after each
   edit. No second repair, fallback, coarser graph, FP8, native-GQA
   optimization, or arithmetic kernel was attempted.
5. **JUDGE** — Gate/control, restoration/counter proof, paired A/B, canonical
   benchmark, and paired Kineto/host-API profile are all green. The paired
   result clears both pre-registered thresholds, so the candidate is default-on
   WIN rather than STOP.

## Frozen target and identities

| Item | Observed |
|---|---|
| task base | `4208abdd0f8420f9db5e890cd135685ba271bfec` |
| model | `x-square-robot/wall-oss-0.5`, revision `b7dc23a82dbf70a65859c9fdd596703234597028` |
| checkpoint config | SHA-256 `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, exactly ten flow steps, BF16 |
| container | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| execution | Linux/aarch64, network `none`, UID/GID `1000:1000`, Python `3.12.3` |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / CUDA `13.0` |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, `CUDA_VISIBLE_DEVICES=0`, BF16 supported |
| Wall-X | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| overlays | `qwen_vl_utils==0.0.11`, `torchdiffeq==0.2.5`, FlashAttention `2.7.4.post1` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode `66305/31487090` |
| campaign lease | `/tmp/ane-b200-gpu-0.lock`, device/inode `66305/3145742` |
| target math | matmul TF32 `False`, cuDNN TF32 `False` |

Every smoke, test, model, CUDA, timing, and profiling process ran as UID/GID
1000 in `ane-walloss05-thor-runtime`. Every model/GPU command held the shared
lock and followed a quiet `nvidia-smi pmon` census. The host Wall-X venv was
used only for task-control checks/handoff and was not mutated.

## Implementation and focused validation

Changed worker-owned paths:

- `vendor/walloss_fixed_index/__init__.py` — post-cache triplet parity,
  explicit attention mode, and fail-closed executor ownership;
- `omoe/walloss_runtime.py` — named SDPA/native-GQA compositions and default
  selection;
- `tests/test_walloss_fixed_index.py`,
  `tests/test_walloss_native_gqa.py`, and
  `tests/test_walloss_prepared_inputs.py` — dtype, ordering, composition,
  ownership, registry, and default checks;
- `vendor/walloss_fixed_index/README.md` — contract, verdict, and rollback.

Focused CPU tests start with BF16 new Q/K/V plus FP32 prefix K/V and prove both
backend triplets finish in projection BF16. They also prove cache concatenation
precedes SDPA K/V repetition, repetition precedes coercion, and coercion
precedes both backend calls. Existing same-dtype tensors preserve identity at
the coercion seam.

| Check | Result |
|---|---|
| pre-edit smoke | **SMOKE PASS** |
| pre-edit focused suite | **59 passed, 2 skipped** |
| final smoke | **SMOKE PASS** |
| final focused suite | **65 passed, 2 skipped** |
| Python compile | **PASS** |
| task contract integrity | **PASS (v2)** |
| oracle/judge guard | **PASS** |
| `git diff --check` | **PASS** |

The two skipped tests are the pre-existing explicit GPU-only flat-outer tests.

## Gate, control, and two-call ownership

The exact named faithful gate was run before timing and again after selecting
the default:

| Gate field | Result |
|---|---:|
| output | finite `(1,32,26)` |
| rel-L2 | `7.023949e-04` (bar `<=8e-3`) |
| cosine | `0.999999821` (bar `>=0.999`) |
| max abs | `1.542449e-03` |
| result | **GATE PASS** |

The exact negative control was also run before timing and after default
selection:

| Control field | Result |
|---|---:|
| broken rel-L2 | `2.171872e-01` |
| broken cosine | `0.978222787` |
| broken max abs | `3.774543e-01` |
| result | **CONTROL PASS** |

The separate two-call proof records:

- `capture_count=1`, `replay_count=18`, exactly nine replays per call;
- exact repeated outputs and finite `(1,32,26)`;
- original entry Python object, contents, and data pointer restored after both
  calls;
- identical graph-owned pointer snapshots across calls;
- zero calls to the native-GQA helper.

Artifact: `evidence/two-call-fixed-index-sdpa.json`.

## Same-process opposite-order A/B

One model was loaded. Each arm received two alternating warmups, followed by
five synchronized complete-action samples in AB/BA/AB/BA/AB order. No samples
were removed.

| Arm | Samples (ms) | Median | Min / max |
|---|---|---:|---:|
| `fused_rmsnorm` | `615.313396, 606.693085, 599.805268, 621.072829, 602.470703` | **606.693085** | 599.805268 / 621.072829 |
| `fixed_index_capture_sdpa` | `344.522124, 340.845186, 339.237758, 344.044405, 338.669108` | **340.845186** | 338.669108 / 344.522124 |

Improvement is **265.847899 ms / 43.819174% lower**. The exact noise threshold
is `max(2 ms, 2% * 606.693085 ms) = 12.133862 ms`; the result clears both that
threshold and the 5% bar. Final arm outputs are bit-exact: rel-L2 `0`, cosine
`1`, max abs `0`. Graph state is one capture and 63 replays, exactly
`(2 warmups + 5 samples) * 9`.

Artifact: `evidence/paired-ab-fixed-index-capture-sdpa.json`.

## Canonical benchmark

The final exact contract benchmark reports:

| Field | Value |
|---|---|
| samples | `339.133762, 340.254188, 341.182127, 340.696705, 340.584016 ms` |
| median / min / max | `340.584016 / 339.133762 / 341.182127 ms` |
| output | finite `(1,32,26)`, float32 |
| path | `fixed_index_capture_sdpa` |

Artifact: `evidence/bench-walloss-fixed-index-capture-sdpa.json`.

## Paired Kineto and host-API profile

The paired profile loaded one model, alternated two warmups per arm, measured
three synchronized wall samples per arm, then captured one Kineto trace for
each path.

| Measurement | `fused_rmsnorm` | `fixed_index_capture_sdpa` | Change |
|---|---:|---:|---:|
| wall median | 615.960583 ms | 340.127862 ms | -275.832721 ms |
| summed kernel GPU busy | 319.581587 ms | 319.350201 ms | -0.231386 ms |
| wall minus GPU busy | 296.378996 ms | 20.777661 ms | -275.601335 ms |
| wall-gap share | 48.1166% | 6.1088% | -42.0078 pp |
| executed child kernels | 30,938 | 28,377 | -2,561 |
| host kernel-launch calls | 30,938 | 5,040 | -25,898 |
| host kernel-launch API time | 151.388263 ms | 25.489482 ms | -125.898781 ms |
| host graph launches | 0 | 9 | +9 |
| host graph-launch API time | 0 | 63.871128 ms | +63.871128 ms |

The negligible GPU-busy change with a 275.6 ms wall-gap recovery confirms the
pre-registered launch/orchestration mechanism rather than an arithmetic speedup.
The candidate profile advanced the executor by exactly nine replays.

Baseline suffix steps 1–9 each execute 2,850 kernels and measure
`15.706162, 15.475318, 15.441720, 15.560720, 15.576214, 15.562642,
15.441176, 15.384635, 15.454245 ms` summed GPU busy. Candidate step 0 remains
eager at `112.321050 ms`; each graph replay executes 2,593 child kernels, with
steps 1–9 summed child busy
`15.487488, 15.493214, 15.413151, 15.342878, 15.417728, 15.393413,
15.366112, 15.421855, 15.291043 ms`.

Artifact: `evidence/profile-pair-fixed-index-sdpa/profile-pair.json`; raw
Kineto traces are retained beside it.

## Recipe outcomes and variant disposition

- `fixed-contract-vla-megagraph-ladder=HELD` — fresh Thor wall-gap evidence
  selected the smallest retained suffix boundary, and the paired profile proves
  it recovers host/launch time without materially changing GPU busy.
- `iterative-denoise-graph-replay=HELD` — the fixed nine-update suffix captured
  once, preserved stable storage, and replayed exactly nine times per action.
- `sdpa-relerr-acceptance-bar-vla=HELD` — the source-visible SDPA composition
  was judged only by the unchanged continuous-output gate and passed far inside
  the `8e-3`/`0.999` bars.

`fixed_index_capture_sdpa` is MERGED/default-on with the measured Thor verdict.
`fixed_index_capture_native_gqa` is KEPT/default-off under distinct executor
ownership and was not optimized or timed. The legacy environment-selected
`fixed_index_capture`, explicit `fused_rmsnorm` rollback, official eager path,
and every coarser graph variant remain intact. No new recipe was drafted
because the measured mechanism directly re-verifies the existing graph-replay
recipes rather than adding a distinct transferable lesson.

`RESULT.md`, `evidence/**`, and `runs/**` remain ignored/uncommitted. Only the
worker-owned source, tests, and vendor documentation are committed.

TASK-DONE walloss05-thor-phase1-fixed-index-postcache-cast

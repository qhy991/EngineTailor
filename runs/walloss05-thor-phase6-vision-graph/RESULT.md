---
slug: walloss05-thor-phase6-vision-graph
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: candidate Phase-A window_index dtype contract failure; accepted fixed_index_capture_native_gqa default untouched
metric_name: e2e_action_chunk_ms
metric_before: 292.4780550019932
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD;iterative-denoise-graph-replay=DID_NOT_HOLD
direction_id: thor-vision-graph
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The resolved Thor visual metadata path returns CUDA int64 window_index while the retained vision graph contract requires int32, so the mandatory exact Phase-A differential fails before graph construction.
direction_evidence: RESULT.md,runs/walloss05-thor-phase6-vision-graph/phase-a-failure.json
direction_reopen_trigger:
stop_reason: CORRECTNESS_FAIL
summary: The named native-GQA plus vision-graph composition is retained REJECTED and default-off after its one-shot exact Phase-A metadata contract failed before capture; no candidate gate or latency claim is admissible.
---

# RESULT — Thor native-GQA plus vision graph

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The bounded candidate implemented
the three authorized structural changes and passed smoke, focused CPU tests,
task-contract validation, and the oracle guard. Its mandatory one-shot Phase A
then failed before graph construction:

```text
VisionGraphContractError: window_index descriptor
TensorDescriptor(shape=(512,), stride=(1,), storage_offset=0,
dtype=torch.int64, device=device(type='cuda', index=0))
does not match shape=(512,), stride=(1,), offset=0,
dtype=torch.int32, device=cuda:0
```

The exact live official vision call completed, but
`materialize_static_metadata()` rejected the resolved loader output before
`run_static_vision_eager()` could execute. Therefore full output element parity
was not established. No `VisionGraphExecutor` or `CUDAGraph` was constructed.

TASK ordered protocol step 5 makes any red Phase-A item terminal and forbids a
second metadata repair. I did not cast or alter `window_index`, modify the
vision body, capture a graph, run the candidate gate/control, or time the
candidate. The absent-environment default remains the accepted
`fixed_index_capture_native_gqa` path.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`,
   campaign OBJECTIVE/PLAN and manager evidence, the accepted Phase-3 RESULT
   and paired/profile evidence, the B200 R9 EXPERIENCE entry, the retained
   vision adapter, live Wall-X `visual.forward`, loader pin logic, and both
   declared recipes. The B200 R9 vision result was used only as a transfer
   hypothesis, never as a Thor denominator.
2. **EVIDENCE** — Before editing, the current accepted Thor default passed its
   faithful gate and negative control, measured `292.478055 ms` median-of-five,
   and profiled at `297.312533 ms` wall with `273.547769 ms` summed GPU busy,
   a `23.764764 ms` / `7.993193%` wall gap, 5,040 host kernel calls, and nine
   graph launches. That left enough measured wall share to test one
   orchestration-only vision graph.
3. **HYPOTHESIS** — The retained exact-shape vision body could transfer from
   B200 to Thor after only the registered SM110 allowlist and resolved-loader
   provenance changes, preserve exact live vision results, and recover at
   least 5% e2e when composed with the unchanged accepted native-GQA action
   graph.
4. **TRY** — Extended the fail-closed public CUDA capability set to exactly
   `{(10,0),(11,0)}`; bound provenance to
   `loader_walloss._resolve_target_pin()` and required the live source under
   that resolved root; added named
   `fixed_index_capture_native_gqa_vision_graph`, which scopes official
   preparation through the retained vision graph and then invokes the
   unchanged explicit native-GQA suffix composition. Added focused structural
   tests. No action graph, cache, dtype, attention, precision, arithmetic,
   package, image, overlay, external checkout, oracle, gate, benchmark, or
   profile semantics changed.
5. **JUDGE** — The pre-capture exact differential encountered live
   `window_index=torch.int64` against the retained `torch.int32` descriptor.
   This falsifies the prerequisite that the retained fixed graph contract
   matches the resolved Thor source. TASK policy determines FAIL before any
   gate or performance result can be admissible.

## Frozen target and provenance

| Item | Observed |
|---|---|
| task base | `4ae2e8a7113297e13d6034dde7d4d17cfa4e5676` |
| worker commit | `fcdf9bbb4f65b93915a6446baac236c61a9603d9` |
| model | `x-square-robot/wall-oss-0.5`, revision `b7dc23a82dbf70a65859c9fdd596703234597028` |
| checkpoint config | SHA-256 `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` |
| checkpoint weights | SHA-256 `37f8f327d3f9c27f056ed078db43c0e39b8caf3df0dc0163cdb8cf92c167968a` |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, exactly ten flow steps, BF16 |
| container | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| execution | Linux/aarch64, UID/GID `1000:1000`, Python `/usr/bin/python` 3.12.3 |
| Torch / CUDA / cuDNN | `2.9.0a0+50eac811a6.nv25.09` / CUDA `13.0` / cuDNN `91300` |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, `CUDA_VISIBLE_DEVICES=0`, BF16 supported |
| Wall-X | root `/mnt/users/external-owner/wall-x`, commit `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| Wall-X runtime tree | SHA-256 `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` |
| live visual source | `wall_x/model/qact/qwen2_5/modeling_qwen2_5_vl.py`, SHA-256 `7301ac9261af4dbccdc891da1273ddb9d41b53ac276016992f0d51f499b0a9ab` |
| overlays | `qwen_vl_utils==0.0.11`, `torchdiffeq==0.2.5`, FlashAttention `2.7.4.post1` |
| target math | matmul TF32 `False`, cuDNN TF32 `False` after `configure_runtime()` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode `66305:31487090` |
| campaign lock | `/tmp/ane-b200-gpu-0.lock`, device/inode `66305:3145742` |

Every required smoke, test, model, CUDA, timing, profile, and Phase-A command
ran as UID/GID 1000 inside `ane-walloss05-thor-runtime` with the qualified HOME,
worktree-first `PYTHONPATH`, model/Wall-X roots, campaign TMPDIR, and leased GPU
0. Each model/GPU command held the inode-qualified shared lock, and the
immediately preceding `nvidia-smi pmon -c 1` census was quiet.

One non-measurement inspection command,
`python -m omoe.profile_walloss --help`, was accidentally invoked on the host
before the container-only execution pattern was fixed. It stopped during
module import on missing host `flash_attn`, before model construction, GPU
access, profiling, or mutation. No reported result derives from that command.

Final worker-source SHA-256 values:

| Path | SHA-256 |
|---|---|
| `omoe/walloss_runtime.py` | `b3d7b56a925e7887e8df7949d43ece55233b97070d1d359002924fdbdcd5ed22` |
| `vendor/walloss_vision_graph/__init__.py` | `78b1877fc0d6c1022bf2d6cf1574a10642f48eff2a6809f5920d30fb6aaf936d` |
| `vendor/walloss_vision_graph/executor.py` | `f9ea2f515f00713965e67e3ae7e4e2ec91a24bf006a9dc79819273a23081cad8` |
| `tests/test_walloss_vision_graph.py` | `8c5383fcd3419a850550450bd33b2f141e421e865073eab20e032da0cfcc8fff` |
| `tests/test_walloss_fixed_index.py` | `872823450842f0c0493dec68561aaf198180a932224324444265a2d99187a79e` |
| `tests/test_walloss_native_gqa.py` | `91d5ac522d40b07434eb0ac3759603c92336ab182bd371ef4a03a5803fdcb3e0` |

## Fresh current-default saturation board

The current accepted `fixed_index_capture_native_gqa` path was measured before
any edit.

### Correctness

| Check | Fresh result |
|---|---|
| faithful gate | **GATE PASS** |
| output | finite `(1,32,26)` |
| rel-L2 | `7.048976e-04` (bar `<=8e-3`) |
| cosine | `0.999999762` (bar `>=0.999`) |
| max-abs | `1.359820e-03` |
| negative control | **CONTROL PASS** |
| broken rel-L2 / cosine | `2.171872e-01` / `0.978222787` |

### Exact median-of-five benchmark

```text
samples_ms = [
  292.64604399941163,
  293.6136130010709,
  292.4780550019932,
  291.02214399608783,
  292.2489830016275
]
median = 292.4780550019932 ms
min    = 291.02214399608783 ms
max    = 293.6136130010709 ms
```

The output was finite float32 `(1,32,26)`. The external 70--72 ms class is
`220.478055--222.478055 ms` below this result, or about
`4.062x--4.178x` faster. That is only a distance marker: the external system
does not share this harness contract, so no parity or product-speed claim is
made.

### Kineto and host-API profile

| Quantity | Fresh current-default result |
|---|---:|
| synchronized wall samples | `300.113454`, `297.140308`, `297.312533` ms |
| synchronized wall median | `297.312533 ms` |
| summed child-kernel GPU busy | `273.547769 ms` |
| wall minus summed GPU busy | `23.764764 ms` |
| wall-gap share | `7.993193%` |
| executed / correlated child kernels | `26,109 / 26,109` |
| host kernel-launch calls | `5,040` |
| host kernel-launch API time | `26.733643 ms` |
| graph-launch calls | `9` |
| graph-launch API time | `32.455687 ms` |
| profiled action replays | `9` (`45 -> 54`) |

Top kernel groups by summed GPU busy:

| Kernel group | GPU ms | Launches | Busy share |
|---|---:|---:|---:|
| `nvjet_tst_256x128_64x5_2x1_2cta_v_bz_TNT` | `27.652967` | 72 | `10.1090%` |
| `nvjet_tst_256x208_64x4_2x1_2cta_v_bz_TNT` | `23.498545` | 36 | `8.5903%` |
| `nvjet_tst_224x64_64x6_2x1_v_bz_TNN` | `18.094529` | 360 | `6.6148%` |
| `nvjet_tst_128x256_64x6_2x1_2cta_v_bz_bias_TNT` | `16.500873` | 96 | `6.0322%` |
| `nvjet_tst_64x32_64x16_2x1_2cta_v_bz_TNT` | `14.116904` | 720 | `5.1607%` |

Coherent role attribution covered only `4.8908%` of summed GPU busy:
`action.attention_core=8.933439 ms`, `action.mlp.gate_up=1.893714 ms`,
`action.attn.qkv_proj=1.115064 ms`, `action.mlp.down=0.722175 ms`,
`action.attn.o_proj=0.695170 ms`, and
`action.output_projection=0.019103 ms`. The remaining
`260.169104 ms / 95.1092%` was conservatively recorded as unattributed rather
than assigned to an unsupported role.

## Structural implementation and CPU validation

The retained default-off candidate has:

- an exact CUDA capability membership guard for `(10,0)` and `(11,0)`, with
  tested rejection of other capabilities;
- resolved B200 provenance when `ANE_WALLX_ROOT` is absent and resolved Thor
  provenance under the pinned Thor root, with source containment enforced;
- one source-visible named composition whose scope surrounds official
  preparation and ends before unchanged explicit native-GQA action execution;
- explicit selection tests while the accepted native-GQA default and SDPA
  rollback remain unchanged;
- a one-block `REJECTED/default-off` VERDICT documenting the terminal Phase-A
  failure.

| Check | Result |
|---|---|
| pre-edit smoke | **SMOKE PASS** |
| pre-edit focused suite | **53 passed** |
| post-implementation smoke | **SMOKE PASS** |
| post-test-edit smoke | **SMOKE PASS** |
| post-implementation focused suite | **61 passed** |
| final smoke after VERDICT update | **SMOKE PASS** |
| final focused suite | **61 passed** |
| strict task contract | **PASS (v2)** |
| oracle/judge guard before commit | **PASS** |
| oracle/judge guard on worker commit | **PASS** |
| `git diff --check` | **PASS** |

## Mandatory Phase-A failure

The single authorized live differential ran inside the pinned container and
shared lock after a quiet GPU census:

```text
flock /mnt/users/wangxiaojian/shared/thor-gpu.lock \
  python evidence/phase_a_vision.py
```

It used the exact seeded two-camera `inputs.model_inputs`, called official
`visual.forward`, then attempted to materialize the identical static metadata
for `run_static_vision_eager()`. The returned 512-element `window_index` was
contiguous CUDA `torch.int64`; the retained graph contract requires contiguous
CUDA `torch.int32`. The exception arose in `_require_descriptor()` before the
static eager body, `VisionGraphExecutor`, or graph capture.

The exact log is `evidence/phase-a-vision.log` with SHA-256
`c2bf756c2d5b4c69f23d805c7999fd5476d2e4dbd35cb5b70749ba55e92a5e84`.
The archival receipt is
`runs/walloss05-thor-phase6-vision-graph/phase-a-failure.json`. The receipt
records exit status 1, quiet pre-run `pmon`, the failed descriptor, and
`graph_capture_attempted=false`.

## Candidate acceptance and performance status

| Required downstream item | Status |
|---|---|
| exact Phase-A output/metadata parity | **FAIL — metadata dtype descriptor** |
| vision graph construction/capture | **NOT RUN — Phase-A terminal FAIL** |
| vision capture/replay counters | **NOT AVAILABLE — no graph exists** |
| candidate faithful gate | **NOT RUN — prohibited after Phase-A FAIL** |
| candidate negative control | **NOT RUN — prohibited after Phase-A FAIL** |
| stable-pointer/repeated-call proof | **NOT RUN — no admissible graph** |
| opposite-order median-of-five A/B | **NOT RUN — no admissible candidate** |
| exact candidate benchmark | **NOT RUN — WIN bar not reached** |
| paired candidate profile | **NOT RUN — WIN bar not reached** |

No candidate latency, speedup, rel-L2, cosine, capture count, replay count, or
pointer-stability claim is made. The configured gate did not print GATE PASS
because TASK policy correctly prevented it from being invoked after the
pre-capture failure.

## Residual closure inventory

- The fresh accepted benchmark is `292.478055 ms`; a 5% win would require at
  least `14.623903 ms`, and the noise threshold is
  `max(2%,2 ms)=5.849561 ms`.
- The current profile exposes `23.764764 ms / 7.993193%` wall-minus-summed-GPU
  space and 5,040 kernel plus nine graph submissions. Host API durations and
  GPU busy overlap and are not additive, so the report does not turn their sum
  into a speedup forecast.
- The transferred vision-graph direction cannot legally reach capture on this
  resolved Thor target under its fixed metadata contract. Repairing the
  metadata dtype would be the explicitly forbidden second repair.
- The GPU-busy census is dominated by unattributed work; no remaining coherent
  role has a calibrated isolated ceiling at or above the 5% e2e bar in this
  run.
- This was the campaign's final registered Thor saturation direction. Per TASK,
  no seventeenth task, alternative lever, or dispatch recommendation is
  proposed.

## Recipe outcomes and variant disposition

- `fixed-contract-vla-megagraph-ladder=HELD` — the recipe's exact live
  Phase-A rung rejected a stale fixed metadata assumption before graph capture
  or timing, exactly as intended.
- `iterative-denoise-graph-replay=DID_NOT_HOLD` — stable replay topology is
  structurally attractive, but it cannot transfer when the retained static
  metadata descriptor does not match the resolved target.

`fixed_index_capture_native_gqa_vision_graph` remains a named, fail-closed,
default-off **REJECTED** variant. The accepted
`fixed_index_capture_native_gqa`, explicit `fixed_index_capture_sdpa`, and
every prior variant remain intact. No recipe draft was added because this run
re-verifies the existing fixed-contract ladder rather than establishing a new
general mechanism.

## Cost and delivery

| Item | Count / value |
|---|---|
| worker interval | `2026-07-29T23:23:54Z` to `2026-07-29T23:44:22Z` (`20m28s`) |
| candidates implemented | 1 |
| current accepted gate / control | 1 / 1 |
| current benchmark / profile | 1 / 1 |
| exact Phase-A attempts | 1 |
| candidate gate / control | 0 / 0 |
| candidate A/B / benchmark / profile | 0 / 0 / 0 |
| candidate graph captures | 0 |
| worker source commits | 1 (`fcdf9bbb4f65b93915a6446baac236c61a9603d9`) |

The commit contains only the six authorized worker-owned source/test paths.
`RESULT.md`, `evidence/**`, and `runs/**` remain uncommitted for supervisor
archival.

TASK-DONE walloss05-thor-phase6-vision-graph

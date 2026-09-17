---
slug: walloss05-thor-phase2-flat-action-graph
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: candidate Phase-A prefix-cache dtype mismatch; accepted default untouched
metric_name: e2e_action_chunk_ms
metric_direction: lower
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=HELD;iterative-denoise-graph-replay=DID_NOT_HOLD;sdpa-relerr-acceptance-bar-vla=NOT_APPLICABLE
direction_id: thor-flat-action-graph
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The retained flat adapter materializes BF16 prefix K/V while the qualified Thor eager source returns FP32 prefix K/V, so the mandatory exact Phase-A differential fails before graph capture.
direction_evidence: RESULT.md,runs/walloss05-thor-phase2-flat-action-graph/phase-a-failure.json
direction_reopen_trigger:
summary: The named SDPA flat-action candidate is retained default-off after a pre-capture Phase-A prefix-cache dtype failure; no gate or latency claim is admissible.
---

# RESULT — Thor flat SDPA action graph

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The authorized structural candidate
was implemented and passed smoke plus focused CPU tests, but its mandatory
pre-capture Phase-A differential failed on the first required prefix-K
comparison. The candidate cache is `torch.bfloat16`; the qualified eager
source cache is `torch.float32`. The comparison used `rtol=0` and `atol=0`, so
the dtype mismatch is a hard contract failure before value comparison.

TASK policy says any red Phase-A item ends this direction as FAIL and forbids a
second dtype/cache repair. Therefore no CUDA graph was captured, and the
faithful gate, negative control, two-call replay proof, opposite-order A/B,
canonical benchmark, and paired profile were intentionally not run. The
accepted `fixed_index_capture_sdpa` default remains unchanged.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`, the
   campaign OBJECTIVE/PLAN, `manager-evidence/phase2-flat-action-next.md`, the
   accepted Phase-1 RESULT and paired/profile JSON, the exact B200 R7
   EXPERIENCE entry, `recipes/INDEX.md`, all three declared recipes, and the
   current runtime, fixed-index, native-GQA, and flat-outer sources. The B200
   R7 result was treated only as a transfer hypothesis.
2. **EVIDENCE** — The accepted Thor suffix path measured `340.127862 ms` wall,
   `319.350201 ms` summed GPU busy, and `20.777661 ms` wall gap
   (`6.108779%`) with nine graph launches. Recovering the 5% bar required at
   least `17.042259 ms`, leaving a narrow launch-only hypothesis.
3. **HYPOTHESIS** — Replacing nine suffix graph submissions with one full
   action replay would keep GPU arithmetic essentially unchanged and recover
   at least `17.042259 ms`, provided the retained full adapter remained exactly
   faithful to the qualified source.
4. **TRY** — Extended the fail-closed capability allowlist from SM100-only to
   exactly `{(10,0),(11,0)}`; added explicit SDPA selection through full and
   postfix attention; bound the named `fixed_index_flat_outer_sdpa` graph to
   `_omoe_flat_outer_executor_sdpa`, distinct from the legacy executor; and
   added CPU structural coverage. No environment mutation, native-GQA change,
   attention arithmetic change, cache cast, graph coarsening, or second repair
   was attempted.
5. **JUDGE** — Pre-edit smoke and focused tests passed. Post-edit smoke and 67
   focused tests passed, but Phase A returned pytest status 1 at
   `candidate.prefix_keys[0]` because BF16 and FP32 cache tensors cannot satisfy
   the existing exact differential. This is the task's terminal FAIL branch.

## Frozen target and identities

| Item | Observed |
|---|---|
| task base | `0b35426d5f2dd7760b4a494b6feac2b4e264e759` |
| model | `x-square-robot/wall-oss-0.5`, revision `b7dc23a82dbf70a65859c9fdd596703234597028` |
| checkpoint config | SHA-256 `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, ten flow steps, BF16 |
| container | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| execution | Linux/aarch64, UID/GID `1000:1000`, Python `3.12.3` |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / CUDA `13.0` |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, `CUDA_VISIBLE_DEVICES=0` |
| Wall-X | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| overlays | `qwen_vl_utils==0.0.11`, `torchdiffeq==0.2.5`, FlashAttention `2.7.4.post1` |
| target math | matmul TF32 `False`, cuDNN TF32 `False` after `configure_runtime()` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode `66305:31487090` |
| campaign lock | `/tmp/ane-b200-gpu-0.lock`, device/inode `66305:3145742` |

Final worker-source SHA-256 values before commit:

| Path | SHA-256 |
|---|---|
| `omoe/walloss_runtime.py` | `bd07010741488f3cf3561aedb565ac44f48c8a8c1e1280c2d649b296fb076f70` |
| `vendor/walloss_fixed_index/flat_outer.py` | `c91911858926278961b71f19f473906c7c3018458771e677c15e06bd6f6b943e` |
| `vendor/walloss_fixed_index/README.md` | `e9b9d82fc5baeae9e5e5d1fe54d2f0f20a5cfd66ececab5ce4440aea5702efa8` |
| `tests/test_walloss_flat_outer_contract.py` | `96ac18e352975a3aa422b13286b41bbf815c1579d8c85bb9bb25ae4f8bb9bdd7` |
| `tests/test_walloss_fixed_index.py` | `e463f84d9ed40cf73a47329ae9aec494d8adaf9c5889a53c35bed1268eaa18f6` |

Every Python, smoke, test, model, and CUDA process ran as UID/GID 1000 inside
`ane-walloss05-thor-runtime` with the qualified HOME, worktree-first
`PYTHONPATH`, `/mnt/models/wall-oss-0.5`, `/mnt/users/external-owner/wall-x`,
campaign TMPDIR, and leased GPU 0. The GPU census was quiet before Phase A,
and the model command held the inode-qualified shared lock.

## Structural implementation and CPU validation

The retained variant now has:

- the exact capability set `{sm_100, sm_110}` with all other capabilities
  rejected by membership, never by a device-name special case;
- an explicit SDPA mode in full attention and the imported postfix attention
  path, with repeated K/V and unchanged projection/RoPE/SDPA math;
- source-visible `fixed_index_flat_outer_sdpa` selection without reading or
  mutating `ANE_WALLOSS_NATIVE_GQA`;
- distinct legacy, explicit-SDPA, and explicit-native executor attributes;
- exactly one `CUDAGraph` constructor, one executable replay site, ten
  directly captured flow updates, and no suffix/nested graph reference.

| Check | Result |
|---|---|
| pre-edit smoke | **SMOKE PASS** |
| pre-edit focused suite | **65 passed, 2 skipped** |
| post-implementation smoke | **SMOKE PASS** |
| post-implementation focused suite | **67 passed, 2 skipped** |
| final smoke after VERDICT update | **SMOKE PASS** |
| final focused suite | **67 passed, 2 skipped** |
| `git diff --check` | **PASS** |

The two skips are the existing explicit GPU-only Phase-A and flat-graph tests;
Phase A was then invoked separately under its explicit environment gate.

## Mandatory Phase-A failure

Exact command body, run inside the pinned container and shared lock:

```text
ANE_RUN_WALLOSS_FLAT_PHASE_A=1 CUDA_VISIBLE_DEVICES=0 \
python -m pytest -q -s \
tests/test_walloss_flat_outer_contract.py::test_gpu_phase_a_full_hidden_action_all_kv_and_first_state
```

Observed terminal assertion:

```text
candidate.prefix_keys[0] versus reference.prefix_keys[0]
torch.testing.assert_close(rtol=0.0, atol=0.0)
The values for attribute 'dtype' do not match:
torch.bfloat16 != torch.float32
```

Both tensors have the pinned `(1,2,606,128)` layer-0 pre-repeat prefix shape.
The mechanism is source-visible: `_allocate_flat_prefix_cache()` allocates from
the QKV projection weight dtype (BF16), whereas the qualified eager
`past_key_values` returned FP32 on this Thor path. The failure occurred in
`run_flat_outer_phase_a_eager`; no `FlatOuterActionExecutor` or `CUDAGraph`
was constructed.

Receipt:
`runs/walloss05-thor-phase2-flat-action-graph/phase-a-failure.json`.

## Acceptance and performance status

| Required downstream item | Status |
|---|---|
| graph capture / one-replay topology | **NOT RUN — Phase-A terminal FAIL** |
| exact faithful gate | **NOT RUN — Phase-A terminal FAIL** |
| negative control | **NOT RUN — Phase-A terminal FAIL** |
| two complete candidate calls | **NOT RUN — no admissible graph** |
| opposite-order median-of-five A/B | **NOT RUN — no admissible candidate** |
| exact benchmark | **NOT RUN — WIN bar not reached** |
| paired Kineto/host profile | **NOT RUN — WIN bar not reached** |

No candidate latency, speedup, gate rel-L2/cosine, capture count, or replay
count is claimed. The accepted rollback remains explicit
`ANE_WALLOSS_VARIANT=fixed_index_capture_sdpa`, and absent-environment
selection remains that accepted Phase-1 path.

## Recipe outcomes and variant disposition

- `fixed-contract-vla-megagraph-ladder=HELD` — the recipe requires exact
  model/shape state and an output oracle before trusting graph topology. Its
  Phase-A rung rejected the transfer before capture or timing.
- `iterative-denoise-graph-replay=DID_NOT_HOLD` — fixed ten-step replay remains
  structurally applicable, but the retained full-action composition failed the
  prerequisite prefix-cache contract before a replay could exist.
- `sdpa-relerr-acceptance-bar-vla=NOT_APPLICABLE` — the continuous-output
  rel-L2/cosine gate is downstream of the stricter Phase-A contract and was
  never legally reached.

`fixed_index_flat_outer_sdpa` remains a named, runnable, default-off
**REJECTED** variant with its source VERDICT. The legacy
`fixed_index_flat_outer`, accepted `fixed_index_capture_sdpa`, explicit
native-GQA suffix composition, and every coarser graph variant remain intact.
No new recipe was drafted because this run re-verifies the existing fixed
contract ladder's pre-capture failure rule rather than establishing a distinct
transferable mechanism.

`RESULT.md` and `runs/**` remain uncommitted for supervisor archival. Only
worker-owned source, tests, and vendor documentation are committed.

TASK-DONE walloss05-thor-phase2-flat-action-graph

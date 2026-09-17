---
slug: walloss05-thor-phase1-fixed-index-sdpa-isolation
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "the explicitly isolated existing repeated-K/V SDPA path fails before graph capture because SDPA receives BF16 query with FP32 key/value; fused_rmsnorm remains the default"
metric_name: e2e_action_chunk_ms
metric_before: 610.3163700026926
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: fixed-contract-vla-megagraph-ladder=DID_NOT_HOLD;iterative-denoise-graph-replay=DID_NOT_HOLD;fused-expert-glue-kernel-count-floor-sm87=NOT_APPLICABLE
direction_id: thor-fixed-graph-ladder
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: "On the pinned Thor BF16 workload, the existing fixed_index_capture path with native GQA explicitly disabled reaches repeated-K/V PyTorch SDPA but fails before capture because query is BF16 while concatenated prefix K/V are FP32."
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: "The manager-authorized isolated SDPA exploratory gate failed on a Q/K/V dtype mismatch before graph capture, so TASK policy forbids the named composition, timing, or a default change."
---

# RESULT — Thor fixed-index suffix graph SDPA isolation

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The required pre-edit smoke and
focused structural suite passed. The one manager-authorized exploratory gate
then ran the existing `fixed_index_capture` with
`ANE_WALLOSS_NATIVE_GQA=0`, reached the repeated-K/V PyTorch-SDPA branch, and
failed before CUDA graph capture or numerical comparison:

```text
runtime failure: RuntimeError: Expected query, key, and value to have the same
dtype, but got query.dtype: c10::BFloat16 key.dtype: float and value.dtype:
float instead.
GATE FAIL — RuntimeError: Expected query, key, and value to have the same
dtype, but got query.dtype: c10::BFloat16 key.dtype: float and value.dtype:
float instead.
```

TASK ordered protocol step 2 states that this exploratory gate must pass before
adding `fixed_index_capture_sdpa`, and that any other failure is terminal
`FAIL` with no repair. Accordingly:

- no source or test file changed;
- no named composition was added;
- no negative control, two-call replay probe, paired A/B, canonical benchmark,
  or profile ran;
- no capture/replay, latency, or output-agreement result is inferred;
- the implicit and explicit `fused_rmsnorm` rollback remains unchanged.

The only tracked worker action is the required empty provenance commit
`02012e091e9f701a00897b20bb5b26c3fe4c58fc`. Its tree
`ed4a7e06f98a3e452d9541161a588f6741656fca` is identical to task base
`0a887cccc3f0de62c5296cb576060a1b9ba936f7`.

## Five-step decision protocol

1. **MEMORY** — Read `PHILOSOPHY.md`, `.task-contract.json`, `TASK.md`, the
   campaign OBJECTIVE and current PLAN, the native-GQA isolation replan, the
   failed first Thor Phase-1 RESULT, the accepted Thor BF16 RESULT, the Thor
   role profile, the accepted B200 fixed-index RESULT, commit `dde0a13`, the
   current fixed-index/native-GQA source and focused tests, and all three
   declared recipes. B200 results were used only to define the smallest
   rollback experiment; no B200 performance result was transferred to Thor.
2. **EVIDENCE** — The accepted Thor profile measures official-eager wall
   `631.259164 ms`, summed GPU busy `323.724331 ms`, a `307.534833 ms`
   (`48.717682%`) wall gap, and 34,578 launches. The accepted explicit
   `fused_rmsnorm` denominator is `610.316370 ms`. Pre-edit smoke passed and
   the four focused files passed `59` tests with only two explicit GPU-only
   flat-outer tests skipped.
3. **HYPOTHESIS** — Explicitly disabling the accidentally inherited native-GQA
   route would expose the arithmetic-preserving repeated-K/V PyTorch-SDPA
   suffix, allowing the retained fixed-index executor to capture once and
   replay exactly nine postfix updates.
4. **TRY** — After a quiet `nvidia-smi pmon` census, ran exactly one configured
   exploratory gate in the immutable dependency-closed Thor container as
   UID/GID `1000:1000`, under the shared lock, with leased
   `CUDA_VISIBLE_DEVICES=0`, `ANE_WALLOSS_VARIANT=fixed_index_capture`, and
   `ANE_WALLOSS_NATIVE_GQA=0`.
5. **JUDGE** — The configured gate printed `GATE FAIL` before capture. The
   isolated path therefore fails its mandatory prerequisite. Per the
   pre-registered protocol, the task terminates as correctness `FAIL`; a cast,
   cache conversion, fallback, native-GQA change, or second candidate would be
   an unauthorized repair.

## Fixed target and identities

| Item | Observed |
|---|---|
| model | `x-square-robot/wall-oss-0.5`, checkpoint revision `b7dc23a82dbf70a65859c9fdd596703234597028` |
| checkpoint config | `/mnt/models/wall-oss-0.5/config.json`, SHA-256 `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, exactly ten flow steps, BF16 |
| container | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| execution | Linux/aarch64, network `none`, UID/GID `1000:1000`, Python `3.12.3` |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / CUDA `13.0` |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, BF16 supported, `CUDA_VISIBLE_DEVICES=0` |
| Wall-X | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| overlays | `qwen_vl_utils==0.0.11`, `torchdiffeq==0.2.5`, FlashAttention `2.7.4.post1` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode `66305/31487090` |
| campaign lease | `/tmp/ane-b200-gpu-0.lock`, device/inode `66305/3145742` |
| target math | gate reported text/action PyTorch SDPA, vision FlashAttention-2, matmul TF32 `False`, cuDNN TF32 `False` |

Every Python, test, smoke, model, CUDA, and `nvidia-smi` command ran inside the
required container. The host venv, container, overlays, packages, image,
external Wall-X checkout, checkpoint, oracle, model wrapper, gate, benchmark,
profile, harness, fixture, task contract, locks, and campaign control plane
were not modified.

## Validation receipts

| Required item | Result |
|---|---|
| pre-edit `python -m omoe.smoke` | **SMOKE PASS** |
| fixed-index, flat-outer, native-GQA, prepared-input tests | **PASS**, `59 passed, 2 skipped` |
| pre-gate GPU census | quiet; no compute or graphics process |
| exploratory isolated-SDPA gate | **GATE FAIL** before candidate comparison |
| first blocker | BF16 query versus FP32 key/value at PyTorch SDPA |
| finite `(1,32,26)` candidate output | not produced |
| rel-L2 / cosine / max-abs | not measured |
| capture count / replay count | capture not reached |
| named `fixed_index_capture_sdpa` implementation | prohibited after red exploratory gate |
| faithful named gate / negative control | not run |
| two-call restoration / determinism | not run |
| same-process opposite-order A/B | not run |
| exact benchmark / paired profile | not run |
| source/default change | none; `fused_rmsnorm` remains default |

The source-visible mechanism is consistent with the gate error:
`_fixed_attention_forward` casts the live postfix K/V before concatenating the
persistent prefix cache. On this Thor path the resulting K/V passed to SDPA are
FP32 while query is BF16. This is a diagnosis of the observed failure, not
authorization to repair it.

## Variant disposition

- `official_eager` remains the sacred public reference seam.
- `fused_rmsnorm` remains the accepted implicit default and explicit rollback.
- `fixed_index_capture` remains explicit/default-off and unchanged.
- The inherited native-GQA route remains unchanged.
- `fixed_index_capture_sdpa` was not registered because its required
  exploratory predecessor gate was red.
- Every coarser graph and all other retained variants remain intact and
  unexecuted.

## Recipe outcomes

- `fixed-contract-vla-megagraph-ladder=DID_NOT_HOLD` — the recipe correctly
  starts at the smallest suffix boundary and stops on a red fresh gate. The
  isolated Thor SDPA stage failed before graph capture, so the ladder cannot
  advance.
- `iterative-denoise-graph-replay=DID_NOT_HOLD` — the workload remains a
  fixed-shape nine-replay suffix with measured launch headroom, but its
  arithmetic-preserving SDPA prerequisite is not executable under the live
  prefix-cache dtype contract. Capture and replay were never reached.
- `fused-expert-glue-kernel-count-floor-sm87=NOT_APPLICABLE` — arithmetic
  kernel work is forbidden in this task, and no in-graph execution occurred.

No new reusable candidate or independently tested general mechanism exists, so
no recipe draft was added. Root `RESULT.md` remains ignored and uncommitted,
and no `runs/**` artifact was committed.

TASK-DONE walloss05-thor-phase1-fixed-index-sdpa-isolation

---
slug: walloss05-thor-phase1-fixed-index-capture
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "fixed_index_capture faithful gate fails before numerical comparison in inherited native-GQA dtype validation; fused_rmsnorm default is unchanged"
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
direction_reason: "The unchanged Thor fixed_index_capture gate fails before capture or numerical comparison because its inherited default-on native-GQA branch rejects the live Q/K/V dtype contract; the TASK permits repair only for a source-visible structural fingerprint and explicitly forbids an attention swap."
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: "The unchanged smallest suffix-graph candidate failed its first faithful Thor gate in native-GQA BF16 validation before capture, so no latency claim or default change is admissible."
---

# RESULT — Wall-OSS-0.5 Thor fixed-index suffix graph

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The unchanged
`fixed_index_capture` path reached the first TASK-authorized faithful gate, but
failed before graph capture and before candidate-versus-oracle numerical
comparison:

```text
NativeGQAError: native-GQA route is pinned to BF16 Q/K/V
GATE FAIL — NativeGQAError: native-GQA route is pinned to BF16 Q/K/V
```

The gate printed the pinned checkpoint revision
`b7dc23a82dbf70a65859c9fdd596703234597028`, Thor Wall-X commit
`35831a3071ca837b10dcdd568aa9d0d2961a1546`, text/action PyTorch SDPA,
vision FlashAttention-2, and matmul/cuDNN TF32 both `False`. The immediately
preceding `nvidia-smi pmon -c 1` census was quiet.

This is not a source-visible fixed-contract fingerprint rejection. The current
fixed-index implementation imports `vendor.walloss_fixed_index.native_gqa`,
whose `enabled()` default is true and whose fail-closed runtime contract
requires BF16 Q, K, and V. One or more tensors on the live Thor path violated
that nested attention-candidate contract. Per TASK ordered protocol step 4,
the sole compatibility repair is legal only for a source-visible fingerprint
that rejects an otherwise identical frozen contract; any other failure ends
the task. The same contract also forbids an attention swap and requires the
exact configured gate environment, so `ANE_WALLOSS_NATIVE_GQA=0`, a dtype
cast, eager fallback, or altered gate command was not tried.

No negative control, paired A/B, exact benchmark, Kineto profile, default
selection edit, or latency claim is admissible after this red faithful gate.
The accepted implicit `fused_rmsnorm` default and its explicit rollback remain
unchanged.

## Five-step decision protocol

1. **MEMORY** — Read `PHILOSOPHY.md`, `.task-contract.json`, `TASK.md`, the
   campaign OBJECTIVE and current PLAN, the Phase-0 measured-FP8 skip, accepted
   Thor BF16 runtime RESULT, Thor role-profile RESULT, exact-model B200
   fixed-index RESULT, and all three declared recipes. The B200 measurements
   were used only as a decision procedure; no B200 latency or compatibility
   conclusion was transferred to Thor.
2. **EVIDENCE** — Read the `omoe-profiling` skill and selected its wall-versus-
   GPU-busy branch. Fresh archived Thor evidence reports official-eager wall
   `631.259164 ms`, summed GPU busy `323.724331 ms`, a
   `307.534833 ms` (`48.717682%`) wall gap, and 34,578 launches. The accepted
   comparison floor is explicit `fused_rmsnorm` at `610.316370 ms`.
   Pre-edit smoke passed, both focused test files passed 45/45, and a
   source-visible structural audit found no legal fingerprint mismatch.
3. **HYPOTHESIS** — The retained smallest rollback stage would preserve the
   frozen eager prefix and first Euler update, capture one fixed postfix step,
   and replay it exactly nine times, thereby attacking the measured host/
   launch gap without changing arithmetic.
4. **TRY** — Ran exactly one faithful configured gate with
   `ANE_WALLOSS_VARIANT=fixed_index_capture` as UID/GID 1000 inside the
   immutable Thor container, under the shared lock and leased
   `CUDA_VISIBLE_DEVICES=0`. The path failed in inherited native-GQA BF16
   validation before capture. No repair was authorized.
5. **JUDGE** — The configured gate is red, so the hypothesis is rejected for
   this frozen current tip. The TASK maps a gate/structural-execution failure
   to `FAIL / TESTED_FAIL / CORRECTNESS_FAIL`; speed, capture count, replay
   count, output agreement, and the WIN bar are all unmeasured rather than
   inferred.

## Frozen target and identities

| Item | Observed |
|---|---|
| task base | `e07b17d96eaf5cd2ce84a0bb33eefdc47b038b73` |
| worker commit | `fd315e31d0deec4ae0fda639adbc58a047a5879f` — empty measurement-provenance commit |
| base / worker tree | both `8765810ae87559e86ca951648cfd42a06a3d97a2` |
| tracked source diff | zero paths |
| container | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| execution | Linux/aarch64, network `none`, UID/GID `1000:1000`, `/usr/bin/python` 3.12.3 |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / CUDA 13.0 |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, BF16 supported, `CUDA_VISIBLE_DEVICES=0` |
| workload | B=1, `face_view` + `right_wrist_view`, 448×448, H=32, D=26, exactly ten flow steps, BF16 |
| Wall-X | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| checkpoint | revision `b7dc23a82dbf70a65859c9fdd596703234597028`; `config.json` SHA-256 `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` |
| Thor sidecar | SHA-256 `43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0` |
| overlays | `qwen_vl_utils==0.0.11`; `torchdiffeq==0.2.5`; FlashAttention `2.7.4.post1` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode `66305/31487090` |
| campaign lease lock | `/tmp/ane-b200-gpu-0.lock`, device/inode `66305/3145742` |
| target math | target-path matmul TF32 `False`; cuDNN TF32 `False` |

The host Wall-X venv and external checkout were not mutated. Every Python,
test, smoke, CUDA, and model command ran inside the required container. No
package, image, overlay, site-package, checkpoint, external checkout, oracle,
judge, gate, control, benchmark, profiler, fixture, harness, task contract, or
campaign control-plane file changed.

## Pre-execution structural audit

The retained adapter was audited before its first gate:

| Contract area | Positive source-visible proof |
|---|---|
| B/H/D/schedule | sidecar fixes H=32 and two 448×448 cameras; checkpoint fixes D=26, ten steps, `s=0.999`; adapter requires float32 `(1,32,26)` noise and exact 11-point `linspace(0,1)*0.999` |
| token layout | official source derives `flow_action_mask` from the action token; adapter requires one contiguous terminal 32-token suffix and fingerprints mask shape/stride/offset/content |
| expert layout | checkpoint and adapter require two experts with widths `(2048,1024)`; adapter proves expert-1 equals the action interval and pins permutation/inverse plus CPU boundaries |
| masks | official postfix builder materializes a boolean `(B,32,prefix+32)` mask with causal action rows; adapter pins shape, dtype, and content fingerprint |
| position ids | official source slices three RoPE planes at the prefix; adapter requires `(3,1,32)`, dense last dimension, non-overlap, positive strides, then clones and fingerprints the view |
| attention | loader requires text/action SDPA; adapter validates 36 layers, 16 query heads, 2 KV heads, head dimension 128, dropout 0, and exact action QKV/O shapes |
| prefix cache | official prefill returns 36 key/value pairs; adapter pins cloned persistent cache storage, checks metadata per layer, and refreshes contents with `copy_` |
| call structure | official path is prepare → eager prefill/first Euler update → postfix loop → finalize; candidate preserves prepare/finalize, executes the eager prefill/first update, and only replaces the nine postfix updates |
| stable storage | executor owns persistent state, scratch, invariant, output, and cache tensors; it snapshots every pointer and checks before/after refresh, capture, and replay |
| entry restoration | original `ctx["noisy_action"]` object and independent contents snapshot are restored immediately before replay and again in `finally` |

The audit deliberately did not rewrite
`PINNED_WALL_X_REVISION=334c8728...` merely because the qualified Thor checkout
has a different Git identity; TASK.md explicitly forbids weakening that
fail-closed structural fingerprint for this reason. No source-visible
fingerprint rejected the Thor context.

## Validation receipts

| Required item | Result |
|---|---|
| pre-edit repository smoke | **SMOKE PASS** |
| pre-edit focused fixed-index + prepared-input tests | **PASS**, 45 passed in 1.68 s |
| faithful gate | **GATE FAIL** before candidate comparison |
| first blocker | `NativeGQAError: native-GQA route is pinned to BF16 Q/K/V` |
| finite `(1,32,26)` candidate output | not produced |
| rel-L2 / cosine | not measured |
| capture count / replays | capture not reached |
| two-call restoration/determinism | not legal after red gate |
| negative control | not run after red faithful gate |
| same-process opposite-order A/B | not run |
| exact benchmark / paired profile | not run |
| source/default change | none; `fused_rmsnorm` remains implicit default |

## Variant disposition

- `official_eager` remains the sacred public reference seam.
- `fused_rmsnorm` remains the accepted implicit default and explicit rollback.
- `fixed_index_capture` remains named, runnable only by explicit variant
  selection, and default-off with its existing `VERDICT` docstring unchanged.
- `cuda_graph_replay` and every coarser fixed-index graph variant remain intact
  and were not executed.

No variant was deleted, no eager fallback was added, and no sibling graph stage
was attempted.

## Recipe outcomes

- `fixed-contract-vla-megagraph-ladder=DID_NOT_HOLD` — the recipe correctly
  required starting at the smallest graph boundary and stopping on a red fresh
  gate. On this Thor tip, that stage inherited a nested native-GQA route whose
  dtype contract failed before capture, so the ladder did not qualify.
- `iterative-denoise-graph-replay=DID_NOT_HOLD` — the fixed-shape repeated
  suffix and persistent-address design are present, but the candidate did not
  reach capture or replay. The recipe's faithful replay prerequisite therefore
  did not hold for the configured path.
- `fused-expert-glue-kernel-count-floor-sm87=NOT_APPLICABLE` — this task
  permitted no arithmetic kernel work and never reached an in-graph execution
  profile. The inherited fused RMSNorm comparison floor was retained, but the
  recipe's post-capture tiny-kernel mechanism was not tested.

No new generalizable mechanism was measured, so no recipe draft was added.
Root `RESULT.md` remains ignored/uncommitted as required; the worker commit is
an empty provenance commit and contains no report or `runs/**` evidence.

TASK-DONE walloss05-thor-phase1-fixed-index-capture

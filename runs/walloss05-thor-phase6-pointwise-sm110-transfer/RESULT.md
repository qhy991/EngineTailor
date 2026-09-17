---
slug: walloss05-thor-phase6-pointwise-sm110-transfer
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_direction: lower
sla_target: 275.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-b200-pointwise-portfolio=DID_NOT_HOLD;residual-add-norm-fusion=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=HELD
direction_id: thor-pointwise-portfolio-sm110
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: The unchanged arithmetic was bit-exact and spill-free on SM110, but its 5.513280 ms real-tensor complete-action projection was below the mandatory 5.614959 ms noise bar, so the task stopped before model integration.
direction_evidence: RESULT.md
direction_reopen_trigger: Reopen only when the same 648-seam discriminator saves more than the current 2% bar, such as fused median below 2.379409 ms at the recorded baseline, or an accepted pointwise-OFF denominator below 275.664008 ms makes the measured 5.513280 ms saving above noise.
summary: The exact B200 residual-to-next-RMSNorm arithmetic compiled correctly for SM110 but missed Thor's pre-integration projection bar and remains explicit-opt-in/default-off.
---

# RESULT — Wall-OSS pointwise portfolio SM110 transfer

## Terminal verdict

**STOP / TESTED_STOP / CEILING_BELOW_BAR.** The sole authorized candidate was
the existing B200 residual-to-next-RMSNorm arithmetic plus one
architecture-aware JIT dispatch. The CUDA/C++ arithmetic stayed byte-identical,
compiled to a cubin-only SM110 artifact, produced bit-exact real-tensor
residual and normalized outputs, and had no stack, local memory, or spills.

Its exact 648-seam CUDA-graph discriminator measured:

```text
pointwise OFF median       7.994368076 ms
pointwise ON median        2.481087923 ms
projected saving           5.513280153 ms
admission noise bar        5.614958820 ms
shortfall                  0.101678667 ms
projected relative saving  1.963782934% of the accepted 280.747941 ms tip
```

TASK step 5 requires projection strictly above `max(2%,2 ms)` before model
integration. The projection missed, so the candidate-on model gate, exact
candidate benchmark, and paired e2e A/B were intentionally not run. No
`e2e_action_chunk_ms` before→after value is claimed or inferred, and the
`275.0 ms` SLA is untested.

The final tree leaves SM110 absent-environment selection **OFF** and
`prepare()` returns `None`; explicit
`ANE_WALLOSS_POINTWISE_PORTFOLIO=0` remains the rollback. The accepted SM100
default, JIT name, target, and arithmetic are unchanged. A final explicit
pointwise-OFF faithful gate and negative control passed, so the retained tip
has no observed regression.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`,
   `AGENTS.md`, the full campaign OBJECTIVE and PLAN, both required manager
   evidence files, the accepted Thor SwiGLU RESULT, the current Thor causal
   profile, the B200 pointwise RESULT, all three declared recipes, and the
   `omoe-profiling` plus `cuda-ptx-sass-optimization` instructions and their
   metric-to-hypothesis, PTX/SASS-audit, and minimal-experiment references.
2. **EVIDENCE** — With pointwise OFF, smoke and 40 initial focused tests
   passed, then the unchanged gate/control passed. The live capture proved 72
   ungated private residual→norm seams per replay, 648 per action, with only
   expert 1 active at 32×1024 inside full-width 32×2048 tensors.
3. **HYPOTHESIS** — Compiling the exact existing arithmetic for SM110 under a
   distinct JIT identity should preserve the BF16 rounding seam, delete the
   dependency-closed full-width round trips, remain spill-free, and project
   above the current 2% e2e noise threshold.
4. **TRY** — Added only SM100/SM110 build selection and cache identity. The
   `.cu`, `.cpp`, and `.h` files were not edited. Built the exact SM110
   artifact, audited its final SASS/resources, and ran a balanced, captured
   real-tensor 648-seam OFF/ON discriminator before any candidate-on model
   execution.
5. **JUDGE** — Source reachability, arithmetic correctness, target identity,
   and low-level resource bars passed. Performance admission failed by
   `0.101679 ms`. The configured outcome is therefore STOP, with no redraw,
   alternate kernel, retuning, model integration, or downstream dispatch.

## Frozen target and runtime

| Item | Observed |
|---|---|
| dispatch base | `3edd4d4eaee3d56565eb6b7587cc49ae54b17e87` |
| worker source commit | `1e86deac` |
| model / checkpoint | `x-square-robot/wall-oss-0.5` / `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X source | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| workload | B=1, face + right-wrist 448×448, H=32, D=26, ten flow steps, BF16, TF32 off |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, only `CUDA_VISIBLE_DEVICES=0` |
| container image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| runtime | Python 3.12.3, Torch `2.9.0a0+50eac811a6.nv25.09`, CUDA 13.0, FlashAttention `2.7.4.post1` |
| fixed arm | `fixed_index_capture_native_gqa_swiglu`, layout/three compile transfers OFF |

All Python, model, CUDA build, disassembly, profiling, and GPU measurements ran
as UID/GID 1000 inside `ane-walloss05-thor-runtime`; every CUDA/model/profile
command held `/mnt/users/wangxiaojian/shared/thor-gpu.lock`. The mounted
`/mnt/users/external-owner/wall-x/.venv` was probed read-only: it contains Torch
2.12 but lacks `flash_attn`. The task's already qualified dependency-closed
container interpreter was therefore the authoritative runtime, as required by
the fixed execution boundary. No package, venv, container, overlay,
site-packages, checkpoint, or external Wall-X file was changed.

## Source reachability and ownership

Artifacts:

- `evidence/source-child-off/census.json`
- `evidence/source-child-off/pointwise-off.kineto.json`

The pre-edit imported hashes were:

| Source | SHA-256 |
|---|---|
| `pointwise_portfolio.py` | `a053e184fd1684b8dcc511cd3f53505ea7816a591537d9a7b0afe0d46d3a8fac` |
| `pointwise_portfolio.cpp` | `c48b5db18d618db7e519ae432ef4df5b90bc64e5c676c10711240b8feca19051` |
| `pointwise_portfolio.cu` | `d1e4515d5dae86be018e80311699ecd748ba435f7fce32ce9c8cb362c02b3bbc` |
| `pointwise_portfolio.h` | `875088dab8584a1c84b454c74a4f57ec90c6f03b8cfd3cdd3a7092a0c58c94a3` |
| combined CUDA/C++/header identity | `c08ac47e63749515f2270498a196bc809050d20bdb3cc8ad079253e57c830790` |

The combined arithmetic identity is unchanged after adaptation and is pinned
by the focused test.

The live postfix layout was:

| Expert | Rows | Width | Status |
|---|---:|---:|---|
| 0 | `[0:0]` | 2048 | empty |
| 1 | `[0:32]` | 1024 | all 32 postfix tokens |

Capture instrumentation observed 72 residual calls and 73 norms per replay.
All 72 residual gates were `None`; every residual and delta pointer was
distinct; and every residual output pointer was the exact input pointer of the
immediately following norm. Thus the output is private until that next norm
and the candidate's in-place overwrite is legal. Nine graph replays make
exactly `72 × 9 = 648` dependency-closed seams per complete action.

The source sequence is the same mechanism as the B200 recipe:

1. full-width BF16 residual add;
2. allocate/zero a full 32×2048 normalized buffer;
3. select and upcast the active 32×1024 slice to FP32;
4. FP32 RMS reduction/scale with FP32 weight;
5. convert normalized values to BF16;
6. copy the active result into the zero full-width buffer.

The fresh pointwise-OFF profile retained one capture and nine replays, with
2,305 graph children per replay after the accepted SwiGLU transfer. It
recorded 25,687 total kernels and `255.080878 ms` summed profiler GPU busy for
the complete profiled invocation. Its broad add/copy/fill/multiply/norm family
totals include eager step 0 and other source chains, so they are ceilings and
are not added together as pointwise headroom.

This distinguishes the candidate from `residual-add-norm-fusion`: the accepted
Thor profile's isolated 648-add pass is only `0.914102 ms`, below bar. The
pointwise candidate additionally deletes full-width zero/copy/conversion/norm
materializations, but the real-tensor discriminator—not overlapping family
totals—decides whether that larger dependency-closed mechanism transfers.

## Optimization card and minimal change

**Primary bottleneck:** repeated full-width pointwise materialization in a
tiny-grid, graph-replayed dependency chain.

**Secondary bottleneck:** fixed per-kernel/reduction cost of the SM110 fused
replacement; the exact artifact uses 40 registers/thread versus the archived
SM100 artifact's 32, though this result does not claim register count alone
caused the performance miss.

**Change:** `pointwise_portfolio.py` now maps `(10,0)` to the unchanged
`walloss_pointwise_portfolio_v1` / `sm_100` build and `(11,0)` to
`walloss_pointwise_portfolio_v1_sm110` / `sm_110`. Unsupported architectures
fail closed. SM110 stays default-off until a full task requalifies it.

**Expected signal:** exact SM110 cubin identity; BF16 residual bit identity;
FP32-weight RMSNorm parity; no `LDL`/`STL`; and more than `5.614959 ms`
complete-action projected saving.

**Observed signal:** every correctness/resource prediction held, but the
projected saving was only `5.513280 ms`.

**Decision:** keep the architecture-specific attempt runnable and explicit
opt-in as negative evidence; do not integrate it into the SM110 default and do
not run the model-level candidate ladder after the failed admission razor.

## Exact SM110 artifact and SASS audit

Artifact: `evidence/pointwise-sm110-artifact-audit.json`.

| Field | Value |
|---|---|
| extension | `walloss_pointwise_portfolio_v1_sm110` |
| target | `-gencode=arch=compute_110,code=sm_110` |
| compiler | CUDA 13.0, nvcc V13.0.88 |
| ELF | one `pointwise_portfolio.sm_110.cubin`; no PTX fallback |
| `.so` SHA-256 | `f91f59cd67692b07fb760414539a8854fc162ac5f30136cd1def0116056f8efd` |
| registers/thread | 40 |
| shared memory | 1,152 B |
| stack / local | 0 / 0 B |
| spill loads / stores | 0 / 0 |

Compact static SASS instruction table:

| Group | Count |
|---|---:|
| `LDG` / `STG` | 18 / 2 |
| `LDL` / `STL` | 0 / 0 |
| `SHFL` | 15 |
| `BAR` | 2 |
| `MUFU` | 4 |
| conversions | 17 |
| FP arithmetic | 110 |
| integer/address | 178 |
| `MOV` | 15 |

The two wide global loads are `LDG.E.ENL2.256`; both global stores are
`STG.E.ENL2.256`. The reduction contains 15 `SHFL.BFLY`, two barriers, and
two `MUFU.RSQ` plus two `MUFU.RCP`. There is no unexpected local-memory or
spill traffic.

## Real-tensor discriminator

Artifact: `evidence/real-tensor-pointwise-sm110.json`.

The discriminator first built the extension, then switched pointwise OFF and
captured one real accepted-path seam without executing the integrated
candidate. Inputs were full `(32,2048)` BF16 tensors at stride `(2048,1)`,
with an active `(32,1024)` view and contiguous `(1024,)` FP32 weight. The
producer's inactive delta tail was exactly zero and the residual/delta
storages did not alias.

Correctness:

| Check | Result |
|---|---:|
| BF16 rounded residual | bit-exact |
| normalized active slice max-abs / rel-L2 | `0.0 / 0.0` |
| normalized cosine | `0.999999881` |
| inactive normalized tail | bit-exact |
| finite | true |

Balanced graph samples, with two warmups per arm and no removal:

```text
OFF = [7.994368, 8.071616, 7.907616, 8.015520, 7.969568] ms
 ON = [2.441888, 2.446496, 2.481088, 2.484256, 2.506304] ms
order = OFF,ON,ON,OFF,OFF,ON,ON,OFF,OFF,ON
```

The projection is positive and mechanistically real, but it is below this
task's pre-registered acceptance noise floor. Per the CUDA optimization
decision rules, this is a positive-but-too-small result, not a WIN.

## Correctness authorities and final checks

Candidate-on gate status is **n/a by contract** because the pre-integration
projection failed. The final explicit pointwise-OFF rollback remained green:

```text
GATE PASS
  rel_l2 = 3.492546e-03
  cosine = 0.999993801
  shape  = (1, 32, 26)

CONTROL PASS
  broken_rel_l2 = 2.171117e-01
  broken_cosine = 0.978243649
```

Final verification:

| Check | Result |
|---|---|
| initial smoke / focused tests | PASS / 40 passed |
| final smoke / focused tests | PASS / 42 passed |
| strict v2 task contract | PASS |
| oracle/judge guard | PASS |
| final unset-SM110 default probe | disabled; `prepare() -> None` |
| explicit rollback gate / control | PASS / PASS |
| `git diff --check` | PASS |

Receipt: `evidence/final-verification.txt`.

## Recipe outcomes

- `walloss-b200-pointwise-portfolio=DID_NOT_HOLD` — its exact source
  reachability and correctness preconditions held, but the task-local
  performance admission did not: `5.513280 < 5.614959 ms`. The existing
  recipe's `transfer:` line records the SM110 falsification; no duplicate
  recipe was added.
- `residual-add-norm-fusion=NOT_APPLICABLE` — the simple add-only removable
  ceiling is `0.914102 ms` under the existing graph, far below the task bar.
  The broader pointwise chain was measured separately without adding
  overlapping family totals.
- `native-fragment-reachability-gates-fuse=HELD` — execution, not flag state,
  decided admission: live capture counted all 72 seams/replay and proved
  private pointer flow. That reachability evidence enabled the discriminator,
  whose measured projection then stopped integration.

## Variant disposition and authority

- **SM100:** remains the previously merged/default-on P3-C1 implementation,
  with the exact original JIT name, target, and arithmetic.
- **SM110:** remains **KEPT/default-off** behind
  `ANE_WALLOSS_POINTWISE_PORTFOLIO=1`. Its VERDICT docstring records the
  bit-exact `7.994368 → 2.481088 ms` discriminator and the failed noise bar.
  Explicit `=0` is rollback.
- **Reopen trigger:** rerun only after evidence predicts the same exact
  648-seam discriminator will exceed the then-current 2% bar—for example,
  fused median below `2.379409 ms` at the recorded baseline, or an accepted
  pointwise-OFF denominator below `275.664008 ms`. A reopened task must still
  run candidate gate/control, rollback, exact benchmark, paired e2e, topology,
  and artifact proof.

Prior B200 authority is limited to its archived SM100 WIN. This worker's Thor
authority is the source/projection STOP and rollback verification above. The
deterministic supervisor still owns independent guard/verification, archive,
and campaign-direction disposition. No layout or compile consumer was
self-dispatched.

TASK-DONE walloss05-thor-phase6-pointwise-sm110-transfer

---
slug: walloss05-thor-phase6-layout-glue-container-retry
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 280.7479409966618
metric_after:
metric_direction: lower
sla_target: 275.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-b200-layout-glue-tiny-grid=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: thor-layout-glue-container-retry
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact current-tip layout-OFF source census retained every identity/alias precondition, but conservative dependency-closed Q/K/V-fill plus identity-gather deletion was only 2.904047 ms versus the mandatory 5.614959 ms noise bar.
direction_evidence: RESULT.md,runs/walloss05-thor-phase6-layout-glue-container-retry/evidence/layout-off-source-child/census.json,runs/walloss05-thor-phase6-layout-glue-container-retry/evidence/layout-off-source-child/layout-off.kineto.json
direction_reopen_trigger: Reopen only when a fresh layout-OFF dependency-closed projection exceeds max(2% of the accepted denominator,2 ms), for example an accepted denominator below 145.202350 ms at the measured 2.904047 ms deletion or newly attributable deletion with no compensating materialization.
summary: Qualified-container preflight passed, but exact Thor layout-glue deletion projected below the admission razor, so candidate-on integration was not run.
---

# RESULT — Thor certified identity layout-glue container retry

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The qualified container, baseline,
source reachability, immutable routing metadata, producer lifetime, and
one-capture/nine-replay topology all passed. The exact current-tip layout-OFF
census found the intended source boundary, but its conservative
dependency-closed complete-action projection was:

```text
972 Q/K/V BF16 fills              0.872307 ms
1,314 identity long-index gathers 2.031740 ms
972 Q/K/V slice writes            0.000000 ms credit
---------------------------------------------
conservative deletion projection  2.904047 ms
registered noise bar              5.614959 ms
shortfall                         2.710912 ms
```

TASK step 4 requires that projection to exceed
`max(2% of the accepted layout-OFF denominator, 2 ms)` before candidate-on
integration. It did not. Therefore the layout-ON model gate, exact configured
candidate benchmark, balanced paired A/B, child-deletion comparison, and
`275.0 ms` SLA judgment were intentionally not run. No candidate
`e2e_action_chunk_ms` after-value or speedup is claimed or inferred.

This is a measured transfer STOP, not a correctness failure and not a
refutation of the accepted B200 default. Later Thor work must continue to pin
`ANE_WALLOSS_LAYOUT_GLUE=0` unless the concrete reopen trigger fires.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`,
   `AGENTS.md`, the complete campaign `OBJECTIVE.md` and `PLAN.md`, both
   required manager evidence files, the archived wrong-runtime layout attempt,
   accepted Thor SwiGLU archive, independently verified Thor pointwise STOP,
   current Thor causal profile, B200 layout archive, `recipes/INDEX.md`, all
   three declared recipes, and the complete `omoe-profiling` and
   `cuda-ptx-sass-optimization` skills plus their metric-to-hypothesis,
   PTX/SASS-audit, and minimal-experiment references.
2. **EVIDENCE** — The mandated container reports the pinned image, Torch
   `2.9.0a0+50eac811a6.nv25.09`, CUDA `13.0`, FlashAttention
   `2.7.4.post1`, and one NVIDIA Thor `(11,0)`. Layout OFF passed the faithful
   gate and negative control before attribution. Fresh capture evidence then
   proved expert 0 empty, expert 1 owning all 32 tokens, both maps identity,
   36 live packed QKV producers, exact source operation counts, and 2,305
   children in each of nine graph replays.
3. **HYPOTHESIS** — If the exact identity specialization could delete its
   dependency-ordered Q/K/V fills and permutation gathers for more than
   `5.614959 ms` without moving work into direct copies, cats, contiguous
   materializations, or outside-graph work, the already merged source-only
   candidate would merit candidate-on integration on Thor.
4. **TRY** — Reused the archived B200 TorchDispatch plus graph-correlation
   method. Under layout OFF, instrumented only source/capture evidence, retained
   the exact current-tip Kineto trace, and conservatively credited the fastest
   matching family children for the exact removable source count. Broad copy
   and cat time received zero credit. No product candidate, alternate layout,
   custom kernel, package, external checkout, judge, or runtime was changed.
5. **JUDGE** — `2.904047 < 5.614959 ms`. The pre-registered razor says STOP
   before candidate-on integration. No redraw, second algorithm, kernel tuning,
   compile fusion, FP8 pivot, or self-dispatch followed.

## Frozen target and runtime

| Item | Observed |
|---|---|
| dispatch base | `243c28131dc5bce7e7ca212af28f676c26f291e8` |
| worker-owned commit | `8a75ea5a493e08fa2aec6051bca68317449bc124` |
| model / checkpoint | `x-square-robot/wall-oss-0.5` / `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X source | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| workload | B=1, face + right-wrist 448×448, H=32, D=26, ten flow steps, BF16, TF32 off |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, only `CUDA_VISIBLE_DEVICES=0` |
| container image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| container runtime | Python `3.12.3`, Torch `2.9.0a0+50eac811a6.nv25.09`, CUDA `13.0`, FlashAttention `2.7.4.post1` |
| fixed arm | `fixed_index_capture_native_gqa_swiglu`; pointwise and all compile transfers OFF |
| only comparison switch | layout OFF=`0`; layout ON was not admitted |

Every task Python, test, model, profiler, Torch/CUDA probe, and GPU command ran
as UID/GID 1000 inside `ane-walloss05-thor-runtime`, with worktree-first
`PYTHONPATH`, pinned `/mnt` model and Wall-X roots, campaign `HOME`/`TMPDIR`,
GPU 0, and the shared Thor lock. The host venv was recorded only through static
filesystem metadata: Python `3.12.3`, Torch `2.12.0+cu130`, no FlashAttention.
It was never executed or imported.

The fixed wrapper and exact expanded commands/results are preserved in
`runs/walloss05-thor-phase6-layout-glue-container-retry/evidence/command-receipts.md`.

## Preflight correctness authorities

The required layout-OFF faithful gate passed before source attribution:

```text
GATE PASS — rel_l2=3.492546e-03 cosine=0.999993801 shape=(1, 32, 26)
tf32: matmul=False cudnn=False
```

The immediately following layout-OFF negative control convicted the deliberate
fault:

```text
CONTROL PASS — broken_rel_l2=2.171117e-01 broken_cosine=0.978243649
```

These are rollback/baseline authorities. Front-matter `gate: n/a` is deliberate:
the configured candidate-on gate is conditional on passing the source-deletion
admission razor, and that razor failed.

## Source, cache, and binary identity

Pre- and post-task source hashes are identical:

| Source | SHA-256 |
|---|---|
| `vendor/walloss_fixed_index/__init__.py` | `b9a1b7bf8a720e033c6255c7599c9684b2e3ecb034ed4320d5e2454307a93020` |
| `vendor/walloss_fixed_index/layout_glue.py` | `52719aea0da6ea2e8b6005377303ea2f910d9f739062d2d4fa59600c90622683` |
| `vendor/walloss_prepared_inputs/executor.py` | `71be555ee0377f2aad26c625dc12a2abdee6e329b359930ad9ce50bab79557d2` |

All three imports resolved from this worktree through `SourceFileLoader`.
Timestamp-based pyc headers matched each current source mtime and size.
`vendor/walloss_fixed_index` and `vendor/walloss_prepared_inputs` contain no
`.so`, `.cubin`, `.fatbin`, or `.ptx`.

Surviving runtime identities:

| Artifact | SHA-256 |
|---|---|
| accepted SM110 native SwiGLU `.so` | `3e082d0c7ebf16d11e417453ffed6c0c371afe4ee5a4f749682c7e28112cb6b4` |
| container `libtorch_cuda.so` | `49386d9d40e4639b8fe7b66512d1ec2a44991282927ad509a5ca9a131ad4714c` |
| container FlashAttention-2 extension | `29339977e36fe7f3ee49741344b132c351483f5453d95be9a546739993911b05` |

The candidate adds no CUDA binary, no generated artifact appeared, and the
accepted SwiGLU hash exactly matches its independently verified archive.
Therefore surviving resource/SASS identity is unchanged; no new PTX/SASS
claim or dump is warranted.

## Current-tip source reachability and cold metadata

Artifact:
`runs/walloss05-thor-phase6-layout-glue-container-retry/evidence/layout-off-source-child/census.json`  
SHA-256: `46510fb473536c783b226deb69c1de16b443ccc1a0d9351675a174a56d0116e1`

The executor's immutable cold metadata was:

| Expert | Start:end | Tokens | Hidden width |
|---|---:|---:|---:|
| 0 | `[0:0]` | 0 | 2048 |
| 1 | `[0:32]` | 32 | 1024 |

`token_map_shape=(1,32)`. Both `permutation_indices` and
`inverse_permutation_indices` were exactly `arange(32)`. The captured executor
reported `capture_count=1`; the profiled action added exactly nine replays and
the trace contained exactly nine `cudaGraphLaunch` calls.

Capture-time execution—not environment flag state—mapped:

| Source boundary | Per replay | Complete action |
|---|---:|---:|
| packed QKV producer | 36 | 324 |
| Q/K/V zero buffers | 108 | 972 |
| Q/K/V slice writes | 108 | 972 |
| `_fixed_permute` / `_fixed_unpermute` gathers | 146 | 1,314 |

The extra gather per replay relative to the B200 task's 145-count projection is
the current-tip outer identity boundary. It was measured rather than silently
reusing the B200 count.

## Shapes, consumers, and alias lifetime

For every one of the 36 captured layers:

- active expert input was BF16 `(32,1024)`, stride `(2048,1)`;
- packed QKV output was contiguous BF16 `(32,2560)`, stride `(2560,1)`;
- split views were Q `(32,2048)`, K `(32,256)`, V `(32,256)`, all stride
  `(2560,1)`, offsets `0/2048/2304`, and all shared the packed producer's
  storage;
- the packed producer remained live at all 36 Q/K rotary consumers and all 36
  V post-cache consumers.

Under layout OFF, the consumer tensors correctly no longer alias the packed
producer: Q/K/V first pass through the generic zero buffers and slice writes,
producing contiguous Q `(1,32,16,128)` and K/V `(1,32,2,128)` tensors. That
observed break is the exact materialization the identity branch proposes to
remove. The source identity branch is already covered by focused real-tensor
tests and returns the split views only after the immutable predicate succeeds;
nonidentity/partial metadata remains fail-closed.

## Graph-child proof and conservative projection

Artifact:
`runs/walloss05-thor-phase6-layout-glue-container-retry/evidence/layout-off-source-child/layout-off.kineto.json`  
SHA-256: `88d7ebe9139bfd087bdd80d1a1789a0ef2b51b5116193a55945e30287cb4d509`

The current accepted layout-OFF invocation contained 25,687 total kernels and
`249.536517 ms` summed profiler GPU busy. Each of the nine graph replays had
exactly 2,305 children; their per-replay summed child busy ranged
`9.558003..9.796534 ms`.

Relevant graph-child families:

| Family | Children / busy | Dependency-closed credit |
|---|---:|---:|
| BF16 fill | 2,286 / `2.252200 ms` | fastest exact 972 = `0.872307 ms` |
| long-index gather | 1,323 / `2.056284 ms` | fastest exact 1,314 = `2.031740 ms` |
| BF16 direct copy | 2,925 / `6.251672 ms` | `0 ms` |
| all cat kernels | 1,953 / `6.109061 ms` | `0 ms` |
| exact K/V-cat family | 648 / `2.277893 ms` | `0 ms` |

For every replay, the projection credits only the fastest matching fill and
gather children for the exact source-deletion count. This intentionally
underprices rather than overprices deletion. The broad direct-copy family is
not additive headroom: the 972 slice writes receive zero credit because a
downstream materialization may replace them. K/V cats and all outside source
families also receive zero credit.

The registered accepted layout-OFF denominator is the independently verified
candidate arm from the Thor SwiGLU archive:

```text
samples_ms = [280.285729, 281.074729, 283.007445, 280.560776, 280.747941]
median     = 280.7479409966618 ms
2% bar     = 5.614958819933236 ms
```

No timing/profile data was redrawn after the authoritative trace. The
evidence observer initially carried two stale B200/source-framing assertions;
the first identified the measured 146-gather current-tip count, and the one
allowed profiler retry produced the preserved trace. A final untimed cold
capture wrote the complete payload before exposing the expected layout-OFF
non-aliasing at consumers. Corrected source/payload invariants were then
validated offline against the preserved trace hash:

```text
validation=PASS
projection_ms=2.9040470000000003
noise_bar_ms=5.614958819933236
decision=STOP_BEFORE_CANDIDATE_ON
```

None of those observer assertions changed candidate execution, and none is
used as a performance sample.

## Optimization card and decision

**Primary bottleneck:** repeated tiny-grid identity layout materialization
inside a fixed CUDA graph.

**Secondary bottleneck:** the task-local 2% paired-noise threshold is larger
than the exact dependency-closed removable fill/gather work on SM110.

**Hypothesis:** cold-certified identity routing can safely retain packed QKV
views and alias permute/unpermute, deleting generic buffers/gathers.

**Expected admission signal:** immutable metadata and producer lifetime pass;
the exact conservative deletion projection exceeds `5.614959 ms`.

**Observed signal:** all structural/correctness preconditions passed, but the
projection was only `2.904047 ms`. Broad `6.251672 ms` direct-copy and
`6.109061 ms` cat families overlap other work and cannot close the gap.

**Risk:** proceeding would select a candidate whose maximum credited work is
below the task's noise razor, then invite a noisy e2e redraw. The candidate is
source-only and numerically safe on B200, but Thor performance remains
unqualified.

**Decision:** STOP before candidate-on integration; retain the existing B200
variant/default and explicit `ANE_WALLOSS_LAYOUT_GLUE=0` Thor rollback.

## Final checks

| Check | Result |
|---|---|
| qualified-container identity / FlashAttention pin | PASS / `2.7.4.post1` |
| layout-OFF faithful gate / negative control | PASS / PASS |
| initial smoke / focused suite | SMOKE PASS / 53 passed |
| source/cache/binary identity | PASS |
| immutable metadata / source reachability | PASS |
| QKV split alias + producer lifetime | PASS |
| one capture / nine replay topology | PASS |
| conservative projection | **STOP — `2.904047 < 5.614959 ms`** |
| candidate-on gate/control/rollback | not reached by contract |
| exact candidate benchmark / paired A/B | not reached; no metric claimed |
| final smoke / focused suite | SMOKE PASS / 53 passed |
| strict compiled task contract | PASS (v2) |
| oracle/judge guard | PASS |
| final `git diff --check` | PASS |

## Recipe outcomes

- `walloss-b200-layout-glue-tiny-grid=DID_NOT_HOLD` — the exact structural
  preconditions transferred, but its task-local performance implication did
  not: Thor's conservative `2.904047 ms` deletion is below the
  `5.614959 ms` admission bar. The existing recipe now records this SM110
  transfer evidence; the B200 WIN remains unchanged.
- `native-fragment-reachability-gates-fuse=HELD` — capture-time counts, not
  `ANE_WALLOSS_LAYOUT_GLUE`, established exact execution: 36 QKV producers,
  972 fills/writes, and 1,314 identity gathers per complete action.
- `fixed-contract-vla-megagraph-ladder=HELD` — the accepted one-capture/
  nine-replay boundary was preserved, and the recipe's stop rule prevented a
  below-bar deepening after fresh device-time attribution.

No new recipe was drafted. This is transfer evidence for the existing layout
recipe, not a new mechanism.

## Variant and authority disposition

`is_single_expert_identity` remains the already merged B200 implementation
with its existing B200 `VERDICT` docstring and fail-closed generic fallback.
This worker did not create, tune, execute candidate-on, promote, reject, or
delete a second variant. The Thor comparison remains explicit layout OFF.

Authority is separated:

- the B200 archive remains authoritative for B200 child deletion, bitwise A/B,
  gate, and paired latency;
- the archived first Thor attempt remains authoritative only for its
  wrong-host-runtime failure and supplies no layout verdict;
- this worker is authoritative for qualified-container preflight, current-tip
  layout-OFF source/child projection, and the pre-integration STOP;
- the deterministic supervisor retains independent guard, verification,
  archive, and campaign-direction authority.

The sole committed worker-owned change is recipe transfer commit
`8a75ea5a493e08fa2aec6051bca68317449bc124`. `RESULT.md` and
`runs/**` remain ignored/uncommitted for supervisor archival.

TASK-DONE walloss05-thor-phase6-layout-glue-container-retry

---
slug: walloss05-thor-phase6-postfix-cudagraph-trees
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 324.678
metric_after: 729.141
metric_direction: lower
sla_target: 275.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: torch-compile-fusion-reopens-graph-replay-stop=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: thor-postfix-compile-cudagraph-trees
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On Thor sm_110 an Inductor cudagraph-trees (reduce-overhead) postfix step replacing the manual one-capture/nine-replay is numerically correct (nine-step rel_l2 1.2e-3) but regresses e2e 324.7->729.1 ms (+124%), because the postfix step's expensive ops are native/pybind (FA2 GQA x36, m_rope, RMSNorm, native SwiGLU) that Inductor cannot trace, so 14 graph breaks leave them eager per replay while the manual whole-stream capture eliminates all launches once.
direction_evidence: RESULT.md,runs/walloss05-thor-phase6-postfix-cudagraph-trees/evidence/ct-diag.json
direction_reopen_trigger: A postfix step whose expensive ops become Inductor-traceable (native SwiGLU/GQA/m_rope/RMSNorm lowered to Triton or wrapped as torch-understood custom ops so torch.compile can fuse them into <=1-2 cudagraph segments with no per-replay eager pybind launches), OR a torch build whose cudagraph-trees captures across pybind graph breaks; then re-measure the paired e2e against the manual capture.
summary: Inductor cudagraph-trees postfix step on Thor sm_110 is numerically correct (fixes the manual-capture corruption) but +124% slower e2e — the pybind-op-dominated step cannot be graph-managed, so the accepted manual capture is unbeaten and stays default.
---

# STOP — Inductor cudagraph-trees postfix step on Thor sm_110

**Direction:** `thor-postfix-compile-cudagraph-trees` (direction_policy_version 1).
**Cell 15 / L2 / campaign phase saturation.** Verdict **STOP / TESTED_STOP
(MEASURED_STOP)**. The candidate stays **default-OFF**
(`ANE_WALLOSS_POSTFIX_CUDAGRAPH_TREES=0`), the accepted manual
one-capture/nine-replay path is unchanged, and the B200 `(10,0)` FlatOuter path
is untouched.

## Environment / identity (all commands in `ane-walloss05-thor-runtime`)

- Wrapper: `docker exec --user 1000:1000 -w <worktree>
  -e HOME=/tmp/ane-walloss05-thor-fp8/container-home
  -e PYTHONPATH=<worktree>:/mnt/users/external-owner/wall-x
  -e ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 -e ANE_WALLX_ROOT=/mnt/users/external-owner/wall-x
  -e CUDA_VISIBLE_DEVICES=0 -e TMPDIR=/tmp/ane-walloss05-thor-fp8 ane-walloss05-thor-runtime …`
- GPU: NVIDIA Thor, `sm_110` cap `(11,0)`, `GPU-a7c66ad2-6dbb-0ab8-c1a2-37ba6dba3600`,
  lease `CUDA_VISIBLE_DEVICES=0`. Container image `516624fe3cc4`.
- Torch `2.9.0a0+50eac811a6.nv25.09`, CUDA `13.0`, Triton `3.4.0`,
  FlashAttention `2.7.4.post1`. Checkpoint `b7dc23a8…`, wall_x manifest commit
  `35831a3071…` (gate default constant is `6764e8f1…`; recorded here for provenance).
- All GPU commands ran under `flock /mnt/users/wangxiaojian/shared/thor-gpu.lock`.

## Missing evidence files (recorded ambiguity)

`.task-contract.json` / TASK.md name two mandatory-evidence files that **do not
exist** in this worktree, `manager-evidence/`, or any git branch:
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-postfix-cudagraph-trees-escalation.md`
and `…/phase6-postfix-compile-reachability-and-controlplane.md`. Their escalation
hypothesis, falsifier, and recorded risk are carried instead in TASK.md
(hypothesis §"Reference scaffold", falsifiers/STOP triggers, decision) and the
contract `win_bar` / `headroom_citation`. I reconstructed the escalation from
those and proceeded; flagging the gap for the manager.

## Decision protocol

**(1) MEMORY.** `recipes/INDEX.md` + the three front-matter recipes + the two
parent runs. The parent `…-postfix-compile-fixedindex-wire` (TESTED_STOP) proved
the Inductor-compiled step is correct standalone (`rel_l2 7.3e-5`) but corrupts
under the **manual** `torch.cuda.CUDAGraph` capture (nine-step `rel_l2 1.58`)
because Inductor allocates workspace outside the manual pool. The one authorized
remedy: let Inductor **own** the postfix graph (cudagraph-trees) and **replace**
the manual capture. Recorded risk (contract `headroom_citation`): "13 graph
breaks may erode the manual graph's launch elimination."

**(2) EVIDENCE.** Per `omoe-profiling`, the accepted manual replay is
launch-bound: the sm110-transfer parent measured the eager single step at 54.760
ms wall / 11.400 ms device across 2,961 launches (~79% launch/host overhead) —
overhead the manual whole-stream graph eliminates (accepted graph-replay step
9.5 ms). The central question was therefore whether cudagraph-trees can eliminate
those launches while being numerically correct.

**(3) HYPOTHESIS (falsifiable).** *An Inductor cudagraph-trees
(`mode="reduce-overhead"`) postfix step that replaces the manual capture on Thor
`(11,0)` is numerically correct across the nine-step replay AND lowers candidate
median-of-five `e2e_action_chunk_ms` to `<=275.0 ms`, a paired saving `>=1 ms`
and above `max(2%,2 ms)` versus the manual path.*

**(4) TRY.** Implemented behind the new default-OFF
`ANE_WALLOSS_POSTFIX_CUDAGRAPH_TREES` gate (Thor-only, capability `(11,0)`):
`CudagraphTreesPostfixStep` (`postfix_compile.py`) compiled with
`mode="reduce-overhead"`, `fullgraph=False`, `dynamic=False`; a **functional**
`_postfix_step_body_ct` (no in-place scratch mutation — required so
reduce-overhead does not skip cudagraphs on mutated inputs); static-address
marking of the read-only prefix cache/masks; `_cudagraph_trees_updates` calling
the compiled step nine times with `torch.compiler.cudagraph_mark_step_begin()`
per step (no manual outer graph); `allow_unspec_int_on_nn_module=True` to fold
the 36 per-`layer_idx` recompiles. When OFF or on B200 `(10,0)` the accepted
manual capture and the FlatOuter path are bit-for-bit unchanged.

**(5) JUDGE.** **STOP.** Hypothesis half-confirmed, half-falsified: numerically
**correct**, but a **+124% latency regression**. Details below.

## Results

### Inductor manages the graph on sm_110 (proof — not zero-kernel, not silent fallback)

`runs/…/evidence/ct-diag.json` (isolation variant `fixed_index_capture_native_gqa`,
CT ON, one resident model):

| signal | value |
|---|---|
| compiled step built | `CudagraphTreesPostfixStep`, capability `[11,0]` |
| generated_kernel_count | **53** (>0) |
| graph_breaks | **14** |
| PTX target | `.target sm_110a` (72 ptx files) |
| Inductor cache dir | `/tmp/ane-walloss05-thor-fp8/torchinductor_walloss_postfix/sm110` |
| `cudagraph_recorded_non_static_inputs` | **178** per replay |
| manual outer graph built (ON) | **false** (manual capture replaced) |
| replay_count | 9 |

So Inductor genuinely manages sm_110 cudagraphs (no eager fallback). But 14 graph
breaks and 178 non-static recorded inputs/replay are the tell: the graph is
fragmented and re-copies inputs each replay.

### Correctness — cudagraph-trees FIXES the manual-capture corruption

| comparison | rel_l2 | bar |
|---|---|---|
| candidate (CT ON) vs official eager oracle | **1.203e-3** | ≤ 8e-3 ✓ |
| accepted manual (CT OFF) vs oracle | 7.049e-4 | ≤ 8e-3 ✓ |
| CT ON vs manual OFF | 1.217e-3 (max_abs 2.2e-3) | — |

The nine-step cudagraph-trees replay is **numerically correct** (rel_l2 1.2e-3),
versus the manual-capture wire-in's corrupt **1.58**. This answers the central
correctness question positively: cudagraph-trees *does* place the compiled
workspace in-pool. **The manual-capture corruption STOP of the parent is
resolved by this path — but the performance is not.**

### Latency — massive regression (the STOP)

Same-resident-model paired A/B, opposite order (ON, OFF, ON), 2 warmups, 5
synchronized complete-action samples/arm, **no outlier removal, no redraw**,
isolation variant `fixed_index_capture_native_gqa`:

| arm | samples (ms) | median (ms) |
|---|---|---|
| OFF (accepted manual) | 322.64, 325.14, 322.56, 324.68, 326.73 | **324.678** |
| ON (cudagraph-trees) | 777.3, 756.5, 761.3, 787.7, 782.1 / 701.8, 688.8, 684.1, 688.2, 692.6 | **729.141** |

**ON is +404.463 ms (+124.6%) slower** — far above the 275.0 ms SLA and the
opposite of a ≥1 ms saving. Micro-timing corroborates: per-step manual replay
**9.548 ms** vs CT step **≫** (measurement-inflated but directionally decisive).

### Attribution of the 13(–14)-graph-break launch erosion (required by TASK)

The manual `torch.cuda.graph` records the **entire postfix stream** — every
native launch (FA2 GQA across 36 layers, `m_rope`, RMSNorm, native SwiGLU, all
GEMMs) — into **one** graph and replays it with **zero** Python and zero eager
launches. Inductor cudagraph-trees can only trace/manage the thin Triton glue
**between** the pybind ops; those ops are hard graph breaks (they are C/C++
extensions Dynamo cannot trace), so **each of the 14 breaks runs eagerly on every
one of the nine replays**. The recorded risk is confirmed and then some: the
graph breaks do not merely erode the launch elimination, they **reintroduce
essentially all of it per replay**. `cudagraph_recorded_non_static_inputs=178`
adds per-replay input copies on top.

The accepted variant's own state guard makes this concrete and blocks the exact
contract gate: with the `_swiglu` variant and CT ON, `omoe.gate_walloss`
(CT=1) **FAILS** with `Wall-OSS native SwiGLU dispatch count 611 != expected
287`. `611 − 287 = 324 = 9 × 36`: the native SwiGLU (a pybind graph-break op) is
re-dispatched eagerly on all nine replays instead of being captured once. This is
the launch erosion measured as a dispatch count.

### Gate / control matrix

| run | flags | result | detail |
|---|---|---|---|
| OFF faithful (accepted manual, rollback) | CT=0 | **GATE PASS** | rel_l2 3.492546e-3, cosine 0.999993801, max_abs 8.704066e-3 |
| OFF negative control | CT=0 | **CONTROL PASS** | broken_rel_l2 2.171117e-1 (correctly rejected) |
| ON faithful (contract `_swiglu` variant) | CT=1 | **GATE FAIL** | SwiGLU dispatch count 611 ≠ 287 (topology change) |
| ON negative control | CT=1 | **CONTROL PASS** | broken_rel_l2 2.171117e-1 (control uses the official flow, not the CT path) |

The OFF faithful gate reproduces the accepted value **exactly**
(rel_l2 3.492546e-3, cosine 0.999993801) → the `ANE_WALLOSS_POSTFIX_CUDAGRAPH_TREES=0`
rollback restores the accepted manual one-capture/nine-replay path bit-for-bit.
Evidence: `evidence/off-arm-gate-faithful.log`, `off-arm-control.log`,
`on-arm-gate-faithful.log`, `on-arm-control.log`, `ct-diag.json`, `ct-diag*.log`.

### B200 `(10,0)` preserved

`prepare_fixed_index_cudagraph_trees` returns `None` on any capability `!= (11,0)`,
so on B200 `_ct_step is None` and `FixedIndexActionExecutor` takes the accepted
manual branch; `flat_outer.py`, `CompiledPostfixStep`, `enabled()`, and B200
`prepare()` are byte-for-byte unchanged (verified against `HEAD`). The default-OFF
kill switch is preserved.

## Recipe outcomes

- **torch-compile-fusion-reopens-graph-replay-stop = DID_NOT_HOLD.** The recipe's
  claim (fusion recovers the launch/host-idle gap a graph-replay STOP left) does
  not transfer here: the manual graph already eliminated all launches, and
  cudagraph-trees cannot beat it on a pybind-op-dominated step (graph breaks stay
  eager per replay → +124%). I updated the recipe's `transfer:` line and body with
  this sm_110 result rather than drafting a duplicate.
- **native-fragment-reachability-gates-fuse = HELD.** Reachability was proven by
  **counts, not flag state**: generated_kernel_count 53, replay_count 9, and the
  611 SwiGLU dispatch count all confirm the CT step actually executes on the
  benchmarked path — and the count is precisely what exposed the eager-per-replay
  topology (count during capture/execution, not just flag).
- **fixed-contract-vla-megagraph-ladder = HELD.** "Fewer launches ≠ faster; stop
  coarsening when paired wall time no longer improves." Emphatically upheld:
  handing the graph to Inductor changed the launch topology but the paired wall
  time **regressed** 324.7→729.1 ms — exactly the recipe's cautionary R12
  whole-call precedent, at larger magnitude.

## Disposition of parent / children (per TASK)

- **Manual-capture parent (`…-fixedindex-wire`, TESTED_STOP):** its correctness
  STOP is *resolved* by cudagraph-trees (rel_l2 1.58 → 1.2e-3), but its
  performance conclusion stands and is reinforced — the accepted manual
  one-capture/nine-replay remains the fastest correct postfix path on Thor.
- **Full-step / vision compile children:** unchanged. This result gives no reason
  to pursue Inductor cudagraph management for any pybind-op-dominated Wall-OSS
  stage on this torch build; if anything it argues against it.
- No child was self-dispatched.

## Variants kept (VERDICT docstrings)

`CudagraphTreesPostfixStep`, `prepare_fixed_index_cudagraph_trees`
(`postfix_compile.py`) and the `FixedIndexActionExecutor` CT methods
(`_postfix_step_body_ct`, `_warm_cudagraph_trees`, `_cudagraph_trees_updates`,
`_mark_cudagraph_trees_static_addresses`) are kept, env-gated default-OFF, with a
VERDICT docstring recording this TESTED_STOP and the reopen trigger. Unit tests
in `tests/test_walloss_postfix_compile.py` pin: default-OFF gate, Thor-only build,
`reduce-overhead` config, functional (no in-place-mutation) CT body, nine-call
replay with no manual graph, and the byte-unchanged accepted `_captured_step`.

## Reproduce

```
# accepted (OFF) rollback gate + control — PASS, bit-for-bit accepted path
flock /mnt/users/wangxiaojian/shared/thor-gpu.lock env ANE_WALLOSS_VARIANT=fixed_index_capture_native_gqa_swiglu \
  ANE_WALLOSS_LAYOUT_GLUE=0 ANE_WALLOSS_POINTWISE_PORTFOLIO=0 ANE_WALLOSS_POSTFIX_COMPILE=0 \
  ANE_WALLOSS_POSTFIX_CUDAGRAPH_TREES=0 ANE_WALLOSS_FULL_STEP_COMPILE=0 ANE_WALLOSS_VISION_COMPILE=0 \
  python -m omoe.gate_walloss            # and --negative-control
# candidate (ON) gate — FAILS on the SwiGLU dispatch-count guard (STOP evidence)
#   same command with ANE_WALLOSS_POSTFIX_CUDAGRAPH_TREES=1
# full diagnostic (kernels, correctness, paired A/B, guard cause):
python runs/walloss05-thor-phase6-postfix-cudagraph-trees/evidence/ct_diag.py
```

TASK-DONE walloss05-thor-phase6-postfix-cudagraph-trees

---
slug: walloss05-thor-phase6-postfix-compile-sm110-transfer
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 290.785
metric_after: 290.785
metric_direction: lower
sla_target: 275.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: torch-compile-fusion-reopens-graph-replay-stop=DID_NOT_HOLD;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: thor-postfix-compile-transfer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: On Thor sm_110 the accepted fixed_index_capture_native_gqa_swiglu tip runs FixedIndexActionExecutor (one-capture/nine-replay) and never invokes the flat_outer-bound postfix_compile adapter, so ANE_WALLOSS_POSTFIX_COMPILE is inert (prepare()=0 calls, bitwise-identical OFF/ON output, paired median-5 delta 2.168 ms inside the 5.755 ms noise bar); the fusion mechanism itself transfers (53 real sm_110 Inductor kernels, PTX .target sm_110, no eager fallback, native-SwiGLU postfix step graph-replay 9.895->8.239 ms = +1.656 ms/step, x9=14.907 ms > 5.614959 ms bar) but is unreachable on the accepted tip without editing the out-of-scope vendor/walloss_fixed_index/__init__.py executor.
direction_evidence: RESULT.md,runs/walloss05-thor-phase6-postfix-compile-sm110-transfer/evidence/discriminator-census.json,runs/walloss05-thor-phase6-postfix-compile-sm110-transfer/evidence/graph-mode-fusion-only.json,runs/walloss05-thor-phase6-postfix-compile-sm110-transfer/evidence/graph-mode-projection.json
direction_reopen_trigger: Add vendor/walloss_fixed_index/__init__.py to the authorized change surface to capture an Inductor-compiled postfix step inside FixedIndexActionExecutor.ensure_captured (or adopt a flat_outer-style accepted Thor tip); then requalify the measured 14.907 ms nine-replay fusion projection with a same-resident-model paired e2e A/B plus gate and negative control.
summary: Postfix-compile transfer STOPs on Thor — Inductor fusion works on sm_110 (53 kernels, +1.656 ms/step graph-replay, x9=14.907 ms) but the B200 adapter is bound to FlatOuterActionExecutor and is never reached by the accepted FixedIndexActionExecutor tip, so ANE_WALLOSS_POSTFIX_COMPILE is inert and no in-scope change moves the benchmarked metric.
---

# Thor sm_110 requalification of single-postfix-step Inductor fusion — TESTED_STOP

VERDICT: **STOP / TESTED_STOP**. The imported B200 single-postfix-step Inductor
candidate cannot be applied to the accepted Thor tip within the authorized change
surface. The fusion **mechanism transfers** to sm_110, but the adapter is wired
into a different executor than the accepted variant, and the env toggle is
provably inert on the benchmarked path. No source-runtime edit was made; the
worker-owned commit updates only the compile recipe's transfer line. B200
behavior is preserved unchanged.

## Fixed target and provenance

- Model: `x-square-robot/wall-oss-0.5`, checkpoint
  `b7dc23a82dbf70a65859c9fdd596703234597028` (Thor pin, wall_x_commit
  `35831a3071ca837b10dcdd568aa9d0d2961a1546`).
- Hardware: NVIDIA **Thor**, compute capability **(11, 0) / sm_110**, leased
  `CUDA_VISIBLE_DEVICES=0`. Torch `2.9.0a0+50eac811a6.nv25.09`, CUDA `13.0`,
  Triton `3.4.0`, FlashAttention `2.7.4.post1`. TF32 off (matmul/cudnn=False).
- Container: `ane-walloss05-thor-runtime` (image
  `516624fe3cc4…`); every Python/GPU command ran via
  `docker exec --user 1000:1000` (wrapper recorded below). No host-side Python.
- Accepted variant (both arms): `fixed_index_capture_native_gqa_swiglu` with
  `ANE_WALLOSS_LAYOUT_GLUE=0 ANE_WALLOSS_POINTWISE_PORTFOLIO=0
  ANE_WALLOSS_FULL_STEP_COMPILE=0 ANE_WALLOSS_VISION_COMPILE=0`; only
  `ANE_WALLOSS_POSTFIX_COMPILE` differs (OFF=0 / ON=1).
- Imported adapter `vendor/walloss_fixed_index/postfix_compile.py` sha256
  `35f0ae78b062575cbae9512f76ba90a9297e892e36641c405f7c1d8e743342fa` — byte
  identical to the merged B200 adapter. No package install/upgrade, no
  site-packages/checkpoint/Wall-X/container mutation.

### Docker-exec wrapper (every task command)

```
docker exec --user 1000:1000 -w <repo> \
  -e HOME=/tmp/ane-walloss05-thor-fp8/container-home \
  -e TMPDIR=/tmp/ane-walloss05-thor-fp8 -e PIP_CACHE_DIR=/tmp/ane-pip-cache \
  -e PYTHONPATH=<repo>:/mnt/users/external-owner/wall-x \
  -e ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 -e ANE_WALLX_ROOT=/mnt/users/external-owner/wall-x \
  -e CUDA_VISIBLE_DEVICES=0 ane-walloss05-thor-runtime bash -lc '<command>'
```
GPU-touching commands were serialized under
`flock /mnt/users/wangxiaojian/shared/thor-gpu.lock`.

## (1) Memory and current-tip requalification

- `python -m omoe.smoke`: **PASS**.
- Focused adapter tests `tests/test_walloss_postfix_compile.py`: **7 passed**.
- Runtime identity recorded (`evidence/runtime-identity.txt`).
- Postfix-**OFF** faithful gate (rollback arm): **GATE PASS**
  `rel_l2=3.492546e-03 cosine=0.999993801 max_abs=8.704066e-03`.
- Postfix-OFF negative control: **CONTROL PASS**
  `broken_rel_l2=2.171117e-01 broken_cosine=0.978243649`.
- Postfix-**ON** faithful gate (candidate arm): **GATE PASS**, numerically
  identical `rel_l2=3.492546e-03 cosine=0.999993801` (first proof of inertness).
- Postfix-ON negative control: **CONTROL PASS**, identical
  `broken_rel_l2=2.171117e-01`.

## (2) Architecture map — the adapter is not on the accepted tip

The accepted Thor variant `fixed_index_capture_native_gqa_swiglu`
(`omoe/walloss_runtime.py`) calls
`execute_fixed_index_action(model, ctx, attention_mode="native_gqa")`, which
builds/reuses **`FixedIndexActionExecutor`** (`vendor/walloss_fixed_index/__init__.py:1480`).
That executor **captures exactly one postfix step into a CUDA graph and replays
it nine times** (`ensure_captured` → `replay_updates`:
`for step_index in range(1, EXPECTED_FLOW_STEPS): self.graph.replay()`).

`postfix_compile.prepare` is invoked **only** from
`FlatOuterActionExecutor.__init__` (`flat_outer.py:1345`), used only by the
default-off `fixed_index_flat_outer*` variants (the B200 accepted candidate was
`fixed_index_flat_outer_vision_graph_prepared`). `__init__.py` contains **zero**
references to `postfix_compile`. Therefore toggling `ANE_WALLOSS_POSTFIX_COMPILE`
cannot alter the benchmarked variant. `vendor/walloss_fixed_index/__init__.py`
is **not** in the authorized `source_change_paths`, and wiring the compiled step
into `FixedIndexActionExecutor.ensure_captured` would change the accepted
executor's capture semantics — outside the "one minimal capability/cache
adaptation" budget.

**Toggle-inertness, proven by counts (not flags)**
(`evidence/discriminator-census.json`):
- `postfix_compile.prepare` calls across warmup + OFF + ON candidate runs: **0**;
  `CompiledPostfixStep.__init__` calls: **0**.
- OFF vs ON candidate output: **bitwise identical**
  (`actions_max_abs_delta=0.0`, normalized identical).
- Same-process balanced median-5 (order off,on,on,off,on,off,off,on,off,on):
  off median `289.926 ms`, on median `287.758 ms`, Δ `2.168 ms` — pure noise
  (execution is identical) and **below** the variant bar
  `max(2% of 287.758, 2) = 5.755 ms`.

## (2b) Fresh Thor census of one accepted postfix step

Eager `_captured_step()` profiled 10× (`evidence/discriminator-census.json`):
device time **11.400 ms/step** across **2,961 launches**, but wall
`54.760 ms/step` → **~43 ms/step (79%) is launch/host overhead** that the
accepted one-capture/nine-replay CUDA graph already eliminates (measured
graph-replay of the accepted step: **9.467–9.895 ms**). Compiler-reachable
families per step (copy 2.869, elementwise 1.877, reduce 0.438, gather/index
0.314, fill 0.287) sum to a loose, non-additive ceiling `5.786 ms/step`
(×9 = 52.07 ms); opaque work is GEMM `0.880` + attention/unresolved `4.734`.
This ceiling is only an upper bound; the measured discriminator decides.

## (3) Falsifiable hypothesis and the compiled-vs-eager discriminator

Hypothesis: compiling one fixed-shape postfix body with Inductor and reusing it
inside the accepted nine-replay graph would save more than the
`5.614958819933236 ms` bar without a nested graph or state drift. Falsifiers:
zero generated kernels, silent eager fallback, a nine-call projection ≤ bar, or
an unreachable seam.

**Inductor fires on sm_110 — no silent fallback**
(`evidence/discriminator-census.json`, `evidence/inductor-sm110-artifact.txt`):
- `torch.compile(backend="inductor", fullgraph=False, dynamic=False,
  options={"triton.cudagraphs": False})` under `torch.no_grad()` with ordinary
  (non-inference) tensors; compile time `16.24 s`.
- **53 generated kernels**, 13 graph breaks (at the Wall-X `m_rope`/FA2/RMSNorm
  pybind seams and integer `layer_idx` specialization), `silent_eager_fallback=False`.
- Standalone artifact proof: generated **PTX `.target sm_110`**, Triton metadata
  `{'target': {'backend': 'cuda', 'arch': 110, 'warp_size': 32}, 'arch': 'sm110'}`,
  fused kernel `triton_poi_fused_add_mul_silu_0`.
- Output vs eager `max_abs=2.34e-03` (within the gate `rel_l2<=8e-3` tolerance);
  every persistent buffer (`x_static, v_padding_static, time_static, dt_static,
  attention_mask, position_ids, cache_position, dof_mask, one_minus_dof`)
  **bitwise unchanged**.

**Eager-mode single-step** (inflated by launch overhead): eager `54.760 ms`,
compiled `51.217 ms`, saving `3.543 ms/step`, ×9 = `31.887 ms`. This over-states
the realizable saving because the accepted topology already removes per-kernel
launch overhead.

## (4) Faithful nine-replay projection (the accepted topology)

Because the accepted tip replays a captured graph, the realizable saving is the
**device-time** reduction under graph replay, not the eager saving. Both arms
captured into CUDA graphs and timed by `.replay()`:

| comparison | eager step | compiled step | saving/step | ×9 | vs 5.615 ms bar |
|---|---:|---:|---:|---:|---|
| confounded (native vs official SwiGLU) `graph-mode-projection.json` | 9.467 | 8.382 | 1.085 | 9.766 | above |
| **fusion-only, native SwiGLU both arms** `graph-mode-fusion-only.json` | 9.895 | 8.239 | **1.656** | **14.907** | **above** |

The clean fusion-only projection **exceeds** the bar (`14.907 ms > 5.615 ms`),
with 53 sm_110 kernels captured cleanly into a CUDA graph (no nested Inductor
cudagraph). **So the STOP is a reachability/scope STOP, not a sub-bar STOP:** the
B200 mechanism genuinely transfers to Thor, but the compiled callable is not on
the accepted metric's execution path and cannot be placed there within the
authorized change surface.

## (5) Exact benchmark

`python -m omoe.bench_walloss --candidate --variant
fixed_index_capture_native_gqa_swiglu --out evidence/bench-postfix-compile-sm110.json`
(POSTFIX_COMPILE=1): samples `[295.316, 291.725, 290.785, 290.573, 290.219]`,
**median 290.785 ms** — the accepted variant latency (toggle inert), above the
`275.0 ms` SLA and the `280.747941 ms` layout-off denominator. No win.

## Decision, recipes, and children

- **STOP / TESTED_STOP.** No default path changed; B200 preserved; the runnable
  candidate remains env-gated and fail-closed (adapter capability stays `(10,0)`,
  correctly rejecting any accidental Thor construction). Reopen trigger in
  front matter.
- **No strategic ENABLE** was taken (explicitly unauthorized): the imported
  adapter already exists, and a capability-only edit with no reachable payoff
  would be ENABLE substrate.

Recipe outcomes (all three `recipe_ids` classified):
- `torch-compile-fusion-reopens-graph-replay-stop` = **DID_NOT_HOLD** on the
  accepted Thor tip. The fusion *mechanism* transferred (53 sm_110 kernels,
  +1.656 ms/step graph-replay device saving), but it did **not** reopen the
  graph-replay STOP into a default-path win because the compiled seam is not on
  the accepted executor's path. Recipe transfer line updated (worker-owned).
- `native-fragment-reachability-gates-fuse` = **HELD**. "Reachability, not flag
  state, gates a fusion's ceiling — prove with counts." The
  `ANE_WALLOSS_POSTFIX_COMPILE` flag is set yet `prepare()` executes 0×; the
  ceiling on the benchmarked metric is 0 despite a 14.907 ms isolated projection.
- `fixed-contract-vla-megagraph-ladder` = **HELD**. The accepted tip is already
  at the bottom of the boundary ladder (one-capture/nine-replay); graph replay
  has removed ~43 ms/step of launch overhead, so only the ~1.656 ms/step
  device-time fusion remains — a recoverable arithmetic ceiling that this
  direction measured, exactly as the recipe prescribes before coarsening.

Full-step / vision compile children: the measured evidence establishes only that
sm_110 Inductor codegen is available and that the postfix seam is unreachable on
the accepted `FixedIndexActionExecutor` tip. It supplies **no** Thor performance
claim for a full-step or vision compile child, and both stages are likewise
capability-gated to `(10,0)` and wired to their own executors, so they face the
same reachability question. Measured Thor evidence therefore **does not** permit
registering a full-step or vision compile child. Not self-dispatched.

## Variants and worker-owned changes

- `postfix_compile.py` named variants `accepted` (KEPT ROLLBACK) and
  `inductor_single_step` (MERGED P6-C1) retain their `VERDICT` docstrings,
  unchanged.
- Worker-owned commit: `recipes/torch-compile-fusion-reopens-graph-replay-stop.md`
  transfer line + body note (the Thor reachability lesson). No runtime module
  edited; B200 provenance hashes untouched.

## Evidence files (under `runs/walloss05-thor-phase6-postfix-compile-sm110-transfer/`)

`evidence/runtime-identity.txt`, `smoke-initial.txt`, `smoke-final.txt`,
`focused-tests-initial.txt`, `focused-tests-final.txt`,
`adapter-hashes-initial.txt`, `gate-off-faithful.txt`, `control-off.txt`,
`gate-on-faithful.txt`, `control-on.txt`, `bench-on.txt`,
`discriminator-census.json`, `graph-mode-projection.json`,
`graph-mode-fusion-only.json`, `inductor-sm110-artifact.txt`, and the driver
scripts `discriminator.py`, `graph_mode.py`, `graph_mode_clean.py`,
`evidence/bench-postfix-compile-sm110.json` (repo `evidence/`, ignored).

TASK-DONE walloss05-thor-phase6-postfix-compile-sm110-transfer

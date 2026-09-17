---
slug: walloss05-thor-phase6-postfix-compile-fixedindex-wire
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 280.747941
metric_after: 280.747941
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
direction_reason: The Inductor-compiled fixed postfix step wired into FixedIndexActionExecutor.ensure_captured is numerically correct standalone (rel_l2 7.3e-5 vs the accepted eager step) but corrupts when captured into the accepted MANUAL one-capture/nine-replay torch.cuda.CUDAGraph (rel_l2 0.098 first replay, 1.58 after nine; faithful gate rel_l2 1.35 >> 8e-3 bar), deterministically across 4/16/32 pre-capture warmups and with allow_unspec_int_on_nn_module and mark_static_address; the only known remedy is Inductor CUDA-graph trees which the accepted contract forbids (no nested Inductor CUDA graph), so no in-scope change turns the +1.656 ms/step device-time projection into a correct e2e win.
direction_evidence: RESULT.md,runs/walloss05-thor-phase6-postfix-compile-fixedindex-wire/evidence/diag-native.json,runs/walloss05-thor-phase6-postfix-compile-fixedindex-wire/evidence/diag-nocap.json,runs/walloss05-thor-phase6-postfix-compile-fixedindex-wire/evidence/wire-verify.json
direction_reopen_trigger: A capture-correct path for a torch.compile-d single step inside a MANUAL (non-Inductor) CUDA graph on sm_110 — e.g. a Torch/Inductor release whose compiled callable places its workspace tensors in the active capture pool, or an authorized allowance for Inductor cudagraph-trees / a single compiled+captured whole-postfix subgraph that does not nest a second CUDA graph under the accepted outer graph. Then requalify with a same-resident-model paired e2e A/B plus faithful gate and negative control, gated behind ANE_WALLOSS_POSTFIX_COMPILE_ALLOW_UNSAFE_CAPTURE.
summary: Postfix-compile wire-in into FixedIndexActionExecutor STOPs on Thor — the compiled step is correct standalone (7.3e-5) but corrupts under the accepted manual CUDA-graph capture+replay (rel_l2 up to 1.58), unfixable by warmup/unspec-int/mark-static and forbidden from the only fix (Inductor cudagraph-trees), so it fails closed to the accepted eager step and the metric is unchanged.
---

# Thor sm_110 wire-in of the single-postfix-step Inductor fusion into FixedIndexActionExecutor — TESTED_STOP

VERDICT: **STOP / TESTED_STOP** (direction `thor-postfix-compile-transfer`). The
owner-authorized reopen wired the imported B200 single-postfix-step Inductor
candidate into `FixedIndexActionExecutor.ensure_captured` (the accepted Thor tip's
executor) with a Thor `(11,0)` capability/cache path. The **fusion mechanism
transfers** to sm_110 (53 generated `sm_110a` Inductor kernels, no silent eager
fallback), and the compiled step is numerically correct **standalone**. But it is
**not capturable into the accepted manual one-capture/nine-replay CUDA graph**: the
captured-then-replayed step is numerically wrong, and the only known fix (Inductor
CUDA-graph trees) is forbidden by the accepted contract. The wire-in therefore
**fails closed to the accepted eager step** on Thor; the acceptance gate passes
bit-for-bit identical to the accepted path, and no default path changed. B200
`(10,0)` behavior is preserved unchanged.

## Fixed target and provenance

- Model: `x-square-robot/wall-oss-0.5`, checkpoint
  `b7dc23a82dbf70a65859c9fdd596703234597028` (Thor pin `c354103`), wall_x
  `334c872832e3a10332054b6044b8a7127194f68e`.
- Hardware: **NVIDIA Thor**, compute capability **(11, 0) / sm_110**, leased
  `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease=0`). Torch `2.9.0a0+50eac811a6.nv25.09`,
  CUDA `13.0`, Triton `3.4.0`, FlashAttention `2.7.4.post1`. TF32 off.
- Container: `ane-walloss05-thor-runtime` (image `516624fe3cc4…`); **every**
  Python/GPU command ran via `docker exec --user 1000:1000` (wrapper below). No
  host-side Python. GPU-touching commands serialized under
  `flock /mnt/users/wangxiaojian/shared/thor-gpu.lock`.
- Accepted variant (both arms): `fixed_index_capture_native_gqa_swiglu` with
  `ANE_WALLOSS_LAYOUT_GLUE=0 ANE_WALLOSS_POINTWISE_PORTFOLIO=0
  ANE_WALLOSS_FULL_STEP_COMPILE=0 ANE_WALLOSS_VISION_COMPILE=0`; only
  `ANE_WALLOSS_POSTFIX_COMPILE` differs (OFF=0 / ON=1).
- Imported adapter provenance: `vendor/walloss_fixed_index/postfix_compile.py`
  began byte-identical to the merged B200 adapter (sha256
  `35f0ae78b062575cbae9512f76ba90a9297e892e36641c405f7c1d8e743342fa`); this task
  extends it with a Thor `(11,0)` capability/cache path (below). No package
  install/upgrade, no site-packages/checkpoint/Wall-X/container mutation.

### Docker-exec wrapper (every task command)

```
docker exec --user 1000:1000 -w <repo> \
  -e HOME=/tmp/ane-walloss05-thor-fp8/container-home \
  -e TMPDIR=/tmp/ane-walloss05-thor-fp8 -e PIP_CACHE_DIR=/tmp/ane-pip-cache \
  -e PYTHONPATH=<repo>:/mnt/users/external-owner/wall-x \
  -e ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 -e ANE_WALLX_ROOT=/mnt/users/external-owner/wall-x \
  -e CUDA_VISIBLE_DEVICES=0 ane-walloss05-thor-runtime bash -lc '<command>'
```

## (1) Memory and current-tip requalification

- `python -m omoe.smoke`: **PASS** (baseline and after every edit).
- Focused tests `tests/test_walloss_postfix_compile.py` +
  `tests/test_walloss_fixed_index.py`: **48 passed** (11 in the postfix suite,
  including 4 new Thor-path cases).
- Runtime identity recorded: Thor `(11,0)`, Torch `2.9.0a0+…nv25.09`, CUDA 13.0,
  Triton 3.4.0, FA2 `2.7.4.post1`.
- Postfix-**OFF** faithful gate (rollback arm): **GATE PASS**
  `rel_l2=3.492546e-03 cosine=0.999993801 max_abs=8.704066e-03`.
- Postfix-OFF negative control: **CONTROL PASS**
  `broken_rel_l2=2.171117e-01 broken_cosine=0.978243649`.

Memory (`recipes/INDEX.md`, `EXPERIENCE.md`) recorded the prior
`walloss05-thor-phase6-postfix-compile-sm110-transfer` STOP: the mechanism
transfers but the adapter was unreachable from `FixedIndexActionExecutor`. This
task is that STOP's explicit reopen trigger — add the executor to the change
surface and wire the compiled step in.

## (2) Architecture map and the drop-in contract

The accepted Thor variant calls `execute_fixed_index_action(model, ctx,
attention_mode="native_gqa")` inside the `native_walloss_swiglus` +
`fused_action_rmsnorms` contexts, building/reusing **`FixedIndexActionExecutor`**
(`vendor/walloss_fixed_index/__init__.py`). That executor captures **one**
`_captured_step()` into `self.graph = torch.cuda.CUDAGraph()` and replays it nine
times (`replay_updates`: `for step_index in range(1, EXPECTED_FLOW_STEPS):
self._set_step_inputs(...); self.graph.replay()`), mutating the persistent static
buffers (`x_static`, `v_padding_static`, `time_static`, `dt_static`) between
replays.

I refactored the eager step body into `_postfix_step_body(state, v_padding,
time_embedding, dt)` — byte-for-byte the accepted arithmetic — and made
`_captured_step()` call `self._postfix_compiled_step or self._postfix_step_body`
with the executor's own static buffers. A design probe confirmed the compiled
adapter is a genuine drop-in for these buffers: all four are contiguous CUDA FP32
(w1.weight is FP32 so `time_static` is FP32), `requires_grad=False`,
`is_inference()=False`, and `postfix_compile.validate_inputs` passes against the
live buffers. The action path runs under `torch.no_grad()`
(`omoe/model_walloss.py:176`) with normal (non-inference) tensors — the exact
precondition `torch.compile` needs.

## (3) Falsifiable hypothesis and result

Hypothesis: compiling one fixed-shape postfix body with Inductor and capturing it
inside the accepted nine-replay graph would save > the `5.614959 ms` bar while
staying within gate tolerance. **Falsifier that fired: the compiled step cannot be
captured into the accepted graph correctly.**

**Inductor fires on sm_110 — no silent fallback** (wire-verify + prove-stop):
`torch.compile(backend="inductor", fullgraph=False, dynamic=False,
options={"triton.cudagraphs": False})` under `torch.no_grad()`, capability
`(11,0)`, arch-scoped cache `…/torchinductor_walloss_postfix/sm110`,
**generated_kernel_count = 53**, generated PTX **`.target sm_110a`**,
`silent_eager_fallback = False`. Capture succeeded with **one capture and nine
replays**, and every read-only persistent buffer (`attention_mask`,
`position_ids`, `cache_position`, `dof_mask`, `one_minus_dof`, `moe_token_types`,
`time_embeddings`, `dts`, `postfix_input_ids`, `prefix_key_0`) was **bitwise
unchanged** between the OFF and ON arms.

**The correctness falsifier (the decisive evidence).** Measured inside the
faithful native-SwiGLU + fused-RMSNorm context (as the gate runs it), comparing
the compiled step against the accepted eager step on **identical** inputs:

| configuration | rel_l2 vs eager | max_abs |
|---|---:|---:|
| compiled step, **no CUDA graph** (`diag-nocap.json`) | **7.33e-05** | 2.71e-04 |
| compiled step, **captured into `torch.cuda.graph`** (first replay) | **9.81e-02** | 3.14e-01 |
| captured+replayed nine-step trajectory, final (`diag-native.json`) | **1.58** | 3.14 |
| faithful postfix-ON gate (candidate vs oracle) | **1.35** (bar 8e-3) | 2.00 |

The compiled callable is correct **standalone** and corrupts **only under manual
CUDA-graph capture**. This is deterministic and unfixable within scope: identical
`rel_l2` (1.36 step-1 / 1.58 final) across **4, 16, and 32** pre-capture warmups,
and with both `torch._dynamo.config.allow_unspec_int_on_nn_module=True` and
`torch._dynamo.mark_static_address` on the four input buffers. (An initial probe
appeared to show 16 warmups fixing it, but that measurement was contaminated —
`native_walloss_swiglus` restores the official fusible SwiGLU on context exit, so
the probe had compiled the wrong, non-native step; the faithful in-context
diagnosis above is authoritative.)

**Mechanism.** `torch.compile`/Inductor allocates its kernels' workspace/output
tensors outside the manually captured graph's memory pool, so the bare
`self.graph.replay()` (which never re-enters Python) reads stale/aliased
intermediates. The blessed remedy is Inductor's own CUDA-graph trees
(`options={"triton.cudagraphs": True}`), which place those tensors in the captured
pool — but the accepted contract explicitly forbids a nested Inductor CUDA graph
under the accepted outer graph, and the budget forbids alternate compile
modes/backends. The B200 win avoided this because `FlatOuterActionExecutor`
captures the compiled step inside its *whole-`_flat_body`* graph, where the
compiled intermediates are in-pool; the isolated `FixedIndexActionExecutor`
capture is a structurally different, unsupported case.

## (4) Fail-closed wiring and preserved rollback

`postfix_compile.prepare_fixed_index` returns `None` (accepted eager step) on
Thor even with `ANE_WALLOSS_POSTFIX_COMPILE=1`, unless the requalification
override `ANE_WALLOSS_POSTFIX_COMPILE_ALLOW_UNSAFE_CAPTURE=1` is set. It always
returns `None` on B200 `(10,0)` and any non-Thor device. Consequences, all
measured:

- **Contract acceptance gate** (`POSTFIX_COMPILE=1`, as `verify.sh` runs it):
  **GATE PASS** `rel_l2=3.492546e-03 cosine=0.999993801` — bit-for-bit identical
  to the accepted eager path (fail-closed).
- **Negative control** (`POSTFIX_COMPILE=1`): **CONTROL PASS**
  `broken_rel_l2=2.171117e-01` — the gate still convicts the broken path.
- **`POSTFIX_COMPILE=0` rollback gate**: **GATE PASS** `rel_l2=3.492546e-03` —
  restores the accepted path bit-for-bit.
- Fail-closed proof (`prove-stop.json`): with `POSTFIX_COMPILE=1` and no override,
  `_postfix_compiled_step is None`, `capture_count=1`, `replay_count=9`
  (accepted topology unchanged). With the override, the compiled step builds
  (capability `(11,0)`, 53 sm_110a kernels) — retained only to requalify a future
  capture-correct path, and known-incorrect until then.

Thor `(11,0)` cache/artifact isolation: `CompiledPostfixStep` scopes
`TORCHINDUCTOR_CACHE_DIR` under an `smMAJORMINOR` tag on Thor only (B200 path
untouched, no cache re-scoping), and the generated PTX independently carries
`.target sm_110a`, so a `(10,0)` artifact can never serve `(11,0)`.

## (5) Exact benchmark

`python -m omoe.bench_walloss --candidate --variant
fixed_index_capture_native_gqa_swiglu --out evidence/bench-postfix-wire.json`
(`POSTFIX_COMPILE=1`): samples `[451.116, 318.000, 391.727, 570.280, 332.729]`,
median **391.727 ms** over 5 repeats. Because the wire-in fails closed, this is
the accepted variant latency (toggle-inert); the wide spread (318–570 ms) reflects
shared-box contention on this run, not the wire-in, but every sample is far above
the `275.0 ms` SLA and the accepted `280.747941 ms` layout-off denominator. **No
win.** A paired OFF-vs-ON A/B is degenerate here (both arms execute the identical
eager step); the correctness falsifier, not latency, decides the STOP.

## Decision, recipes, and children

- **STOP / TESTED_STOP.** No default path changed; B200 `(10,0)` preserved; the
  wired candidate is env-gated and fails closed on Thor (capability + explicit env
  + unsafe-capture override all required to even build it). The registered STOP
  condition — "a compiled step that cannot be captured into the accepted graph" —
  is exactly what fired, now with a *correctness* proof (not the prior
  timing-only projection).
- **No strategic ENABLE.** The wire-in is complete substrate, but it produces a
  known-incorrect result on the only path it could take, so it is not a
  default-OFF-but-usable durable win; it is retained solely as a requalification
  scaffold behind an explicit unsafe-capture override.

Recipe outcomes (all three `recipe_ids` classified):
- `torch-compile-fusion-reopens-graph-replay-stop` = **DID_NOT_HOLD** on the Thor
  `FixedIndexActionExecutor` transfer. The recipe's "compile the single step and
  reuse it in the loop" holds only when the *reuse* is a plain call or an
  Inductor-captured graph; a hand-rolled `torch.cuda.graph` replay of the compiled
  step corrupts on sm_110. Recipe transfer line + body addendum updated
  (worker-owned): verify replayed-vs-eager **correctness**, not replay timing.
- `native-fragment-reachability-gates-fuse` = **HELD**. Reachability, proven by
  execution not flag state, gates the ceiling: here the seam is now reachable
  (`prepare_fixed_index` executes, 53 kernels generated) yet the realized ceiling
  is still 0 because the reachable path is numerically invalid — the recipe's
  "flag ≠ execution ≠ *correct* execution" refinement.
- `fixed-contract-vla-megagraph-ladder` = **HELD**. The accepted tip is already at
  the bottom of the boundary ladder (one-capture/nine-replay); the recipe's rule
  "verify capture prerequisites before trusting graph replay" is exactly the
  prerequisite that failed — the compiled step is not capture-safe under a manual
  replay, and the ladder says stop coarsening rather than nest a second graph.

Full-step / vision compile children: the measured Thor evidence establishes that
sm_110 Inductor codegen works but that a compiled single step **cannot be captured
into a manual CUDA graph** correctly. A full-step or vision compile child that
also relies on capturing a `torch.compile`-d callable inside a manual outer CUDA
graph faces the **same** capture-correctness failure and is **not** permitted by
this evidence. Both remain capability-gated and default-off; not self-dispatched.

## Variants and worker-owned changes

- `postfix_compile.py`: added Thor `(11,0)` support to `CompiledPostfixStep`
  (arch-scoped Inductor cache; B200 path byte-unchanged), `enabled_explicit`,
  `prepare_fixed_index` (STOP, fails closed with a documented unsafe-capture
  requalification override), and `_unsafe_capture_override`. Named variants
  `accepted` / `inductor_single_step` retain their B200 `VERDICT` docstrings.
- `__init__.py`: `FixedIndexActionExecutor` gains `_postfix_step_body` (refactor
  of the eager body) and a one-site compiled-step selector in `_captured_step`,
  plus a `prepare_fixed_index` call in `__init__`. Accepted topology
  (one-capture/nine-replay), pointer guards, and the B200 FlatOuter path are
  unchanged; the eager warmup budget is untouched (dispatch count stays 287).
- `tests/test_walloss_postfix_compile.py`: 4 new Thor-path suites (explicit-env
  semantics, fail-closed default, both-capability build, one-step-scope/no-child-graph
  wiring).
- `recipes/torch-compile-fusion-reopens-graph-replay-stop.md` + `recipes/INDEX.md`:
  Thor transfer line + addendum.

## Evidence files (under `runs/walloss05-thor-phase6-postfix-compile-fixedindex-wire/evidence/`)

`wire-verify.json` (53 kernels, sm_110a PTX, bitwise read-only buffers, 1
capture/9 replays), `diag-replay.json` (per-step graph-vs-eager drift),
`diag-native.json` (faithful native-context capture wrong across all warmups/config),
`diag-nocap.json` (compiled correct without capture 7.3e-5 vs wrong captured),
`prove-stop.json` (fail-closed + override-builds-inductor), `capture-fix2.json`
(contaminated official-SwiGLU probe, retained for audit), gate/control logs, and
`bench-postfix-wire.json`. Driver scripts under the same `evidence/` dir.

TASK-DONE walloss05-thor-phase6-postfix-compile-fixedindex-wire

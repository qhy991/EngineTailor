---
slug: walloss05-thor-phase6-swiglu-sm110
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: sole authorized negative-control command stopped on an incorrect candidate call-count assertion before mutation judgment; accepted default untouched
metric_name: e2e_action_chunk_ms
metric_before: 292.9609109996818
metric_after:
metric_direction: lower
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: swiglu-activation-standalone-c-abi=HELD;fused-expert-glue-kernel-count-floor-sm87=HELD;native-fragment-reachability-gates-fuse=HELD;header-jit-source-fusion=NOT_APPLICABLE
direction_id: thor-sm110-swiglu-cabi
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: The source-built SM110 candidate passed its faithful numerical gate, but its sole authorized mutation-control invocation was rejected by an implementation assertion that counted ten action updates instead of the control schedule's nine, so the bounded protocol provides no admissible control or e2e speed verdict.
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: The SM110 native SwiGLU path is retained default-off after a faithful gate pass but a terminal bounded-protocol control failure; no paired latency or default-promotion claim is admissible.
---

# RESULT — Wall-OSS-0.5 native SwiGLU on Thor SM110

## Terminal verdict

**FAIL / TESTED_FAIL / VERIFIER_REJECTED.** The one admitted implementation
passed its faithful candidate gate, but the sole authorized negative-control
command stopped before mutation judgment:

```text
RuntimeError: Wall-OSS native SwiGLU dispatch count 395 != expected 431
CONTROL FAIL
```

The assertion incorrectly assumed the faithful ten-update action schedule.
The skip-final mutation deliberately shortens that schedule to nine updates,
so the exact control count is
`warm 3 + vision 32 + prefix 36 + action (9 * 36) = 395`. The implementation
now encodes 395 and a focused test covers it, but TASK.md permits at most one
control and declares a control failure terminal. I therefore did not rerun the
control, did not run the opposite-order A/B, canonical candidate benchmark, or
final candidate profile, and did not promote the default. No candidate e2e
latency or speedup is claimed.

The explicit accepted rollback and absent-environment selector both remain
`fixed_index_capture_native_gqa`.

## Five-step decision protocol

1. **MEMORY** — Read the task contract, PHILOSOPHY, current campaign
   OBJECTIVE/PLAN and manager evidence, all four declared recipes, the current
   Thor profile and raw trace, the B200 D4 result, and the existing native
   SwiGLU source/build/adapter/tests. B200 behavior was treated only as a
   transfer hypothesis.
2. **EVIDENCE** — Fresh accepted median-of-five latency was
   `292.9609109996818 ms`. Its trace contained 428 BF16 SiLU launches
   (`13.812750 ms`) and 428 BF16 multiply launches (`13.684943 ms`), including
   324+324 children in nine postfix graph replays. Exact live hooks established
   the 32 vision, 36 prefix, 36 step-0 action, and 324 replayed action sites.
3. **HYPOTHESIS** — One source-built standalone kernel could replace each
   reached SiLU/multiply pair while preserving official projections and the
   accepted fixed-index native-GQA graph, recovering more than the
   `5.859218 ms` noise threshold.
4. **TRY** — Rebuilt the existing frozen C ABI exactly once for SM110, selected
   artifacts by exact CUDA capability while retaining SM100, and added one
   fail-closed named candidate. It swaps exactly 104 MLP modules, warms the
   three measured shapes, isolates candidate and accepted graph executors,
   restores official modules in `finally`, forbids artifact override, and has
   no fallback inside the candidate.
5. **JUDGE** — Real-tensor admission projected `15.235402 ms` complete-action
   saving and the faithful gate passed. The first and only control command then
   hit the incorrect count assertion before its numerical mutation check.
   Bounded policy makes this run FAIL regardless of the promising upstream
   evidence.

## Frozen target and identities

| Item | Observed |
|---|---|
| task base / final worker HEAD | `50e911c73c56e013e95095d57b053020d589e87e` / `0fd23e249920f6ac631b9e1f4bdfd4c6a26f994f` |
| model / checkpoint revision | `x-square-robot/wall-oss-0.5` / `b7dc23a82dbf70a65859c9fdd596703234597028` |
| checkpoint config / weights SHA-256 | `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` / `37f8...` (full value in `evidence/runtime-identities-before.json`) |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, ten flow steps, BF16, TF32 off |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, 20 SMs, `CUDA_VISIBLE_DEVICES=0` |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / CUDA `13.0` |
| compiler | nvcc and ptxas `13.0.88` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| overlays | FlashAttention `2.7.4.post1`, `qwen_vl_utils==0.0.11`, `torchdiffeq==0.2.5` |
| Wall-X | commit `35831a3071ca837b10dcdd568aa9d0d2961a1546`; runtime-tree SHA-256 `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` before and after |

All Python, smoke, test, model, CUDA, compilation, SASS, timing, and profiling
work ran as UID/GID 1000 inside `ane-walloss05-thor-runtime`, with the qualified
HOME, worktree-first `PYTHONPATH`, pinned model/Wall-X mounts, campaign TMPDIR,
leased GPU 0, and the shared GPU lock for every GPU/model/compiler command.
The user-preferred host Wall-X venv was not used because Phase 0 established it
does not contain the task-qualified FlashAttention runtime; TASK.md's fixed
dependency-closed container boundary is the dispatch authority.

The external Wall-X checkout had unrelated pre-existing dirty files under
`workspace/wall-oss-kersor/**`; none was touched by this worker. Its verified
runtime tree hash and commit were unchanged.

## Accepted baseline and headroom

The pre-edit accepted authorities all ran in a fresh process:

| Authority | Result |
|---|---|
| faithful gate | **GATE PASS**, rel-L2 `7.048976e-04`, cosine `0.999999762`, finite `(1,32,26)` |
| negative control | **CONTROL PASS**, broken rel-L2 `0.2171872`, cosine `0.978222787` |
| benchmark samples (ms) | `293.5834980016807`, `295.4004899947904`, `292.9609109996818`, `292.36410299199633`, `290.84552299173083` |
| benchmark median / min / max | `292.9609109996818` / `290.84552299173083` / `295.4004899947904` ms |
| noise threshold | `max(2%, 2 ms) = 5.859218219993636 ms` |
| profile wall samples (ms) | `292.9373590013711`, `294.1382349963533`, `293.4202399919741` |
| profile median / GPU busy / gap | `293.4202399919741` / `270.9244990000001` / `22.495740991974003` ms |
| graph topology | one capture, nine graph launches/replays |

The accepted trace split the 428 pairs as follows:

| Scope | SiLU launches / ms | multiply launches / ms |
|---|---:|---:|
| once-per-action eager scopes | 104 / `12.847679` | 104 / `12.699516` |
| nine postfix graph replays | 324 / `0.965071` | 324 / `0.985427` |
| total | 428 / `13.812750` | 428 / `13.684943` |

Live reachability reconciled the source-derived 360 action expectation:
step 0 executes 36 action MLPs eagerly, while one captured 36-MLP postfix step
is replayed nine times, producing 324 graph children and 360 semantic action
pairs. The first capture build additionally invoked 180 action MLPs during
backend/workspace settling and 36 during capture; those are build mechanics,
not extra semantic flow steps.

## Source-built SM110 artifact

Exactly one authorized build ran:

```text
OMOE_SWIGLU_ARCH=sm_110 bash native/swiglu/build.sh
```

| Property | Receipt |
|---|---|
| source / header / build SHA-256 | `dadb4e05442b5f75edb71228aebdf36633594132f01c5a38a867e9aa8d3872fd` / `4d68e4d70e0b35da111e3f1436e9e100f8f497cee74994dd30191dc5febb4bbf` / `b97109bdab5b02316ee86f6f4fbdc36b26e6be279d03ad702c2ec88cd78d24dc` |
| artifact SHA-256 | `3e082d0c7ebf16d11e417453ffed6c0c371afe4ee5a4f749682c7e28112cb6b4` |
| code generation | `-gencode arch=compute_110,code=sm_110`, cubin-only SM110; no PTX/JIT |
| resource use | 24 registers, 0 stack, 0 spill loads/stores, 0 local bytes, 0 barriers |
| dynamic dependencies | libcudart, libstdc++, libgcc_s, libc, aarch64 loader; no torch/c10/tvm-ffi/FlashInfer/SGL |
| memory SASS | two `LDG.E.128.CONSTANT`, one `STG.E.128` |

The retained SM100 artifact remains present and the loader chooses exactly
SM100 or SM110 from the live compute capability. Unsupported capabilities fail
closed.

## Real-tensor admission and integrated proof

All three real gate/up tensors were contiguous CUDA BF16:

| Scope | Gate/up shape | Native rel-L2 / cosine / max-abs | Complete group incumbent -> native |
|---|---|---|---:|
| vision, 32 sites | `(2048,6912)` | `0.002871825` / `0.999995947` / `0.25` | `12.752592 -> 5.784848 ms` |
| prefix, 36 sites | `(606,22016)` | `0.002901502` / `0.999995828` / `0.125` | `13.487824 -> 6.153472 ms` |
| action, 36 sites | `(32,4096)` | `0.001629085` / `0.999998689` / `0.5` | eager step 0 `0.543616 -> 0.572288 ms` |

For the action graph group, 72 incumbent child kernels became 36 native
kernels. Median replay time was `0.1731184 -> 0.0662320 ms`; nine replays
projected `0.961978 ms` saving. Graph capture dispatched 108 warm/capture calls,
replay re-entered Python zero times, and pointers remained stable. The measured
scope projection was:

```text
vision       +6.967744 ms
prefix       +7.334352 ms
action step0 -0.028672 ms
action 9x    +0.961978 ms
total       +15.235402 ms
```

That exceeded the `5.859218 ms` admission threshold, so integration was legal.

The live integrated probe then established:

- 104 exact module swaps and full restoration of original module identities;
- cold/warm native call deltas `287` / `107`;
- one candidate graph capture and replay counters `9 -> 18`;
- all 84 executor static pointers stable;
- two candidate outputs bit-identical;
- candidate versus explicit accepted rel-L2 `0.002639047`, cosine
  `0.999996543`, max-abs `0.006469965`;
- accepted and candidate executors distinct; the explicit accepted rollback
  dispatched zero native SwiGLU calls.

## Candidate gate and terminal control

The one faithful candidate gate passed:

```text
GATE PASS
shape=(1,32,26), finite=True
rel_l2=3.492546e-03
cosine=0.999993801
max_abs=8.704066e-03
```

The sole negative-control command executed the shortened candidate computation
and observed the correct 395 native calls, then the stale 431 assertion raised
while the context exited. Consequently `gate_walloss` never received the
mutated output and could not establish that the mutation was rejected. The
corrected final source is covered by a 395-count unit test, but it is not
reclassified as a control pass.

The gate above preceded a mechanical guard-driven relocation of the swap helper
from a new protected `omoe/ops` file into the already-authorized existing
`omoe/walloss_runtime.py`. Smoke and all focused tests were rerun after that
relocation; the gate/control were not rerun because their one-run budgets were
already consumed.

## Final checks and downstream status

| Check | Result |
|---|---|
| pre-edit and every post-edit smoke | **SMOKE PASS** |
| post-build focused tests | **50 passed** |
| integrated focused tests | **54 passed** |
| final focused tests | **55 passed** |
| strict v2 task contract | **PASS** |
| final oracle guard | **PASS**, judges/oracle untouched |
| final `git diff --check` | **PASS** |
| exact opposite-order A/B | **NOT RUN — control failure is terminal** |
| canonical candidate benchmark | **NOT RUN — WIN preconditions not met** |
| final paired profile | **NOT RUN — WIN preconditions not met** |
| default change / kill switch | **NOT APPLICABLE — no qualifying WIN** |

The first guard invocation correctly rejected the newly created
`omoe/ops/walloss_swiglu.py` as unreviewed op infrastructure despite that path
being named by TASK.md. The same helper was moved into the existing authorized
runtime module and the protected new file was deleted; the final guard passed
without editing guard policy.

## Recipe outcomes and disposition

- `swiglu-activation-standalone-c-abi=HELD` — the existing stable C ABI
  source-built cleanly for SM110, loaded without runtime JIT or torch linkage,
  served every real reached shape, captured, and passed the faithful model
  gate.
- `fused-expert-glue-kernel-count-floor-sm87=HELD` — the transferable
  kernel-count mechanism held on SM110: each action graph group changed from
  36 SiLU + 36 multiply children to 36 native children, with measured replay
  saving. This is mechanism evidence only, not an accepted e2e win.
- `native-fragment-reachability-gates-fuse=HELD` — exact hooks, real-tensor
  shapes, live call counts, graph capture, and projected complete-action saving
  were measured before integration; the projection cleared the admission
  threshold.
- `header-jit-source-fusion=NOT_APPLICABLE` — no dependency-owned header-JIT
  seam exists or was needed. The task explicitly reused the repo-owned
  standalone C ABI and forbade installing or mutating dependencies.

No new recipe was drafted: the successful mechanisms revalidate existing
recipes, while the terminal outcome is a task-local count-invariant mistake,
not a transferable optimization lesson.

No distinct measured residual seam of at least 5% or 1 ms was discovered.
Because correctness qualification stopped at the control, there is no final
candidate profile from which to claim a residual ceiling or recommend another
candidate. Workers do not self-dispatch.

The named `fixed_index_capture_native_gqa_swiglu` variant remains
**KEPT/default-off after bounded FAIL** with its one-block source VERDICT.
Every prior variant remains intact. `RESULT.md` and raw `evidence/**` remain
untracked for supervisor archival; only worker-owned source, tests,
documentation, and the reproducible SM110 artifact were committed.

TASK-DONE walloss05-thor-phase6-swiglu-sm110

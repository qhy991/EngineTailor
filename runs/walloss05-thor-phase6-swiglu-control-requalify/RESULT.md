---
slug: walloss05-thor-phase6-swiglu-control-requalify
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 292.32735399273224
metric_after: 278.89902000606526
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: swiglu-activation-standalone-c-abi=HELD;fused-expert-glue-kernel-count-floor-sm87=HELD;native-fragment-reachability-gates-fuse=HELD;header-jit-source-fusion=NOT_APPLICABLE
direction_id: thor-sm110-swiglu-control-requalify
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The archived cubin-only SM110 SwiGLU composition passed its corrected one-shot control and lowered the explicit native-GQA rollback by 13.428334 ms, exceeding the 5.846547 ms noise threshold.
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: Corrected SM110 native SwiGLU passed gate/control and won the one-resident-model Thor A/B, so it is default-on with explicit native-GQA rollback.
---

# RESULT — corrected SM110 SwiGLU control requalification

## Terminal verdict

**WIN / TESTED_WIN / MEASURED_WIN.** The exact archived
`fixed_index_capture_native_gqa_swiglu` implementation passed the faithful gate
and corrected one-shot negative control. In the frozen one-resident-model
opposite-order A/B it lowered median-of-five complete-action latency from
`292.32735399273224` to `278.89902000606526 ms`, saving
`13.428333986666985 ms` (`4.593594750288348%`). The absolute task bar
(`>=1 ms`) and the noise threshold
`max(2%, 2 ms) = 5.846547079854645 ms` both passed.

The named composition is now the absent-`ANE_WALLOSS_VARIANT` default.
`ANE_WALLOSS_VARIANT=fixed_index_capture_native_gqa` is the documented
zero-native-call rollback.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `PHILOSOPHY.md`, campaign
   OBJECTIVE/PLAN, manager requalification evidence, the archived prior RESULT,
   and all four declared recipes. The prior gate and `15.235402 ms` scope
   projection were treated as admission evidence, not an accepted win.
2. **EVIDENCE** — The archived run measured an accepted
   `292.960911 ms` denominator, a `5.859218 ms` noise threshold, and a
   `15.235402 ms` complete-action scope projection, but exhausted its one-shot
   control on a stale 431-call assertion after the shortened path correctly
   made 395 native calls.
3. **HYPOTHESIS** — Reusing the exact archived source and SM110 artifact, with
   only the already-corrected 395-call invariant, should preserve the accepted
   one-capture/nine-replay native-GQA topology and recover more than timing
   noise without fallback.
4. **TRY** — Smoked the clean base, cherry-picked exactly `cdf715f` then
   `0fd23e2`, rebuilt nothing, verified source/artifact/provenance identity,
   ran the complete 55-test focused suite, smoke, and guard, then consumed
   exactly one faithful candidate gate and one negative control. Only after
   both passed, ran the frozen paired A/B and exact benchmark.
5. **JUDGE** — Gate, control, topology, call-count, pointer, restoration,
   rollback, noise, and absolute latency bars all passed. The qualifying WIN
   permitted the minimal default promotion; focused tests, smoke, and guard
   were rerun after that edit and remained green.

## Frozen target and runtime

| Item | Observed |
|---|---|
| task base | `82d576485a427e7be61668a16d0cacafb4191845` |
| archived source commits reused | `cdf715f`, then `0fd23e2` |
| final worker HEAD | `a995270` |
| model / checkpoint revision | `x-square-robot/wall-oss-0.5` / `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| workload | B=1, two 448×448 cameras, H=32, D=26, ten flow steps, BF16, TF32 off |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, `CUDA_VISIBLE_DEVICES=0` |
| image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| runtime | Torch `2.9.0a0+50eac811a6.nv25.09`, CUDA 13.0, FlashAttention `2.7.4.post1` |

All task Python, tests, model, CUDA, and timing ran as UID/GID 1000 inside
`ane-walloss05-thor-runtime`, with worktree-first `PYTHONPATH`, the pinned
`/mnt` model and Wall-X roots, campaign TMPDIR, GPU 0, and the shared Thor lock
for GPU work. The host Wall-X venv was not used for acceptance because the
campaign had already proven it lacks the task-qualified SM110 FlashAttention
runtime; the dependency-closed container is TASK.md's fixed execution
authority. No package, image, overlay, checkpoint, or external checkout was
mutated.

## Source, artifact, loader, and diff proof

The archived identities reproduced exactly:

| Artifact | SHA-256 |
|---|---|
| `native/swiglu/src/swiglu.cu` | `dadb4e05442b5f75edb71228aebdf36633594132f01c5a38a867e9aa8d3872fd` |
| `native/swiglu/include/omoe_swiglu.h` | `4d68e4d70e0b35da111e3f1436e9e100f8f497cee74994dd30191dc5febb4bbf` |
| `native/swiglu/build.sh` | `b97109bdab5b02316ee86f6f4fbdc36b26e6be279d03ad702c2ec88cd78d24dc` |
| SM110 `.so` | `3e082d0c7ebf16d11e417453ffed6c0c371afe4ee5a4f749682c7e28112cb6b4` |
| SM110 provenance | `eb72530ed6c1f248c682a789ec84405342d81a97b469eb3c9d9e68bfa5ce73ed` |

`cuobjdump -lelf` found only two `swiglu.sm_110.cubin` entries and
`cuobjdump -lptx` found no PTX. Dynamic dependencies were only
`libcudart.so.13`, `libstdc++`, `libgcc_s`, libc, and the AArch64 loader.
On the live leased GPU the loader reported NVIDIA Thor, capability `(11,0)`,
selected `prebuilt/sm_110/libomoe_swiglu.so`, loaded ABI version 1, and did not
use an artifact override.

The final base-to-HEAD diff is confined to all and only the nine declared
paths:

```text
native/swiglu/README.md
native/swiglu/build.sh
native/swiglu/prebuilt/sm_110/libomoe_swiglu.so
native/swiglu/prebuilt/sm_110/provenance.txt
omoe/backends/native_swiglu.py
omoe/walloss_runtime.py
tests/test_native_swiglu.py
tests/test_walloss_fixed_index.py
tests/test_walloss_swiglu.py
```

## Correctness authorities

The sole faithful candidate gate passed:

```text
GATE PASS — rel_l2=3.492546e-03 cosine=0.999993801 shape=(1, 32, 26)
finite=True
```

The immediately following sole negative control passed:

```text
CONTROL PASS — broken_rel_l2=2.171117e-01 broken_cosine=0.978243649
```

The control reached mutation judgment, which is only possible after the
candidate context validates its corrected shortened-path count. Therefore the
one-shot command proves the required 395 native calls rather than the stale
431 assertion from the archived predecessor.

## Frozen opposite-order A/B

Artifact:
`evidence/paired-native-gqa-swiglu-control-r2.json`
(SHA-256
`1dd6247e397978704d98cb6c08ab69b373f4df7d0ab6fadc828b80ebbb658681`).

- One resident model and identical seeded inputs.
- Warmup order: accepted→candidate, then candidate→accepted.
- Measurement order: AB, BA, AB, BA, AB.
- Two warmups and five synchronized complete-action samples per arm.
- No sample discarded and no outlier removal.

| Arm | Samples (ms) | Median / min / max (ms) |
|---|---|---|
| explicit accepted `fixed_index_capture_native_gqa` | `291.769495`, `295.527433`, `291.937180`, `293.169953`, `292.327354` | `292.327354` / `291.769495` / `295.527433` |
| candidate `fixed_index_capture_native_gqa_swiglu` | `279.093955`, `279.245212`, `278.024737`, `278.899020`, `277.455061` | `278.899020` / `277.455061` / `279.245212` |

Result:

```text
accepted - candidate = 13.428333987 ms
candidate improvement = 4.593594750%
noise threshold       = 5.846547080 ms
absolute >=1 ms bar   = PASS
outside noise         = PASS
```

Candidate versus accepted output agreement was:

| Output | rel-L2 | cosine | max-abs |
|---|---:|---:|---:|
| normalized actions | `3.5331086e-3` | `0.999993742` | `0.009149194` |
| actions | `2.6390473e-3` | `0.999996483` | `0.006469965` |

Both outputs were finite `(1,32,26)`. Each arm captured exactly once and
replayed nine times per complete action (`63` replays after seven invocations).
All 84 graph pointers per arm stayed stable; executor objects, graph objects,
and graph storage were distinct. Candidate native dispatch deltas were exactly
`287, 107, 107, 107, 107, 107, 107`; the explicit accepted rollback dispatched
zero native calls on all seven invocations. Every candidate context swapped
exactly 104 MLPs, all official module identities were restored, and the named
candidate's direct native call path admitted no fallback.

## Exact front-matter benchmark

Artifact:
`evidence/bench-walloss-native-gqa-swiglu-control-r2.json`
(SHA-256
`1223168aea779eaa55c7b33b18800dd045dfdde436873f74958b0e66ab1fe482`).

```text
samples_ms = [277.509961, 279.262392, 277.159109, 277.955394, 278.456160]
median     = 277.955394 ms
min / max  = 277.159109 / 279.262392 ms
output     = finite float32 (1,32,26)
```

## Final checks and committed disposition

| Check | Result |
|---|---|
| clean-base smoke | **SMOKE PASS** |
| focused suite before gate | **55 passed** |
| pre-gate smoke / guard | **PASS / PASS** |
| strict v2 task contract | **PASS** |
| faithful gate / control | **GATE PASS / CONTROL PASS** |
| paired A/B / exact benchmark | **WIN / PASS** |
| post-promotion focused suite | **55 passed** |
| post-promotion smoke / guard | **PASS / PASS** |
| final `git diff --check` | **PASS** |

The worker-owned source history contains the two exact cherry-picks plus commit
`a995270` for the measured default promotion and rollback documentation.
`RESULT.md` and `evidence/**` remain ignored/uncommitted for supervisor
archival.

## Recipe outcomes

- `swiglu-activation-standalone-c-abi=HELD` — the archived stable C ABI loaded
  its exact cubin-only SM110 artifact, served every reached real shape, passed
  the faithful model gate, and produced the measured e2e win.
- `fused-expert-glue-kernel-count-floor-sm87=HELD` — the transferable
  kernel-count mechanism held under the Thor graph: each reached SiLU/multiply
  pair became one native activation, preserving one capture/nine replays and
  translating the prior scope projection into a `13.428334 ms` e2e saving.
- `native-fragment-reachability-gates-fuse=HELD` — live call counts proved the
  candidate reached all 32 vision, 36 prefix, and 36 action sites; exact
  cold/warm counts and zero accepted-arm native calls prevented a false
  flag-only win.
- `header-jit-source-fusion=NOT_APPLICABLE` — this bounded task reused the
  repo-owned standalone AOT C ABI exactly and prohibited dependency mutation,
  kernel rebuild, or GEMM-epilogue work.

No new recipe was drafted: the result transfers mechanisms already captured by
the three HELD recipes; the corrected 395-call invariant is task-local rather
than a new general optimization mechanism.

## Variant verdicts

- `fixed_index_capture_native_gqa_swiglu` is **MERGED/default-on**: faithful
  gate and control passed, paired e2e improved
  `292.327→278.899 ms`, and topology/call-count/fallback/restoration proofs
  were green.
- `fixed_index_capture_native_gqa` remains **MERGED/explicit rollback**:
  `ANE_WALLOSS_VARIANT=fixed_index_capture_native_gqa` selected a distinct
  graph and made zero native SwiGLU calls throughout the paired run.

TASK-DONE walloss05-thor-phase6-swiglu-control-requalify

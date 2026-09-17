---
slug: walloss05-thor-phase6-swiglu-container-reverify
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 294.6984890004387
metric_after: 280.7479409966618
metric_direction: lower
sla_target: 290.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: swiglu-activation-standalone-c-abi=HELD;fused-expert-glue-kernel-count-floor-sm87=HELD;native-fragment-reachability-gates-fuse=HELD;header-jit-source-fusion=NOT_APPLICABLE
direction_id: thor-sm110-swiglu-container-reverify
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The byte-identical SM110 SwiGLU candidate passed qualified-container gate and control, met the 290 ms SLA, and saved 13.950548 ms outside the paired noise threshold.
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: Qualified-container re-verification accepted the exact SM110 native SwiGLU default with the explicit native-GQA rollback preserved.
---

# RESULT — qualified-container SM110 SwiGLU re-verification

## Terminal verdict

**WIN / TESTED_WIN / MEASURED_WIN.** The exact three-commit
`fixed_index_capture_native_gqa_swiglu` implementation passed the faithful gate
and negative control in the qualified container. In the frozen one-resident-model
opposite-order A/B, it lowered median-of-five complete-action latency from
`294.6984890004387` to `280.7479409966618 ms`, saving
`13.95054800377693 ms` (`4.7338376423627215%`). The saving exceeded the
`5.893969780008774 ms` noise threshold and the pre-registered absolute 1 ms
anchor.

The exact task benchmark measured `283.56076699856203 ms`, below the
pre-registered `290.0 ms` SLA. The named candidate remains absent-environment
default-on, while
`ANE_WALLOSS_VARIANT=fixed_index_capture_native_gqa` remains the explicit
zero-native-call rollback.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `PHILOSOPHY.md`, the current
   campaign OBJECTIVE and PLAN, the manager's container-reverification
   evidence, `recipes/INDEX.md`, the relevant `EXPERIENCE.md` entries, all four
   declared recipes, and the archived R2 RESULT. The archived R2 worker WIN
   was treated as admission evidence only because its independent verifier
   stopped before model load.
2. **EVIDENCE** — The accepted Thor profile attributes separate BF16 multiply
   (`428` launches / `14.045773 ms`) and SiLU (`428` /
   `13.926967 ms`) to `27.972740 ms`, or `9.408530%` of the profiled
   `297.312533 ms` wall, with 324 reached pairs in the nine postfix replays.
   Archived R2 then measured explicit accepted `292.327354 ms` versus this
   exact candidate `278.899020 ms`, a `13.428334 ms` saving outside noise.
   The only missing authority was a verifier running in the qualified
   container rather than host Python.
3. **HYPOTHESIS** — Byte-identically reconstructing `cdf715f`, `0fd23e2`, and
   `a995270` under the corrected container supervisor should preserve the
   one-capture/nine-replay native-GQA topology, pass the unchanged gate and
   corrected 395-call control, remain below `290 ms`, and save at least 1 ms
   outside `max(2%,2 ms)` noise without fallback.
4. **TRY** — Smoked the clean base, cherry-picked exactly those three commits
   with no conflict, implementation edit, or rebuild, and smoked after every
   cherry-pick. Verified exact tree/artifact identity, ran all 55 focused
   tests, smoke, guard, one faithful gate, and one immediately following
   negative control. Only after both passed, ran the frozen A/B and exact
   benchmark.
5. **JUDGE** — Gate, control, source/artifact identity, loader, topology,
   pointer, restoration, call-count, rollback, noise, paired saving, and
   absolute SLA bars all passed. The configured result is therefore WIN; no
   additional candidate, repair, or promotion edit was attempted.

## Frozen target and runtime

| Item | Observed |
|---|---|
| task base | `1bbbab641d03e3fd4261854f330708d068fc2465` |
| exact source commits reconstructed | `cdf715f`, then `0fd23e2`, then `a995270` |
| worker cherry-pick commits | `e3ce6f6`, `0271352`, `e86fd8a` |
| model / checkpoint revision | `x-square-robot/wall-oss-0.5` / `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Wall-X source | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| workload | B=1, two 448x448 cameras, H=32, D=26, ten flow steps, BF16, TF32 off |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, `CUDA_VISIBLE_DEVICES=0` |
| image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| runtime | Python `3.12.3`, Torch `2.9.0a0+50eac811a6.nv25.09`, CUDA `13.0`, FlashAttention `2.7.4.post1` |

All task Python, tests, model, CUDA, and timing ran as UID/GID 1000 inside
`ane-walloss05-thor-runtime`, with worktree-first `PYTHONPATH`, pinned `/mnt`
model and Wall-X roots, campaign TMPDIR, GPU 0, and the shared Thor lock for GPU
work. The host Wall-X venv remained immutable; the task's fixed boundary
requires its already-qualified dependency-closed container runtime. No package,
image, overlay, checkpoint, external checkout, or shared environment was
mutated.

## Source, artifact, loader, and diff proof

Every final declared path has the same Git blob id as `a995270`. The base-to-HEAD
diff contains all and only:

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

Archived identities reproduced exactly:

| Artifact | SHA-256 |
|---|---|
| `native/swiglu/src/swiglu.cu` | `dadb4e05442b5f75edb71228aebdf36633594132f01c5a38a867e9aa8d3872fd` |
| `native/swiglu/include/omoe_swiglu.h` | `4d68e4d70e0b35da111e3f1436e9e100f8f497cee74994dd30191dc5febb4bbf` |
| `native/swiglu/build.sh` | `b97109bdab5b02316ee86f6f4fbdc36b26e6be279d03ad702c2ec88cd78d24dc` |
| SM110 `.so` | `3e082d0c7ebf16d11e417453ffed6c0c371afe4ee5a4f749682c7e28112cb6b4` |
| SM110 provenance | `eb72530ed6c1f248c682a789ec84405342d81a97b469eb3c9d9e68bfa5ce73ed` |

`cuobjdump -lelf` found exactly two `swiglu.sm_110.cubin` entries and
`cuobjdump -lptx` found no PTX. Dynamic dependencies are only
`libcudart.so.13`, `libstdc++.so.6`, `libgcc_s.so.1`, `libc.so.6`, and the
AArch64 loader.

The live leased-GPU probe reported NVIDIA Thor, capability `(11,0)`, selected
`native/swiglu/prebuilt/sm_110/libomoe_swiglu.so`, loaded ABI version 1, and
confirmed no artifact override. A real `(32,4096)` BF16 call incremented the
native counter by one, returned finite `(32,2048)`, and had max-abs error
`0.0` against the FP32-accumulated reference.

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

The complete focused suite reported `55 passed`, including the explicit
`call_delta == expected_call_delta == 395` shortened-path test. The live
negative control reached mutation judgment, which independently requires the
candidate context's corrected 395-call validation to have passed.

## Frozen opposite-order A/B

Artifact:
`evidence/paired-native-gqa-swiglu-container-r3.json`
(SHA-256
`ba6635e4d79440118e4a110a7ce1ca9b0505970cbe3254960bc3de8ac3c922fd`).

- One resident model and identical seeded inputs.
- Warmups: accepted→candidate, then candidate→accepted.
- Measurements: AB, BA, AB, BA, AB.
- Two warmups and five synchronized complete-action samples per arm.
- No discarded sample and no outlier removal.

| Arm | Samples (ms) | Median / min / max (ms) |
|---|---|---|
| accepted `fixed_index_capture_native_gqa` | `293.322052`, `296.896598`, `296.405913`, `293.822668`, `294.698489` | `294.698489` / `293.322052` / `296.896598` |
| candidate `fixed_index_capture_native_gqa_swiglu` | `280.285729`, `281.074729`, `283.007445`, `280.560776`, `280.747941` | `280.747941` / `280.285729` / `283.007445` |

Result:

```text
accepted - candidate = 13.950548004 ms
candidate improvement = 4.733837642%
noise threshold       = 5.893969780 ms
candidate <=290 ms    = PASS
absolute >=1 ms bar   = PASS
outside noise         = PASS
```

Candidate-versus-accepted output agreement:

| Output | rel-L2 | cosine | max-abs |
|---|---:|---:|---:|
| normalized actions | `3.5331086e-3` | `0.999993742` | `0.009149194` |
| actions | `2.6390473e-3` | `0.999996483` | `0.006469965` |

Both outputs were finite `(1,32,26)` and stable within each arm. Each arm
captured exactly once and replayed nine times per invocation (`63` total
replays after seven invocations). All graph pointers stayed stable; executor
objects, graph objects, and graph storage were distinct. Candidate native
dispatch deltas were exactly `287, 107, 107, 107, 107, 107, 107`; accepted
rollback deltas were all zero. Every candidate context swapped exactly 104
MLPs, all official module identities were restored, and the direct native path
reported no fallback.

## Exact task benchmark

Artifact:
`evidence/bench-walloss-native-gqa-swiglu-container-r3.json`
(SHA-256
`eb0c3ae2ad48563754a48756a4d7e57e34b4a07f656746a368ffc6cfcb912ca0`).

```text
samples_ms = [283.560767, 283.595452, 287.565965, 282.060612, 282.033951]
median     = 283.560767 ms
min / max  = 282.033951 / 287.565965 ms
SLA        = <=290.0 ms PASS
output     = finite float32 (1,32,26)
```

## Checks and committed disposition

| Check | Result |
|---|---|
| clean-base smoke | **SMOKE PASS** |
| smoke after each of three cherry-picks | **PASS / PASS / PASS** |
| final declared-path identity versus `a995270` | **9/9 identical** |
| complete focused suite | **55 passed** |
| pre-gate smoke / oracle guard | **PASS / PASS** |
| strict compiled task contract | **PASS (v2)** |
| faithful gate / negative control | **GATE PASS / CONTROL PASS** |
| frozen paired A/B / exact benchmark | **WIN / SLA PASS** |
| final `git diff --check` | **PASS** |

Worker-owned source and tests are committed solely through the three exact
cherry-picks. `RESULT.md` and `evidence/**` remain ignored and uncommitted for
supervisor archival.

## Recipe outcomes

- `swiglu-activation-standalone-c-abi=HELD` — the stable C ABI selected the
  exact cubin-only SM110 artifact, served every reached real shape, passed the
  faithful model gate, and produced a measured e2e win.
- `fused-expert-glue-kernel-count-floor-sm87=HELD` — its transferable tiny-M,
  in-graph kernel-count mechanism held on Thor: replacing each reached
  SiLU/multiply pair with one native activation preserved graph topology and
  recovered `13.950548 ms` e2e.
- `native-fragment-reachability-gates-fuse=HELD` — live stage/count evidence
  proved execution rather than flag state: exactly 104 MLP sites were swapped,
  cold/warm candidate dispatches were `287/107`, and rollback dispatches were
  zero.
- `header-jit-source-fusion=NOT_APPLICABLE` — this anomaly-scoped task reused
  the exact repo-owned AOT C ABI and prohibited dependency mutation, rebuild,
  or GEMM-epilogue work.

No new recipe was drafted: this run independently re-verifies mechanisms
already represented by the three HELD recipes; the container-supervisor path
correction and 395-call invariant are task-local qualification details.

## Variant verdicts

- `fixed_index_capture_native_gqa_swiglu` remains **MERGED/default-on**. Its
  byte-identical VERDICT docstring records the R2 gate/control and
  `292.327→278.899 ms` evidence; this fresh qualified-container run
  independently confirms it at `294.698→280.748 ms`, with exact benchmark
  `283.561 ms`.
- `fixed_index_capture_native_gqa` remains **MERGED/explicit rollback**.
  Selecting it created a distinct native-GQA graph and produced zero native
  SwiGLU calls throughout the paired run.

TASK-DONE walloss05-thor-phase6-swiglu-container-reverify

---
slug: walloss05-thor-phase3-native-gqa
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 340.1772900033393
metric_after: 292.65563099761494
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: walloss-native-gqa-fixed-attention=HELD;attn-backend-gputime-under-graph=HELD;sdpa-relerr-acceptance-bar-vla=HELD
direction_id: thor-attention-gqa
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "Ordinary FlashAttention-2 native GQA preserves Thor's exact full/postfix bottom-right causal masks, passes the unchanged gate/control, and lowers the one-model opposite-order median action latency from 340.177 to 292.656 ms versus explicit fixed_index_capture_sdpa."
direction_evidence: RESULT.md
direction_reopen_trigger:
summary: "The retained fixed_index_capture_native_gqa path passes every correctness and source invariant and saves 47.522 ms / 13.970% on Thor, so it becomes the absent-environment default with fixed_index_capture_sdpa retained as rollback."
---

# RESULT — Thor retained native-GQA qualification

## Terminal verdict

**WIN / TESTED_WIN / MEASURED_WIN.** The existing
`fixed_index_capture_native_gqa` composition passed the unchanged faithful gate
and negative control, proved exact live mask/layout/backend/capture invariants,
projected above the pre-registered razor, and then lowered the same-model
opposite-order median from `340.177290003` to `292.655630998 ms`.

The saving is `47.521659006 ms` / `13.969674%`, above the `5%` bar and outside
the exact `6.803545800 ms` noise threshold. Native GQA is therefore the
absent-environment default. Explicit
`ANE_WALLOSS_VARIANT=fixed_index_capture_sdpa` remains the rollback, and every
other registered variant remains present.

## Five-step decision protocol

1. **MEMORY** — Read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`, the
   campaign OBJECTIVE/PLAN, the Phase-3 manager evidence, accepted Phase-1
   result/profile, Phase-2 closure, the B200 native-GQA result, current runtime
   and vendor source/tests, `EXPERIENCE.md`, `recipes/INDEX.md`, and all three
   task-declared recipes. B200 supplied a measurement protocol only; no B200
   latency was transferred to Thor.
2. **EVIDENCE** — The accepted Thor profile attributed
   `20.129954 ms / 360` calls to expanded SDPA, or `5.918349%` of
   `340.127862 ms` wall. Source inspection proved explicit
   `attention_mode="native_gqa"` selection, mode-owned executor attributes, and
   fail-closed ordinary FlashAttention-2 use. Pre-edit smoke, 41 focused tests,
   the faithful gate, and the negative control passed.
3. **HYPOTHESIS** — At the exact live full and postfix shapes, avoiding
   expansion from two to sixteen K/V heads would recover at least
   `17.042259 ms` over 36 full plus 324 postfix attention calls, while retaining
   exact bottom-right causal masks and continuous-output gate acceptance.
4. **TRY** — Measured the already retained candidate only. A captured
   CUDA-event microbench compared complete expanded-K/V SDPA with ordinary FA2
   native GQA for both live shapes, retaining 120 samples per route/shape. The
   measured projection cleared the razor, so one one-model AB/BA e2e comparison
   was run. No backend implementation, graph, cache, dtype, dependency, image,
   external checkout, oracle, judge, or harness was changed.
5. **JUDGE** — Projection recovered `29.877120 ms`; paired e2e recovered
   `47.521659 ms / 13.969674%`; final gate/control, exact benchmark, paired
   Kineto/host profile, smoke, tests, task-contract check, and diff check were
   green. This is a default-on WIN, not a sub-bar STOP.

## Frozen target and identities

| Item | Observed |
|---|---|
| task base | `331ffb5737e6249e551ed4c55dcf942b19b75404` |
| model | `x-square-robot/wall-oss-0.5`, revision `b7dc23a82dbf70a65859c9fdd596703234597028` |
| checkpoint config / model | SHA-256 `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` / `37f8f327d3f9c27f056ed078db43c0e39b8caf3df0dc0163cdb8cf92c167968a` |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, exactly ten flow steps, BF16 |
| container | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| execution | Linux/aarch64, UID/GID `1000:1000`, Python `3.12.3` |
| Torch / CUDA / cuDNN | `2.9.0a0+50eac811a6.nv25.09` / `13.0` / `91300` |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, `CUDA_VISIBLE_DEVICES=0`, BF16 supported |
| Wall-X | verified runtime tree at `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| overlays | FlashAttention `2.7.4.post1`, `qwen_vl_utils==0.0.11`, `torchdiffeq==0.2.5` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode `66305/31487090` |
| campaign lease | `/tmp/ane-b200-gpu-0.lock`, device/inode `66305/3145742` |
| target math | matmul TF32 `False`, cuDNN TF32 `False` |

All Python, tests, smoke, model, CUDA, timing, and profiling ran as UID/GID
1000 inside `ane-walloss05-thor-runtime`. Every model/GPU command held the
inode-qualified shared lock after a quiet `nvidia-smi pmon` census. The
portable Wall-X venv was used only for host control and final handoff and was
not mutated.

Artifact: `evidence/runtime-identities.json`.

## Source selection, ownership, and live inputs

The native composition requests `attention_mode="native_gqa"` directly; neither
the native nor SDPA composition reads or mutates `os.environ`. Live executor
state proved distinct objects, distinct graph objects, and disjoint graph
storage:

| Variant | Executor attribute | Capture | Replays per action |
|---|---|---:|---:|
| `fixed_index_capture_sdpa` | `_omoe_fixed_index_executor_sdpa` | 1 | 9 |
| `fixed_index_capture_native_gqa` | `_omoe_fixed_index_executor_native_gqa` | 1 | 9 |

The exact backend-boundary tensors captured before graph timing were finite,
same-device BF16:

| Shape | Q | native K/V | Hq/Hkv | Exact mask row counts |
|---|---|---|---:|---|
| full | `(1,16,638,128)` | `(1,2,638,128)` | 8 | `1..638` |
| postfix | `(1,16,32,128)` | `(1,2,638,128)` | 8 | `607..638` |

Both boolean masks matched bottom-right causal semantics at every row. Thor's
raw persistent prefix cache is FP32 before the already accepted post-cache
coercion; the compared SDPA-expanded and FA2-native backend tensors after that
seam are all BF16. Native K/V occupy `653,312` bytes versus `5,226,496` bytes
after expansion.

The live native candidate made 180 postfix native-GQA Python calls during graph
setup and zero postfix SDPA fallback calls. Its full pass remains the
task-specified 36 eager SDPA calls; each complete action then contains 324
native-GQA postfix calls through nine graph replays.

Artifacts: `evidence/source-selection-proof.txt` and
`evidence/native-gqa-thor-microbench.json`.

## Faithful gate and negative control

The exact named faithful gate passed before timing and again on the final
default-selected source:

| Gate field | Result |
|---|---:|
| output | finite `(1,32,26)` |
| rel-L2 | `7.048976e-04` (bar `<=8e-3`) |
| cosine | `0.999999762` (bar `>=0.999`) |
| max abs | `1.359820e-03` |
| result | **GATE PASS** |

The exact negative control remained sensitive:

| Control field | Result |
|---|---:|
| broken rel-L2 | `2.171872e-01` |
| broken cosine | `0.978222787` |
| broken max abs | `3.774543e-01` |
| result | **CONTROL PASS** |

Artifacts: `evidence/gate-faithful-final.txt` and
`evidence/gate-negative-control-final.txt`.

## Exact-shape captured CUDA-event projection

Each route/shape received 10 warmups followed by 120 retained CUDA-event
samples inside graph replay, with alternating order and no outlier removal.

| Shape / route | Median ms | Min / max ms | Executed kernels |
|---|---:|---:|---:|
| full expanded materialization + SDPA | `0.291936` | `0.288896 / 0.311584` | 8 |
| full ordinary FA2 native GQA | `0.069120` | `0.063744 / 0.089120` | 1 |
| postfix expanded materialization + SDPA | `0.094528` | `0.088864 / 0.105216` | 8 |
| postfix ordinary FA2 native GQA | `0.027072` | `0.025856 / 0.034176` | 2 |

Numerics versus expanded SDPA:

| Shape | rel-L2 | cosine | max abs |
|---|---:|---:|---:|
| full | `5.478135e-04` | `0.999999881` | `0.0078125` |
| postfix | `1.578626e-04` | `1.0` | `0.00390625` |

The traces show `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` for expanded SDPA,
ordinary `flash_fwd_kernel` for full native GQA, and
`flash_fwd_splitkv_kernel` plus its combine kernel for postfix native GQA.
After one priming replay, each route was bit-exact across three compared
replays with a stable output pointer. Capture execution was recorded
separately because the capture output buffer is not the replay result.

The pre-registered projection was:

```text
(0.222816013 ms * 36) + (0.067455998 ms * 324)
= 29.877119713 ms
```

This clears both the frozen `17.042259 ms` e2e razor and
`6.816903720 ms` projected noise threshold, admitting the sole e2e A/B.

The first two evidence-probe invocations stopped before performance sampling:
one intercepted the raw pre-coercion FP32 cache tensors, and one incorrectly
compared capture execution with replay output. Only the corrected,
backend-boundary/replay-to-replay run above produced timing evidence; no
candidate source changed between attempts.

## One-model opposite-order e2e A/B

One model and identical prepared inputs were used. Each explicit arm received
two alternating warmups, then five synchronized samples in
AB/BA/AB/BA/AB order. No sample was removed.

| Arm | Samples (ms) | Median | Min / max |
|---|---|---:|---:|
| `fixed_index_capture_sdpa` | `340.177290, 343.225458, 348.162708, 339.710349, 340.093672` | **340.177290** | 339.710349 / 348.162708 |
| `fixed_index_capture_native_gqa` | `292.345364, 293.080277, 293.926941, 292.503336, 292.655631` | **292.655631** | 292.345364 / 293.926941 |

Improvement is **47.521659 ms / 13.969674% lower**. The exact threshold is
`max(2 ms, 2% * 340.177290 ms) = 6.803546 ms`; the result clears both that
threshold and the 5% bar.

Native output versus explicit SDPA was finite with rel-L2
`6.887433e-04`, cosine `0.999999762`, and max abs `0.001487374`. Each arm was
hash-stable internally. Both mode-owned executors captured once and advanced
exactly 63 replays, `(2 warmups + 5 samples) * 9`.

Artifact: `evidence/paired-native-gqa-thor-ab.json`.

## Exact contract benchmark

The required final command reports:

| Field | Value |
|---|---|
| samples | `291.653, 297.635, 292.066, 294.488, 290.869 ms` |
| median / min / max | `292.066 / 290.869 / 297.635 ms` |
| output | finite `(1,32,26)`, float32 |
| path | `fixed_index_capture_native_gqa` |

Artifact: `evidence/bench-walloss-native-gqa.json`.

## Paired Kineto and host-API profile

The final paired profile loaded one model, alternated two warmups per arm,
measured three synchronized wall samples per arm, and captured one Kineto trace
for each explicit path.

| Measurement | SDPA rollback | Native GQA | Change |
|---|---:|---:|---:|
| wall median | `337.199876 ms` | `289.609165 ms` | `-47.590711 ms` |
| summed kernel GPU busy | `303.864968 ms` | `269.338294 ms` | `-34.526674 ms` |
| wall minus GPU busy | `33.334908 ms` | `20.270871 ms` | `-13.064037 ms` |
| wall-gap share | `9.8858%` | `6.9994%` | `-2.8864 pp` |
| executed child kernels | 28,377 | 26,109 | -2,268 |
| correlated children | 28,377 | 26,109 | -2,268 |
| host kernel-launch calls | 5,040 | 5,040 | 0 |
| host graph launches | 9 | 9 | 0 |

Action-attention kernel census:

| Arm / symbol | Count | GPU time |
|---|---:|---:|
| SDPA `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` | 360 | `20.159999 ms` |
| native eager-full `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` | 36 | `8.206437 ms` |
| native postfix `flash_fwd_splitkv_kernel` | 324 | `4.706021 ms` |
| native postfix split-KV combine | 324 | `1.573399 ms` |

The common 32-call vision `flash_fwd_kernel` measured `4.166392 ms` on the SDPA
trace and `3.947823 ms` on the native trace. Including vision, total
attention-symbol time was `24.326391` versus `18.433680 ms`. The action
attention substitution itself recovered `5.674142 ms`; the rest of the
`34.526674 ms` GPU-busy reduction is consistent with eliminated K/V expansion
and associated graph work.

Artifact: `evidence/profile-pair-native-gqa/profile-pair.json`; raw Kineto
traces are beside it.

## Final source state and validation

The qualifying source change only selects the retained candidate by default
and records its verdict:

- `omoe/walloss_runtime.py` — absent-environment fallback now selects
  `fixed_index_capture_native_gqa`; native is `MERGED/default-on`, while SDPA
  is `KEPT/default-off rollback`;
- `vendor/walloss_fixed_index/README.md` — Thor gate/A-B evidence and explicit
  SDPA rollback;
- `tests/test_walloss_native_gqa.py` — default and rollback expectations;
- `tests/test_walloss_fixed_index.py` — the pre-existing registry assertion was
  updated to the newly qualified default so the complete required focused
  suite remains internally consistent. This test-only coupled expectation is
  the sole changed path not named in the task's anticipated source-path list;
  no protected test, implementation, oracle, or judge changed.

Final source hashes:

| Path | SHA-256 |
|---|---|
| `omoe/walloss_runtime.py` | `0e2e43d33fae28501c6452770020be7de759d8ef4f2b2f497860bb2dfee1eba5` |
| `vendor/walloss_fixed_index/README.md` | `9c4184ee2c178a6ced4dee00749f949db28c280016b0878d0643d6a9ad1dd401` |
| `tests/test_walloss_native_gqa.py` | `e6bf4c66a6ae4b62a7a8085a9707218ab152babdf7bad74f20493431b78ca432` |
| `tests/test_walloss_fixed_index.py` | `03d82d1be9ef75c8bcd9b960abae1ad61a57dcb85936a038aa1c89c36583bcf2` |
| unchanged `vendor/walloss_fixed_index/__init__.py` | `2144567435dd884de674e44e0c3db4ed9df388617dcd9f16aa3449eea60af498` |
| unchanged `vendor/walloss_fixed_index/native_gqa.py` | `6de595efabacd1278514b17992b8fc825bc92b02887eb67fe2feceaa44c54e29` |

| Check | Result |
|---|---|
| pre-edit smoke | **SMOKE PASS** |
| pre-edit focused suite | **41 passed** |
| final smoke | **SMOKE PASS** |
| final focused suite | **42 passed** |
| faithful gate / control | **GATE PASS / CONTROL PASS** |
| task contract | **PASS (v2)** |
| `git diff --check` | **PASS** |
| oracle/judge guard | **PASS** |

## Recipe outcomes and variant disposition

- `walloss-native-gqa-fixed-attention=HELD` — the recipe's exact live-mask,
  native-layout, captured CUDA-event projection, gate, and e2e sequence
  transferred from B200 to SM110; the Thor result is an independent
  `13.969674%` WIN.
- `attn-backend-gputime-under-graph=HELD` — CUDA events inside replay prevented
  an eager-dispatch claim; the accepted route then won both graph GPU busy and
  complete e2e.
- `sdpa-relerr-acceptance-bar-vla=HELD` — op-level max error was exploratory
  only; the unchanged continuous-output gate accepted the full native
  composition at rel-L2 `7.048976e-04`.

This run revalidates the existing native-GQA recipe on Thor and adds no distinct
generalizable mechanism, so it does not duplicate the recipe. The manager can
append the independently verified Thor transfer during recipe curation.

All registered runtime variants remain:

| Variant | Disposition |
|---|---|
| `fixed_index_capture_native_gqa` | **MERGED/default-on** by this Thor WIN |
| `fixed_index_capture_sdpa` | **KEPT/default-off rollback** by this A/B |
| `fixed_index_capture` | **KEPT/default-off** with its original history |
| `fused_rmsnorm` | **MERGED/default-off** prior verified win |
| `official_eager` | **MERGED candidate seam**, faithful reference-shaped fallback |
| `fixed_index_flat_outer` | **EXPERIMENTAL/default-off** |
| `fixed_index_flat_outer_vision_graph` | **EXPERIMENTAL/default-off** |
| `fixed_index_flat_outer_vision_graph_prepared` | **EXPERIMENTAL/default-off** |
| `cuda_graph_replay` | **REJECTED/default-off** with its original reopen trigger |

Raw evidence remains untracked under `evidence/` for orchestrator archival.

TASK-DONE walloss05-thor-phase3-native-gqa

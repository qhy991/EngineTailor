---
slug: walloss05-thor-phase0-container-bf16
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: faithful gate blocked before model construction because the stock image lacks qwen_vl_utils, leaving the qwen2_5 adapter registry empty
metric_name: bf16_fused_rmsnorm_e2e_action_chunk_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: rmsnorm-fused-kernel-substitution=NOT_APPLICABLE;fixed-contract-vla-megagraph-ladder=NOT_APPLICABLE
direction_id: thor-phase0-container-bf16
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The exact stock image verifies FlashAttention and all pinned source/checkpoint identities, but its unchanged Wall-X load path cannot register qwen2_5 because qwen_vl_utils is absent, so the faithful BF16 gate fails before model construction.
direction_evidence: RESULT.md
direction_reopen_trigger: A single-owner image qualification adds and hash-pins the Wall-X-required qwen_vl_utils dependency without changing the oracle, gate, benchmark, source checkout, or checkpoint; then a fresh read-only task reruns the unchanged gate first.
stop_reason: CORRECTNESS_FAIL
summary: Stock-image identities and the SM110 FlashAttention call verified, but missing qwen_vl_utils left the Wall-X adapter registry empty and the sole faithful gate failed before model construction.
---

# RESULT — Wall-OSS-0.5 Thor stock-container BF16 qualification

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The exact immutable image, pinned
FlashAttention files and functional call, Wall-X source closure, checkpoint,
sidecar, smoke, and focused non-skipped tests verified. The one configured
faithful gate ended in exactly one terminal `GATE FAIL`:

```text
runtime failure: ValueError: unknown architecture='qwen2_5', registered=[]
GATE FAIL — ValueError: unknown architecture='qwen2_5', registered=[]
```

A read-only direct import after the gate exposed the swallowed registration
failure:

```text
wall_x._vendor.harrix.adapters.variants.qwen2_5
  -> wall_x._vendor.harrix.adapters.qwen_vlact
  -> ModuleNotFoundError: No module named 'qwen_vl_utils'
```

The official adapter package discovers variants dynamically and catches
`ImportError`, so this missing dependency leaves `ADAPTER_REGISTRY` empty and
the unchanged loader fails at `build_adapter(cfg)`. No model was constructed
and no action output was produced. The task forbids package installation,
container/source repair, or a gate retry.

Consequently oracle self-consistency, candidate rel-L2/cosine/max-abs, output
shape/dtype, runtime attention manifest, negative control, eager benchmark,
and fused-RMSNorm benchmark are unavailable. `metric_before` and
`metric_after` are intentionally blank; no historical or partial number is
relabelled as a fresh Thor denominator.

## Five-step decision protocol

1. **MEMORY** — Consulted `recipes/INDEX.md`, both task-declared recipes, and
   the Wall-OSS/RMSNorm/graph entries in `EXPERIENCE.md`. Prior B200 wins are
   reuse and sequencing hypotheses only, not Thor performance evidence.
2. **EVIDENCE** — Read the `omoe-profiling` skill. This measurement-only task
   expressly forbids profile/graph candidates, so the appropriate evidence was
   the existing 100% admission-headroom citation plus the exact image/vendor
   manifest, functional FlashAttention probe, source/checkpoint verification,
   smoke, focused suite, and faithful gate. No wall-share, NSYS, NCU, or
   latency claim was manufactured.
3. **HYPOTHESIS** — The owner-pinned source/checkpoint plus the exact stock
   image would admit the unchanged BF16 eager oracle and inherited
   `fused_rmsnorm` candidate. The image and FlashAttention sub-hypotheses held;
   the full admission hypothesis was falsified by the absent
   `qwen_vl_utils` dependency.
4. **TRY** — Ran the configured faithful gate once under the shared lock on
   leased `CUDA_VISIBLE_DEVICES=0`, immediately after a quiet
   `nvidia-smi pmon` census. No source, package, image, container layer,
   checkpoint, Wall-X, judge, harness, candidate, or default was changed.
5. **JUDGE** — The task requires `FAIL / TESTED_FAIL / CORRECTNESS_FAIL` when
   the faithful gate is red. The dependent control and timing commands were
   therefore inadmissible and were not run. Reopen only with a separately
   owner-qualified, hash-pinned image dependency closure, then dispatch a fresh
   read-only qualification beginning at the unchanged gate.

## Required evidence

### Target, image, runtime, and locks

| Item | Observed |
|---|---|
| task base | `ea2613a05470693fa3eb8aadd8d3c17f96831e31` |
| initial task tree | `d52742afdfc0e795bbb21c5105368b68222bd351` |
| worker commit | `a0005c6fa9abd6ae1e1179f4e1dcf845f97338b8` |
| worker diff | empty provenance commit; zero changed paths |
| container ID | `ecf508d64cfa6e5d6e0062c51cb1576cac2317b3d14c3894dc4bef68d81de503` |
| immutable image ID | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| container identity | `linux/arm64`, network `none`, configured and exec UID/GID `1000:1000` |
| mounts | `/home/wwxq/Projects -> /mnt`; campaign tmpdir and leased-lock bind mounts only |
| Python | `3.12.3`, `/usr/bin/python` in the task-mandated stock container |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / `13.0` |
| GPU / lease | NVIDIA Thor, SM110, BF16 supported, `CUDA_VISIBLE_DEVICES=0` |
| driver | `580.00` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device `66305`, inode `31487090` |
| campaign lease lock | `/tmp/ane-b200-gpu-0.lock`, device `66305`, inode `3145742` |
| GPU process census | no compute or graphics process reported before the functional probe or faithful gate |
| workload | B=1, two 448x448 cameras, H=32, D=26, exactly ten flow steps, BF16 |

The image ID matches the front matter exactly. The pre/post sorted
`docker diff` sets have the same SHA-256
`5134c23c3fcb8328914bd07a2ecc8e69234e7df88bbecc4d6305e15edb18ea99`
and zero differing lines, proving these commands did not mutate the container
writable layer.

### FlashAttention and vendor inventory

FlashAttention distribution `2.7.4.post1` was imported from the stock image.
All three manager-pinned files matched:

| File | SHA-256 |
|---|---|
| `flash_attn_2_cuda.cpython-312-aarch64-linux-gnu.so` | `29339977e36fe7f3ee49741344b132c351483f5453d95be9a546739993911b05` |
| `flash_attn/flash_attn_interface.py` | `d8eaf989a5401fedd23d11a336a7f38e67596d0a4d5a279df14cbe2d7de2ed75` |
| `flash_attn/layers/rotary.py` | `32ab1467e1b16b439c60bb4bf0eb231c83a4ab24da7101e4306a6a0036b67ba4` |

The hashes were identical after all commands. Under the shared lock, a BF16
`flash_attn_func` call on `(1,128,8,64)` completed on SM110 with finite BF16
output and max absolute difference `1.220703125e-4` versus Torch SDPA. TF32 was
explicitly off for that functional probe.

`python scripts/probe_vendor_env.py --require` preserved stdout, stderr, and
exit status `1`. Its only missing tip-critical package was FlashInfer; the task
explicitly classifies that as an inventory skip for this BF16 qualification.
DeepGEMM, sgl-kernel, SGLang, and `flash_attn.cute` were absent; Triton `3.4.0`
was present. No package operation occurred. The separate Wall-X-required
`qwen_vl_utils` miss was not part of that generic probe and became blocking
only when the unchanged model gate exercised adapter registration.

### Source, checkpoint, and sidecar

| Item | Observed |
|---|---|
| Wall-X HEAD | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| imported Wall-X | `/mnt/users/caozhisen/wall-x/wall_x/__init__.py` |
| runtime/build closure SHA-256 | `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` |
| checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| model size / SHA-256 | `8331486672` / `37f8f327d3f9c27f056ed078db43c0e39b8caf3df0dc0163cdb8cf92c167968a` |
| Thor sidecar size / SHA-256 | `1159` / `43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0` |

All nine semantic checkpoint inputs matched their pinned sizes and SHA-256
values both before and after execution. Config verification resolved
`qwen2_5_vl`, 36 language/action layers, 32 vision layers,
FlashAttention-2, H=32, D=26, ten flow steps, and both 448x448 cameras. The
targeted Wall-X runtime/build closure check passed before and after; its
pre-existing changes remain confined to the explicitly waived
`workspace/wall-oss-kersor/**` subtree.

### Tests, smoke, gate, and metric disposition

| Required item | Result |
|---|---|
| focused suite | exit 0: `10 passed, 1 skipped`; the skip is the test's hardcoded host `/home/.../wall-x` path, absent by design in the mandated `/mnt` container |
| equivalent runtime-tree assertion | PASS independently through the unchanged loader: exact closure SHA-256 matched |
| initial smoke | **SMOKE PASS** |
| final smoke | **SMOKE PASS** |
| faithful gate | **GATE FAIL**, missing `qwen_vl_utils` leaves adapter registry empty |
| terminal `GATE PASS` count | 0 |
| oracle exact self-consistency | unavailable; model was not constructed |
| candidate rel-L2 / cosine / max-abs | unavailable |
| output shape / dtype / finite | unavailable |
| runtime attention / TF32 gate manifest | unavailable; bundle did not load |
| negative control | not run; dependent faithful admission was red |
| eager oracle benchmark | not run; no accepted oracle |
| fused-RMSNorm benchmark | not run; no accepted candidate |
| `bf16_fused_rmsnorm_e2e_action_chunk_ms` | unavailable; no latency claim |

The exact focused command could not produce the task prose's requested
`11 passed` because `tests/test_loader_walloss_thor.py` hardcodes the host path
`/home/wwxq/Projects/users/caozhisen/wall-x`, while this task simultaneously
requires the stock container's equivalent mount
`/mnt/users/caozhisen/wall-x` and forbids modifying the container. The one
skipped assertion was re-established against the mounted checkout by the
loader's exact pinned closure verifier. This discrepancy does not hide the
independent terminal failure: the configured end-to-end gate is red.

Raw receipts remain ignored/untracked under `evidence/`.

## Recipe outcomes

- `rmsnorm-fused-kernel-substitution=NOT_APPLICABLE` — its preconditions were
  never reached: the official model could not be constructed, the candidate
  did not run, and no Thor denominator exists. The inherited candidate stayed
  selected and unchanged, but no transfer result is inferred.
- `fixed-contract-vla-megagraph-ladder=NOT_APPLICABLE` — its first
  prerequisite is a qualified current fixed-contract baseline. Admission
  failed before that baseline, and the task forbade graph/profile work. No
  transfer result is inferred.

## Source, variant, and delivery disposition

- Product/default/vendor/dependency/oracle/gate/benchmark/harness edits: **0**.
- Optimization candidates or new variants: **0**.
- Existing variants and `VERDICT` docstrings remain unchanged.
- Worker-owned commit: the required empty provenance commit only.
- `RESULT.md`, raw `evidence/`, and all `runs/**` artifacts remain uncommitted.
- Integration policy: archive-only; this FAIL is not a performance verdict.

TASK-DONE walloss05-thor-phase0-container-bf16

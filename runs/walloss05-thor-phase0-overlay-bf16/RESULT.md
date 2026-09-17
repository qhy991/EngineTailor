---
slug: walloss05-thor-phase0-overlay-bf16
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "faithful gate blocked before model construction because the stock image plus qwen_vl_utils overlay lacks Wall-X's declared torchdiffeq dependency"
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
direction_reason: "The exact stock image plus hash-pinned qwen_vl_utils overlay clears the prior adapter-registration blocker, but the unchanged Wall-X Qwen2.5 model import requires absent torchdiffeq, so the faithful BF16 gate fails before model construction."
direction_evidence: RESULT.md
direction_reopen_trigger: "A single-owner immutable-runtime qualification supplies Wall-X's declared torchdiffeq==0.2.5 through a hash-pinned read-only overlay or image layer, verifies the complete declared runtime dependency closure, and dispatches a fresh gate-first task."
stop_reason: CORRECTNESS_FAIL
summary: "Image, overlay, source, checkpoint, focused tests, and smoke verified, but absent torchdiffeq stopped the sole faithful gate before model construction; no control or BF16 timing denominator is admissible."
---

# RESULT — Wall-OSS-0.5 Thor overlay-runtime BF16 qualification

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The exact immutable image,
FlashAttention package, read-only `qwen_vl_utils==0.0.11` overlay, Wall-X
source closure, checkpoint, sidecar, focused tests, and smoke all verified.
The one configured faithful gate ended in exactly one terminal failure:

```text
runtime failure: ModuleNotFoundError: No module named 'torchdiffeq'
GATE FAIL — ModuleNotFoundError: No module named 'torchdiffeq'
```

The newly reachable Wall-X Qwen2.5 model files import
`from torchdiffeq import odeint`, and the pinned Wall-X `requirements.txt`
declares `torchdiffeq==0.2.5`. The stock image has no importable distribution:

```text
torchdiffeq_spec None
declared None
```

The task forbids dependency repair, package/image/overlay mutation, and a gate
retry. No model was constructed and no action output was produced. Therefore
the dependent negative control, eager-oracle benchmark, and fused-RMSNorm
benchmark were not run. Oracle self-consistency, candidate agreement metrics,
output metadata, target-path TF32 state, and latency denominators are
unavailable. `metric_before` and `metric_after` are intentionally blank.

## Five-step decision protocol

1. **MEMORY** — Consulted `recipes/INDEX.md`, both task-declared recipes, the
   prior archived Thor container result, and the Wall-OSS/RMSNorm/graph entries
   in `EXPERIENCE.md`. B200 results remain transfer hypotheses, not Thor
   performance evidence.
2. **EVIDENCE** — Read the `omoe-profiling` skill. This measurement-only task
   expressly forbids profile, graph, repair, and optimization candidates, so
   the relevant measured headroom was the cited 100% model-admission blocker.
   The evidence ladder was exact image/overlay/package identities, source and
   checkpoint manifests, focused tests, smoke, vendor inventory, quiet GPU
   census, and the unchanged faithful gate. No wall-share, NSYS, NCU, or
   latency claim was manufactured.
3. **HYPOTHESIS** — Adding the exact declared `qwen_vl_utils` dependency as a
   read-only overlay would complete stock-image dependency admission and allow
   the unchanged BF16 gate to construct the official model. The overlay and
   adapter-registration sub-hypotheses held; complete admission was falsified
   by the next declared dependency, `torchdiffeq==0.2.5`, being absent.
4. **TRY** — Ran the configured faithful gate once under the shared lock on
   leased `CUDA_VISIBLE_DEVICES=0`, immediately after a quiet
   `nvidia-smi pmon` census. No source, package, image, container layer,
   checkpoint, Wall-X, overlay, judge, harness, candidate, or default changed.
5. **JUDGE** — TASK requires `FAIL / TESTED_FAIL / CORRECTNESS_FAIL` when the
   faithful gate is red. The control and timing commands were consequently
   inadmissible. Reopen only after a single-owner immutable-runtime
   qualification supplies the exact declared dependency and audits the full
   Wall-X runtime requirement closure, then use a fresh gate-first dispatch.

## Required evidence

### Task, image, runtime, mounts, and locks

| Item | Observed |
|---|---|
| task base / initial HEAD | `9a1c8020fdffb73f9c0ad143e674e816a8d962cb` |
| initial/final task tree | `6de2aeff200af09f6d3a5569b19768d7d9ca61b6` |
| worker commit | `812181f` — required empty provenance commit |
| worker diff | zero changed paths; commit tree is identical to the task base tree |
| main HEAD / tree, before and after | `6f4ab49901ed81a00686af54ecc14a07a6103328` / `39b4357ca1c601aa8779b4c56018107ea796f58b` |
| container ID | `7a86687169e6a0f608942af3690af9237c545a166bdaaa95ea515d4ff849a2fa` |
| immutable image ID | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| container identity | Linux/aarch64, network `none`, configured and exec UID/GID `1000:1000` |
| Python | `3.12.3`, `/usr/bin/python` |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / `13.0` |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, BF16 supported, `CUDA_VISIBLE_DEVICES=0` |
| GPU memory | `131881119744` bytes |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device `66305`, inode `31487090` |
| campaign lease lock | `/tmp/ane-b200-gpu-0.lock`, device `66305`, inode `3145742` |
| GPU process census | no compute or graphics process before the faithful gate |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, ten flow steps, BF16 |

All Docker-inspected mounts and access modes were:

| Source | Destination | Mode |
|---|---|---|
| `/lib/aarch64-linux-gnu/libutempter.so.0` | `/lib/aarch64-linux-gnu/libutempter.so.0` | read-only |
| `/home/wwxq/Projects` | `/mnt` | read-write |
| `/home/wwxq/Projects` | `/home/wwxq/Projects` | read-write |
| overlay `qwen_vl_utils-0.0.11.dist-info` | `/usr/local/lib/python3.12/dist-packages/qwen_vl_utils-0.0.11.dist-info` | read-only |
| `/lib/aarch64-linux-gnu/libevent_core-2.1.so.7` | `/lib/aarch64-linux-gnu/libevent_core-2.1.so.7` | read-only |
| overlay `qwen_vl_utils` | `/usr/local/lib/python3.12/dist-packages/qwen_vl_utils` | read-only |
| `/tmp/ane-b200-gpu-0.lock` | `/tmp/ane-b200-gpu-0.lock` | read-write |
| `/tmp/tmux-1000` | `/tmp/tmux-1000` | read-write |
| `/tmp/ane-walloss05-thor-fp8` | `/tmp/ane-walloss05-thor-fp8` | read-write |
| `/usr/bin/tmux` | `/usr/local/bin/tmux` | read-only |

The sorted `docker diff` digest was identical before and after all commands:
`a638c6570e19566d4d5f7f00429371ab76e0055fa8e3e3da1495a7e2d87786e0`.
The pip and dpkg inventory digests were likewise unchanged:
`6cb8102ee06a8eb1a9bbba0234343c15243beb534f01741d85b45443a7a4ca5f`
and
`eae1c40d86c9d7665574d987582f7abbd6c44ea92c3e2c68d6531aa0b691f931`.

The stock process starts with both legacy Torch TF32 flags `True` because the
image declares `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`. The unchanged
`model_walloss.configure_runtime()` normally pins matmul and cuDNN TF32 off
before inference, but the faithful gate failed during Wall-X model import
before model construction and before its target manifest could attest those
flags. No TF32-off execution or output is claimed.

### Overlay and FlashAttention identities

The canonical path-sorted seven-file overlay manifest recomputed to:

```text
6f3344161a123a1cfef8fe308b7a88346ec18b0a32c07de723c2282a56bca776
```

The distribution is `qwen-vl-utils==0.0.11`, imports from the read-only stock
site-package destination, and registers exactly `['qwen2_5']`. Individual
payload hashes were:

| File | SHA-256 |
|---|---|
| `qwen_vl_utils-0.0.11.dist-info/INSTALLER` | `e6184ce10e266134fdcfa401e8f1a95005bcd4f18d16b62b757323e2833fe9a9` |
| `qwen_vl_utils-0.0.11.dist-info/METADATA` | `cd409cfb5bd0c01c2f9c43e3ad84876546e3d2ccc8bacd5f6c0669362f0f1231` |
| `qwen_vl_utils-0.0.11.dist-info/RECORD` | `070787b656ce87b286ba1819fa34cb8146fcfdc8ad1f6ebfdfe7ac667bbc4a5f` |
| `qwen_vl_utils-0.0.11.dist-info/REQUESTED` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `qwen_vl_utils-0.0.11.dist-info/WHEEL` | `aad0b0a12256807936d52d4a6f88a1773236ae527564a688bab4e3fe780e8724` |
| `qwen_vl_utils/__init__.py` | `a0c454a56f2ba478731013afe1ba5d5d9caff652fe0ce51be1c315476e5c7905` |
| `qwen_vl_utils/vision_process.py` | `77a14dda7d6f3ddf1a1280c75d14f3424155d409296accdee8fb7ebbe883866e` |

FlashAttention distribution `2.7.4.post1` was present. All three manager-pinned
files matched before and after:

| File | SHA-256 |
|---|---|
| `flash_attn_2_cuda.cpython-312-aarch64-linux-gnu.so` | `29339977e36fe7f3ee49741344b132c351483f5453d95be9a546739993911b05` |
| `flash_attn/flash_attn_interface.py` | `d8eaf989a5401fedd23d11a336a7f38e67596d0a4d5a279df14cbe2d7de2ed75` |
| `flash_attn/layers/rotary.py` | `32ab1467e1b16b439c60bb4bf0eb231c83a4ab24da7101e4306a6a0036b67ba4` |

### Source, checkpoint, and sidecar

| Item | Observed |
|---|---|
| Wall-X HEAD | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| runtime/build closure SHA-256 | `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` |
| checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Thor sidecar size / SHA-256 | `1159` / `43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0` |

The protected `wall_x/**` and tracked `pyproject.toml`/`uv.lock` closure stayed
clean. Existing unrelated Wall-X changes remained confined to the loader's
explicitly waived `workspace/wall-oss-kersor/**` subtree. The pre-existing
untracked root `uv.lock` is absent from the pinned commit tree and is explicitly
ignored by the fail-closed closure verifier.

All nine semantic checkpoint inputs matched the same sizes and hashes before
and after:

| File | Bytes | SHA-256 |
|---|---:|---|
| `model.safetensors` | 8331486672 | `37f8f327d3f9c27f056ed078db43c0e39b8caf3df0dc0163cdb8cf92c167968a` |
| `config.json` | 2148 | `9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a` |
| `ar_normalizer_action.pth` | 41654 | `2b39692f6670d9367adf93c1bf8a002f68ed44e0d6ab3be5e7cc0e551f9e9f0e` |
| `normalizer_action.pth` | 41242 | `62f3bf32e68f09968c56b88a279a796801f8bef1bb2a7ba88c8fcb343d89ba02` |
| `normalizer_propri.pth` | 41242 | `9f3c34fac521f1ca365993c9dc5b8c6e49aa453605ed996d03078a8e0296b589` |
| `preprocessor_config.json` | 350 | `f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0` |
| `tokenizer.json` | 7031645 | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| `tokenizer_config.json` | 7255 | `4827803832328bf1e43f274f6ccdeffecb3a4c406f51a19a96db404902512fe9` |
| `vocab.json` | 2776833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |

### Tests, smoke, vendor inventory, gate, and metric disposition

| Required item | Result |
|---|---|
| focused suite | **PASS**, `11 passed in 0.51s` |
| initial smoke | **SMOKE PASS** |
| final smoke | **SMOKE PASS** |
| vendor probe | exit 1 only for absent FlashInfer; Torch 2.9, Triton 3.4, and FlashAttention present; DeepGEMM, sgl-kernel, SGLang, and `flash_attn.cute` absent as task-authorized inventory skips |
| faithful gate | exactly one **GATE FAIL**, missing `torchdiffeq` before model construction |
| terminal `GATE PASS` count | 0 |
| oracle exact self-consistency | unavailable; model was not constructed |
| candidate rel-L2 / cosine / max-abs | unavailable |
| output shape / dtype / finite | unavailable |
| runtime attention / target TF32 manifest | unavailable; bundle did not load |
| negative control | not run; dependent faithful admission was red |
| eager oracle benchmark | not run; no accepted oracle |
| fused-RMSNorm benchmark | not run; no accepted candidate |
| `bf16_fused_rmsnorm_e2e_action_chunk_ms` | unavailable; no latency claim |

## Recipe outcomes

- `rmsnorm-fused-kernel-substitution=NOT_APPLICABLE` — model construction and
  the candidate path were never reached, so no Thor RMSNorm denominator or
  transfer result exists.
- `fixed-contract-vla-megagraph-ladder=NOT_APPLICABLE` — its first prerequisite
  is a qualified fixed-contract baseline. Admission failed before that
  baseline, and this task forbids graph/profile work.

## Source, variant, and delivery disposition

- Product/default/vendor/dependency/oracle/gate/benchmark/harness edits: **0**.
- Optimization candidates or new variants: **0**.
- Existing variants and `VERDICT` docstrings remain unchanged.
- Worker-owned commit: the required empty provenance commit only.
- No benchmark receipts were generated because faithful admission failed.
- `RESULT.md` remains untracked; no `runs/**` artifact was added or committed.
- Integration policy: archive-only; this FAIL is not a performance verdict.

TASK-DONE walloss05-thor-phase0-overlay-bf16

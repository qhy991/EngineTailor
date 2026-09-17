---
slug: walloss05-thor-owner-bf16-requalify
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: bf16_fused_rmsnorm_e2e_action_chunk_ms
metric_before: 609.6500049970928
metric_after: 609.6500049970928
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: rmsnorm-fused-kernel-substitution=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: thor-phase0-pin-bf16
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The exact owner-landed c354103 source pin qualifies unchanged in the dependency-closed immutable Thor runtime: identity, focused tests, smoke, faithful gate, negative control, and both BF16 denominators are green."
direction_evidence: RESULT.md
direction_reopen_trigger:
stop_reason: MEASUREMENT_COMPLETE
summary: "The owner-landed Thor BF16 pin passed read-only requalification with one faithful gate, one negative control, and quiet eager plus explicit fused-RMSNorm median-of-five denominators."
---

# RESULT — owner-landed Thor BF16 source-pin requalification

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP / MEASUREMENT_COMPLETE.** The exact
owner-landed `c354103` three-path unit remains present and unchanged. In the
already qualified dependency-closed Thor runtime, all 11 focused tests and
both smoke runs passed, the unchanged faithful gate printed exactly one
`GATE PASS`, and the negative control printed exactly one `CONTROL PASS`.
The official eager and explicit `fused_rmsnorm` paths each completed the
prescribed quiet median-of-five measurement.

This is measurement-complete source qualification. It is not a performance
WIN, does not change the default, has no strategic merge, and does not
authorize another task. The primary front-matter value therefore records the
fresh explicit `fused_rmsnorm` denominator unchanged on both sides:
`609.6500049970928 -> 609.6500049970928 ms`. The eager and fused measurements
below are independent qualification denominators, not a paired speedup claim.

## Five-step decision protocol

1. **MEMORY** — Read `PHILOSOPHY.md`, the campaign objective and PLAN,
   `OWNER-REVIEW.md`, the three required manager-evidence records, the
   archived runtime-closure RESULT, `recipes/INDEX.md`, both declared recipes,
   and the relevant Wall-OSS entries in `EXPERIENCE.md`. The archived BF16
   numbers and B200 recipe results were treated as provenance and reuse
   hypotheses only.
2. **EVIDENCE** — Consulted the `omoe-profiling` skill. This task expressly
   forbids profile, FP8, graph, attention, fusion, repair, or a new candidate,
   so no profile was run. The registered headroom is the original 100% Thor
   model-admission blocker; the changed precondition is the already qualified
   immutable container. Evidence consisted of the exact landing tree,
   direction snapshot, immutable runtime/source/checkpoint audit, focused
   suite, smoke, quiet GPU censuses, unchanged gate/control, and the two
   official benchmark artifacts.
3. **HYPOTHESIS** — Current HEAD still contains the exact owner-reviewed
   `c354103` loader/config/test landing, and that unchanged landing admits the
   official BF16 eager oracle and inherited explicit `fused_rmsnorm` path in
   the dependency-closed runtime.
4. **TRY** — Verified the landing and runtime identities, ran the focused
   suite and initial smoke, then executed exactly one faithful gate. Only
   after `GATE PASS`, executed exactly one negative control. Only after
   `CONTROL PASS`, ran the unchanged eager benchmark once and the exact
   front-matter `fused_rmsnorm` benchmark once. Every gate/control/timed run
   used leased `CUDA_VISIBLE_DEVICES=0`, held the shared Thor lock, and
   followed an empty `nvidia-smi pmon` census.
5. **JUDGE** — The hypothesis held. The TASK contract classifies a complete
   green read-only qualification as `STOP / TESTED_STOP / MEASURED_STOP`;
   source, package, image, overlay, checkpoint, external checkout, judge,
   candidate, and default changes are all zero.

## Protected landing and direction snapshot

| Item | Observed |
|---|---|
| task base / initial HEAD | `46ea4199f27d2dfd0dc76e446b87a48cd628db95` |
| initial task tree | `b77c2241a1264f077afb064409d43f758bc043fb` |
| owner landing | `c354103241b8e256db9e8e60fff620a5e945a29f` is an ancestor of task HEAD |
| landing parent | `e02283856bea909bf332a78835a60c5f630ab116` |
| landing subject | `feat(walloss): land Thor BF16 loader pin for phase-0` |
| worker provenance commit | `2ba68aef487b705abaa053fc18edafaac65c87d8` — required empty commit |
| final task tree | `b77c2241a1264f077afb064409d43f758bc043fb`, identical to task base |
| worker-owned source diff | zero paths |
| main HEAD/tree before and after | `579a26b3a084e36400c96a66a237723ac6c21c46` / `ba7a04481025cb172a12918ce93a1808003be50a` |

`git show --name-only c354103` identified exactly:

- `omoe/loader_walloss.py`
- `omoe/testdata/walloss05_thor/config.yml`
- `tests/test_loader_walloss_thor.py`

`git diff --exit-code c354103 --` over those three paths was empty.
The direction snapshot was `thor-phase0-pin-bf16`, status `eligible`,
reason code `PRECONDITION_MATCH`, evaluated against manager commit
`0741253f1e62ce2577adeba31844c3d8ca365cd4`, with the falsifier remaining any
source/checkpoint/config/runtime identity drift or a red unchanged
gate/control.

## Runtime and immutable identities

| Item | Observed |
|---|---|
| container | `ane-walloss05-thor-runtime`, ID `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| container policy | network `none`; configured and executed UID/GID `1000:1000` |
| platform | Linux `6.8.12-tegra`, `aarch64` |
| Python | `3.12.3`, `/usr/bin/python` inside the task-mandated container |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / `13.0` |
| GPU | NVIDIA Thor, capability `(11,0)`, BF16 supported, `131881119744` bytes |
| lease | only dispatch-owned `CUDA_VISIBLE_DEVICES=0` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device `66305`, inode `31487090` |
| campaign lease lock | `/tmp/ane-b200-gpu-0.lock`, device `66305`, inode `3145742` |
| environment | `HOME=/tmp/ane-walloss05-thor-fp8/container-home`; task worktree first on `PYTHONPATH`; `/mnt/users/external-owner/wall-x` second; `ANE_MODEL_DIR=/mnt/models/wall-oss-0.5`; `TMPDIR=/tmp/ane-walloss05-thor-fp8` |
| GPU process census | no compute or graphics process before faithful gate, control, eager timing, or fused timing |

Both overlay package and dist-info mounts were read-only. Canonical
relative-path-sorted manifests recomputed exactly:

| Overlay | Version | Files | Aggregate SHA-256 |
|---|---:|---:|---|
| `qwen_vl_utils` | `0.0.11` | 7 | `6f3344161a123a1cfef8fe308b7a88346ec18b0a32c07de723c2282a56bca776` |
| `torchdiffeq` | `0.2.5` | 24 | `488c55676eba7091375b9e81a2be8a6389f217ce4204a3a9c6ed853ee49b0526` |

Required overlay payloads also matched:

| File | SHA-256 |
|---|---|
| `qwen_vl_utils/__init__.py` | `a0c454a56f2ba478731013afe1ba5d5d9caff652fe0ce51be1c315476e5c7905` |
| `qwen_vl_utils/vision_process.py` | `77a14dda7d6f3ddf1a1280c75d14f3424155d409296accdee8fb7ebbe883866e` |
| `torchdiffeq/__init__.py` | `9092b253060d186b00846d00ff260b6dec72f9fe7e0a9aa0d5bbf87e7c45dcd9` |
| `torchdiffeq/_impl/odeint.py` | `fe10e0df2967f17670b971f25ebb322f2a84ed84909d5dc32e3949f5d703fca5` |

`torchdiffeq.odeint` was callable. The Wall-X base, action, and inference-mixin
Qwen modules imported from the pinned checkout, and the adapter registry was
exactly `['qwen2_5']`.

FlashAttention was `2.7.4.post1`; the pinned payloads matched:

| File | SHA-256 |
|---|---|
| `flash_attn_2_cuda.cpython-312-aarch64-linux-gnu.so` | `29339977e36fe7f3ee49741344b132c351483f5453d95be9a546739993911b05` |
| `flash_attn/flash_attn_interface.py` | `d8eaf989a5401fedd23d11a336a7f38e67596d0a4d5a279df14cbe2d7de2ed75` |
| `flash_attn/layers/rotary.py` | `32ab1467e1b16b439c60bb4bf0eb231c83a4ab24da7101e4306a6a0036b67ba4` |

## Source, checkpoint, sidecar, and workload

| Item | Observed |
|---|---|
| Wall-X HEAD | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| Wall-X runtime/build tree SHA-256 | `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` |
| Wall-X closure | protected `wall_x/**` plus tracked `pyproject.toml`/`uv.lock` clean; pre-existing root `?? uv.lock` is absent from the pinned tree and the existing waived changes remain under `workspace/wall-oss-kersor/**` |
| requirements SHA-256 | `e5301ed2bbd9afa3134f3bf0435affdb0defa795f510cf82a9020fbf0f0f2754` |
| checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Thor sidecar | 1,159 bytes; `43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0` |
| architecture | `Qwen2_5_VLForConditionalGeneration`; 36 language/action layers; 32 vision layers |
| workload | B=1; `face_view` + `right_wrist_view`; 448x448; H=32; D=26; ten flow steps; BF16 |

All nine semantic checkpoint inputs matched before model execution and again
at the final immutable-boundary check:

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

The stock process exposes legacy TF32 flags as enabled, but the unchanged
Wall-OSS runtime set both matmul and cuDNN TF32 to `False`; the faithful gate
and both benchmark artifacts independently report the required off state.

## Tests, gate, and control

| Required item | Result |
|---|---|
| focused suite | **PASS**, `11 passed in 0.51s` |
| initial smoke | **SMOKE PASS** |
| final smoke | **SMOKE PASS** |
| faithful gate | exactly one **GATE PASS** |
| oracle self-consistency | exact; normalized/action max-abs delta both `0` |
| candidate agreement | rel-L2 `7.023949e-04`; cosine `0.999999821`; max-abs `1.542449e-03` |
| output invariants | oracle and candidate normalized/action shapes `(1,32,26)`, finite |
| paths | oracle `official_public_eager`; explicit candidate `fused_rmsnorm` |
| attention | text/action PyTorch SDPA; vision FlashAttention-2 |
| TF32 | matmul `False`; cuDNN `False` |
| negative control | exactly one **CONTROL PASS**; broken rel-L2 `2.171872e-01`; cosine `0.978222787`; max-abs `3.774543e-01` |

## Quiet BF16 qualification denominators

Both commands used two warmups and retained all five synchronized samples.
Load, processor/input setup, and warmup are outside the measured interval.

| Path | Load | Samples (ms) | Median / min / max (ms) |
|---|---:|---|---|
| official eager oracle | `85.4s` | `626.616824, 633.366191, 632.886274, 633.494567, 630.702204` | `632.886274 / 626.616824 / 633.494567` |
| explicit `fused_rmsnorm` | `85.6s` | `611.219630, 608.545431, 607.656066, 609.650005, 612.567034` | `609.650005 / 607.656066 / 612.567034` |

Both artifacts report shape `(1,32,26)`, dtype `float32`, finite output, exact
model/source/checkpoint/GPU identities, two cameras at 448x448, H=32, D=26,
ten flow steps, BF16, and TF32 off:

- `evidence/bf16-owner-requalify-eager-oracle.json`
- `evidence/bf16-owner-requalify-fused-rmsnorm.json`

## Final no-mutation proof and recipe disposition

Before/after digests were identical within this task:

| Surface | Before | After |
|---|---|---|
| path-sorted Docker writable-layer diff | `d5523c50b5179a461c457893d2814d5ee9778ae59621dd61ae599aa803e22a1d` | same |
| sorted `pip freeze` inventory | `139b5e068b79cdd9fab33e1de4e7e67113b3c4c1e29d589fde15cdefd5b8f6e5` | same |
| sorted `dpkg-query` inventory | `ba2e7618c86faf72d8b762eeb7209f6b444d6dc78786ac9397ca1555b145fb1d` | same |
| task tracked tree | `b77c2241a1264f077afb064409d43f758bc043fb` | same |
| main HEAD/tree | `579a26b3a084e36400c96a66a237723ac6c21c46` / `ba7a04481025cb172a12918ce93a1808003be50a` | same |

- `rmsnorm-fused-kernel-substitution=HELD` — the explicit inherited fused
  RMSNorm path reached the exact Thor model, passed the family gate, and
  produced the required fresh denominator. This does not turn the two
  independent denominator runs into a paired performance WIN.
- `fixed-contract-vla-megagraph-ladder=HELD` — the recipe's fixed-contract
  provenance/baseline prerequisite remains qualified. No graph work was
  authorized or attempted.

No new mechanism was tested, so no recipe was added. No implementation
variant was created, modified, or deleted, and no `VERDICT` docstring was
needed. Source, test, recipe, vendor, package, image, overlay, checkpoint,
Wall-X, oracle, gate, harness, candidate, and default changes are all zero.
The only commit is the required empty provenance commit. `RESULT.md` and
`evidence/**` remain ignored and uncommitted, consistent with
`integration_policy=archive_only`.

TASK-DONE walloss05-thor-owner-bf16-requalify

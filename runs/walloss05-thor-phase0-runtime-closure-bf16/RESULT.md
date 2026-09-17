---
slug: walloss05-thor-phase0-runtime-closure-bf16
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: bf16_fused_rmsnorm_e2e_action_chunk_ms
metric_before: 610.3163700026926
metric_after: 610.3163700026926
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: rmsnorm-fused-kernel-substitution=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: thor-phase0-container-bf16
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "exact stock-image plus both hash-pinned read-only overlays independently qualifies the unchanged Thor BF16 gate, control, and baseline board"
direction_evidence: RESULT.md
direction_reopen_trigger:
stop_reason: MEASUREMENT_COMPLETE
summary: "The dependency-closed immutable Thor runtime passed the unchanged BF16 gate and control and produced the required quiet eager and fused-RMSNorm median-of-five denominators."
---

# RESULT — Wall-OSS-0.5 Thor Phase-0 runtime closure

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP / MEASUREMENT_COMPLETE.** The exact
stock image plus both hash-pinned read-only overlays completed model admission.
The unchanged faithful BF16 gate printed exactly one `GATE PASS`, its
mechanically derived negative control printed exactly one `CONTROL PASS`, and
both prescribed quiet median-of-five denominators completed. This is the
TASK-specified archive-only Phase-0 floor measurement, not a speedup claim and
not a rejected optimization candidate.

The primary front-matter metric is therefore the fresh `fused_rmsnorm`
denominator on both sides: `610.3163700026926 -> 610.3163700026926 ms`.
The official eager-oracle denominator is reported separately below.

## Five-step decision protocol

1. **MEMORY** — Consulted `recipes/INDEX.md`,
   `rmsnorm-fused-kernel-substitution`,
   `fixed-contract-vla-megagraph-ladder`, the relevant Wall-OSS entries in
   `EXPERIENCE.md`, and all three archived Thor Phase-0 results. The B200
   numbers were treated as sequencing/reuse hypotheses only; no B200
   performance number was transferred to Thor.
2. **EVIDENCE** — Read the `omoe-profiling` skill. This measurement-only TASK
   expressly forbids profile, graph, repair, FP8, and optimization candidates,
   so the relevant measured headroom was the cited 100% model-admission
   blocker. The evidence ladder was the exact image and overlay identities,
   complete declared-requirements reachability audit, source/checkpoint
   manifests, focused suite, smoke, vendor inventory, quiet GPU censuses, and
   the unchanged gate. No wall-share, NSYS, NCU, or latency-win claim was
   manufactured.
3. **HYPOTHESIS** — The immutable stock image plus exact read-only
   `qwen_vl_utils==0.0.11` and `torchdiffeq==0.2.5` overlays would close every
   gate-reachable Wall-X dependency and admit the official BF16 eager oracle
   and inherited `fused_rmsnorm` path.
4. **TRY** — Verified the complete runtime closure, ran all 11 focused tests
   and initial smoke, then ran exactly one faithful gate under the shared lock
   on leased `CUDA_VISIBLE_DEVICES=0`. Only after it passed, ran exactly one
   negative control; only after that passed, ran the unchanged eager benchmark
   once and exact front-matter `fused_rmsnorm` benchmark once. Each gate/timed
   command followed a quiet `nvidia-smi pmon` census. No source, package, image
   layer, overlay, container state, external checkout, checkpoint, judge,
   harness, candidate, or default changed.
5. **JUDGE** — The hypothesis held. Per the TASK verdict contract, successful
   Phase-0 admission and denominator publication is `STOP`,
   `MEASUREMENT_COMPLETE`, not `WIN`: the required floor is now measured and
   later optimization direction selection belongs to the persistent manager.

## Runtime, mounts, and immutable identities

| Item | Observed |
|---|---|
| task base / initial HEAD | `31ce3ef4970459b3773557d98fd6d99dff52f158` |
| initial/final task tree | `44ddde18f51a64b1b4df4af5ea0029e4fd6ec230` |
| worker commit | `acc0d36ab7cc009d735af1d0443467f1bd410339` — required empty provenance commit |
| worker diff | zero changed paths; commit tree equals task-base tree |
| main HEAD/tree before and after | `c1a1083da276bdc725197327adce49265c86bc8d` / `d86261c53064ebc3cb15cabc80477cc87255d1f8` |
| container ID | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image ID | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| container identity | Linux/aarch64, network `none`, configured and exec UID/GID `1000:1000` |
| Python | `3.12.3`, `/usr/bin/python` inside the task-mandated container |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / `13.0` |
| GPU / lease | NVIDIA Thor, SM110 `(11,0)`, BF16 supported, `131881119744` bytes, `CUDA_VISIBLE_DEVICES=0` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device `66305`, inode `31487090` |
| campaign lease lock | `/tmp/ane-b200-gpu-0.lock`, device `66305`, inode `3145742` |
| GPU process census | no compute or graphics process before faithful gate, control, eager timing, or fused timing |
| workload | B=1, `face_view` + `right_wrist_view`, 448x448, H=32, D=26, ten flow steps, BF16 |

All Docker-inspected mounts and access modes were:

| Source | Destination | Mode |
|---|---|---|
| `/home/wwxq/Projects` | `/mnt` | read-write |
| `/home/wwxq/Projects` | `/home/wwxq/Projects` | read-write |
| `/tmp/ane-walloss05-thor-fp8` | `/tmp/ane-walloss05-thor-fp8` | read-write |
| `/tmp/ane-b200-gpu-0.lock` | `/tmp/ane-b200-gpu-0.lock` | read-write |
| `/tmp/tmux-1000` | `/tmp/tmux-1000` | read-write |
| `/usr/bin/tmux` | `/usr/local/bin/tmux` | read-only |
| `/lib/aarch64-linux-gnu/libutempter.so.0` | same path | read-only |
| `/lib/aarch64-linux-gnu/libevent_core-2.1.so.7` | same path | read-only |
| qwen overlay `qwen_vl_utils` | stock Python site package | read-only |
| qwen overlay `qwen_vl_utils-0.0.11.dist-info` | stock Python site package | read-only |
| torchdiffeq overlay `torchdiffeq` | stock Python site package | read-only |
| torchdiffeq overlay `torchdiffeq-0.2.5.dist-info` | stock Python site package | read-only |

The path-sorted container-layer diff digest was identical before and after:
`ee1dfa4bc1747d8eb62f36a77b81d6f4e9de368a5bfb2cf553f1db063525f93d`.
The complete before/after runtime audit receipts were byte-identical at
`4901bdffe806ce372b98f643a66ac84afcb133594cb6bec6616eb3f94f273a47`.
The final pip and dpkg inventory digests were
`274bffe659fdbe91b07410689f60ea7ac90584903afd68389cf080ef879ef464`
and `eae1c40d86c9d7665574d987582f7abbd6c44ea92c3e2c68d6531aa0b691f931`.

The stock process begins with the legacy Torch TF32 flags enabled because the
image declares `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`. The unchanged
`model_walloss.configure_runtime()` set both matmul and cuDNN TF32 flags to
`False`; the gate and both benchmark artifacts independently attest the
target-path off state.

## Overlay and declared-requirements closure

Both canonical, relative-path-sorted file-hash manifests recomputed exactly:

| Overlay | Files | Version | Aggregate SHA-256 |
|---|---:|---|---|
| `qwen_vl_utils` | 7 | `0.0.11` | `6f3344161a123a1cfef8fe308b7a88346ec18b0a32c07de723c2282a56bca776` |
| `torchdiffeq` | 24 | `0.2.5` | `488c55676eba7091375b9e81a2be8a6389f217ce4204a3a9c6ed853ee49b0526` |

Required payload hashes also matched:

| File | SHA-256 |
|---|---|
| `qwen_vl_utils/__init__.py` | `a0c454a56f2ba478731013afe1ba5d5d9caff652fe0ce51be1c315476e5c7905` |
| `qwen_vl_utils/vision_process.py` | `77a14dda7d6f3ddf1a1280c75d14f3424155d409296accdee8fb7ebbe883866e` |
| `torchdiffeq/__init__.py` | `9092b253060d186b00846d00ff260b6dec72f9fe7e0a9aa0d5bbf87e7c45dcd9` |
| `torchdiffeq/_impl/odeint.py` | `fe10e0df2967f17670b971f25ebb322f2a84ed84909d5dc32e3949f5d703fca5` |

`torchdiffeq.odeint` was callable; the Wall-X base, action, and inference-mixin
Qwen modules all imported from `/mnt/users/caozhisen/wall-x`; and the adapter
registry was exactly `['qwen2_5']`.

The pinned Wall-X `requirements.txt` hash was
`e5301ed2bbd9afa3134f3bf0435affdb0defa795f510cf82a9020fbf0f0f2754`.
The complete declared-requirements audit was:

| Declared | Runtime | Gate-path result |
|---|---|---|
| `torch==2.6.0` | `2.9.0a0+50eac811a6.nv25.9` | stock-image authority; Qwen imports, tests, smoke, and gate pass |
| `torchvision==0.21.0` | `0.24.0a0+98f8b375` | vision-path imports and focused tests pass |
| `torchaudio==2.6.0` | absent | AST scan of every `wall_x/**/*.py` found zero imports |
| `transformers==4.49.0` | `4.53.2` | directly reachable APIs and all three Qwen modules import |
| `accelerate==1.10.1` | `1.2.1` | AST scan found zero source imports |
| `peft==0.17.1` | `0.17.0` | `LoraConfig` and `get_peft_model` imports pass |
| `scipy==1.15.3` | `1.16.1` | reachable signal and spatial-transform APIs import |
| `torchdiffeq==0.2.5` | `0.2.5` read-only overlay | exact version; `odeint` and importing Qwen modules pass |
| `qwen_vl_utils==0.0.11` | `0.0.11` read-only overlay | exact version; `smart_resize(448,448)` and registry pass |

FlashAttention was `2.7.4.post1`; all three manager-pinned files matched:

| File | SHA-256 |
|---|---|
| `flash_attn_2_cuda.cpython-312-aarch64-linux-gnu.so` | `29339977e36fe7f3ee49741344b132c351483f5453d95be9a546739993911b05` |
| `flash_attn/flash_attn_interface.py` | `d8eaf989a5401fedd23d11a336a7f38e67596d0a4d5a279df14cbe2d7de2ed75` |
| `flash_attn/layers/rotary.py` | `32ab1467e1b16b439c60bb4bf0eb231c83a4ab24da7101e4306a6a0036b67ba4` |

## Source, checkpoint, and sidecar

| Item | Observed |
|---|---|
| Wall-X HEAD | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| runtime/build closure SHA-256 | `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` |
| checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Thor sidecar size / SHA-256 | `1159` / `43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0` |

The protected `wall_x/**` plus tracked `pyproject.toml`/`uv.lock` closure
remained clean. Existing unrelated Wall-X changes remained confined to the
loader-waived `workspace/wall-oss-kersor/**` subtree; the pre-existing
untracked root `uv.lock` is absent from the pinned commit tree.

All nine semantic checkpoint inputs matched before and after:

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

## Tests, gate, control, and denominators

| Required item | Result |
|---|---|
| focused suite | **PASS**, `11 passed in 0.50s` |
| initial smoke | **SMOKE PASS** |
| final smoke | **SMOKE PASS**; byte-identical log to initial smoke |
| vendor probe | exit `1` only because FlashInfer is absent; DeepGEMM, sgl-kernel, SGLang, and `flash_attn.cute` are task-authorized BF16 inventory skips; Triton `3.4.0` and working FlashAttention are present |
| faithful gate | exactly one **GATE PASS** |
| oracle self-consistency | exact; normalized/action max-abs delta both `0` |
| candidate agreement | rel-L2 `7.023949e-04`, cosine `0.999999821`, max-abs `1.542449e-03` |
| output invariants | normalized and action shapes `(1,32,26)`, finite |
| paths | oracle `official_public_eager`; candidate `fused_rmsnorm` |
| attention / TF32 | text/action PyTorch SDPA; vision FlashAttention-2; matmul/cudnn TF32 both `False` |
| negative control | exactly one **CONTROL PASS**; broken rel-L2 `2.171872e-01`, cosine `0.978222787` |

Quiet synchronized benchmark receipts:

| Path | Load | Warmups / samples | Samples (ms) | Median / min / max (ms) |
|---|---:|---:|---|---|
| official eager oracle | `86.1s` | 2 / 5 | `638.241982, 632.667541, 632.195185, 641.337252, 631.450808` | `632.667541 / 631.450808 / 641.337252` |
| `fused_rmsnorm` | `86.2s` | 2 / 5 | `596.201622, 600.178649, 615.251762, 622.117636, 610.316370` | `610.316370 / 596.201622 / 622.117636` |

Both artifacts report output shape `(1,32,26)`, dtype `float32`, finite
values, the exact target identities, two cameras at 448x448, H=32, D=26, ten
flow steps, and TF32 off. The measured interval is already-constructed model
inputs through final normalized GPU action output, synchronized; load,
processor/input setup, and warmup are excluded.

## Recipe and delivery disposition

- `rmsnorm-fused-kernel-substitution=HELD` — the inherited public fused
  RMSNorm path reached the Thor model, passed the family gate, and produced
  the required fresh denominator. This classifies the recipe mechanism; the
  separate eager/fused numbers are not presented as a paired optimization win.
- `fixed-contract-vla-megagraph-ladder=HELD` — its first prerequisite,
  a qualified exact fixed-contract baseline with gate/control, now holds.
  This TASK correctly stopped before graph/profile work; later ladder choices
  require fresh manager-authorized Thor evidence.

No new generalizable optimization mechanism was tested, so no recipe draft was
added. Product/default/vendor/dependency/oracle/gate/benchmark/harness edits:
**0**. New optimization candidates or variants: **0**. Existing variants and
their `VERDICT` docstrings remain unchanged. The only worker-owned commit is
the required empty provenance commit. `RESULT.md` and raw `evidence/` remain
uncommitted/ignored. Integration policy is archive-only.

TASK-DONE walloss05-thor-phase0-runtime-closure-bf16

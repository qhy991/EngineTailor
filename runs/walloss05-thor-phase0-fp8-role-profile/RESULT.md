---
slug: walloss05-thor-phase0-fp8-role-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: profiled_projection_gpu_busy_ms_per_action_chunk
metric_before: 43.65588199999999
metric_after: 43.65588199999999
metric_direction: higher
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD;prefill-fp8-triton-fused-act-quant=HELD;prefill-fp8-role-widen-unblocked-by-triton-actquant=DID_NOT_HOLD
direction_id: thor-phase0-fp8-role-profile
direction_outcome: PARKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: "stock Torch 2.9 CUDA 13 on SM110 rejects rowwise-scaled E4M3 torch._scaled_mm for every representative reached V/L/A bucket, and no other task-legal FP8 GEMM backend is installed"
direction_evidence: RESULT.md,runs/walloss05-thor-phase0-fp8-role-profile/profile_walloss.json,runs/walloss05-thor-phase0-fp8-role-profile/linear_fp8_census_microbench.json,runs/walloss05-thor-phase0-fp8-role-profile/linear_fp8_census_microbench.corrected.json,runs/walloss05-thor-phase0-fp8-role-profile/projection_summary.json
direction_reopen_trigger: "an owner supplies an immutable dependency-closed SM110-capable rowwise E4M3 GEMM backend (stock torch._scaled_mm dispatch or repo-owned equivalent), after which exact reached-shape timing and the unchanged Wall-OSS gate must be rerun"
stop_reason: DEPENDENCY_UNAVAILABLE
summary: "Thor has 43.655882 ms of profiled action projection GPU busy, but the existing rowwise FP8 seam is not executable because stock torch._scaled_mm has no SM110 rowwise dispatch."
---

# RESULT — Thor Wall-OSS FP8 role/profile qualification

## Terminal verdict

**STOP / PARKED / DEPENDENCY_UNAVAILABLE.** The immutable Thor runtime, faithful
BF16 gate, and negative control remain green. The required official-eager
profile and one-inference V/L/A Linear census completed. They expose
`43.65588199999999 ms` of mutually exclusive action projection-role GPU busy,
which is `7.152992%` of the accepted `610.3163700026926 ms` fused-RMSNorm
denominator.

That measured share cannot be converted into a legal recoverable-ms candidate
on the current image. The in-repo Triton activation quantizer is present,
selected, and returns on SM110, but stock `torch._scaled_mm` rejects rowwise
scaling before producing an FP8 output:

```text
RuntimeError: Rowwise scaling is not currently supported on your device
```

All ten representative reached V/L/A buckets hit the same device-level
rejection. DeepGEMM, sgl-kernel, FlashInfer, and SGLang are absent and could
not be installed or substituted under this TASK. Therefore there is no valid
FP8/BF16 speed ratio, no numerical FP8 output, no candidate scope to rank, and
no integrated model path. Current legal recoverable time is conservatively
`0.0 ms`.

This satisfies the TASK's backend-frontier-closure arm, but it is not a
latency WIN or durable ENABLE: `default_on=false`, `win_bar_met=false`, and
`strategic_merge=false`. The external 70–72 ms ambition remains an external
anchor, not a same-harness measurement.

## Five-step decision protocol

1. **MEMORY** — Read `PHILOSOPHY.md`, the campaign OBJECTIVE/PLAN, the accepted
   Thor BF16 runtime-closure RESULT, vendor and recipe classifications,
   `EXPERIENCE.md`, `recipes/INDEX.md`, all three declared recipes,
   `omoe/backends/fp8_gemm.py`, and `omoe/profile_walloss.py`. The relevant
   prior lesson was conditional: missing sgl-kernel makes the in-repo Triton
   quantizer load-bearing, while rowwise `_scaled_mm` must be requalified at
   exact target shapes. No B200 or SM120 performance number was transferred to
   Thor.
2. **EVIDENCE** — Revalidated the exact image, read-only overlays, Wall-X,
   checkpoint/sidecar, SM110 runtime, focused tests, smoke, faithful gate, and
   negative control. Then ran exactly one mandated `profile_walloss` process:
   official-eager wall median `631.259164 ms`, summed kernel busy
   `323.724331 ms`, wall gap `307.534833 ms` (`48.717682%`), and 34,578/34,578
   correlated kernel launches. The complete one-inference Linear census found
   422 reached module/shape records and 17 corrected shape buckets.
3. **HYPOTHESIS** — The existing per-output-channel E4M3 weight quantization,
   Triton per-row activation quantization, and rowwise `torch._scaled_mm`
   BF16-output seam would execute on SM110. If representative reached shapes
   were faster, the cheapest directly profiled action projection role would be
   projected against the accepted fused denominator.
4. **TRY** — Kept weight preparation outside timing, selected
   `ANE_FP8_ACT_QUANT=triton` process-locally because sgl-kernel is absent, and
   used actual captured BF16 activations plus actual model weights for the top
   reached V/L/A buckets. The helper was configured for 10 warmups and 30
   synchronized CUDA-event samples. Its first FP8 call for every bucket
   returned from Triton quantization and then failed at `_scaled_mm`; the
   incomplete unpaired records were correctly retained as `UNSUPPORTED`, not
   converted into timings.
5. **JUDGE** — The hypothesis is falsified at the backend prerequisite.
   Because no FP8 result exists, BF16/FP8 median, cosine, max-abs, and rel-L2
   are all legitimately unavailable rather than inferred. Torch's own binary
   corroborates the runtime mechanism: it contains rowwise implementations
   named for SM89 and SM100/SM120, but no SM110 rowwise implementation, even
   though the Torch build's NVCC architecture list includes SM110. Per the
   explicit TASK verdict contract, this is `STOP / PARKED /
   DEPENDENCY_UNAVAILABLE`, with an owner/runtime reopen trigger.

## Fixed target and immutable admission

| Item | Observed |
|---|---|
| model | `x-square-robot/wall-oss-0.5`, revision `b7dc23a82dbf70a65859c9fdd596703234597028` |
| workload | B=1, `face_view` + `right_wrist_view`, 448×448, H=32, D=26, exactly 10 flow steps |
| hardware | NVIDIA Thor, SM110 `(11,0)`, leased `CUDA_VISIBLE_DEVICES=0` |
| container | `cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75` |
| immutable image | `sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5` |
| execution identity | Linux/aarch64, network `none`, UID/GID `1000:1000`, `/usr/bin/python` 3.12.3 |
| Torch / CUDA | `2.9.0a0+50eac811a6.nv25.09` / CUDA 13.0 |
| Wall-X | `35831a3071ca837b10dcdd568aa9d0d2961a1546`; runtime tree `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` |
| Thor sidecar | 1,159 bytes; SHA-256 `43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0` |
| qwen overlay | 7 files, `qwen_vl_utils==0.0.11`, aggregate `6f3344161a123a1cfef8fe308b7a88346ec18b0a32c07de723c2282a56bca776` |
| torchdiffeq overlay | 24 files, `torchdiffeq==0.2.5`, aggregate `488c55676eba7091375b9e81a2be8a6389f217ce4204a3a9c6ed853ee49b0526` |
| shared lock | `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, device/inode `66305/31487090` |
| campaign lease | `/tmp/ane-b200-gpu-0.lock`, device/inode `66305/3145742` |
| target math | BF16 supported; target-path matmul TF32 `False`; cuDNN TF32 `False` |

The host Wall-X venv was not mutated. Phase 0 had already proven that its
FlashAttention binary cannot execute this target, so the TASK-mandated
dependency-closed container was used for every Python/test/smoke/model/CUDA/
profiler/microbenchmark/`nvidia-smi` command. The host venv remains only the
campaign shell/handoff environment.

All four overlay mounts were read-only. The nine semantic checkpoint hashes,
three pinned FlashAttention hashes, Wall-X closure, adapter registry
`['qwen2_5']`, model H36 / vision depth 32 / action D26, and both lock inodes
matched the accepted board. Every pre-gate/profile/probe `nvidia-smi pmon`
census showed no compute or graphics process.

## Tests, faithful gate, and control

| Required item | Result |
|---|---|
| focused Thor loader suite | **PASS**, 11/11 in 0.54 s |
| initial smoke | **SMOKE PASS** |
| final smoke | **SMOKE PASS**, byte-identical to initial |
| faithful gate | exactly one **GATE PASS** |
| oracle self-consistency | exact; normalized/action max-abs delta both `0` |
| candidate agreement | rel-L2 `7.023949e-04`, cosine `0.999999821`, max-abs `1.542449e-03` |
| output | normalized/action shapes `(1,32,26)`, finite |
| paths | `official_public_eager` versus `fused_rmsnorm` |
| attention | text/action PyTorch SDPA; vision FlashAttention-2 |
| TF32 in gate | matmul `False`, cuDNN `False` |
| negative control | exactly one **CONTROL PASS** |
| broken control | rel-L2 `2.171872e-01`, cosine `0.978222787`, max-abs `3.774543e-01` |

The gate and control ran only after separate quiet `pmon` censuses and under
the shared Thor lock. No profiler or microbenchmark was allowed to precede
their PASS results.

## Required official-eager profile

Exact front-matter benchmark, executed once from `evidence/profile-root`:

```text
flock /mnt/users/wangxiaojian/shared/thor-gpu.lock env \
  PYTHONPATH=/home/wwxq/Projects/users/wwxq/ane-walloss05-thor-phase0-fp8-role-profile:/mnt/users/caozhisen/wall-x \
  ANE_MODEL_DIR=/mnt/models/wall-oss-0.5 \
  ANE_WALLX_ROOT=/mnt/users/caozhisen/wall-x \
  ANE_WALLOSS_VARIANT=fused_rmsnorm \
  python -m omoe.profile_walloss
```

This profiler intentionally measures the **unmodified official eager** path.
Its `631.259164 ms` wall median is not relabeled as the fused denominator.
Only the previously accepted `610.3163700026926 ms` fused board is used for
e2e share calculations.

| Measurement | Value |
|---|---:|
| load | 85.6 s |
| warmups / synchronized wall samples | 2 / 3 |
| wall samples | `626.699264`, `632.562983`, `631.259164` ms |
| wall median | `631.259164` ms |
| summed kernel GPU busy | `323.724331` ms |
| wall minus summed kernel | `307.534833` ms |
| wall gap share | `48.717682%` |
| total kernel launches | 34,578 |
| correlated kernel launches | 34,578 (`100.0%`) |

### Flow-step census

| Step | GPU ms | Kernel launches | Meaning |
|---:|---:|---:|---|
| 0 | 109.674464 | 4,090 | joint V/L prefix/KV transformer + action preprocessing |
| 1 | 16.203916 | 3,215 | suffix transformer + action preprocessing |
| 2 | 16.101711 | 3,215 | suffix transformer + action preprocessing |
| 3 | 16.062547 | 3,215 | suffix transformer + action preprocessing |
| 4 | 16.059472 | 3,215 | suffix transformer + action preprocessing |
| 5 | 16.042930 | 3,215 | suffix transformer + action preprocessing |
| 6 | 15.997421 | 3,215 | suffix transformer + action preprocessing |
| 7 | 16.069108 | 3,215 | suffix transformer + action preprocessing |
| 8 | 15.990607 | 3,215 | suffix transformer + action preprocessing |
| 9 | 16.143348 | 3,215 | suffix transformer + action preprocessing |

Key non-overlapping stage labels were vision `68.168505 ms` / 1,160 launches,
step-0 joint-prefix transformer `109.520736 ms` / 4,072 launches, and the nine
suffix-transformer labels `143.303603 ms` in total. These are stage ceilings,
not projection-only totals, and are never added to role or kernel totals.

### Action role census

| Innermost role | GPU ms | Kernel launches | Share of total GPU busy |
|---|---:|---:|---:|
| `action.mlp.gate_up` | 18.109191 | 360 | 5.5940% |
| `action.attn.qkv_proj` | 10.372337 | 360 | 3.2041% |
| `action.attn.o_proj` | 7.649367 | 360 | 2.3629% |
| `action.mlp.down` | 7.339228 | 360 | 2.2671% |
| `action.output_projection` | 0.185759 | 20 | 0.0574% |
| **non-double-counted projection metric** | **43.655882** | — | **13.486%** |

The four BF16 roles eligible in principle for the specified rowwise seam total
`43.470123 ms`, or `7.122556%` of the accepted fused e2e denominator. The
output projection is reached in FP32 and contributes the remaining
`0.185759 ms`. The metric sums only mutually exclusive innermost profiler role
labels; stage, step, top-kernel, and role values are not double-counted.

For context, attention core was `23.929327 ms` and action RMSNorm was
`12.982866 ms`; neither is included in the projection metric.

### Top kernels

| Rank | GPU ms | Launches | Kernel |
|---:|---:|---:|---|
| 1 | 23.381799 | 72 | `nvjet_tst_256x128_64x5_2x1_2cta_v_bz_TNT` |
| 2 | 21.737800 | 36 | `nvjet_tst_256x208_64x4_2x1_2cta_v_bz_TNT` |
| 3 | 20.025459 | 360 | `fmha_cutlassF_bf16_aligned_64x128_rf_sm80` |
| 4 | 19.356786 | 794 | ATen FP32 direct-copy elementwise |
| 5 | 18.109191 | 360 | `nvjet_tst_224x64_64x6_2x1_v_bz_TNN` |
| 6 | 15.845520 | 96 | `nvjet_tst_128x256_64x6_2x1_2cta_v_bz_bias_TNT` |
| 7 | 15.766741 | 3,133 | ATen FP32 multiply elementwise |
| 8 | 15.547479 | 2,043 | ATen BF16 vectorized copy |
| 9 | 14.988595 | 720 | `nvjet_tst_64x32_64x16_2x1_2cta_v_bz_TNT` |
| 10 | 13.739832 | 428 | ATen BF16 SiLU elementwise |
| 11 | 13.446421 | 428 | ATen BF16 multiply elementwise |
| 12 | 13.081142 | 1,378 | ATen cat batched copy |

Full unmangled names and the remaining top-20 entries are preserved in the
profile JSON and 93 MiB Kineto trace.

## Complete reached-Linear census

One additional official inference was instrumented. It registered process-local
pre-hooks on 423 `torch.nn.Linear` modules, observed 422 reached module/shape
records, then removed all hooks. Hook count was `0 -> 0`; output remained
`(1,32,26)`. No parameter was mutated and no model patch survived the process.

| Role | Reached module/shape records | Calls per action chunk | Total input rows |
|---|---:|---:|---:|
| vision | 130 | 130 | 263,168 |
| language/prefix | 144 | 144 | 87,264 |
| action | 148 | 1,480 | 47,360 |
| **total** | **422** | **1,754** | **397,792** |

The initial raw helper mislabeled the 72 action-attention module records ending
in `_experts.1` as prefix. The raw JSON is retained unchanged. A zero-inference,
zero-CUDA derived JSON corrects only those role labels and shape-bucket
aggregation; all measurements remain identical.

### BF16 V/L/A shape buckets

| Role / module pattern | `(M,K,N)` | Modules | Calls | Total rows | Bias |
|---|---:|---:|---:|---:|---|
| vision `visual.blocks.0-31.mlp.gate_up_proj` | `(2048,1280,6912)` | 32 | 32 | 65,536 | BF16 |
| vision `visual.blocks.0-31.attn.qkv` | `(2048,1280,3840)` | 32 | 32 | 65,536 | BF16 |
| vision `visual.blocks.0-31.mlp.down_proj` | `(2048,3456,1280)` | 32 | 32 | 65,536 | BF16 |
| vision `visual.blocks.0-31.attn.proj` | `(2048,1280,1280)` | 32 | 32 | 65,536 | BF16 |
| vision `visual.merger.mlp.0` | `(512,5120,5120)` | 1 | 1 | 512 | BF16 |
| vision `visual.merger.mlp.2` | `(512,5120,2048)` | 1 | 1 | 512 | BF16 |
| prefix `model.layers.0-35.moe.experts.0.gate_up_proj` | `(606,2048,22016)` | 36 | 36 | 21,816 | none |
| prefix `model.layers.0-35.moe.experts.0.down_proj` | `(606,11008,2048)` | 36 | 36 | 21,816 | none |
| prefix `model.layers.0-35.self_attn.qkv_proj_experts.0` | `(606,2048,2560)` | 36 | 36 | 21,816 | BF16 |
| prefix `model.layers.0-35.self_attn.o_proj_experts.0` | `(606,2048,2048)` | 36 | 36 | 21,816 | none |
| action `model.layers.0-35.moe.experts.1.gate_up_proj` | `(32,1024,4096)` | 36 | 360 | 11,520 | none |
| action `model.layers.0-35.moe.experts.1.down_proj` + `o_proj_experts.1` | `(32,2048,1024)` | 72 | 720 | 23,040 | none |
| action `model.layers.0-35.self_attn.qkv_proj_experts.1` | `(32,1024,2560)` | 36 | 360 | 11,520 | BF16 |

The four action-preprocessor Linears are reached in FP32 and are therefore not
silently treated as BF16 FP8 candidates:

| Module | `(M,K,N)` | Calls | Total rows |
|---|---:|---:|---:|
| `action_preprocessor.w1` | `(32,52,1024)` | 10 | 320 |
| `action_preprocessor.w2` | `(32,2048,1024)` | 10 | 320 |
| `action_preprocessor.w3` | `(32,1024,1024)` | 10 | 320 |
| `action_preprocessor.action_proj_back` | `(32,1024,26)` | 10 | 320 |

The corrected raw JSON lists every exact module name individually, along with
input shape/dtype, weight/bias dtype, call count, and total input rows.

## FP8 backend functional probe

### Selected reusable path

| Component | Observed |
|---|---|
| weight quant | existing `fp8_gemm.quantize_weight`, per-output-channel E4M3; one-time and outside timing |
| activation quant | existing one-pass in-repo Triton kernel, per-row E4M3 |
| activation quant backend | `triton` selected process-locally |
| Triton | present, version `3.4.0` |
| FP8 GEMM | stock `torch._scaled_mm`, requested BF16 output |
| sgl-kernel | absent |
| DeepGEMM | absent |
| FlashInfer | absent |
| SGLang | absent |

The ten representatives were the four highest-MAC vision buckets, four
language/prefix buckets, and the two action MLP buckets. Inputs and weights
came from the one instrumented model inference; weights were never modified.
For every representative, weight preparation and Triton activation
quantization completed, then `_scaled_mm` raised the identical rowwise-device
error. Successful FP8 buckets: `0/10`.

The intended paired portfolio used 10 warmups and 30 synchronized CUDA-event
iterations per side. Since the task says to verify stock rowwise `_scaled_mm`
*before* trusting a microbenchmark, the device rejection terminates the
portfolio. No BF16/FP8 speedup, cosine, max-abs, or rel-L2 is reported from an
unpaired or nonexistent FP8 result.

The mechanism is not a generic missing-SM110 Torch build:

- `torch.__config__` includes `-gencode;arch=compute_110,code=sm_110`.
- `libtorch_cuda.so` contains `f8f8bf16_rowwise_impl_sm89`.
- It contains `f8f8bf16_rowwise_impl_sm100_sm120`.
- It contains `dispatch_fp8_rowwise_kernel_on_sm`.
- It contains no named SM110 rowwise implementation adjacent to those
  dispatch symbols and emits the measured unsupported-device error on SM110.

This is an inference from the local binary corroborated by ten runtime
rejections: this Torch build has general SM110 support, but its rowwise FP8
scaled-matmul dispatch excludes SM110.

## Conservative recoverable-ms projection

| Quantity | Value |
|---|---:|
| accepted fused-RMSNorm denominator | `610.316370 ms` |
| all directly profiled action projection roles | `43.655882 ms` (`7.152992%`) |
| BF16 action roles in principle eligible for rowwise FP8 | `43.470123 ms` (`7.122556%`) |
| current successful exact-shape FP8 buckets | `0` |
| current legal recoverable projection | **`0.000000 ms` (`0.000000%`)** |

No candidate scopes are ranked. In particular:

- `action.mlp.gate_up` has a directly measured `18.109191 ms` ceiling, but no
  measured FP8 speed ratio because the backend cannot dispatch.
- Combining qkv/o/gate-up/down would double-count nothing and has a
  `43.470123 ms` ceiling, but it is not a candidate while every constituent
  depends on the same unavailable rowwise backend.
- Vision and joint-prefix stage ceilings (`68.168505 ms` and `109.520736 ms`)
  include attention, elementwise, copy, and other work; they are not
  misrepresented as projection time.

The manager should reopen only on the front-matter trigger. A role/layer mask
cannot repair a device-dispatch rejection, and broader V/L/A composition is
forbidden until every constituent exact shape has a successful faster backend
measurement.

## Recipe dispositions

- `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD`
  — its central conditional warning held: DeepGEMM and sgl-kernel are absent,
  so explicit fallback qualification is load-bearing and silent fallback is
  invalid. The recipe's 8 GiB weight-prep crater does not apply to this
  131.9 GB unified-memory target; Thor instead exposes a harder fallback
  closure because rowwise `_scaled_mm` is unsupported.
- `prefill-fp8-triton-fused-act-quant=HELD` — sgl-kernel is absent, Triton
  3.4.0 is present, and the in-repo one-pass per-row quantizer is selected and
  executes. It cannot create a complete FP8 path without an SM110 GEMM backend,
  so no latency effect is claimed.
- `prefill-fp8-role-widen-unblocked-by-triton-actquant=DID_NOT_HOLD` — unlike
  SM120, Triton act quant does not unblock role widening on this SM110 image:
  the subsequent stock rowwise GEMM dispatch rejects the device before any
  shape can be timed.

The SM110 rowwise-dispatch gap is a new target-specific mechanism recorded in
the run archive. No tracked recipe was drafted because the compiled task
allows zero source paths and requires an empty provenance commit; recipe
curation belongs to the manager from the archived evidence.

## Provenance and closure

| Item | Evidence |
|---|---|
| task base | `ee96d67d010f090e7d06ccfa125462bf5797898d` |
| required worker commit | `da799655f83f1822b058c4dabe0bdd79955123de` — `measure: profile Thor Wall-OSS FP8 roles` |
| base / worker tree | both `6c6c7fbdc7f785a6ae8cde7618ef3f8cde2aa940` |
| tracked diff | zero paths; one empty provenance commit |
| runtime audit before/after | byte-identical SHA-256 `de42e4183b3d1db9b95b3fd6cbff874468ff8564325e5f520f7b6307c937da61` |
| smoke before/after | byte-identical SHA-256 `ab9d29aafc81a5e11b8502d433f88c8e8f88aaba224120e59d021bd6252b7b52` |
| container layer diff before/after | byte-identical SHA-256 `0514ac852122fad016111607312fcac5a0359d0958017edddecad1e7db9c687a` |
| pip inventory before/after | byte-identical SHA-256 `ed0ac61eae9d178bca1a0ac7226a69205789c8ca16a15f38a32dc674e011896e` |
| dpkg inventory before/after | byte-identical SHA-256 `bf1f928f71bd7cd0b3c637c823ac1071c86533cee104d172e0a24edb3d58c4f0` |

No source, package, image layer, overlay, container state, external checkout,
checkpoint, oracle, gate, benchmark, profiler, default, or integrated FP8
candidate changed. Existing variants and VERDICT docstrings remain untouched;
there was no runnable integrated variant to add under this measurement-only
contract.

## Raw artifacts

| Artifact | SHA-256 |
|---|---|
| `evidence/profile-root/runs/walloss05-b200-omoe-bringup/profile_walloss.json` | `94b5080950ccfd9202d43921936ea35ef60333e8859753f8c14d08d95dc2ce3f` |
| `evidence/profile-root/runs/walloss05-b200-omoe-bringup/profile_walloss_trace.json` | `4439dd6f45894c9d917d974ccfe0b5069b720aa72a745da2147ec7cab459f8ec` |
| `evidence/linear_fp8_census_microbench.json` (immutable raw helper output) | `8a2a9996cb8c8072b2e082482879f669ed822efdab285bd66b9ba1574ac6f7b9` |
| `evidence/linear_fp8_census_microbench.corrected.json` (role-only derivation) | `cfb587123e9e4c4354e1c8e302de198b0962b7ce635616d27f1b454854e4f7e5` |
| `evidence/projection_summary.json` | `285b0fe5d1e355b415672075d5c356729dc59fb36670501cf41bcda424f2f434` |
| `evidence/gate-faithful.txt` | `b0aba40326b3baa5bdc3d73cc2637c2eb96c5b8456708e0a3dd5979e19ab3c86` |
| `evidence/gate-negative-control.txt` | `b61af46664723c8cce0e8da6c73459039cd711f372244d17be6e3f0a6b5beb81` |
| `evidence/scaled-mm-rowwise-binary-strings.txt` | `0d0f6cd92019805e95af7f7ef44ecfa55d2968eb5cb852be6e0cc20d55bd1a4e` |
| `evidence/torch-build-config.txt` | `90436becf6ed2bad8baa5f45e15b9894c9cd051695ed1efc45918e56f984374d` |

Task-scoped JSON copies under
`runs/walloss05-thor-phase0-fp8-role-profile/` remain untracked for the
direction handoff and archive. Root `RESULT.md`, all `evidence/`, and those
`runs/**` copies remain uncommitted as required.

TASK-DONE walloss05-thor-phase0-fp8-role-profile

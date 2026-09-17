---
slug: walloss05-thor-phase0-cutlass46-highm-profile
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: projected_e2e_recovery_ms
metric_before: 0.0
metric_after: -7.776574730873108
metric_direction: higher
sla_target: 1.0
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-role-widen-unblocked-by-triton-actquant=DID_NOT_HOLD;prefill-fp8-triton-fused-act-quant=HELD;header-jit-source-fusion=HELD
direction_id: thor-cutlass46-highm-profile
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Native SM110 FP8 SASS, finite output, cosine above 0.999, and zero spills all held, but the best exact high-M complete operator was 0.808048 ms versus 0.592032 ms BF16 and projected -7.776575 ms recovery; neither scope was faster.
direction_evidence: RESULT.md
direction_reopen_trigger: Reopen only when a fused single-kernel scale/conversion epilogue or materially different SM110 kernel family makes a complete exact consumer faster than BF16 and projects at least 1.0 ms recovery; larger M alone is now falsified for these scopes.
summary: Exact M606 prefix and M2048 vision CUTLASS FP8 consumers both lost to BF16 despite native UTCQMMA, high cosine, and zero spills, so the archive-only direction stops without runtime integration.
---

# RESULT — Wall-OSS-0.5 Thor CUTLASS v4.6.1 high-M FP8

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The retained CUTLASS v4.6.1 source
was successfully widened to both exact reached high-M consumers, and the
packaged `sm_110a` artifact contains native FP8 `UTCQMMA` instructions. All
four outputs were finite, cleared cosine `>0.999`, and used kernels with no
local, stack, or spill traffic. Performance nevertheless failed the admission
condition:

| Best config per scope | BF16 | Complete FP8 | BF16 / FP8 | Exact calls | Projected recovery |
|---|---:|---:|---:|---:|---:|
| prefix `M606 K2048 N22016`, 2-SM | `0.592032 ms` | `0.808048 ms` | `0.732669x` | 36 | `-7.776575 ms` |
| vision `M2048 K1280 N6912`, 2-SM | `0.328784 ms` | `0.719424 ms` | `0.457010x` | 32 | `-12.500480 ms` |

Even both best prequantized bodies lost to BF16 (`0.801408` and `0.693024
ms`). Dynamic quantization was therefore not the deciding deficit, and larger
M did not rescue the retained separate GEMM plus FP32 scale/BF16 conversion
epilogue on either exact scope.

The TASK requires this archive-only worker to stop regardless of performance,
and specifically forbids runtime integration. No Wall-OSS candidate, module
replacement, `CANDIDATE_VARIANTS` entry, or product dispatch was added. The
accepted `ANE_WALLOSS_VARIANT=fused_rmsnorm` path remains unchanged.
`gate: PASS` qualifies that unchanged BF16 path; it does not claim that an
unregistered FP8 model composition passed an end-to-end gate.

## Five-step decision record

### 1. Memory

I read the compiled task contract, `TASK.md`, `PHILOSOPHY.md`, campaign
objective and plan, the manager high-M evidence, archived role profile,
archived low-M CUTLASS result, relevant experience, the three declared
recipes, and the retained `sm110-cutlass-fp8-aot` recipe before choosing any
configuration.

| Item | SHA-256 / identity |
|---|---|
| compiled task contract | `3451095ca35dd8199ae0f5cafa0134532f3cb7b7766a14f99457a7a7e4170bbd` |
| TASK | `a8112023d6eee197286e43042b6e1e54ccc1224940b83f596b0be77583e78999` |
| philosophy | `d9f93df407dac5c5d27b7c1fb312a9b0ce557b52fa9b49cbdafaabe6955c83ad` |
| manager high-M evidence | `bb86f2d84b13a213277a76736627373755cbe86f0862439112762f995515f99a` |
| archived role-profile RESULT | `9946de153ddcacb9facead85455b36248556ea4f936239b0885e467afe221492` |
| archived low-M CUTLASS RESULT | `2b605a74ec9242ca4780f1c935c625d6c2cec4d7d8adc07a6c94a8621a542029` |
| task base | `07f6487ff0cc437afab773c7a9219877622314f5` |
| retained source branch | `task/walloss05-thor-phase0-cutlass46-fp8-gemm` = `bf7ef3c620be955bea906b745e2912cb9924e5d5` |
| retained cherry-pick on this branch | `70b1136` |
| final worker source commit | `c4b0bb2be53537934fa1b733d5a2392f120be9c1` |

The prior role profile established the reached scopes and their call counts:
prefix expert `gate_up` is `M606 K2048 N22016` times 36
(`983656562688` MACs/action), while vision `gate_up` is
`M2048 K1280 N6912` times 32 (`579820584960` MACs/action). Its broader
`109.520736 ms` and `68.168505 ms` stage ceilings were not used as projection
headroom.

The retained low-M configuration names and their full one-block verdict text
were preserved unchanged. That earlier run proved native SM110 FP8 but found
the complete `M32 K1024 N4096` consumer `2.188x` slower than BF16. The sole
remaining question was whether the two reached high-M scopes changed
amortization.

### 2. Evidence

All Python, smoke, CUDA, `nvcc`, disassembly, model, and GPU commands ran as
UID/GID 1000 in the existing `ane-walloss05-thor-runtime` container, image
`sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5`.
The run used GPU 0 only, CUDA 13.0, Torch
`2.9.0a0+50eac811a6.nv25.09`, read-only `qwen_vl_utils 0.0.11` and
`torchdiffeq 0.2.5` overlays, checkpoint
`b7dc23a82dbf70a65859c9fdd596703234597028`, and Wall-X
`35831a3071ca837b10dcdd568aa9d0d2961a1546`. TF32 was false for matmul and
cuDNN.

Every compile, disassembly, GPU, and model command held
`/mnt/users/wangxiaojian/shared/thor-gpu.lock`, inode
`66305:31487090`, owned by UID/GID 1000. `nvidia-smi pmon` showed no foreign
compute process before the board, final gate, or control. The image, venv,
overlays, checkpoint, Wall-X checkout, site-packages, and staged CUTLASS tree
were not mutated; no package was fetched or installed.

The exact board command made one official frozen-workload inference. Two
temporary pre-hooks captured both actual consumers and were removed:

| Capture property | Receipt |
|---|---|
| official inferences | exactly `1` |
| output | finite `(1,32,26)` |
| hook count | `0 -> 2 -> 0` |
| module registry | 1,291 entries; before/after identity hash `81611e030a609a7dd5c6c632beba5683506997b1eaafe4115b098bef21065a0c` |
| parameter registry/version | 1,061 entries; before/after identity hash `80b0271c2a02e0b3072e8175f9c84d4bf9091f87af394c5ff6b7780b359bfb1e` |
| target weights/biases | unchanged by exact tensor equality |

Actual captured tensors were:

| Scope | Activation SHA-256 | Weight SHA-256 | Bias SHA-256 |
|---|---|---|---|
| prefix `(606,2048) × (22016,2048)`, no bias | `5d9244337c4d0d29e85965676b438ff1bee8814e055a262461de5b72e7a27f7b` | `e52a8f9d0361b57571b441265a4f9c1a16298e017a9ad6c272ad2b44a44d522c` | none |
| vision `(2048,1280) × (6912,1280)`, BF16 bias | `687567d8b06d1a59d72d812559d047ba7e10f7d9b67c687fac91e30d6bc2ed19` | `92a66f75701a5e67efe6f0f32e53ff389d2231d000b62475bdcbd1efd8168194` | `be776374f376ed5f72ca1c449a62fc719151bfafa405ecf8ea7eb251d9ee662b` |

Each actual weight was quantized exactly once outside timing. The board saved
all 50 samples for each BF16 baseline and every prequantized/full candidate
path. Every sample synchronized its own CUDA end event after ten warmups.

### 3. Hypothesis

High M could amortize the existing one-pass Triton activation quantizer,
launches, and separate FP32 row/channel scale plus optional-bias/BF16
conversion epilogue. The portfolio was fixed before model capture at exactly
two configurations per shape and four IDs total:

| Config IDs | Tile | Cluster | Schedule | Falsifier |
|---|---|---|---|---|
| prefix/vision `m128n256k64_c1` | `128x256x64` | `1x1x1` | `KernelScheduleAuto`, TMA warp-specialized 1SM | broad N tile; prefix M tail |
| prefix/vision `m256n128k64_c2x2` | `256x128x64` | `2x2x1` | `KernelScheduleAuto`, TMA warp-specialized 2SM | larger M tile; vision divides M exactly |

A scope could qualify only if the actual artifact had native SM110 FP8 SASS,
the complete output was finite with cosine strictly above `0.999`, the
complete operator beat BF16, and exact-call projection recovered at least
`1.0 ms`. Prequantized timing was diagnostic only.

### 4. Try

The clean read-only CUTLASS v4.6.1 checkout remained at
`e05f953a5b3d38adc240df2ff928e0421c2abba3`. Required anchors were:

| Source anchor | SHA-256 |
|---|---|
| `LICENSE.txt` | `ad1513ca983da737a6843364ad19e8424a56d860736c2da773b8c5be527e1475` |
| `include/cutlass/arch/config.h` | `1baf70cb9b5c0feba43b78e5791f0befca0a38de0806e15f66ef1c46d95cb6e9` |
| `include/cute/arch/config.hpp` | `47dbe891dabdbfda797e4c1efc5cbdfbd84975eed1be5cf6ce606a7af545458a` |
| example 70 FP8 source | `198825780dbd3597260c5e880f7e2dd8a9b9fbae03a01f0c16ca166b2d8b9948` |

The final AOT build used NVCC `13.0.88`, Torch ABI 1, and flags
`-gencode=arch=compute_110a,code=sm_110a -std=c++20 -O3 -lineinfo
--expt-relaxed-constexpr --expt-extended-lambda --ptxas-options=-v`.
Runtime remains compiler/source-tree independent and fail-closed on
architecture, source hashes, artifact hash, shape, dtype, config, and device.

Final manifest source hashes are:

| Source | SHA-256 |
|---|---|
| `LICENSE.txt` | `ad1513ca983da737a6843364ad19e8424a56d860736c2da773b8c5be527e1475` |
| `README.md` | `8a22821474d002101066ad0d3d6ae94a60a7b066e38bd15c1b6e2902c8d6d1b6` |
| `__init__.py` | `66804c0a653c9bed8e5f7ef637a64f29880034737f2ea2e47dec3d808bc32d48` |
| `bench_highm.py` | `a43a750beddb829590239edf0f12737962af941ab8f586234f09ab174321103c` |
| `binding.cu` | `4c17d082d08cb58354f710e24bffb9a8b7f446fd8f406cca51eeb927e2007616` |
| `build_aot.py` | `dcfea30d365396ef3aa20efe9a6856af7586b66d57ffa3a4d594a0e8ee36dec2` |

The complete hot operator included Triton per-row activation quantization,
native CUTLASS FP8 GEMM, FP32 per-row/per-channel scale application, optional
BF16 bias, hot output allocation, and exactly one BF16 rounding. Scratch and
the bounded 8 MiB CUTLASS workspace were persistent prepared buffers.

| Config | BF16 | Prequantized FP8 | Complete FP8 | BF16 / full | Projection | Diagnostics |
|---|---:|---:|---:|---:|---:|---|
| prefix 1-SM | `0.592032` | `0.915328` | `0.920576` ms | `0.643110x` | `-11.827584` ms | finite; cosine `0.999582112`; rel-L2 `0.028924078`; max `0.13671875` |
| prefix 2-SM | `0.592032` | `0.801408` | `0.808048` ms | `0.732669x` | `-7.776575` ms | finite; cosine `0.999582112`; rel-L2 `0.028924078`; max `0.13671875` |
| vision 1-SM | `0.328784` | `0.713360` | `0.741872` ms | `0.443182x` | `-13.218816` ms | finite; cosine `0.999799430`; rel-L2 `0.020069246`; max `0.15625` |
| vision 2-SM | `0.328784` | `0.693024` | `0.719424` ms | `0.457010x` | `-12.500480` ms | finite; cosine `0.999799430`; rel-L2 `0.020069246`; max `0.15625` |

The 50-sample min/median/max ranges were:

| Path | Prefix (ms) | Vision (ms) |
|---|---|---|
| BF16 | `0.575776 / 0.592032 / 0.626464` | `0.300480 / 0.328784 / 0.351392` |
| 1-SM prequantized | `0.887392 / 0.915328 / 0.967136` | `0.695904 / 0.713360 / 0.776064` |
| 1-SM complete | `0.905504 / 0.920576 / 1.002944` | `0.730240 / 0.741872 / 0.810400` |
| 2-SM prequantized | `0.768704 / 0.801408 / 0.893760` | `0.675520 / 0.693024 / 0.760576` |
| 2-SM complete | `0.785120 / 0.808048 / 0.885280` | `0.702848 / 0.719424 / 0.800032` |

### 5. Judge

Disassembly of the exact loaded timed artifact found:

| Kernel family | Native sites | Registers | Barriers | Static shared | Stack/local/spills | SASS dependency ops |
|---|---:|---:|---:|---:|---:|---:|
| `highm_m128n256k64_c1` | 2 × `UTCQMMA` | 81 | 7 | 1,024 B | all 0 | `BAR=20`, `DEPBAR=10`, `LDL=STL=0` |
| `highm_m256n128k64_c2x2` | 2 × `UTCQMMA.2CTA` | 63 | 7 | 1,024 B | all 0 | `BAR=11`, `DEPBAR=6`, `LDL=STL=0` |

`cuobjdump` and `nvdisasm` each found eight `UTCQMMA` sites in the complete
artifact, four belonging to the high-M families. The timed receipts were:

| Timed object | SHA-256 |
|---|---|
| artifact | `3f46d6251c684909aa010434c434fe1abc4524e3bbb0cddda06facba9db9e393` |
| manifest | `bf0f04a1363c2d8684baec314610bf32251e273473d1b97d182520514e1fdd88` |
| extracted cubin | `e6ebf208876713a8bf9c6f9227e3853d4e91049b74ab973e9db1cb446f9be890` |
| raw `cuobjdump` SASS | `cfe6e75998ac03633e90e3af37ad32c4370402eab4eaa376b124a7ab5a0f4750` |
| raw `nvdisasm` text | `acfb019713a71866c6fc21d5d9610046a0e94a62f236195316159698bf4a12f8` |
| normalized SASS | `01fead0b50e673a9d50606e7026172593041d4fbe8992714340a7f4cabb122b3` |

After writing measured variant verdicts and documentation, the artifact was
rebuilt so its manifest binds the committed sources. The final 1,796,000-byte
artifact and receipts are:

| Final object | SHA-256 |
|---|---|
| artifact | `630191496044275ec3c710393c4c14f2b09ddd1e138019ca97543e4389cb6550` |
| manifest | `987f630e3fe18045b730f438b8ad3cc3c0082e6336c0048bf59454a189a84a46` |
| extracted cubin | `ac4176450568c15ae50b1a7359c509830317e1abb9d6594ffb1d76dbbe927dfb` |
| raw `cuobjdump` SASS | `abb1a4dea7c410471efb8a54bdba602b668e3ad69922378349614f37d2fb2280` |
| raw `nvdisasm` text | `04da506a97c6284c988178e5e598579fca99fe27278f69882f042d1c464d8d25` |
| normalized SASS | `01fead0b50e673a9d50606e7026172593041d4fbe8992714340a7f4cabb122b3` |

The timed and final normalized SASS hashes are identical. Rebuild-only
anonymous-namespace metadata accounts for the raw binary/text hashes changing;
the measured device program, instruction census, and resource rows are
unchanged.

The full qualification hierarchy therefore reads:

- native SASS: **PASS**;
- finite output and cosine `>0.999`: **PASS** for both scopes;
- complete operator faster than BF16: **FAIL** for both scopes;
- projected recovery `>=1.0 ms`: **FAIL**, best `-7.776575 ms`;
- scope qualification: **none**;
- runtime integration: **forbidden and not performed**.

## Acceptance and regression receipts

| Check | Result |
|---|---|
| focused final module suite | **PASS**, `13 passed` on SM110 |
| exact shape/config, manifest/artifact fail-closed, algebra, bias, finite diagnostics | **PASS** |
| final repository smoke | **SMOKE PASS** |
| final oracle guard after commit | **PASS**, judges/oracle untouched |
| accepted-path faithful gate | **GATE PASS** |
| oracle self-consistency | exact; normalized/action max delta `0` |
| accepted `fused_rmsnorm` vs oracle | rel-L2 `7.023949e-04`, cosine `0.999999821`, max abs `1.542449e-03`, finite `(1,32,26)` |
| negative control | **CONTROL PASS**; broken rel-L2 `2.171872e-01`, cosine `0.978222787`, max abs `3.774543e-01` |
| default/runtime change | none |

Raw receipts remain untracked under `evidence/`. The 68,481-byte
`cutlass-highm-board.json` contains every sample, capture identity, tensor
hash, metric input/output, manifest, compile log, and artifact audit.
Disassembly sidecars preserve the ELF list, resource rows, complete
`cuobjdump` SASS, and complete `nvdisasm` output with their hashes.

## Variant disposition

All four attempted configurations remain named in `HIGH_M_CONFIGS` with
one-block `VERDICT — REJECTED / MEASURED_STOP` records:

- prefix 1-SM: full `0.920576` vs BF16 `0.592032 ms`, `0.643x`,
  projected `-11.828 ms`; prequantized `0.915328 ms`;
- prefix 2-SM: full `0.808048` vs BF16 `0.592032 ms`, `0.733x`,
  projected `-7.777 ms`; prequantized `0.801408 ms`;
- vision 1-SM: full `0.741872` vs BF16 `0.328784 ms`, `0.443x`,
  projected `-13.219 ms`; prequantized `0.713360 ms`;
- vision 2-SM: full `0.719424` vs BF16 `0.328784 ms`, `0.457x`,
  projected `-12.500 ms`; prequantized `0.693024 ms`.

The existing `sm110-cutlass-fp8-aot` ANTI recipe was extended with this
transfer result instead of duplicated. Its sharpened mechanism is that native
SASS and M alone are insufficient when the exact prequantized CUTLASS body
plus separate scale/conversion epilogue already loses to tuned BF16. Reopen
only for a fused epilogue or materially different complete kernel family,
measured on these tensors.

## Declared recipe outcomes

| Declared recipe | Outcome | Concrete effect on this task |
|---|---|---|
| `prefill-fp8-role-widen-unblocked-by-triton-actquant` | `DID_NOT_HOLD` | On SM110 with this CUTLASS family, the existing Triton quantizer did not flip either high-M scope; even the prequantized paths lost, so the SM120 rowwise-GEMM transfer condition was absent. |
| `prefill-fp8-triton-fused-act-quant` | `HELD` | sgl-kernel was absent and the existing one-pass Triton per-row quantizer was reused. Its cost was included in every complete sample, not hidden behind prequantization. |
| `header-jit-source-fusion` | `HELD` | The legal pinned BSD header source was deepened into exact high-M AOT kernels and a reproducible fail-closed artifact/manifest without changing site-packages or adding a runtime compiler dependency. |

## Delivery

Worker commit `c4b0bb2be53537934fa1b733d5a2392f120be9c1` contains only
the allowed retained/vendor source, high-M benchmark, tests, recipe/index, and
prebuilt artifact/manifest. Root `RESULT.md`, raw `evidence/**`, and dispatch
files remain untracked as required. No oracle, gate, harness, benchmark
authority, profiler, task contract, campaign control plane, Wall-X source,
dependency, image, overlay, checkpoint, default path, graph, or attention
implementation changed.

TASK-DONE walloss05-thor-phase0-cutlass46-highm-profile

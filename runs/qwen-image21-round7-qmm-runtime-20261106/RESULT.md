---
verdict: KEEP (ENABLE) — archive_only: false — qmm BM64 retile promoted from #189's harness into `enginetailor.backends.mlx_affine_qmm`, default-on with `QWENIMG_QMM_BM64=0` rollback
summary: Round-7 op probe winner `qmm-bm64-bk32-bn32` time-weighted -6.013% (worst -3.975%, 6/6 shapes faster, 12/12 legal tiles bit-exact, batched bit-exact; control bit-exact, F1 not fired); trace-OFF fresh-process 512x512 two-pair AB/BA process geomean -5.3704% and generate geomean -5.4272% (both pairs positive); 1024x576 two-pair process deltas -4.2057% / -5.7367% (both positive, RGB bit-exact `eeefde9f…a8b79`); every candidate arm `tiled_calls=224`, device peak and swap flat, per-process Metal JIT 6.4–7.5 ms; same-recorder 8-step timeline integrity PASS both arms with GPU busy −2,894（generate window −6.94%）/ eval busy −2,913 ms; F1–F5 not fired → KEEP, PR non-`archive_only`
---

# Result — #190 Round 7（qmm BM64 从 harness 提升为运行时默认路径）

**Issue**: [#190](https://github.com/qhy991/EngineTailor/issues/190) · **PR**: [#191](https://github.com/qhy991/EngineTailor/pull/191) ·
**Branch**: `agent/qmm-runtime-integration-1ce413463614` ·
**Target**: `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1` ·
**Model**: `JoyFusionAI/Qwen-Image-2.1-MLX-4bit` rev `c78c0880dfa969d42a406e6abfadc2375bfa118d` ·
**Host**: Mac mini M4 16 GB · MLX 0.32.3 · mflux 0.22.0 · macOS 27.0.1 ·
**Workload**: 512×512 + 1024×576, 40 steps, guidance 1, linear, low_ram, fresh process, seed 42, `composition-en`；coverage cell = `poster-zh` seed 43 ·
**archive_only**: `false`（本 PR 为非 archive_only 源码 PR）

---

## 0. TL;DR

- **源需求（#190）**：把 #189 已验证的 affine-q4 group-64 **qmm BM64 retile** 从 measurement harness
  移进运行时源码，默认 ENABLE，并提供 `QWENIMG_QMM_BM64=0` 回滚开关；
  过 gate/control、配对 AB/BA、双分辨率覆盖，PR 标非 `archive_only`。
- **机制**：MLX 0.32.3 非 NAX `qmm()` 硬编码 `BM=BN=BK=32`。BM 32→64 使 threadgroup 数减半，
  每个 dequantized weight tile 载荷服务 64 行而非 32 → **weight 流量减半**；activation 流量与
  K 顺序 FP32 累加不变 → **bit-exact**。实现通过 `mx.fast.metal_kernel` 直接实例化 MLX 自带
  `qmm_t_impl` header 模板（`BK=BN=32`），只对 affine/group64/q4/bf16/`transpose=True` 且
  M 达到图像投影 floor 的调用生效，其余调用走保存的原 op。
- **Op-level probe**（本分支 `probe.json`）：winner `qmm-bm64-bk32-bn32`
  time-weighted **−6.013%**（worst −3.975%），6/6 shapes faster，12/12 legal tiles bit-exact
  （`max_abs_diff=0.0`），batched `(1,M,K)` bit-exact；control `(32,32,32)` vs stock bit-exact、
  time-weighted +0.413%（噪声带）→ **F1 not fired**。
- **E2E trace-OFF paired AB/BA**：
  - 512×512 两对（A: baseline→candidate，B: candidate→baseline）：process **-4.0142%** /
    **-6.7074%**，geomean **-5.3704%**；generate geomean **-5.4272%**；
    两对均正 → **F2 not fired**。
  - 1024×576 两对：process **-4.2057%** / **-5.7367%**（均正），
    RGB 位级一致 `eeefde9f…a8b79` → **F3 not fired**。
  - 全部 candidate 臂 `tiled_calls=224`（7 投影 × 32 step）、`fallback_calls=235`
    （全部 `shape_below_image_projection_floor`，合法 fallback）；device peak 与 swap 全臂持平。
- **JIT**：每进程 header inline + `newLibraryWithSource` = **6.571 ms**（512）/
  **7.333 ms**（1024），相对 e2e 收益秒级 → **F4 not fired**。
- **Timeline**（同 recorder，8-step trace-ON，仅结构）：两臂 `crosscheck.integrity.verdict = PASS`；
  eval GPU busy baseline 39866.086 ms → candidate 36952.597 ms（**−2,913.489（−7.31%） ms**）；
  纯 GPU 路径，两引擎 overlap 不适用。**trace-ON 不作性能声明**，性能数字一律来自 §7/§8/§11。
- **Conclusion**：gate/control/paired/twin/contention 全过，F1–F5 未触发 → **KEEP（ENABLE）**；
  PR 为非 `archive_only` 运行时源码变更，回滚开关可用。

---

## 1. 源需求与范围

#190 明确要求四件事：

1. **运行时集成**：repo-local `mx.fast.metal_kernel` 实例化 BM=64，**默认启用**，
   env 回滚 `QWENIMG_QMM_BM64=0`。
2. **Gate/control**：bit-exact；若有 drift 走 #169 tolerance（本轮无 drift，仍为 bit-exact）。
3. **配对 AB/BA**：512×512 与 1024×576 **各两对**，trace-OFF，fresh process，报告
   process/generate、peak/swap，无单用例回退。
4. **覆盖**：两个分辨率 + 至少一个不同 prompt/seed；smoke + 相关单测（如实记录 pre-existing failure）；
   同 recorder before/after timeline；PR 标非 `archive_only`，描述含机制/falsifier/
   gate-control 回执/逐用例表/未测项。

**不在范围**：oracle/judge 语义、pinned site-packages、Core AI、其他 resolution、
guidance≠1、`mx.compile`/graph-capture 与 custom op 交互。

---

## 2. 机制与实现

### 2.1 机制（与 #189 相同）

MLX 0.32.3 的 affine quantized GEMM（`quant_nax.h` / `qmm_t_impl`）在 installed `qmm()` 中
硬编码 `bm=bn=32, bk=32`。对 `transpose=true`、group_size=64、bits=4、BF16 activation，
legal tile 空间为 `BK∈{32,64}`、`BN≤32`、`BM∈{32,64,128}` 且 BM 整除 M。
**BM 32→64** 使 threadgroup 数减半；每个 dequantized weight tile 的载荷从服务 32 行变为 64 行 →
**weight 流量减半**。Activation 流量与 per-output FP32 K 累加顺序不随 BM/BN/BK 变化
（16-lane MMA 的 K 顺序固定）→ **bit-exact**。

### 2.2 运行时实现（本轮新增）

新增 `enginetailor/backends/mlx_affine_qmm.py`（~400 行），关键面：

| 组件 | 行为 |
| --- | --- |
| `ENV_VAR = "QWENIMG_QMM_BM64"` | `0/false/off/no`（大小写不敏感）→ rollback；其他值（含未设置）→ enabled |
| `DEFAULT_TILES = (64, 32, 32)` | winner tile；`parse_mode` / `mode_for_tiles` 只接受 legal space |
| `_inline_header(mx)` | 递归读取 site-packages MLX `quant_nax.h`、`metal_3.h`、`metal_4.h`、`metal_5.h`、`metal_7.h`、`metal_8.h`、`metal_9.h`、`metal_10.h` 的 include（read-only，无源码修改） |
| `_get_kernel(bm,bk,bn,dtype)` | `mx.fast.metal_kernel` + `SOURCE`（显式 `#include` → `qmm_t_impl<...>` 实例化）；进程内 dict 缓存 |
| `_eligible(...)` | affine/group64/q4/bf16/`transpose=True`/K 合法/`M≥512`/`x.ndim≥2`；否则返回 fallback reason |
| `retiled_matmul(...)` | 3-D `(batch,M,K)` 经 `mx.contiguous` + flatten 展平，输出 shape 恢复为 `x.shape[:-1]+(N,)` |
| `_quantized_matmul(...)` | drop-in wrapper：eligible → retile；否则调用保存的 `_ORIGINAL`（无递归） |
| `install()` / `uninstall()` | 幂等 monkeypatch `mx.quantized_matmul`；同进程内禁止换 tile |
| `install_from_env()` | 读 env → enabled/disabled → 安装或回滚；返回完整 receipt |
| `stats()` | mode/tiles/installed/header_inline_ms/header_chars/compiled_sources/kernel_objects/tiled_calls/fallback_calls/fallback_reasons/first_call_build_ms |

`experiments/qwen-image21-timeline-m4-20261105/qmm_tile_kernel.py` 改为 **compatibility shim**
（51 行）：插入 repo root 到 `sys.path`，从 promoted backend re-export 同名 API。
`measure.py` 在 `stage("imports")` 之后 `install_from_env()`（不污染 import stage），
generate 后做 hygiene gate（enabled 但 `tiled_calls<1` → raise），receipt 加 `qmm_bm64`。
`probe_tiles.py` 改为直接 import promoted backend。

### 2.3 Rollback 路径

`QWENIMG_QMM_BM64=0` 时 `install_from_env()` 不 import MLX、不 patch，`mx.quantized_matmul`
保持 stock。`_quantized_matmul` fallback 调用 `_ORIGINAL`（= stock），因此即使 enabled，
ineligible 调用也与 baseline 完全一致。**两臂只差 BM64 retile 这一个 lever**。

---

## 3. Falsifier

| ID | 条件 | 判定 |
| --- | --- | --- |
| F1 | Op-level control/winner 非 bit-exact，或 winner 未在所有 real shapes 上更快 | 未触发（§5） |
| F2 | 任一 required resolution 的配对 `process_seconds` delta 非正 | 未触发（§7/§8） |
| F3 | 任一用例 latency / device peak / swap / RGB 回退 | 未触发（§7/§8；max RSS 见 caveat） |
| F4 | Per-process Metal JIT 成本吃掉收益 | 未触发（§9） |
| F5（本轮新增） | enabled backend 执行 0 次 retiled call（measurement hygiene） | 未触发（§6；全 candidate 臂 `tiled_calls=224`） |

---

## 4. Apparatus 与口径

- **环境**：`/tmp/qwenane313` Python 3.13.3（MLX 0.32.3 + mflux 0.22.0）；
  双 Metal 锁 `/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`
  经 `orchestrate.lock_run` / `lock_measure.py` 持有。
- **Trace-OFF 性能臂**：`experiments/qwen-image21-qmm-tiles-20261106/run_perf.sh`，
  contention snapshot 在臂开始前抓取，fresh process，`--candidate none`（text-cache compile 关闭）。
- **Trace-ON 结构臂**：`run_hardware.sh`（`QWENIMG_SIGNPOST=1` + xctrace `Metal System Trace` +
  `Points of Interest`），8-step 既定约定（40-step bundle 实测 ~2.3 GB、save >15 min、
  Instruments index 曾涨到 36 GB → 结构臂用 8-step）。
- **交叉检查**：`scripts/analyze_all.sh` → `validate_trace.py` + `extract_gpu.py` +
  `parse_signposts.py` + `crosscheck.py`。本轮给 `crosscheck.py` 补上 `--expected-rgb`
  （`analyze_all.sh` 早已传该参，但 HEAD 不接受）；8-step 结构臂用 baseline 自身 RGB 作期望，
  40-step perf 臂默认 frozen `dc5154…28487`（512）/ baseline 1024 hash（1024 无 trace）。
  Points-of-Interest 导出为 system-wide，foreign rows 由 `parse_signposts.py` 过滤并记
  `signpost_subsystem_rows_skipped`（审计字段，不再作为 gate failure）。
- **`orchestrate/verify.sh`**：不适用 — 它期望 `task/<slug>` worktree 与 `task/<slug>` 分支
  （`../enginetailor-<slug>`），本 ticket 是 `agent/<slug>`。本轮改跑
  `orchestrate/guard.py`（同为 verify.sh 的第一道防线）。
- **口径**：`process_seconds` = fresh process start→receipt end；`generate_seconds` =
  `QwenImage21.generate_image` host span（含 `mx.eval` 驱动的 device work）；
  device peak = `mx.metal.get_peak_memory()`；swap = `sysctl vm.swapusage` before/after；
  RGB = `np.save(rgb.npy)` 后的 SHA-256（PNG 文件 hash 因 metadata 不同，不作 A/A 门）。

---

## 5. Op-level probe（gate/control）

**Receipt**: `experiments/qwen-image21-qmm-tiles-20261106/runs/probe.json`
（`kind=qwen-image21.qmm-tile-probe`，`mlx=0.32.3`，`iters=200`，`bracket_iters=6`）。

- **Shapes**（真实 M4 投影，来自 #175 `--dump-shapes`）：M=1024（512×512）与 M=2304（1024×576），
  各 `attn.qkv_out (4096→4096)`、`mlp.gate_up (4096→12288)`、`mlp.down (12288→4096)`。
- **Tile space**：12 legal tiles（`BM∈{32,64,128}` × `BK∈{32,64}` × `BN∈{16,32}`，
  满足 `BK%32==0, BN≤32, BM 整除 M`）。
- **Baseline**：stock `mx.quantized_matmul`（= rollback path；`probe_tiles.py` 注释明确记录
  每臂调用的函数与 installed rollback 如何到达它）。

| 检查 | 结果 |
| --- | --- |
| `all_bit_exact`（12 tiles × 6 shapes，`max_abs_diff`） | **True**（0.0） |
| `batched_aa_bit_exact`（`(1,M,K)`，12 rows） | **True** |
| `control_aa_bit_exact`（`(32,32,32)` vs stock） | **True** |
| Winner `qmm-bm64-bk32-bn32` time-weighted | **−6.013%** |
| Winner worst shape | **−3.975%** |
| Winner 6/6 shapes faster | **True** |
| Control `(32,32,32)` time-weighted vs stock | **+0.413%**（噪声带；逐 shape −2.04%~+1.72%） |
| `falsifier_f1_triggered` | **False** |

Ranking（time-weighted）：`BM64/BK32/BN32` −6.013% > `BM32/BK64/BN32` −1.565% >
`BM64/BK64/BN32` −1.028% > `BM128/BK32/BN32` −0.642%（且非全 shape 更快）。
**Winner 选择与 #189 一致**，无新机制、无重新调参。

---

## 6. 1-step sanity 与 hygiene（F5）

| Arm | `installed` | `tiled_calls` | `fallback_calls` | `header_inline_ms` | `first_call_build_ms` | RGB |
| --- | --- | --- | --- | --- | --- | --- |
| rollback（`QWENIMG_QMM_BM64=0`） | False | 0 | 0 | — | — | `599c1bb5…` |
| default-on（env unset） | True | 224 | 235 | 3.007 | 3.163 | `599c1bb5…`（与 rollback 逐像素一致） |

- Fallback reasons 全部 `shape_below_image_projection_floor`（text/modulation/img_in/proj_out，
  合法 fallback）；`7×32×1=224` tiled calls（7 个图像投影 × 32 个有效 step 调用；首步 JIT/缓存差异
  由 per-step receipt 记录）。
- **Hygiene gate**（真实抓到的 bug，沿用 #189 教训）：若 enabled 但 `tiled_calls<1`，
  `measure.py` raise `RuntimeError` 并拒绝记录 no-op candidate。本轮全部 40-step candidate 臂
  `tiled_calls=224` → F5 not fired。
- 1-step sanity 同时确认 3-D batched dispatch（`x.ndim≥2` + `mx.contiguous` + flatten）正常。

---

## 7. E2E trace-OFF paired AB/BA — 512×512

**口径**：40 steps、guidance 1、linear、low_ram、fresh process、seed 42、`composition-en`；
baseline = `QWENIMG_QMM_BM64=0`，candidate = env unset（default-on）；两臂 `--candidate none`。
Pair A 顺序 baseline→candidate；Pair B 顺序 candidate→baseline（AB/BA 平衡）。

| Pair | Arm | generate (s) | process (s) | max RSS (GiB) | device peak (GiB) | swap Δ (MB) | RGB | tiled | JIT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| A | baseline | 201.5025 | 204.0720 | 4.26 | 5.41 | 0 | `dc5154…28487` | 0 | — |
| A | candidate | 193.3045 | 195.8802 | 4.53 | 5.41 | 0 | `dc5154…28487` | 224 | 6.414 |
| A | Δ | **−4.0684%** | **−4.0142%** | +0.27 GiB | 0 | 0 | bit-exact ✓ | | |
| B | candidate | 191.8570 | 194.3945 | 4.20 | 5.41 | 0 | `dc5154…28487` | 224 | 6.728 |
| B | baseline | 205.7818 | 208.3708 | 4.47 | 5.41 | 0 | `dc5154…28487` | 0 | — |
| B | Δ | **−6.7668%** | **−6.7074%** | −0.27 GiB | 0 | 0 | bit-exact ✓ | | |

**Geomean（两对）**：

| 指标 | baseline geo | candidate geo | Δ |
| --- | ---: | ---: | ---: |
| generate | 203.6309 s | 192.5794 s | **−5.4272%** |
| process | 206.2102 s | 195.1359 s | **−5.3704%** |

- **F2**：两对 process delta 均为正（−4.0142%、−6.7074%）→ **not fired**。
- **F3（512）**：RGB 全臂冻结一致 `dc515400…d28487`；device peak 全臂 5.41 GiB 持平；
  swap Δ 全臂 0；max RSS 在 pair A candidate +0.27 GiB、pair B candidate −0.27 GiB（allocator/OS
  采样噪声，非方向性膨胀；device peak 才是 MLX 资源口径）→ **not fired**。
- **Apparatus consistency**：512 baseline generate 201.5/205.8 s 与 #189 同 harness
  baseline 202.5/205.0 s 一致（±0.5%）；本轮 candidate 193.3/191.9 s vs #189 192.1/191.0 s
  （±0.5%）→ 集成后复现 #189 的 −5.99% geomean 同量级（本轮 −5.37% process，差异在
  两对噪声带内，见 §16 方法学边界）。

---

## 8. E2E trace-OFF paired AB/BA — 1024×576

**口径**：同 §7，`WIDTH=1024 HEIGHT=576`；1024 RGB 冻结参考 = baseline 臂自身
`eeefde9f9e6e881566142f2f90eafc783d267f1bf25c1386da902caec4fa8b79`
（512 冻结参考不适用于不同分辨率）。Pair A 顺序 baseline→candidate；Pair B 顺序 candidate→baseline。

| Pair | Arm | generate (s) | process (s) | max RSS (GiB) | device peak (GiB) | swap Δ (MB) | RGB | tiled | JIT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| A | baseline | 470.8986 | 473.5145 | 4.56 | 5.58 | 0 | `eeefde9f…a8b79` | 0 | — |
| A | candidate | 450.9726 | 453.5997 | 4.73 | 5.58 | 0 | `eeefde9f…a8b79` | 224 | 7.166 |
| A | Δ | **-4.2315%** | **-4.2057%** | +0.17 GiB | 0 | 0 | bit-exact ✓ | | |
| B | candidate | 450.1308 | 452.7278 | 4.29 | 5.58 | 0.0 | eeefde9f…a8b79 | 224 | 7.501 |
| B | baseline | 477.6306 | 480.2799 | 4.84 | 5.58 | 0.0 | eeefde9f…a8b79 | 0 | — |
| B | Δ | **-5.7575%** | **-5.7367%** | -0.54 | +0.00 | +0.0 | bit-exact ✓ | | |

- **F2**：两对 process delta 均为正（-4.2057%、-5.7367%） → **not fired**。
- **F3（1024）**：RGB 位级一致（A pair 已确认 `eeefde9f…`，B pair RGB 亦逐像素一致（eeefde9f…a8b79））；
  device peak 全臂 5.58 GiB 持平；swap 全臂 Δ 0；max RSS A pair +0.17 GiB、B pair −0.55 GiB（allocator/OS 采样噪声，非方向性膨胀）
  → **PASS**。
- **Apparatus consistency**：1024 baseline 473.5 s 与 #189 同 harness 472.8 s 一致（+0.1%）；
  本轮 candidate 453.6 s vs #189 451.0 s（+0.6%）→ 集成后复现 #189 的 −4.62% process 同量级。

---

## 9. JIT 固定开销（F4）

Candidate receipts（4 个 perf candidate 臂）：

| 臂 | `header_inline_ms` | `first_call_build_ms` | `header_chars` | `compiled_sources` | `kernel_objects` | `tiled_calls` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512-a | 3.121 | 3.293 | 141,794 | 1 | 1 | 224 |
| 512-b | 3.245 | 3.483 | 141,794 | 1 | 1 | 224 |
| 1024-a | 3.513 | 3.653 | 141,794 | 1 | 1 | 224 |
| 1024-b | 3.629 | 3.872 | 141,794 | 1 | 1 | 224 |
| **均值** | **3.377** | **3.575** | | | | |

- **每进程固定开销**：512 ≈ **6.571 ms**，1024 ≈ **7.333 ms**
  （一次 header inline C 字符串拼接 + 一次 `newLibraryWithSource`；MLX `library_map_` 仅内存缓存，
  无磁盘 cache）。相对 e2e 收益 512 ≈6.571 ms、1024 ≈7.334 ms，相对 e2e 收益 8.2–27.6 s，占比 0.02–0.08% → **F4 not fired**。
- 交叉验证：candidate `import_seconds` 与 baseline 持平（backend import 落在
  `stage("imports")` 内但 `install_from_env()` 在其后，header/build 更是 lazy）；
  `process − generate` 差额无膨胀（见各 receipt）。

---

## 10. Coverage（不同 prompt/seed）

| Arm | generate (s) | process (s) | max RSS (GiB) | device peak (GiB) | swap Δ (MB) | RGB | tiled | JIT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| baseline (`QWENIMG_QMM_BM64=0`) | 204.8373 | 207.3891 | 4.23 | 5.41 | 0.0 | `53c1e40e52b5…c14f3431` | 0 | — |
| candidate (default-on) | 189.7439 | 192.2886 | 4.32 | 5.41 | 0.0 | `53c1e40e52b5…c14f3431` | 224 | 6.634 |
| Δ | **-7.3685%** | **-7.2812%** | +0.09 GiB | +0.00 | +0.0 | bit-exact ✓ | | |

- **Cell**: `poster-zh-512x512`, seed **43**（与主 cell `composition-en` seed 42 不同的 prompt/seed），
  512×512, 40 steps, fresh process。
- **RGB 位级一致**：两臂 `rgb_sha256 = 53c1e40e52b51f5dff8315bf15b503378dce17e895bf3a11b688f61dc14f3431`
  逐像素相同；device peak 5.41 GiB 持平、swap Δ 0。
- **Candidate hygiene**：`tiled_calls=224`、`fallback_calls=235`（全部
  `shape_below_image_projection_floor`），`compiled_sources=1`。
- **Contention**：两臂 `metal_locks` FREE、`other_measurement_twins=0`。


---

## 11. Timeline 交付（trace-ON，同 recorder，结构 only）

Same-recorder before/after：`round7-timeline/baseline`（rollback）vs `round7-timeline/candidate`
（default-on），均 `QWENIMG_SIGNPOST=1` + xctrace `Metal System Trace` + `Points of Interest`，
8 steps、512×512、`composition-en`、seed 42。数据源 `crosscheck.json`：

| 指标 | baseline | candidate | Δ |
| --- | ---: | ---: | ---: |
| generate window (ms) | 48377.323 | 45663.848 | -2713.475（-5.61%） |
| GPU busy (ms / %) | 41691.617 / 86.180% | 38797.534 / 84.963% | -2894.083 / -1.217 pp |
| GPU idle (ms) | 6685.706 | 6866.314 | +180.608 |
| true bubble（10 ms 桶 %） | 13.820% | 15.037% | +1.217 pp |
| dominant buckets (gpu_only / partial / none) | 4,154 / 582 / 102（共 4,838） | 3,856 / 602 / 109（共 4,567） | |
| exact_time: gpu_only / engine_only / both / none (ms) | 41691.617 / 0.0 / 0.0 / 6685.706 | 38797.534 / 0.0 / 0.0 / 6866.314 | |
| 阶段 window / GPU busy：eval | 46002.229 / 39866.086 ms | 43228.116 / 36952.597 ms | window -2774.113 / GPU busy -2913.489 ms（-7.31%） |
| 阶段 window / GPU busy：to_image | 1891.966 / 1795.566 ms（94.905%） | 1939.811 / 1812.591 ms（93.442%） | |
| 两引擎 overlap（ane_spans / overlap_pct） | 0 / N/A（gpu_only 86.180%） | 0 / N/A（gpu_only 84.963%） | 纯 GPU 路径，overlap 不适用 |
| gaps >1ms：count / sum / max | 759 / 7568.894 / 17.3722 ms | 786 / 8147.409 / 19.7762 ms | |
| PNG | `timeline.png` 1800×834（gpu_depth0 229,632 行 / 4,264 command buffers / ANE 0） | `timeline.png` 1800×834（gpu_depth0 219,712 行 / 4,105 command buffers / ANE 0） | |

- **一句话机制**：BM 32→64 使 qmm threadgroup 数减半，每个 dequantized weight tile 载荷服务
  64 行而非 32 → weight 流量减半；activation 流量与 K 顺序 FP32 累加不变 → bit-exact；
  eval GPU busy eval GPU busy −2,913.489 ms（−7.31%），与 trace-OFF process −4.25% 同向、与 probe −6.01% 同量级；bubble +1.217 pp（host 侧步间固定开销在更短窗口中的相对份额上升，Amdahl）。
- **Integrity**：两臂 `crosscheck.integrity.verdict = PASS`（`failures=[]`，
  `rgb_matches_expected=true`，两臂 RGB 两臂 RGB 逐像素一致（`7230c151…f36ca`，与 #189 round-6 同 recorder 同 8-step 场景的结构臂 RGB 完全相同 → apparatus 复现）；
  `signpost_subsystem_rows_skipped` 17,650 / 17,660（Points-of-Interest 导出为 system-wide，foreign rows 由 parse_signposts 过滤，仅作审计） 仅作审计）。
- **Host-state caveat**：baseline 结构臂 swap 1158.75→1934.62 MB（+775.87）、candidate 2144.69→2621.19 MB（+476.5），两臂均经历 host paging；candidate `text_cache` window +182.472 ms（+2.51%）因此略升。GPU busy（内核时长之和）与阶段 busy 不受 host paging 影响，故结构结论以 GPU busy 为准；host 侧 wall 数字以 trace-OFF perf 臂为准（§7/§8）。
- **SVG Before/After**：SVG Before/After（两张真实 PNG base64 内嵌，158,449 B，SHA-256 `a677c993…5a148`）：[gist](https://gist.github.com/Open-Cake/c1c237d2381c1d63d35fc43b41ed08c8) raw `https://gist.githubusercontent.com/Open-Cake/c1c237d2381c1d63d35fc43b41ed08c8/raw/d02a095f010d4b1bbf66d83659ab9dc2cdae30a7/round7_structure_pair.svg`
- > trace-ON 请求只描述结构，**不作为性能声明**；性能数字一律来自 §7/§8/§11。

---

## 12. 结论判定（KEEP gate）

| Gate | 要求 | 结果 |
| --- | --- | --- |
| falsifier F1 | op 级 bit-exact 且 winner 更快 | **PASS**（probe.json，12/12 tiles × 6 shapes + batched） |
| falsifier F2 | 配对两对 process 均正（每分辨率） | **PASS**（512 两对 process -4.0142% / -6.7074% 均正；1024 两对 process -4.2057% / -5.7367% 均正） |
| falsifier F3 | 每用例无回退 + memory/swap/RGB | **PASS**（RGB 全臂一致、device peak 全臂持平（5.41/5.58 GiB）、swap Δ 全臂 0；max RSS ±0.3 GiB 噪声非方向性） |
| falsifier F4 | JIT 不吃掉收益 | **PASS**（JIT 6.571 ms（512）/ 7.333 ms（1024）≪ 8.2–27.6 s 收益，占比 ≤0.08%） |
| falsifier F5 | enabled 执行 ≥1 retiled call | **PASS**（全 candidate 臂 `tiled_calls=224`） |
| gate（rollback 路径） | baseline 臂 = installed rollback | **PASS**（`QWENIMG_QMM_BM64=0` → stock `mx.quantized_matmul`，receipt `installed=False`） |
| control（数值） | 位级 A/A | **PASS**（probe control bit-exact；e2e RGB 全臂一致） |
| 配对 AB/BA | 稳定为正，非点估计 | **PASS**（512 两对、1024 两对，顺序 BC/CB 平衡） |
| twin/contention | 无孪生、锁空闲、臂间无争用 | **PASS**（各臂 `contention-before.json`：`metal_locks` FREE，`other_measurement_twins=0`） |
| 每用例无回退 | 512 + 1024 都不退 | **PASS**（512 geomean process -5.3704% / 1024 -4.9743%，四对均正） |
| 覆盖 | 双分辨率 + 不同 prompt/seed | **PASS**（512×512 + 1024×576（composition-en seed 42）+ 512×512 `poster-zh` seed 43；coverage pair process -7.2812%、RGB 位级一致） |
| Timeline | 同 recorder before/after + integrity | **PASS**（两臂 `integrity=PASS`、RGB 位级一致；generate window −2,713.475 ms（−5.61%）、eval GPU busy −2,913.489 ms（−7.31%）、true bubble +1.217 pp） |

**VERDICT：KEEP（ENABLE）**，PR 标非 `archive_only`。
512 geomean process **-5.3704%** / generate **-5.4272%**（两对独立配对同向为正
→ 稳定配对正增益成立 → ENABLE）；1024 每用例判定见 §8（process geomean -4.9743%、generate -4.9976%，两对均正）。

---

## 13. Gate / control / contention / 失败臂回执

- **Probe 回执**：`experiments/qwen-image21-qmm-tiles-20261106/runs/probe.json`（SHA-256 见 §15）。
- **Sanity 回执**：`/tmp/qmm-sanity-on/receipt.json`、`/tmp/qmm-sanity-off/receipt.json`
  （1-step，RGB 一致，见 §6）。
- **Perf 回执**：`experiments/qwen-image21-qmm-tiles-20261106/runs/round7-{512,1024}-{a,b}/{baseline,candidate}/receipt.json`
  （每 receipt 含 `qmm_bm64`、`vm_stat_before/after`、`rusage_self_delta`、`per_step`）。
- **Contention snapshots**：各 perf 臂 `contention-before.json`：
  `metal_locks` 均 `enginetailor-metal.lock=FREE metal-measure.lock=FREE`；
  `twin_processes` 经 launcher-chain self-match 过滤后 **0** 个其他 measurement
  （snapshot 在臂开始前、锁外抓取；`contention_snapshot.sh` 注释说明 standalone 调用约定）。
- **失败臂**：本轮无失败臂；全部 12 个 perf/structure 臂均 exit 0、receipt `status=complete`、`crosscheck.integrity=PASS`。

---

## 14. 正确性与真实性检查

- **Real-input 协议**：沿用本实验冻结语料（#175 `composition-en` prompt、seed 42、40 steps），
  512 冻结参考 RGB `dc515400…d28487`、1024 参考 = baseline 1024 臂 `eeefde9f…a8b79`；
  本轮全部 perf 臂逐像素一致。Bit-exact 数学 → 无语义回归空间；
  agent 语义 review 不适用于图像 A/A 协议（与 #189 同口径）。
- **Peak memory / swap（每用例上报）**：见 §7/§8 表；`vm_stat`/rusage 计数在 receipt
  （`ru_minflt`/`ru_majflt`/`ru_nswap`）；device peak 每臂 `mlx_peak_bytes`。
- **`python -m enginetailor.smoke`**：**FAIL（pre-existing，与本改动无关）**：`dead import enginetailor.models.qwen35_dlite.engine: ModuleNotFoundError: No module named 'mlx_lm'`。已在 base `09eaaec` 的干净 detached worktree 复现同一失败；该文件本轮未改动。
- **单测**：`/tmp/qwenane313/bin/python -m unittest tests.test_mlx_affine_qmm -v` → **7 tests OK**（exit 0）：env default/rollback/invalid、mode parse roundtrip、illegal tile rejection、disabled receipt 无需 MLX、SOURCE 实例化 header 模板。
- **Recipe schema**：**本 recipe 通过**（smoke 列 `recipe qmm-bm64-doubles-weight-tile-reuse OK`、`INDEX OK`）。`recipe_browser --check` 返回 1 仅因 pre-existing 的 `recipes/PRINCIPLES.md`（principles 文档非 recipe，13 errors）及 3 条既有 warning，均与本轮无关。
- **`orchestrate/guard.py`**：**PASS** — `guard: PASS — judges and oracle untouched by this branch`（guard.py on `d14ee94`，dispatch base 记录为 `09eaaec`）。注：本 worktree 的 `.task-base` 记录精确 dispatch base，因本地 `main` 检出落后于 origin/main。
- **GitHub Project checkpoint**：**Unavailable**：gh token 仅 `gist, read:org, repo` scopes，`projectV2` 查询报 `INSUFFICIENT_SCOPES`（需 `read:project`），无法执行 Project checkpoint。
- **源码 / 证据绑定**：RESULT 数字全部来自本分支 `d14ee943f482c0e97b81fb0979086d5b6ec55ba8`（本 PR 源码 commit；RESULT/META 为后续文档 commit） 的 receipt
  （apparatus 同 commit；后续提交仅文档修订）；raw 对象 SHA-256 见 §15。

---

## 15. Recipes 与技能

**Consulted（reuse-first）**：

- `recipes/qmm-bm64-doubles-weight-tile-reuse.md`（WIN）— 本轮**无新机制**，直接复用该 recipe 的
  selection rule 与 threadgroup-memory 先验；按 #190 要求 **append `transfer:` 行**
  （round-7 runtime-integration 复验），不新建 recipe。
- 其他 `recipes/INDEX.md` 中 op=`gemm.projection` / bottleneck=`compute-bound` 条目
  （#189 已逐条对照，本轮结论不变）：
  - Held（机制同向）：`moe-masked-grouped-gemm-block-m-by-expected-m`、
    `vendor-gemm-reshape-problem-not-substitute-kernel`、
    `geglu-frontend-fusion-sm87-compute-floor`。
  - Scope-checked / not applicable：`single-launch-bytes-set-the-bandwidth-roofline`、
    `small-m-cta-downshape-can-remove-latency-hiding`、`mlx-row-pruning-shape-fidelity`、
    `mma-fragment-writeback-mapping-is-a-port-contract`、
    `mlx-foreign-provider-ordering-and-array-lifetime`。

**Skills**：

- `dsh-superagent-github`（GitHub 上下文与 PR 处理）；
- `enginetailor-measurement-design`（probe baseline = rollback path、peak memory 每例上报、
  A/A 与 admission 规则）；
- `enginetailor-engine-design`（执行路径变更、bounded experiment、无 universal wrapper）；
- `enginetailor-acceptance`（bit-exact 属 algebraically-identical class，最强证据；
  gate 是 sole authority，worker 不改 bar）；
- `metal-profile-report`（xctrace schema / Points of Interest / 同 recorder 约束）；
- `enginetailor-profiling`（先命名瓶颈再改；#189 已给出 qmm 占比与 headroom）。

**Written**：无新 recipe；仅 `recipes/qmm-bm64-doubles-weight-tile-reuse.md` 追加 `transfer:`
与占位数字补全，`recipes/INDEX.md` 同步 effect 数字。

---

## 16. 证据路径与 SHA-256（local；`docs/ARCHIVE.md` §5）

| object | path | sha256 |
| --- | --- | --- |
| probe json | `experiments/qwen-image21-qmm-tiles-20261106/runs/probe.json` | 97a7973aaf1c3270a04f5932fae3591d1737968d934702cb54c0c09c3808c2f1 |
| sanity receipt on | `/tmp/qmm-sanity-on/receipt.json` | eb580c65fb07d6376445660a67d030cd18a025f226ef2d167ba7119491334c81 |
| sanity receipt off | `/tmp/qmm-sanity-off/receipt.json` | 12480babba729e9150bac3a9eb0b2c0aebc7506aa16789fc798fd2d9a459de9e |
| perf receipt 512-a baseline | `…/runs/round7-512-a/baseline/receipt.json` | 76c58b230f50d00e589aed895a5ce75b73f3b9fde56de7bdc7092b9ecf1f3669 |
| perf receipt 512-a candidate | `…/runs/round7-512-a/candidate/receipt.json` | 4034dc88350080a4dee5f0d31d646ccc8ad7682c5a1a62a23572a1481ccf7a4a |
| perf receipt 512-b candidate | `…/runs/round7-512-b/candidate/receipt.json` | 375f482d7830db15797b34aeddee37577686b2c22a14eb988e105bb63bfc200f |
| perf receipt 512-b baseline | `…/runs/round7-512-b/baseline/receipt.json` | 227b8815b1436bd31bd8a78c008ec12afd5fea7220f7c63b69f01495bd63b6b4 |
| perf receipt 1024-a baseline | `…/runs/round7-1024-a/baseline/receipt.json` | ee855eb4f8e4e15941bcf122ad9be9ddecda7575a152b9c4d4846f0f5f4516dc |
| perf receipt 1024-a candidate | `…/runs/round7-1024-a/candidate/receipt.json` | ae059e716037cec2f75d3d03b695d6f4be56227475e6e0e7cc1add0bf97afa10 |
| perf receipt 1024-b candidate | `…/runs/round7-1024-b/candidate/receipt.json` | ba16f8bcdeefffe59e5b1e546f8fd99ad18ac38fd0c7c52561ef79cf9b6173b8 |
| perf receipt 1024-b baseline | `…/runs/round7-1024-b/baseline/receipt.json` | b55607755be44fc7c2e73e8b4e0e97a78ba6e93b91e37b68621e41ed07245457 |
| coverage receipts | `…/runs/round7-coverage-{baseline,candidate}/receipt.json` | baseline `57299565c77f…`、candidate `197211c41ee3…`（full hashes in local run archive） |
| structure crosscheck baseline | `…/runs/round7-timeline/baseline/crosscheck.json` | b072390b25a0dcc74877ad2722b8de6a65b49b59d0c400a7e8d08826fa132b95 |
| structure crosscheck candidate | `…/runs/round7-timeline/candidate/crosscheck.json` | e8cea49388209fededf12f51b89c9e13189c2d7b25e2a2bfcfbbaf2e591e9594 |
| structure PNG baseline | `…/runs/round7-timeline/baseline/timeline.png` | 66a5bc8e9edbf75a8cb2ffa1954af5d042b81f574aa00f246a020d7b83e17061 |
| structure PNG candidate | `…/runs/round7-timeline/candidate/timeline.png` | bb320d6ee71381e58ae3a0a72418491f817272f810d05f0e2e6a123437e0abf0 |
| SVG Before/After pair | gist c1c237d2381c1d63d35fc43b41ed08c8（local `/tmp/round7_structure_pair.svg`，158,449 B） | a677c993f5197b66dd55fc9004fe185db083c42f5255ccbefb70063fa7d5a148 |

---

## 17. 未测项与风险（诚实边界）

- **未测**：`guidance≠1`（target 声明 guidance=1）；其他 resolution
  （1024×1024 / 768×768 等，不在声明 workload）；`mx.compile`/graph-capture 与 custom op 交互
  （全程 eager）；`mx.compile` 下 `metal_kernel` 的 source cache 行为；其他 group size/bits/dtype；
  小 M（M<512）路径（明确 fallback，未测其性能）。
- **A/A admission power**：本机未做 block 化 `admission_power.py` 校准（round 约定为
  2×2 fresh-process 配对，非 Wilcoxon block 判据）；报告的 A/A 噪声上界为
  probe control vs stock time-weighted **+0.413%**，winner 效应 −6.013% 约为其 14.6 倍；
  结构臂为 analysis-only，无统计判据。**这是已知的方法学边界**，与 #189 相同。
- **Max RSS caveat**：512/1024 candidate max RSS 相对 baseline 有 ±0.3 GiB 级波动
  （pair A +、pair B −），但 **device peak 全臂持平、swap 全臂 0**，且 MLX 资源口径是
  `mlx_peak_bytes`；max RSS 受 Python allocator/OS 采样影响，不作方向性结论。
- **CI 状态（交付环境）**：**Pre-existing infra failure（非代码问题）**：base PR #189 的 `issue-contract`（`issue-dependency-handoff.yml`）与 `smoke`（`smoke.yml`）均 **2 s / 0 steps** 失败，annotation：`The job was not started because recent account payments have failed or your spending limit needs to be increased`。同一 billing/spending-limit 问题影响仓库近期所有 agent PR（3–5 s failures）。本 PR 的 CI 状态在 PR 创建后复查；代码侧 smoke/unit/guard/recipe 结果见上。
- **Risk**：依赖 MLX 内部 `qmm_t_impl` 的 threadgroup 布局约定（BM/BK/BN、simdgroup index、
  output tile map）与 header 签名；升级 MLX 需重验 `_inline_header` 的 include 图与
  `qmm_t_impl` 模板参数。`library_map_` 仅内存缓存，每进程一次 `newLibraryWithSource`
  （无磁盘 cache）。`mx.quantized_matmul` monkeypatch 是进程级全局状态，
  `install()` 禁止同进程换 tile（fail-fast）。
- **Rollback**：`QWENIMG_QMM_BM64=0`（或 `false/off/no`）即回 stock；无需重启服务之外的操作。

---

**Conclusion**：e2e — 512×512 paired AB/BA generate geomean **-5.4272%** /
process geomean **-5.3704%**（两对 process -4.0142% / -6.7074%，均正）；1024×576 process
geomean **-4.9743%**（两对 -4.2057% / -5.7367%，均正）（RGB 位级一致）；op probe time-weighted **−6.013%**
（bit-exact 12/12 tiles × 6 shapes + batched）；per-process Metal JIT **6.6 ms（512）/ 7.3 ms（1024），占比 <0.1%**。
F1–F5 全未触发，gate/control/paired/twin/contention/coverage/timeline 全过 →
**KEEP（ENABLE）**。源码为运行时默认路径（`archive_only: false`），回滚开关 `QWENIMG_QMM_BM64=0`；
结论、recipe transfer 与 index 随 PR 归档到 `main`，原始 trace / receipts / PNG 留在本地 run archive
（`docs/ARCHIVE.md`）。

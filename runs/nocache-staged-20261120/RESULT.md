---
slug: nocache-staged-20261120
title: staged 权重 F_NOCACHE 可行性（#589 第 138 轮，零设备 I/O / 加载探针）
verdict: 可行（需 page-aligned reader shim）；stock MLX 公开路径不可行
device_runs: 0
gate: NOT_RUN（无候选；本单只回答「加载能不能不占 page cache」）
cell: qwen35-dlite-m4
issue: '#589'
related: '#574（4 进程/臂的 R95 规则）、#525 / #573（staged S3 与内存闸）'
---

# RESULT：staged 权重 F_NOCACHE 可行性（第 138 轮）

预注册：`runs/nocache-staged-20261120/META.md`（写于测量前；本单零设备，与 probe/RESULT
同一次提交；#589 任务书是权威判据）。探针：`probe/nocache_stage_probe.py`
（sha256 `d7b5cc16…`）；测试：`tests/test_nocache_stage_probe.py`（sha256 `e8cb53f9…`，3 tests PASS）。
不改 `enginetailor/`，不改现有探针，不改 META 阈值，不产生候选。

**一句话：F_NOCACHE 本身成立，但 MLX 0.32.3 的 safetensors 读取起点不是页对齐，普通
file-object + F_NOCACHE 仍会留下 1.81 GiB cache；加一个 page-aligned reader shim 后，
target 冷加载 5.26 s、两分片 cache 增量 0、checksum 与 stock 全等、swap 增量 0。**

## 0. 判定

1. **F_NOCACHE 对页对齐冷读成立。** shard2（3.99 GB，冷）顺序 F_NOCACHE 读
   **1.352 / 1.355 s = 2.95 GB/s**，mincore 始终 0；同量级 shard1 的 buffered 冷读 3.43 GB/s，
   但 cache +4.96 GiB。按 2.95 GB/s，8.68 GiB 的纯 I/O ≈ **3.2 s**，
   远快于 T7 exFAT 的 216 s。
2. **MLX 不是 mmap，是 `open` + `read`/`pread`。** 源码见 §2；公开 API 没有
   F_NOCACHE/fd 入口，Python file-object 只提供 `readinto`/`seek`。
3. **但普通 file-object + F_NOCACHE 不够。** macOS 只在 pread **起点页对齐**时完全绕开
   unified buffer cache；safetensors 的 tensor 数据起点是 `8 + header + data_offset`
   （校准文件 header 90 B，首 tensor 为 98 B），不是 16 KiB 对齐。实测：同一 512 MiB 文件，
   offset 98 的 F_NOCACHE 读留下 **0.4375–0.499 GiB** cache；offset 0/4096/16384/98304/1 MiB
   都是 0。MLX 普通 file-object arm 在真实 target 上留下 **1.8118 GiB** cache、swap +405 MB。
4. **page-aligned shim 成立。** 把每个 pread 的起点向下对齐到 16 KiB、读穿请求、拷回切片后：
   - 冷加载 **5.519 s / 5.263 s**（两次）；
   - 两分片 mincore 增量 **0.0 / 0.0**；
   - peak RSS **9323 / 9319 MB**，`mx.get_peak_memory` 8888 MB，swap 增量 -8 / 0 MB；
   - `checksum_all` **181609.5996**，与 stock 完全相同（426 tensors），数据未错。
5. **窗口算术成立，但有前提。** 16 个进程（4 进程/臂 × 4 臂）×（5.3 s 加载 + 30–40 s 计时）
   ≈ **9.4–12.1 min**，塞得进 30 min。前提是加载路径接上这个 shim；stock
   `mlx_lm.load(dir)` 本身做不到（§3 的 stock 留 1.86 GiB cache，naive 把 8 GB 压进 compressor）。
6. **内存仍是 9–10 GB，不是 0。** 去掉的是 9.32 GB 文件 cache；bf16 模型本身仍在
   wired/RSS 约 9.3–9.7 GiB。aligned arm 没有 swap/compressor 增长，stock/naive 有；
   但 S3 计时还要加 KV/激活，下一轮开窗前必须做一次设备内存 dry run，不能把本单当准入。

## 1. Part A：纯 I/O（shard1 5.33 GB / shard2 3.99 GB）

staged 六个文件 sha256 **全部等于** `contract.MODEL_FILES`（`hash.log`；也复核了冷拷贝，
`hash-cold-copy.log`）。`mincore` 是该文件的 vnode 页驻留量；`vm_stat` 的 File-backed pages
是系统全局量，会被别的 cache 挤掉（io 结束时全局只 +1 GB，而 shard1 自身 +4.96 GiB），
所以下表以 mincore 为准。

| pass | 文件 | 模式 | 秒 | GB/s | mincore before → after | cache Δ |
|---|---|---|---:|---:|---|---:|
| 1 | shard1 | buffered（冷） | 1.556 | **3.426** | 0.002 → 4.9615 GiB | **+4.9595 GiB** |
| 2 | shard1 | buffered（热） | 0.295 | 18.086 | 4.9615 → 4.9634 | +0.0019 |
| 3 | shard1 | F_NOCACHE（cache 已热） | 0.307 | 17.377 | 4.9634 → 4.9634 | 0 |
| 4 | shard1 | F_NOCACHE（cache 已热） | 0.290 | 18.373 | 4.9634 → 4.9634 | 0 |
| 5 | shard2 | **F_NOCACHE（冷）** | 1.352 | **2.952** | 0 → 0 | **0** |
| 6 | shard2 | F_NOCACHE（冷） | 1.355 | 2.946 | 0 → 0 | **0** |

- **F_NOCACHE 不驱逐已有 cache。** pass 3/4 在 shard1 已被 buffered 读热后仍跑出
  17–18 GB/s，因为内核直接命中已驻留页；它只是不**新增**页。真正冷读的 F_NOCACHE 数是
  pass 5/6：2.95 GB/s，cache 0。因此 staged 文件必须是冷的；本单 `cp` 完成后实测
  shard1/shard2 驻留都只有 0.002–0.003 GiB（元数据），条件成立。
- **RSS 不是 page cache。** 顺序读进 8 MiB 复用缓冲，进程当前 RSS 23.4 → 23.4 MB
  （peak 23.7 MB），RSS 增量 ≈ 0.0 MB；4.96 GiB 的 cache 在**内核**侧，进程 RSS 看不见。
  本单因此同时报 mincore 与进程 RSS；只看 RSS 会把「占 cache」误判成「不占」。
- buffered 冷读 3.43 GB/s 比 F_NOCACHE 冷读 2.95 GB/s 快约 16%，仍远好于 exFAT 43 MB/s。

## 2. Part B：MLX 0.32.3 的读路径（源码）

注册环境 `clef-m4-env`：mlx **0.32.3** / mlx-lm **0.32.0**（`python3.12`）。源码按
tag `v0.32.3` 核对：

- `mlx/io/load.h`：`ParallelFileReader` 构造 `fd_(open(file_path.c_str(), O_RDONLY | O_BINARY))`；
  `read(char*, n)` 用 `::read(fd_, ...)`，`read(char*, n, offset)` 用 `pread(fd, ...)`。
  **没有 mmap。**
- `mlx/io/safetensors.cpp`：`load_safetensors` 先 `in_stream->read` 读 8 B 长度和 JSON
  header，再为每个 tensor 建 `array(..., std::make_shared<Load>(stream, in_stream,
  offset + data_offsets[0], false))`。数据是 lazy `Load`，eval 时由 reader 读。
- `mlx/backend/common/load.cpp`：`Load::eval_cpu` `allocator::malloc(out.nbytes())` 后
  `reader->read(out_ptr, n, offset)`；仍走上面的 reader。
- `python/src/load.cpp`：file-like 对象走 `PyFileReader`，`read(n, offset)` 是
  `seek(offset)` + `readinto(memoryview)`；对 file-like 输入它**立即 eval** 每个 array。
  公开签名只有 `file`/`format`/`return_metadata`/`stream`，没有 fd 或 cache 选项。

结论：**不是 mmap，而是 `read`/`pread`。** 因此「mmap 是否继承 F_NOCACHE」的问题不适用；
但反过来，MLX 内部自己 `open` 的 fd 无法从外部设 flag；传 Python 文件对象可以设 flag，
却受下面这个对齐限制。

### 2.1 关键机制：macOS 只绕过页对齐的 read 起点

`fcntl(fd, F_NOCACHE, 1)` 后，同一 512 MiB safetensors（header 90 B，data offset 98 B）：

| 读起点 | mincore after | cache Δ |
|---:|---:|---:|
| 0 | 0 | **0** |
| **98**（tensor 真实起点） | 0.4375 GiB | **+0.4375 GiB** |
| 4096 | 0 | 0 |
| 16384 | 0 | 0 |
| 98304 | 0 | 0 |
| 1048576 | 0 | 0 |

`F_GLOBAL_NOCACHE(55)`、`F_RDAHEAD(45)=0`、`F_NOCACHE+F_NODIRECT(62)`、`F_NOCACHE_EXT(112)`
在 offset 98 上仍然全部留下 0.4375 GiB（`calibrate.log`）。**只改 flag 不够。**

MLX 的两个 file-object arm 在 512 MiB 上：

| arm | cache Δ | checksum |
|---|---:|---:|
| plain `open(path,'rb')` + F_NOCACHE | **+0.499 GiB** | 9007199254740992.0 |
| `AlignedReader` + F_NOCACHE | **0** | 9007199254740992.0 |

（该校准 checksum 因 `arange` 求和溢出到 2^53，只用于相等性；真实 target 的 checksum 见 §3。）

## 3. Part B：target 最小 load（fresh process，`mx.stream(mx.cpu)`，零设备）

同一个冷拷贝（源 sha256 已核；冷拷贝六文件 sha256 也全等，`hash-cold-copy.log`）。
每臂一个新进程；`load_seconds` 含 `mlx_lm.load` + `mx.eval(model.parameters())`；
mincore 是两分片之和；swap 是 `vm.swapusage used` 的进程前后差。

| arm | load s | peak RSS MB | mx peak MB | cache after | swap Δ MB | checksum_all |
|---|---:|---:|---:|---:|---:|---:|
| stock #1（冷） | 3.686 | 4684 | 8022 | 1.698 GiB | -24 | （仅 first8） |
| **stock #2（冷）** | **3.328** | 5010 | 8022 | **1.860 GiB** | **0** | **181609.5996** |
| **aligned #1（冷）** | **5.519** | 9323 | 8888 | **0.0** | -8 | （仅 first8） |
| **aligned #2（冷）** | **5.263** | 9319 | 8888 | **0.0** | **0** | **181609.5996** |
| naive file-object（冷） | 5.497 | 5376 | 8888 | **1.812 GiB**（全在 shard2） | **+405.1** | 181609.5996 |

- **checksum 全等**：aligned、stock、naive 都是 `181609.5996`（426 tensors，全参数求和），
  page-aligned 切片的字节没有错。
- **stock 的 1.86 GiB cache 不是小数**：stock #2 结束后 shard1 1.4477 GiB、shard2 0.4120 GiB
  驻留；同时 compressor 1.28 GiB。stock #1 类似（1.3309 + 0.3675 GiB）。
- **naive 的 1.812 GiB 全在 shard2**：shard1 的 tensor 起点大多页对齐（或先被压力驱逐），
  shard2 的起点不齐；这与 §2.1 的 offset 98 校准一致。naive 还触发 swap +405 MB。
- **aligned 的 cache 真正为 0**：两次都是 0.0 / 0.0；没有 9.32 GB 文件 cache 积累。
- **RSS 的读法要小心**：aligned 的 9.3 GB 是进程 RSS；stock 的 5.0 GB 只是 RSS，模型同时在
  `vm_stat` 的 wired down 里（stock #2 结束后 wired 9.72 GiB、aligned #2 也约 9.72 GiB）。
  stock/naive 还把内存压进 compressor（stock #2 1.28 GiB、naive 7.97 GiB），
  所以「RSS 低」不等于「内存少」。本单判据用「cache 增量 + swap 增量 + checksum」，
  不用单一 RSS 数字。

## 4. 结论（三选一）

**选「可行」，但明确是「可行（需 page-aligned reader shim）」，不是「stock MLX 直接可用」。**

- **F_NOCACHE 本身**：冷读 2.95 GB/s，8.68 GiB 纯 I/O ≈ 3.2 s，cache 增量 0。
- **MLX 读路径**：`read`/`pread`，不是 mmap；公开 `mx.load(path)` 无法设 F_NOCACHE。
- **普通 file-object + F_NOCACHE**：因 safetensors tensor 起点非页对齐，实测仍留
  1.81 GiB cache、swap +405 MB → **不能直接用**。
- **page-aligned shim**：target 冷加载 **5.26–5.52 s**、cache **0**、checksum 全等、
  swap **0** → 4 进程/臂 × 4 臂 ≈ **10–12 min**，30 min 窗口可行。
- **下一步（不在本单做）**：下一轮 S3 若要用 4 进程/臂，需先把 `AlignedReader` 接进
  该轮的加载路径（或给 MLX 加等价的对齐读选项），并做一次设备内存 dry run；stock
  `mlx_lm.load(staged_dir)` 不能直接开这一轮。本单按纪律没有改探针、没有碰设备锁。

## 5. 限制

1. 零设备：load 用 `mx.stream(mx.cpu)`；生产 `Engine` 走默认 GPU stream，模型可能落在
   wired/GPU 内存（RSS 数字会不同），但 shim 的 page-aligned pread 在两种 stream 下都成立。
2. 只测加载，不测 S3 计时；生成阶段的 KV/激活是否仍塞进 12 GB RSS 上限，本单不作保证。
3. stock/naive 的 cache 数受主机内存压力影响（前一个 arm 的 wired/compressor 会驱逐部分页）；
   同一 cold-copy 上 aligned 先跑、stock 后跑，顺序已写明，但没有做多次随机化。
4. 主机 load1 1.9–2.5，非安静窗；I/O 数对 load 不敏感，load 秒数有 ±0.3 s 量级波动。
5. aligned shim 是探针级 60 行实现，未进生产加载路径；本单不主张 e2e 收益。
6. `python -m enginetailor.smoke` 在本机不可用：system python 缺 torch，torch venv 的
   clang/SDK 链接失败（与本改动无关）；本单只新增 stdlib 探针 + 3 个 unittest，均已通过。

## 6. 证据

- 探针 sha256 `d7b5cc16eba8737ad9d336048558931e418147e97e0507923ebf2b4f348a511e`；
  测试 sha256 `e8cb53f9d3814cc2cab9c7166a94f26fa2b083deb1eeeaf4d3bafaddbac79e25`（3 tests PASS）。
- 原始日志（不提交，`runs/nocache-staged-20261120/logs/`；sha256 见 `logs/sha256.txt`）：
  `io.log` `07a977b7…`、`calibrate.log` `e489346e…`、`hash.log` `9e0925bd…`、
  `hash-cold-copy.log` `55c626ae…`、`load-aligned-1.log` `7b293533…`、
  `load-aligned-2.log` `58b9cc83…`、`load-stock-1.log` `8b89e3b9…`、
  `load-stock-2.log` `fd543e30…`、`load-nocache-2.log` `c50a941d…`。
- staged 目录 `~/Agent4Kernel/stage-w8-s3`（8.68 GiB）与冷拷贝在测后已删除；磁盘从
  29 GiB 回到 37 GiB free。

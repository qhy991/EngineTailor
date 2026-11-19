---
slug: nocache-staged-20261120
title: staged 权重 F_NOCACHE 可行性（#589 第 138 轮，零设备 I/O 探针）
kind: 只读 I/O / 加载探针，不改 `enginetailor/`、不改现有探针、不改 META 阈值，不产生候选
device_runs: 0
gate: NOT_RUN（无候选；本单只回答「加载能不能不占 page cache」）
cell: qwen35-dlite-m4
issue: '#589'
related: '#574（4 进程/臂的 R95 规则）、#525 / #573（staged S3 与内存闸）、runs/qwen38-27b-16gb-paper-verdict-20261116（本机 F_NOCACHE 2.0 GB/s 交叉参照）'
---

# META：staged 权重 F_NOCACHE 可行性（第 138 轮）

**本文件在测量前写成，`device_runs: 0`；因为本单是零设备探针，它与 `probe/nocache_stage_probe.py`、`RESULT.md` 同一次提交（没有设备窗口）。正文预测与判据不在测后改动；#589 的任务书是权威预注册。** 测量写进同目录 `RESULT.md`。

## 0. 问题

#589 的死结：w8 速度判定要 4 进程/臂（#574 的 `R95`），冷路径 T7 exFAT 每进程 216 s
放不进 30 min 窗口；staged 本地盘加载 4.45 s（热 cache），但 9.32 GB 文件 cache 加探针内存
在 16 GB 机器上撞内存闸。本单验证第三条路：`fcntl(fd, F_NOCACHE, 1)` 后顺序读，
数据不进 unified buffer cache，读速仍应接近本地 SSD。

本单不测 S3、不碰设备锁、不改探针或 META 阈值；只给 ①F_NOCACHE 与不设的两组
（耗时 + 内存）②MLX 读路径源码 ③最小 load 的两组数字 ④三选一结论。

## 1. 对象与预注册

- staged 目录 `~/Agent4Kernel/stage-w8-s3`，六个文件（两个 safetensors 分片
  5,329,398,688 B + 3,990,429,408 B，合计 9,319,828,096 B = 8.68 GiB），
  sha256 必须与 `enginetailor/models/qwen35_dlite/contract.py` 的 `MODEL_FILES` 全等。
- Part A 只用 Python 标准库 + macOS `fcntl 48`，不 import MLX。
- Part B 用注册解释器 `/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python`
  （mlx 0.32.3 / mlx-lm 0.32.0），`mx.stream(mx.cpu)` 下加载 target 权重；
  不生成 token、不跑 gate、不碰 Metal 计时锁。
- 文件 cache 占用用 `mincore()` 读文件的 page residency（unified buffer cache 的 vnode 页），
  以及 `vm_stat` 的 File-backed pages 交叉核对。**进程 RSS 不是 page cache**：
  `read()` 到固定缓冲区不会让 RSS 随文件大小增长；因此同时报告进程 RSS 与系统
  file-backed 页，不能只拿 RSS 判「占不占 cache」。

## 2. 测量（写死）

### Part A — 纯 I/O

对 shard1（5.33 GB）：

1. 基线：两个分片的 mincore residency、`vm_stat`、swap、当前 RSS。
2. 不设 F_NOCACHE，顺序读完两遍：pass1（冷）耗时、pass2（热）耗时，
   每遍后 mincore + `vm_stat`，RSS 增量与 peak。
3. 设 F_NOCACHE，顺序读完两遍：耗时、mincore、`vm_stat`；再在已热 cache 上读第三遍，
   确认速度仍是盘速。
4. 对 shard2（3.99 GB，保持冷）只做 F_NOCACHE 两遍：mincore 必须仍为 0，
   作为「F_NOCACHE 不新增 cache」的洁净样本。

### Part B — MLX 读路径与最小 load

1. 读 `mlx/io/load.h`、`mlx/io/load.cpp`、`mlx/io/safetensors.cpp` 与 Python 绑定
   （mlx 0.32.3 tag）：判断 `mx.load` 是 mmap 还是 read；公开 API 是否有 fd 入口。
2. 最小 load：`mlx_lm.load(staged_dir)`，fresh process，`mx.stream(mx.cpu)`。
   - 对照 arm：stock `mx.load(path)`（MLX 自开 fd，不设 F_NOCACHE）。
   - 实验 arm：`mx.load(open(path,'rb'))`，打开后先 `fcntl(fd, F_NOCACHE, 1)`；
     MLX 的 Python 文件对象路径走同一 safetensors 解析。
   - 每臂报告加载秒数、`ru_maxrss`、`mx.get_peak_memory`、两分片 mincore、swap 增量。
3. 顺序：F_NOCACHE 先跑（不新增 cache），stock 后跑；各两遍，区分冷/热。

### Part C — 判定

- **可行**：F_NOCACHE 读速 ≥ 1.0 GB/s，且 mincore 显示不新增 file cache；MLX 最小 load
  能在该模式下完成并给出加载秒数/RSS。
- **可行但太慢**：读速 < 1.0 GB/s 或明显低于本地盘基线；给出降速比与是否仍好于 exFAT（43 MB/s）。
- **不可行**：MLX 读路径 mmap 且无法在 mmap 前设 flag，或没有可用 fd 入口；给替代方案。

## 3. 预测（写在测量之前）

| # | 预测 | 把握 |
|---|---|---|
| 1 | F_NOCACHE 8.68 GiB ≈ 4.4–5.5 s（本机此前实测 2.0 GB/s） | 高 |
| 2 | F_NOCACHE 的 mincore residency 增量 ≈ 0；buffered 冷读后 ≈ 文件大小 | 高 |
| 3 | MLX 0.32.3 走 `pread`（`ParallelFileReader`），不是 mmap；公开路径无 F_NOCACHE 选项，Python 文件对象可注入 fd flag | 高 |
| 4 | F_NOCACHE 下 `mlx_lm.load` 成功，load ≈ 5–9 s，peak RSS 与 stock 同量级（≈5 GB） | 中 |

## 4. 卫生与清理

- 只读 staged 文件；临时 `--cold` scratch ≤2 GiB，用完立即删除。
- 不 `kill` 用户进程；不降 preflight、不写 `enginetailor/`。
- 测完删除 `~/Agent4Kernel/stage-w8-s3`（8.68 GiB），恢复磁盘。
- 原始 stdout/日志写 `runs/nocache-staged-20261120/logs/`（不提交，RESULT 引用 sha256）。

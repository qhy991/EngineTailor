---
slug: shim-s3-20261120
title: page-aligned shim 接进 S3 加载路径 + 加载 dry run + 4-block S3（#591 第 139 轮）
kind: 探针/加载路径接线与内存闸；不改 `enginetailor/`、不改 `mx.load`、不改 `v(1,8) ≤ 0.80`
device_runs: 0（第 1 段）；第 2 段仅在 dry run PASS 且安静窗口成立时追加
gate: NOT_RUN（无候选；本单只回答「shim 能不能让 4-block S3 进窗口」）
cell: qwen35-dlite-m4
issue: '#591'
related: '#589 / PR #590（aligned reader 与 2.95 GB/s、cache Δ=0）、#574（R95 规则）、#525 / #573（S3 与主机漂移）'
---

# META：shim 接进 S3 加载路径 + dry run + 4-block S3（第 139 轮）

**本文件在测量前写成。** 第 1 段零设备（纯加载与 I/O）；第 2 段只有第 1 段 PASS
且安静窗口成立才做。正文不改注册阈值；所有数字写进同目录 `RESULT.md`。

## 0. 问题与授权

#589 已证明 page-aligned `AlignedReader` + `F_NOCACHE` 让 target 冷加载
5.26–5.52 s、两分片 cache Δ=0、swap Δ=0、checksum 与 stock 全等，于是
“4 进程/臂 × 4 臂 ≈ 10–12 min” 在 30 min 窗口内可行。本轮把该 shim 接进 S3
的**调用层**加载路径（不改 `mx.load` 库函数），先做一次只加载、不计时的
RSS/cache dry run，再按 #591 的授权跑多 block S3。

## 1. 对象与预注册

- staged 目录 `~/Agent4Kernel/stage-w8-s3`：`config.json`、`tokenizer.json`、
  `tokenizer_config.json`、`chat_template.jinja` 与两个 safetensors 分片
  （5,329,398,688 B + 3,990,429,408 B，合计 8.68 GiB）。六个文件的 sha256
  必须等于 `enginetailor/models/qwen35_dlite/contract.py::MODEL_FILES`。
- 源在 T7 exFAT（`~/models/Qwen3.5-4B-851bf6e`）；staged 是 APFS 副本。
  测完删除 staged 目录（磁盘回到 ~37 GiB free）。
- 注册解释器 `/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python`
  （mlx 0.32.3 / mlx-lm 0.32.0）。
- 第 1 段：`probe/dlite_target_w8_screen.py --s3-dry-run --reader aligned`，
  `mx.stream(mx.cpu)` 下 `mlx_lm.load(staged_dir)` + `mx.eval(parameters)`；
  不生成 token、不碰 Metal 锁。
- 第 2 段（条件）：`--s3-window --reader aligned --s3-blocks 4`，
  4 个 A/B/B/A block（bf16/w8/w8/bf16 各 4 个进程）= **16 个进程、每臂 8 个**，
  与 #591 的 “4 进程/臂 × 4 臂” 预算一致；ctx 512/4096，warm 5 + timed 30，
  anchor start/end，`v(1,8) ≤ 0.80` **不变**。

## 2. 第 1 段判据（写在测量前）

`--s3-dry-run` 的 PASS 必须同时满足：

1. `reader_calls ≥ 2`（两个 safetensors 分片都走 shim）；
2. 两分片 vnode cache 增量 `cache_delta_gib ≤ 0.05`（期望 0）；
3. `swap_delta_mb ≤ 128`（#589 aligned 为 0）；
4. `peak_rss_mb ≤ 12288`（S3 已注册的 RSS cap）；
5. `checksum_all = 181609.5996 ± 0.001`（#589 stock/aligned 一致性）；
6. `--verify-sha256` 下六个文件的 shim 读出 sha256 全等 `MODEL_FILES`。

**关于 RSS 的口径：** #591 写“RSS 增长明显小于 9.32 GiB”，但 #589 §0.6 已实测
aligned arm 的 peak RSS 就是 **9323/9319 MB**，并明确“内存仍是 9–10 GB，不是 0；
去掉的是 9.32 GB 文件 cache；bf16 模型本身仍在 wired/RSS 约 9.3–9.7 GiB”。
因此本单不把“RSS ≈9.3 GiB”当作 shim 失效：**shim 的判据是 cache Δ、swap Δ、
reader_calls 与 checksum**；RSS 只对照已注册的 12 GiB cap。若 cache 仍增长
（>0.05 GiB）或 swap 明显增长，才按 #591 的“停下来查”处理。

### 2.1 测后修正：checksum 的 stream 口径（2026-11-20，dry run 之后）

预注册第 5 条把 `checksum_all` 钉在 **181609.5996**，但 #589 的该数字是在
`with mx.stream(mx.cpu)` **之外**算的（默认 stream）；本单的零设备 dry run 按
“第 1 段不碰设备”在 `mx.stream(mx.cpu)` **之内**算。同一数组的对照：
`mx.random.normal((2048,2048)).astype(bf16)` 的 `mx.sum` 在 CPU stream 是
**-936.0**、默认 stream 是 **-920.0**（两次重复各自稳定）。因此
`checksum_all = 181600.3145` 与 #589 的 181609.5996 不是同一把尺，差值
（9.2851，相对 5.1e-5）来自 bf16 reduction 路径，不是字节错误。

**这不是放宽判据，是修正一把量错尺的尺。** 数据完整性改由更强的
`--verify-sha256` 门承担：六个 pinned 文件的 shim 读出 sha256 必须全等
`MODEL_FILES`（dry run 已 PASS）；另有 260 个真实分片随机 (offset, length)
切片与 `os.pread` 逐字节相等（诊断，不计入 PASS 门）。`checksum_all` 保留为
诊断字段，不再单独否决。swap/cache/reader_calls/RSS 判据不变。

## 3. 第 2 段判据（条件执行，写在测量前）

只有第 1 段 PASS **且** `--s3-window` 的安静 preflight 通过（load1 ≤2.0、
top 非自身进程 CPU ≤15%、free ≥15 GiB、swap <3000 MB、thermal 0、无
apxinf/powermetrics/ANECompiler/ane-weave/ef3_/mt-m4-bin/gate_final/bench/mlx
lane）才开窗；两条 Metal 锁由外层 `orchestrate/lock_run.py` 持有，探针不自己取锁。

- 注册判定仍是 `ratio = mean(w8)/mean(bf16) ≤ 0.80`，ctx 512 与 4096 都要；
- 每个 ctx 报 8 个 bf16 process 的 **A/A CV**（同臂进程级 CV）、w8 CV、
  `R95 = 1.96·sqrt(cv_bf16²/8 + cv_w8²/8)`；
- 按 #574：线落在 CI 内时结果为 **S3_UNDECIDED**，不得写成 PASS/FAIL；
  A/A CV >2% 时同样只能记“未决”。不降低 0.80、不删 ctx、不改 anchor 规则。
- 窗口 30 min；`--budget-s 1500`，剩余 <300 s 不再起新进程。
- 若安静 preflight 不通过：写 `BLOCKED_ON_HOST_QUIET`，**不加载模型、不开窗**；
  不 kill 用户进程。

## 4. 预测

| # | 预测 | 把握 |
|---|---|---|
| 1 | aligned dry run：reader_calls=2、cache Δ=0、swap Δ≈0、checksum 全等 | 高（#589 已测） |
| 2 | peak RSS 9.3–9.8 GiB，仍低于 12 GiB cap | 高 |
| 3 | 16 进程 S3 的总加载+计时 ≈ 12–16 min，塞进 30 min | 中 |
| 4 | 安静窗口是主要风险；host 若仍有桌面/ane-weave 负载则 BLOCKED | 中 |

## 5. 卫生与清理

- 第 1 段不取 Metal 锁；不写 `enginetailor/`；不改 `mx.load` 本身。
- 只读源权重；staged 副本用完删除。
- 原始 stdout / guard JSON 写 `runs/shim-s3-20261120/`（不提交，RESULT 引用 sha256）。

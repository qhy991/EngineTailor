---
slug: shim-s3-20261120
title: page-aligned shim 接进 S3 加载路径 + 加载 dry run（#591 第 139 轮第 1 段）
verdict: 部分——shim 已接进 S3 调用层、六文件字节回归通过、cache Δ≈0；dry run 的 pre-registered swap 门在竞争 lane 上 FAIL，故未开 4-block S3 窗口
device_runs: 0
gate: NOT_RUN（无候选；S3 因 dry run swap 门与 Metal 锁/安静门未开）
cell: qwen35-dlite-m4
issue: '#591'
related: '#589 / PR #590（aligned reader、2.95 GB/s、cache Δ=0）、#574（R95）、#525 / #573（S3 与主机漂移）'
---

# RESULT：shim 接进 S3 加载路径 + 加载 dry run（第 139 轮第 1 段）

预注册：同目录 `META.md`（写在测量前；§2.1 是测后对 checksum 口径的修正，
不是阈值放宽）。本单不改 `enginetailor/`、不改 `mx.load` 本身、不改
`v(1,8) ≤ 0.80`。

**一句话：S3 的每个 `--s3-process` 现在都在调用层用 `AlignedReader` 读 staged
权重（`reader_calls=2`，`mx.load` 未改）；真实 staged 六文件 sha256 全等、
两分片 cache Δ=**-0.0042 GiB**、load 7.473 s。但 dry run 在 `apxinf` lane
运行时 **swap +409.9 MB**（pre-registered 门 128 MB FAIL，compressor 一度
8.07 GiB），按 #591 的“dry run 不过就停”没有开 4-block S3 窗口；两条 Metal
锁当时也被该 lane 的 `hold_locks.py` 持有，安静 preflight 报 BLOCKED。**

## 0. 判定

1. **接线成立。** `--s3-window/--s3-process --reader aligned` 把每个子进程的
   `mlx_lm.load(staged)` 包在 `patch_mx_load(mx)` 里；`mx.load` 本身未被修改，
   两个 shard 都走了 shim（`reader_calls=2`）。
2. **字节回归成立。** 真实 staged 六文件用 `sha256_aligned` 读出后与
   `contract.MODEL_FILES` 全等（7.343 s，`Ran 8 tests ... OK`）；另有 260 个
   真实分片随机 `(offset, length)` 切片与 `os.pread` 逐字节相等。
3. **加载 cache 成立。** dry run 两分片 vnode 驻留 0.0029 → 0.0 GiB，
   `cache_delta_gib = -0.0042`；`reader_calls=2`；六文件 sha PASS。
4. **内存门未通过。** peak RSS 6293.8 MB（低于 12 GiB cap），但
   `swap_delta_mb = +409.9`；同一窗口 `compressor_gib` 0.48 → 8.07、
   `free_gib` 3.76 → 0.08。宿主同时跑 `apxinf-native-worker`（~90–98% CPU、
   1.0–1.4 GiB）和 `hold_locks.py`；这是宿主竞争，不是 shim 把 cache 读进来
   （cache Δ 是 0）。按预注册的 swap 门，dry run **FAIL**，不开设备窗口。
5. **第 2 段未做。** 除 dry run 门外，`lock_run` 在 60 s 内拿不到两条 Metal
   锁（exit 75；`/Users/haiyan-mini/lfm3-dig-run/hold_locks.py` pid 23005
   已持锁 51+ min）；直接跑 S3 preflight 也记 `BLOCKED_ON_HOST_QUIET`
   （load1 2.64、LogiOptionsPlus 15.5%、`apxinf`/`mlx` lane）。没有加载模型、
   没有开 16 进程窗口、没有碰用户进程。

## 1. 接线（第 1 段）

- 新增 `probe/nocache_reader.py`：`AlignedReader`、`patch_mx_load`、
  `mincore_resident_gib`、`vm_stat`、`swap_mb`、`sha256_aligned`。
  `patch_mx_load` 只替换调用层的 `mx.load` 属性，退出时恢复；库函数不改。
- `probe/nocache_stage_probe.py` 改为 import 该模块，删掉重复的 60 行
  reader 与 residency 代码；旧导入路径（tests/外部）保持可用。
- `probe/dlite_target_w8_screen.py`：
  - `--s3-process --reader aligned`：`mlx_lm.load` 外包 `patch_mx_load`；
    receipt 增加 `reader`、`reader_calls`、`load_s`。
  - `--s3-dry-run/--s3-dry-process`：只加载 + 峰值 RSS + mincore cache Δ +
    swap + 校验和；在 `mx.stream(mx.cpu)` 下、不取 Metal 锁、不计时；
    `window.run_guarded` 只做 RSS/swap 守卫。
  - `--s3-window --s3-blocks K --reader aligned`：K 个 A/B/B/A block
    （2K 进程/臂），每 ctx 报 `R95 = 1.96·sqrt(cv_bf16²/k + cv_w8²/k)`、
    A/A CV；线在 CI 内时记 `S3_UNDECIDED`，不写成 PASS/FAIL；0.80 不变。

## 2. dry run（第 1 段唯一一次内存测量）

命令（零设备，未取 Metal 锁）：

```
python probe/dlite_target_w8_screen.py --s3-dry-run --reader aligned --verify-sha256 \
  --model ~/Agent4Kernel/stage-w8-s3 --archive runs/shim-s3-20261120
```

| 指标 | 值 |
|---|---:|
| `reader_calls` | **2** |
| shard vnode cache before / after | 0.0029+0.0029 → 0.0+0.0 GiB |
| `cache_delta_gib` | **-0.0042** |
| `load_s`（含 `mx.eval`） | 7.473 |
| `peak_rss_mb`（`ru_maxrss`） | 6293.8 |
| `mx_peak_mb` | 8888.0 |
| `swap_before → after` | 1038.94 → 1448.81 MB（**+409.9**） |
| `compressor_gib` before → after | 0.4828 → **8.0743** |
| `free_gib` before / after | 3.7554 / 0.0836 |
| 六文件 sha256 | **全等 `MODEL_FILES`**（7.234 s） |
| `checksum_all` | 181600.3145（见 §2.1） |

**为什么 checksum 不是 181609.5996：** #589 的该数在默认 stream 上算，
本单按零设备在 `mx.stream(mx.cpu)` 内算；同一 bf16 数组 CPU stream 求和
**-936.0**、默认 stream **-920.0**（各重复两次稳定）。差值 9.2851
（相对 5.1e-5）来自 reduction 路径。数据完整性由更强的六文件 sha256 与
260 个真实分片随机切片承担；`checksum_all` 只作诊断。详见 META §2.1。

**判定：** cache/reader/字节 PASS；**swap 门 FAIL**（409.9 > 128 MB）。
宿主同时运行的 `apxinf-native-worker`（90–98% CPU、1.0–1.4 GiB RSS）与
`hold_locks.py` 是内存/锁竞争来源；`vm_stat` 显示匿名页被压缩 8 GiB。
因此没有把 `--s3-blocks 4` 的 16 进程窗口开起来——符合 #591
“dry run 不过就停，不硬上设备窗口”。

## 3. 第 2 段：为什么没跑

1. **Metal 锁。** 按注册的 `lock_run.py` 取两条锁，60 s 超时：
   `lock-run: could not acquire 2 locks in order within 60 s`（exit 75）。
   持锁者 `/Users/haiyan-mini/lfm3-dig-run/hold_locks.py` pid 23005，
   `lsof` 同时持有 `metal-measure.lock` 与 `/tmp/enginetailor-metal.lock`。
2. **安静 preflight。** 直接跑 S3 window 的 preflight（在加载模型前返回）
   记 `BLOCKED_ON_HOST_QUIET`：
   `load1 2.64 > 2.00`；`top process CPU 15.5% > 15.0%`
   （LogiOptionsPlus）；`forbidden lane 'apxinf'`（pid 23389）；
   `forbidden lane 'mlx'`（apxinf-serve 的 `libmlx.dylib`）。
   free 28.7 GiB、swap 1039 MB、thermal 0 本身是过的。
3. 没有 `kill` 任何用户进程，没有降 preflight，没有改 0.80 判据。

**下一步（环境满足后照此跑）：**

```
python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \
    --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \
  python probe/dlite_target_w8_screen.py --s3-window --reader aligned --s3-blocks 4 \
    --model ~/Agent4Kernel/stage-w8-s3 --draft ~/models/Qwen3.5-4B-DLite-bf98d74 \
    --archive runs/shim-s3-20261120 --budget-s 1680
```

前置：lfm3-dig 的 g1prime 窗口结束并释放锁；无 apxinf/mlx lane；load1 ≤2.0；
top 非自身 CPU ≤15%；swap <3000 MB；free ≥15 GiB。届时先重跑一次 dry run
（期望 swap Δ≈0、cache Δ≈0），再开 16 进程窗口并报 A/A CV 与 R95。
按 #574，线在 CI 内时只能记 `S3_UNDECIDED`，不能写成 PASS/FAIL。

## 4. 测试与回归

- `python -m unittest discover -s tests -p 'test_nocache_stage_probe.py'`：
  **8 tests OK（1 skipped by default）**；设
  `ENGINETAILOR_STAGED_WEIGHTS=~/Agent4Kernel/stage-w8-s3` 后六文件真实权重
  测试 **PASS**（7.343 s）。
- `python -m unittest discover -s tests -p 'test_dlite_target_w8_screen.py'`：
  **21 tests OK**（新增 dry-run 判定与 R95/A-A 统计）。
- 真实分片随机切片：260 个 `(offset, length)` 与 `os.pread` 逐字节相等。
- `python -m enginetailor.smoke` 未跑：本机 system python 缺 torch，
  torch venv 的 clang/SDK 链接失败（#589 已记录，与本改动无关）；
  本改动只动 `probe/` 与 CPU unittest。
- GitHub Actions：两个 job（`smoke`、`issue-contract`）都在 2–3 s 内失败且
  没有任何 step 或日志（`gh run view --log` 返回 log not found）；这是账户
  Actions 执行环境问题，不是本改动。本单的验证以本地 8+21 unittest、
  六文件真实 sha256 与 260 个随机切片为准。

## 5. 限制

1. 只测加载，不测 S3 计时；KV/激活在 16 GB 机器上的余量仍未验证。
2. dry run 的数字是在**竞争宿主**上取的；swap 409.9 MB 是宿主压力
   （apxinf lane + 5.67 GiB 既有 file cache），不是 shim 新增 cache
   （cache Δ 为负）。干净窗口的 dry run 仍需重跑。
3. `checksum_all` 的 stream 口径已修正；若 reviewer 坚持用 #589 的
   181609.5996，需要在默认 stream 上再算一次（会碰设备，不适合第 1 段）。
4. S3 的 16 进程结果与 A/A CV **未测**，不能从本单推断 w8 速度判定；
   `v(1,8) ≤ 0.80` 未被评估。
5. `runs/` 原始 JSON/guard 日志不提交；RESULT 引用 sha256。

## 6. 证据

- 代码：`probe/nocache_reader.py` `6a5e54fb…`；`probe/dlite_target_w8_screen.py`
  `9104a8f0…`；`probe/nocache_stage_probe.py` `1bcb7f4b…`；
  `tests/test_nocache_stage_probe.py` `e02e12aa…`；
  `tests/test_dlite_target_w8_screen.py` `6ba9e619…`。
- dry run：`runs/shim-s3-20261120/s3-dry-process.json` `d1b9a884…`；
  `s3-dry-run.json` `d5df27aa…`；`guard/s3-dry.stdout.log` `2fa5b566…`。
- S3 preflight 阻塞：`runs/shim-s3-20261120/s3.json` `9ec0ff16…`。
- 锁超时：`lock-run: could not acquire 2 locks in order within 60 s`（exit 75）；
  持锁进程见 §3。
- 预注册/修正：`runs/shim-s3-20261120/META.md`。

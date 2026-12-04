# RESULT — #428 第 84 轮：把 vis009 搬到 main

## 1. 为什么是新 PR 而不是合 #106

第 83 轮评审查明 #106 里**只有 vis009 这一半是真未落地的**：

| #106 的文件 | 与 `origin/main` |
|---|---|
| `contract.py` / `prediction.py` / `run.py` | **逐字节相同**（#122 已带入） |
| `vision_corpus.py` / `vision_manifest.json` | main 更新（schema v2，按机型） |
| `vis009.py` | **main 上不存在** |

而 #106 的 base `campaign/clef-flash9b-m4`（`b1847d3d`）落后 main **861 个提交**，
且 `8df13eab` 已定下这条 lane 走 **port 而非 merge**（merge 会删掉约 188k 行后续 main 内容）。
所以本轮**不动 #106 的分支**，直接从 `origin/main` 开新分支，只带 vis009。

## 2. 三处按评审意见改掉的东西

### 2.1 挂到 main 的机型分发之后，而不是替换它

#106 的 `engine.py` 写的是 `from . import ane, m4a012, vis009` —— 那是 main 重写前的装载路径。
本轮改为与 main 现有结构同形的一张表：

```python
VISION_FRONTIERS = {"m4a012": "vis009"}
```

装载在**解码器 frontier 安装与其内存守卫之后**执行，不触碰 `chip.frontier()` 分发，
也不触碰 `PERSISTENT_SLACK`。

### 2.2 按机型门控 —— **没量过的机器不装**

vis009 的 owner 证据是 **M4（2026-10-18）**，M1 Pro 上没有这样的运行。
所以 `a04` 在表里**没有条目**，M1 Pro 保持 stock tower 原样。

> 「模块 import 得通」不是资格。**缺一次测量就是缺一个 frontier**，不是默认打开。

`test_the_vision_frontier_is_installed_only_where_it_was_measured` 与
`test_the_m1_pro_keeps_the_stock_tower_untouched` 两条正面钉住。

### 2.3 删掉自哈希，没有换一个新的

#106 的 `test_vis009_is_the_harness_frontier_byte_for_byte` 用 sha256 钉自己的源码，
撞 `docs/HASHING.md` 的 **"a tool hashing itself"**。本轮**删掉该测试**，并把
`vis009.py` 文档字符串里那个 64-hex 字面量也一并去掉，换成可读的出处：

```
harness clef-vision-m4-20261018, evidence/vis009-vis009-sdpa-native-head-dim/kernel.py (2026-10-18)
No digest is pinned here: docs/HASHING.md keeps repository source identified by its commit,
and nothing in this repo holds that harness workspace to verify a pin against.
```

**为什么不是「移进 manifest」**：`HASHING.md` 要求外部输入的 pin 进 manifest，
但本仓没有那个 harness workspace，任何 pin 都无法被验证 —— 一个没人能验的 pin 正是
该策略要消灭的东西。另外 `test_hash_literals.py::test_ceilings_are_tight` 要求
CEILING 与实际计数**精确相等**，加一条松的条目也会红。

结果：`vis009.py` 的 hex 字面量计数 **0**，不需要任何 CEILING 条目。

## 3. 位级一致：这次是真跑了，不是跳过

第 83 轮我在 #106 评审里写过「跳过不是证据」。本机恰好是 **Apple M4 + Metal**，
所以本轮**补上了实跑**而不是重复那句话：

```
orchestrate/lock_run.py --lock /tmp/enginetailor-metal.lock -- \
  python -m unittest tests.test_clef_flash.ClefVisionTowerTests

test_vis009_matches_the_stock_tower_bit_for_bit_and_keeps_its_weights ... ok
Ran 1 test in 1.685s
OK
```

断言的是 `mx.array_equal(out, stock)` —— **逐位相同**，不是「误差够小」。
vis009 的整个赌注就是这个：它把 head dim 从 pad 到 80 改回原生 72，而
`vision-set-level-1.25x-v1` 只接受位级一致或严格更准，**「接近」等于拒绝**。

全套：**clef 85 条 OK**（含这条 Metal 测试），`test_spawn_launch_regressions` **29 条 OK**。

## 4. 红证 3 处（第一次的 D3 是无效红证，已改）

```
D1 退回（vision frontier 不按机型门控，M1 Pro 也装）
   → FAILED (failures=3)  engine_load_installs_the_chip_frontier_with_its_guard
                          the_m1_pro_keeps_the_stock_tower_untouched
                          the_vision_frontier_is_installed_only_where_it_was_measured
D2 退回（去掉 tower 参数身份检查）
   → FAILED (failures=1)  a_vision_install_that_copies_the_towers_weights_is_refused
D3 退回（SDPA 前注入微小扰动）
   → FAILED (failures=1)  vis009_matches_the_stock_tower_bit_for_bit_and_keeps_its_weights
恢复后 → OK
```

**D3 第一版是无效红证**：我把 `mx.fast.scaled_dot_product_attention` 换成了
`mlx.nn.scaled_dot_product_attention`，而后者**根本不存在**，结果是 `AttributeError`
（`ERROR` 而非 `FAIL`）。那只证明我打错了符号名，不证明行为错 —— 第 67/75 轮各吃过一次
同样的亏。改成在同一条代码路径上注入一个真实的数值扰动后，才红在断言上。

## 5. 测试夹具里修掉的两个「假绿」

把 vision 安装接进 main 的夹具时发现两处会让检查形同虚设：

| | 问题 | 后果 |
|---|---|---|
| 1 | `utils.tree_flatten = lambda tree: []` | 参数身份检查比较 `set()` 与 `set()`，**永远通过** |
| 2 | `tower.parameters()` 每次返回新 `object()` | id 集合与自己都不相等，**永远失败** |

两者都改掉了（`tree_flatten` 真的展开 dict；权重对象只建一次）。
D2 红证能红，靠的就是第 1 条被修好 —— 否则「去掉检查」也测不出来。

## 6. 顺带发现：**main 自己的 hash-literal gate 是红的**（未修，报给 owner）

跑 `tests/test_hash_literals.py` 时发现它在 `origin/main` 上**已经失败**，
与本轮改动无关：

```
ABOVE CEILING: 15 个文件，其中
  enginetailor/models/clef_flash/vision_manifest.json  (105, ceiling 0)
  enginetailor/models/d3lite/testdata/workload.json    (109, ceiling 0)
  enginetailor/models/qwen35_dlite/contract.py         (11,  ceiling 0)
  …
```

`vision_manifest.json` 是 **#122（`d2044b78`, 2026-10-29）** 带进来的 —— 正是取代 #93 的那条 PR。
它加了 105 个 hex 字面量但没有同步抬高 CEILING，所以这道闸**从 10-29 起就一直红着**。

我改的三个文件**一个都不在清单里**（`vis009.py` 计数为 0）。
**本轮不修它** —— 那 15 个文件分属 d3lite / jev / qwen35_dlite / qwen3_tts 等多条 lane，
逐条判断「该抬 CEILING 还是该移 pin」是 owner 的事，不该由一条 vis009 的 PR 顺手带过。

## 7. 纪律

- **设备**：1 次，全程持 `/tmp/enginetailor-metal.lock`（`lock_run.py`），缩比 tower、未加载 checkpoint；
  开始时磁盘 20 GiB、swap 0.71 GB，均在红线内；
- 未改 oracle / gate / 判据 / 任何阈值常量；未碰 `base-manifest.*`；
- 未改 #106 / #105 的现有分支，未关闭 #106；
- **不声称** GATE PASS、不声称性能收益、不声称当前 commit 的硬件资格（见 META）。

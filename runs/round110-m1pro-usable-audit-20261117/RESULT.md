---
slug: round110-m1pro-usable-audit-20261117
issue: 508
round: 110
kind: A/A `usable` / `host_check` / `admission_power` 判定审计（零设备；CPU-only 统计与 host_check；无模型加载、无 Metal 锁、无判据改动）
device_runs: 0
lock_held: 未取（零设备）
base: 0a88fa62
verdict: AUDIT —— Qwen3 M1 Pro 的 twin usable=true（10 块，已算完，最坏 cell 0.383%）；MiniCPM5 8 块 aggregate proxy usable=true，但注册的 6-cell family 在 8 块上恒为 true，缺的 2 块正是让判定有意义的条件；21 次 STOP 的置信度不能由 usable 单独回答，仍缺 admission power 与 M1 Pro host_check
date: 2026-11-17
summary: 零设备补算：Qwen3 M1 Pro twin usable=true（10 块，min p 0.0527 远高于阈值 0.00625）；MiniCPM5 8 块 aggregate proxy true，但注册 6-cell family 在 8 块上恒真（缺第 9/10 块）；两 lane 均缺 admission power，M1 Pro 缺 host_check；21 条 STOP 中仅 5 条与 A/A 相关。
---

# RESULT — 第 110 轮：M1 Pro 的 `usable` / `host_check` / `admission_power` 补算

**零设备。** 本轮没有加载模型、没有取 Metal 锁、没有跑 gate/bench、没有改任何判据、
bench、gate、oracle、runner、`rank_stats.py` 或 `admission_power.py`。产物是一个
只读统计脚本、两个 aggregate receipt、两份 `admission_power.py` 输出、一份 M4 mini 的
`host_check.py` 输出和这份报告。

## 0. 结论（对应 issue 的四条判据）

> **① `usable` 的定义在脚本里，不在文档里：**
> `skills/enginetailor-measurement-design/scripts/rank_stats.py:100-104`，
> 判定式 `usable = min(tests) > ALPHA / len(tests)`（`ALPHA=0.05`，Bonferroni）。
> `tests` = workload 两个方向 + `weights` 里每个 cell 两个方向（含 weight 0 的 guard）；**没有 effect-size waiver**。
> `admission_power.py:60-64` 只把这条规则重复应用到 label-swapped A/A 重采样上，报告
> `calibration_usable_rate`，它**不定义** `usable`。`host_check.py` 里没有 `usable` 判定。

> **② 用已有数据算：**
> - **Qwen3-0.6B / M1 Pro：`usable = true`（10 valid blocks，已算完，精确）。**
>   TPOT twin 的 8 个方向性检验最小 p = **0.052734**（阈值 `0.05/8 = 0.00625`）；
>   TTFT twin 最小 p = **0.215820**；A/A workload 增益 **+0.0209 %（TPOT）/ +0.0622 %
>   （TTFT）**；最坏单 cell 中位漂移 **+0.383 %**（1K TPOT）。
> - **MiniCPM5-2B / M1 Pro：8 块的 aggregate proxy `usable = true`，但注册的
>   `usable` 从未被计算，严格说“无法判定”。** 8 块的 twin A/A 为 HL **+0.0695 %**、
>   最坏单块 **0.3198 %**、最小 p **0.2734**（aggregate 1-cell 家族，阈值 0.0125）。
>   按归档的 six-cell/等权结构 + 通用规则**推断**的 6-cell 家族是 14 个检验、阈值
>   **0.003571**（模块源码不在 main，无法复核）；**8 块能达到的最小精确 p 是
>   `2^-8 = 0.003906 > 0.003571`，所以 8 块上 `usable` 在数学上必然为 true**——这个
>   true 不构成“device 健康”的证据。10 块时最小 p 才降到 `0.000977`，判定才有失败的可能。
> - 缺的 2 块（第 9、10 块）正是让判定非平凡的条件；另外还缺 per-cell 行、TPOT 块、
>   3 个 MLX-floor 块和 `bench-longctx.json`。

> **③ `host_check`：能在本机（M4 mini）跑，已跑；不能用 M1 Pro 的已知参数合成。**
> 它没有“机器参数”输入，只测它所在的主机。M4 mini 的输出是一份完整对照
> （Mac16,10 / Apple M4 / 16 GiB / 10-core G16 / macOS 27.0.1 / thermal 0 /
> 1 个 GPU registry ID / 无锁持有）。M1 Pro 只有部分事实（MacBookPro18,3、14-core
> G13X、8 logical cores、16 GB、macOS 26.x、MLX 0.31.2），**没有一份 M1 Pro 的
> `host_check.py` JSON**；缺 boot/thermal/GPU registry/锁持有者等字段。
> M4 的对照不能代替 M1 Pro。

> **④ 二选一：选第二项——「无法判定，缺 Y」；但不是“21 条全部打问号”。**
> Qwen3 的 `usable` 是 true 且已算完；无法判定的是 (a) MiniCPM5 的注册校准，
> (b) 两个 lane 的 **admission power / 假准入率**，(c) M1 Pro 的 host_check。
> 更关键的是：**`usable` 只是“device 有没有方向性偏差”的守卫，不是“准入规则有多大
> 分辨力/多少 power”的度量。** 即使 `usable=true`，也不能推出“21 条 STOP 的判据
> 可用”。21 条里与 A/A 有关的只有 5 条（3 条 1K TTFT guard + 2 条 0.1–0.2 % 的
> no-gain）；3 条 TTFT 的判决已被独立的主机伪影证据 + v2 重测推翻，2 条本来就是
> 小效应；其余 16 条不依赖 A/A 校准。补齐所需见 §4.2。

## 1. Part A — `usable` 的定义出处与判定逻辑

### 1.1 `rank_stats.timing_verdict(..., calibration=True)` —— 唯一的 `usable` 定义

文件：`skills/enginetailor-measurement-design/scripts/rank_stats.py`。

- **输入**：`blocks`（每个 block 是 `{'order': 'ABBA'|'BAAB', 'calls': [四个 cell→ms
  dict]}`，A=baseline、B=candidate/twin）；`weights`（`{cell: 生产调用占比}`，0 表示
  只做 guard）；`calibration=True`。
- **中间量**：每块每臂每 cell 取两次访问的几何平均；`agg = Σ weight × log(A/B)`；
  对 `agg`、每个 cell 的 `log(A/B)` 分别做精确单侧 Wilcoxon（`wilcoxon_greater`）。
- **判定**（`rank_stats.py:100-104`）：

  ```python
  if calibration:
      # Family of directional tests (workload and every cell, both ways); Bonferroni keeps
      # the chance of calling a healthy apparatus unusable at or below ALPHA.
      tests = [p, p_reverse] + [x[k] for x in cells.values() for k in ('p_faster', 'p_slower')]
      result['usable'] = min(tests) > ALPHA / len(tests)
  ```

  即 `usable = min(tests) > 0.05 / len(tests)`。`len(tests) = 2 + 2 × len(weights)`。
  **没有 effect-size waiver**：0.001 % 的方向性漂移只要统计显著，也会让 `usable=false`。
- **输出**：原 verdict 字典（`workload_gain`、`p_faster`、`p_slower`、每 cell 的
  `median_gain`/`p_faster`/`p_slower`/CV）加上 `usable`。
- **调用方**：`enginetailor/models/mlx/bench_context.py:478-479` 对 TPOT/TTFT 两个
  metric 各算一次 twin；`judge()` 在 `bench_context.py:493-494` 要求两者都 usable，
  否则把 “A/A twin unusable” 写进 `reasons`。Qwen3 有 3 个 tier，所以是 8 个检验。

### 1.2 `admission_power.py` —— 不是 `usable` 的第二定义，而是这条规则的 power 估计

文件：`skills/enginetailor-measurement-design/scripts/admission_power.py`。

- **输入**：任意含 `blocks`/`weights` 的 JSON receipt（顶层或 `timing`/`result` 下）；
  `contaminated` 块被丢弃。
- **做法**：`draw()` 随机重采样整块并随机翻转 A/B 标签（让 null 精确居中）；
  `scaled()` 把 B 臂按 `1/(1+gain)` 缩放；对每个真 gain 调用
  `rank_stats.timing_verdict(..., admitted)`（power），对 gain=0 得到假准入率。
- **`usable` 相关输出**（`admission_power.py:60-64, 82-85`）：

  ```python
  calibration_usable_rate = mean(timing_verdict(resampled, weights, calibration=True)['usable'])
  ```

  报告 `calibration_usable_rate`（目标约 0.95）和 `rows[]`（每个真 gain 的
  `admit_one_run`、`admit_with_confirmation = admit_one_run²`）。
- **它不定义 `usable`**：单次 run 的 true/false 仍由 `rank_stats` 给出；
  `admission_power` 回答的是“这条规则对健康 A/A 会不会误判 unusable”和
  “对真 gain 有多少 power”。**本轮没有改它一行。**

### 1.3 `host_check.py` —— 与 `usable` 无关

文件：`skills/enginetailor-measurement-design/scripts/host_check.py`。

- **输入**：`--python`（可选，模型环境解释器，用于读 MLX 版本）、`--output`（可选，
  写 JSON 路径）。**没有机器参数输入**。
- **输出**：CPU-only 的主机事实 JSON：`hw_model`、`machine_name`、`chip`、
  `fanless`、`macos`、`boot`、`load_average`、`gpu`（AGX class/registry ID/core
  数）、`memory`（physical/swap used/swapouts/pressure）、`thermal`、`locks`、
  `heavy_processes`、`xcode`、`mlx`、`notes`。
- 它**不判 `usable`**，也不参与 admission；它是“这台主机适不适合按当前设计测量”的
  事实清单。本轮只运行、读数，未改。

### 1.4 定义是否只在文档里？

不是。`usable` 的判定在 `rank_stats.py` 里可执行、有测试
（`scripts/test_rank_stats.py:41-43`）。**真正的缺口是 MiniCPM5 的 bench 模块**：
`enginetailor/models/minicpm/bench_longctx.py` 不在 main，也不在可达的 git 历史里；
归档里只有它当时的 RESULT。所以 **MiniCPM5 的注册 family 到底是 6-cell / 14-test
还是别的，无法从 main 复核**——本报告按“六 cell、等权、每 cell 两个方向 + workload
两个方向 = 14 检验”推断，并把这个推断标出来（§5.2）。Qwen3 的 family 可以从
`bench_context.py:472,478-479` 直接确认。

## 2. Part B — 用已有数据算 `usable`

### 2.1 数据清单：有什么、没有什么

| 数据 | 在 main 的哪里 | 能否直接喂 `admission_power.py` |
|---|---|---|
| MiniCPM5 M1 Pro 8 块的 per-block baseline/candidate/twin equal-cell TTFT sum | `runs/m1p-minicpm-calibration/RESULT.md:74-98` | **只能做 aggregate 1-cell receipt**；per-cell 行不在 |
| MiniCPM5 M1 Pro 的 `bench-longctx.json`、per-cell 行、TPOT 块、3 个 MLX-floor 块 | 无 | 否：run 在 90 分钟上限被杀，模块只在块循环结束后写 JSON |
| Qwen3 M1 Pro 的 10-block twin verdict（完整 p 值/medians/usable） | `runs/m1pro-starting-source-measure/RESULT.md:178-259` | **否**：只有 verdict 摘要，没有 raw blocks |
| Qwen3 M1 Pro 的 raw `bench-context.json` | 无 | 否：按归档规则原始证据不入库 |
| `bench_longctx.py` 源码 | 无（未合 main，分支已删） | 否 |

**结论：两个 lane 的 raw blocks 都不在 main；Qwen3 的 `usable` 已经算过并记录，
MiniCPM5 的没有。** 这不是本轮偷懒，是归档规则的直接后果（`runs/README.md`：只跟踪
`RESULT.md` / `META.md`）。本机（M4 mini）也没有这些 raw 文件；M1 Pro 上的本盘证据
不可达。

### 2.2 MiniCPM5-2B / M1 Pro：8 块数据

`runs/m1p-minicpm-calibration/RESULT.md:74-98` 的 8 个有效块（0 contaminated，
六 cell 等权，fresh KV，128 token）：

| block | baseline (ms) | candidate (ms) | twin (ms) | twin−baseline (%) | candidate−baseline (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 50872.52 | 50846.67 | 50742.59 | −0.255 | −0.051 |
| 2 | 50885.93 | 50761.92 | 50871.03 | −0.029 | −0.244 |
| 3 | 50747.86 | 50806.23 | 50886.68 | +0.274 | +0.115 |
| 4 | 50797.88 | 50760.29 | 50738.35 | −0.117 | −0.074 |
| 5 | 50785.44 | 50834.58 | 50750.36 | −0.069 | +0.097 |
| 6 | 50804.07 | 50776.09 | 50835.97 | +0.063 | −0.055 |
| 7 | 50709.42 | 50733.65 | 50846.35 | +0.270 | +0.048 |
| 8 | 50694.51 | 50839.07 | 50856.61 | +0.320 | +0.285 |

**Twin vs baseline（主 A/A 对）**：HL **+0.0695 %**（twin 慢）、median +0.0167 %、
最坏单块 **0.3198 %**、p_faster（twin 更快）**0.2734**、p_slower **0.7695**。
**Candidate vs baseline（第二 A/A 对）**：HL **+0.0204 %**、最坏单块 **0.2852 %**、
p_faster **0.4219**、p_slower **0.6289**。两个 A/A 对都没有方向信号，这与归档
§1.2 的 `|HL| ≤ 0.07 %`、最坏单块 0.32 % 一致。

> 归档表 §1.2 没有写 `p_faster` 的方向定义；它的数值与 `rank_stats` 的
> `p_faster = P(B 更快)` 正好互换（按 rank_stats 口径，twin 是 `p_faster=0.2734,
> p_slower=0.7695`，归档写的是 `0.770 / 0.273`；candidate 行同样）。**最小 p 和
> `usable` 不受影响**（取两个方向的最小值），但按列名引用会得到相反的方向，
> 记在 §5.2。

**Aggregate proxy 判定**（1 个 cell、4 个检验、阈值 `0.05/4 = 0.0125`）：
`min p = 0.2734 > 0.0125` → **`usable = true`**；candidate 对同样是 true
（min p = 0.4219）。这是“把归档的 8 块数据喂进规则”能得到的、最接近的答案，但它是
**aggregate 1-cell family**，不是模块的 6-cell family。

**为什么这个 true 不能当作“校准完成”**：

| family | 检验数 | 阈值 | n=8 最小可能 p | n=8 会不会被迫 true | n=10 最小可能 p |
|---|---:|---:|---:|---|---:|
| aggregate 1-cell（本报告 proxy） | 4 | 0.0125 | 0.003906 | 否（可失败） | 0.000977 |
| **注册 6-cell（推断）** | **14** | **0.003571** | **0.003906** | **是（必然 true）** | **0.000977** |
| Qwen3 3-cell（已确认） | 8 | 0.00625 | 0.003906 | 否（可失败） | 0.000977 |

对 6-cell family，**8 块的 exact Wilcoxon 最小 p 是 1/256 = 0.003906，已经大于
Bonferroni 阈值 0.05/14 = 0.003571；无论 8 块数据怎么偏，`usable` 都只能是 true。**
所以 8 块上的 `usable=true` 是**恒真、零信息**的。10 块的最小 p 才降到 0.000977，
判定才可能失败；**缺的第 9、10 块正是让这个 flag 有意义的条件**。这与归档自己写的
“8 blocks is below the 10 the registered twin family requires … this band is a
block-level statistic, not the module's calibration test”一致
（`runs/m1p-minicpm-calibration/RESULT.md:134-137`）。

**缺失 2 块的影响**（逐项）：
1. 让注册的 `usable` 从“恒真”变成可失败；没有这两块，无法区分“device 健康”与
   “device 单向漂移”。
2. 模块不会写 `bench-longctx.json`，所以 per-cell timed medians、TPOT 配对、MLX
   floor 比率和 `judge()` verdict 都不存在。
3. 块级噪声带（±0.32 %）的置信区间更宽；10 块能更稳地估计 CV 与最坏块。
4. admission power：用 8 块聚合 receipt 重采样，0.2 % 真 gain 的准入概率约
   **70.9 %**；把每 run 的块数模拟成 10（仍从这 8 块重采样）约 **89.2 %**——
   说明“多 2 块”对 0.2 % 效应的 power 有实质影响，但这是模拟，不是实测的第 9/10 块。
5. 3 个 MLX-floor 块（在 admission 块之后）完全没有跑，candidate/MLX 比率无法计算。

**用未改的 `admission_power.py` 跑 aggregate receipt**（`--draws 4000`）：

| 每 run 块数 | calibration_usable_rate | 假准入 (gain=0) | power @0.1 % | @0.2 % | @0.3 % | @0.5 % |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.975 | 4.53 % | 24.4 % | 70.9 % | 99.1 % | 100 % |
| 10（从 8 块模拟） | 0.979 | 4.98 % | 32.7 % | 89.2 % | 99.98 % | 100 % |

按这组数，80 % 准入概率对应约 **0.23 %**（8 块）/ **0.18 %**（模拟 10 块）。
**这是 aggregate 1-cell、MiniCPM5 TTFT sum 的 power，不是 Qwen3 TPOT、也不是 6-cell
family 的 power**；6 cell 会加入更多 per-cell guard，power 只会更低。它说明“这个
apparatus 对 0.2–0.3 % 量级的效应并不瞎”，但不能直接搬到 21 条 STOP 的 Qwen3 判据上。

### 2.3 Qwen3-0.6B / M1 Pro：10 块锚点

`runs/m1pro-starting-source-measure/RESULT.md:178-259` 记录了 10 valid blocks 的
`tpot_twin` / `ttft_twin` verdict（3/13 块掉线，`contended: true`）。按
`bench_context.py:472` 的 3 tier 权重，family = 8 个检验，阈值 `0.05/8 = 0.00625`。

此表用 bench 的 `workload_gain` / `median_gain` 符号（**正 = B/twin 更快**）；§2.2 的 MiniCPM5 表用 `twin−baseline`（**正 = twin 更慢**）。两表方向相反，比较时看绝对值。

| metric | A/A workload 增益（HL） | 最坏 cell 中位漂移 | 最小方向性 p | usable（记录/复算） |
|---|---:|---:|---:|---|
| TPOT | **+0.0209 %** | +0.383 %（1K） | **0.052734** | true / true |
| TTFT | **+0.0622 %** | +0.170 %（1K） | **0.215820** | true / true |

- 1K/4K/16K TPOT 的 cell 中位漂移：**+0.383 / −0.184 / +0.120 %**；
  TTFT：**+0.170 / −0.114 / +0.076 %**。正负交替，没有单向信号。
- `usable=true` 是**当时就计算并写进 `bench-context.json` 的**，不是本报告新判的；
  本报告只是用记录的 p 值复算 `min p > 0.00625`，结果一致。
- 另外两个 M1 Pro 10-block 锚点也记录了两个 twin usable：
  `m1pro-starting-source-r8a6df469`（TPOT workload +0.1044 %，p_faster 0.348；
  TTFT −0.0489 %，p_faster 0.784）和 `m1pro-hostsync-carry`（TPOT twin
  workload gain −0.00665 % rel，p_faster 0.539；TTFT +0.153 % rel，p_faster 0.138；
  同 run 的 suite TPOT twin 漂移 **+0.139 %**）。两者都 usable。
- **没有 raw blocks**：只有 verdict 摘要。因此 `admission_power.py` 无法对这 10 块
  重跑，Qwen3 lane 的假准入率 / power 仍然未知。**不能把 MiniCPM5 的 power 表当成
  Qwen3 的 power。**
- 10 块的 exact Wilcoxon 最小 p = `2^-10 = 0.000977 < 0.00625`，所以 Qwen3 的
  `usable` 判定有失败的可能，不是恒真；观测到的最小 p 0.0527 又远高于阈值，
  这说明这套 10 块 A/A 在“方向性对称”这一点上是健康的。

### 2.4 小结：`usable` 的结果与“每个块的关键数”

| lane | 块数 | twin A/A HL | 最坏单块/cell | 注册 `usable` | 结论 |
|---|---:|---:|---:|---|---|
| Qwen3-0.6B / M1 Pro | 10 | +0.0209 %（TPOT）/ +0.0622 %（TTFT） | +0.383 %（1K cell） | **true，已算完** | A/A 对称；power 未算 |
| MiniCPM5-2B / M1 Pro | 8/10 | +0.0695 % | +0.3198 %（单块） | **从未计算；aggregate proxy true；6-cell 下恒真** | 校准不完整 |

“每个块的关键数”对 MiniCPM5 是 §2.2 的 8 行；对 Qwen3 归档只有 per-cell 中位数和
p 值，**没有 per-block twin 漂移**，所以只能给到 cell 级——这也是 §5 的归档缺口之一。

**若一定要给一个“A/A 分辨率 X%”**：MiniCPM5 的 aggregate TTFT sum 在 8 块上
80 % 准入概率约 **0.23 %**、模拟 10 块约 **0.18 %**（§2.2 的 power 表）；Qwen3 的
TPOT 只能给观测到的 A/A 漂移 **0.0209 %**（workload HL）和最坏 cell 中位 **0.383 %**，
它的 power / 分辨率**没有算过**，不能从这两个数反推。

## 3. Part C — `host_check`

### 3.1 需要什么输入，输出什么

`host_check.py` 是 CPU-only 的主机事实采集器：

- **输入**：`--python`（可选，模型环境解释器，用来读 MLX 版本）、`--output`（可选，
  JSON 落盘路径）。**没有“指定 chip / 内存 / GPU 型号”的参数。**
- **输出**：§1.3 列的 JSON。它读 `sysctl`、`ioreg`、`vm_stat`、`memory_pressure`、
  `notifyutil`、`system_profiler`、`lsof`、`ps`、`xcrun xctrace`，并检查两个共享
  Metal 锁是否被持有。
- 它的用途是“每台新主机、每次 reboot 后先跑一次，把 JSON 和 task 放在一起”
  （`SKILL.md:151-152, 163`；`references/metal.md:87-94`）。

### 3.2 能不能用 M1 Pro 的已知参数跑？

**不能。** 脚本没有参数化主机事实的入口；它测的是“当前这台机器”。用已知参数手写一份
JSON 不是运行 `host_check.py`，也不能当证据。M1 Pro 的已知事实只够填一部分字段：

| 字段 | M1 Pro 已知值 | 出处 |
|---|---|---|
| chip / machine | Apple M1 Pro；MacBookPro18,3 | `references/metal.md:93`；`runs/m1p-minicpm-calibration/RESULT.md:38` |
| CPU / GPU | 8 logical cores；14-core G13X | 同上 |
| memory | 16 GB | 同上 |
| macOS | 26.x / Darwin 27.0.0 | `runs/m1p-minicpm-calibration/RESULT.md:39` |
| MLX | 0.31.2（mlx-lm 0.31.3） | 同上 |
| 运行前 host 状态 | swap used 1106 MB，swapouts 457807，load 8.84 | `runs/m1p-minicpm-calibration/RESULT.md:42-45` |
| **缺** | boot time、GPU registry ID、thermal pressure、锁持有者、heavy processes、xctrace 版本、完整 JSON | 需要一次 M1 Pro 本机运行 |

**缺的具体动作**：在 M1 Pro 上跑一次
`python3 skills/enginetailor-measurement-design/scripts/host_check.py --python <M1 Pro
模型 venv 的 python> --output host-check-m1pro.json`，把 JSON 与 task 一起归档；每次
reboot 后重跑（技能要求“refuse candidates until a calibration from the current boot
is usable”）。

### 3.3 本机 M4 mini 的对照（已跑）

命令（未改脚本）：

```bash
python3 skills/enginetailor-measurement-design/scripts/host_check.py \
  --output experiments/round110-m1pro-usable-audit-20261117/host-check-m4-mini.json
```

关键读数：

| 项 | 值 |
|---|---|
| hostname / model | `haiyan-Mac-mini.local` / Mac16,10，Mac mini |
| chip | **Apple M4** |
| memory | 16 GiB；swap used 538.19 MiB；swapouts 464,578 |
| GPU | `AGXAcceleratorG16G`，10 cores，1 个 registry ID `4294968338` |
| macOS | 27.0.1 |
| thermal | **0（nominal）** |
| locks | 两个锁文件存在，**0 个持有者** |
| load | 2.51 / 2.89 / 3.31 |
| xctrace | **null**（这台审计机没装/找不到 xctrace） |
| MLX | **null**（本轮用的解释器没有 MLX；仓库锁 `environments/requirements-mac.lock` 钉的是 0.31.2，但这不是本机实测） |

**这只说明 M4 mini 当前适合做 CPU 审计/对照，不构成任何 M1 Pro 的测量结论。**
`mlx: null` 和 `xctrace: null` 是这台控制机的限制，不是 M1 Pro 的事实。

## 4. Part D — 二选一结论

### 4.1 选第二项：「无法判定，缺 Y」

**不能选第一项“usable=True，所以 21 次 STOP 的判据可用”**，理由有三层：

1. **MiniCPM5 的注册 `usable` 从未计算。** 8/10 块，`bench-longctx.json` 不存在；
   aggregate proxy 的 true 在 6-cell family 下是恒真（§2.2），不是证据。
2. **两个 lane 都没有 admission power / 假准入率。** Qwen3 的 raw blocks 不在 main，
   `admission_power.py` 无法重跑；MiniCPM5 的 power 只能用 aggregate proxy 估计，
   且 6-cell family 的 power 未测。**`usable` 本身不是 power。**
3. **没有 M1 Pro 的 `host_check.py`。** 技能要求 host facts 与 task 一起保存；
   当前只有零散字段。

同时要精确限定“重估”的范围：**不是 21 条全部打问号。** #499/106-C 已给出分类：
与 A/A 校准有关的只有 **5 条**——

- 3 条 1K TTFT guard（`m1pro-requalify-seams`、`m1pro-seams-only`、
  `m1pro-seams-blocksoff`）：判决已被**独立的主机伪影证据 + v2 重测**推翻，不是被
  A/A 校准救回来的；
- 2 条 0.1–0.2 % 的 no-gain（`m1pro-hostsync-cleanup`、`m1pro-hostsync-carry`）：
  效应量本来就在 0.3 % 噪声带内，缺 power 只能量化“假阴性率”，不改变“没有正
  admitted gain 就不该合并”的 owner rule。

其余 16 条靠方向、正确性、工具阻塞或真实 tier 取舍成立，不因缺 A/A 校准而动摇。
所以正确的表述是：**“M1 Pro 的完整注册校准（10 块 + twin usable + admission power
+ host_check）从未完成；21 条 STOP 里有 5 条与 A/A 有关，需要重估的是这 5 条的
置信度，而不是全部 21 条。”**

### 4.2 补齐需要什么（按优先级；本轮不执行）

1. **MiniCPM5 补到 10 块**：要么把 twin 改成有界块子集（4 visits/block 而不是 6，
   ~71 min 可到 10 块 + MLX floor），要么给 >120 min 的前台窗口；必须让模块写出
   `bench-longctx.json`（per-cell、TPOT、MLX floor、`judge()` verdict、`usable`）。
2. **把 raw A/A blocks 留在可复算的主机上，并让 receipt / power 输出可追溯**：
   两个 lane 都需要一份 `AA_RECEIPT.json` 才能重跑 `admission_power.py`。按
   `docs/ARCHIVE.md`，原始 blocks 本身不入 Git；因此至少把 receipt 的路径、
   SHA-256 和 `admission_power.py` 的输出 JSON 摘要写进 RESULT/task，并保留
   产出主机上的原始文件。
3. **跑 `admission_power.py`**：Qwen3 M1 Pro 用 10 块 raw blocks；MiniCPM5 用 10 块。
   报告 `calibration_usable_rate`、假准入率、目标效应上的 `admit_one_run`。
4. **M1 Pro 跑 `host_check.py`** 并把 JSON 与 task 一起保存；每次 reboot 后重跑。
5. **只重估 5 条 A/A 相关 STOP**：3 条 TTFT 已有反证，2 条 no-gain 用小效应 +
   power 重新表述；**不要重跑 21 条**（#499 §4.4 已说明重跑不产生新的准入证据）。

## 5. 归档缺口、推断与限制

### 5.1 明说：不能从本轮得到的东西

- **没有任何新的 timing 数**；本轮所有数字都来自已归档的 RESULT / verdict 摘要，
  或由这些数字重算的统计量。
- **没有 Qwen3 的 admission power**；没有 MiniCPM5 的模块 `usable`；没有 M1 Pro 的
  `host_check` JSON。
- **不能把 M4 mini 的 host_check 当成 M1 Pro 的结果**；也不能把 MiniCPM5 的
  aggregate power 当成 Qwen3 或 6-cell family 的 power。
- **没有重跑任何候选、没有取 Metal 锁、没有改判据/bench/gate/oracle/源。**

### 5.2 归档质量问题（发现，不是障碍）

1. **MiniCPM5 的 `bench_longctx.py` 不在 main，也不在可达历史里**；本报告对 6-cell /
   14-test family 的判断是**推断**（依据：归档反复说“six-cell”“equal weights”
   “registered twin family”，且通用 `timing_verdict` 对每个 scored cell 加两个方向）。
   若模块实际只对 aggregate 做校准，8 块 proxy 的 true 就是可失败的；但模块源码
   缺失使这一点无法复核。
2. **`runs/m1p-minicpm-calibration/RESULT.md` 没有给 `p_faster`/`p_slower` 的
   方向定义，且数值与 `rank_stats` 的 `p_faster=P(B 更快)` 正好互换**（twin 行
   0.770/0.273 vs 复算 0.2734/0.7695；candidate 行同样）。最小 p 与 `usable` 不变，
   但读者若按 rank_stats 的列名引用会得到相反的方向。
3. **raw blocks 不在 main**（两个 lane），所以 §2.2 的 power 是 aggregate receipt 的
   估计，§2.3 的 Qwen3 power 根本无法算。
4. **Qwen3 的 `usable` 是已记录值**，不是本轮从 raw blocks 重算；本轮只复算了
   `min p > 0.00625`，一致。
5. **M4 控制机的 `host_check` 没有 MLX/xctrace 字段**（解释器无 MLX；xctrace 不可用）；
   这限制了控制机作为“完整 host_check 示例”的价值，但不影响 M1 Pro 缺 JSON 的结论。

### 5.3 与 #499 的关系

本轮不推翻 #499 的任何分类；它把 #499 §5.4 的“raw A/A blocks 缺失、不能在 main
重算 power”从一个备注变成了可复现的量化结论：**Qwen3 的 `usable=true` 是真的，
MiniCPM5 的 `usable` 是没算完的，21 条 STOP 的置信度缺口是 power 与 host_check，
不是 `usable` 本身。**

## 6. 复现与验证

```bash
# 1) 统计与 receipt/power 输出（纯 stdlib；import 未改的 skill 脚本；无 MLX、无锁）
python3 experiments/round110-m1pro-usable-audit-20261117/usable_audit.py

# 2) 本机 host_check 对照（CPU-only；写 JSON）
python3 skills/enginetailor-measurement-design/scripts/host_check.py \
  --output experiments/round110-m1pro-usable-audit-20261117/host-check-m4-mini.json
```

产物：

- `usable-audit.json`：定义、MiniCPM5 两对 A/A、8/10 块 power、Qwen3 复算、family
  算术。
- `receipts/minicpm5_m1pro_twin_8blocks.json`、
  `receipts/minicpm5_m1pro_candidate_8blocks.json`：aggregate 1-cell receipt，含来源
  行号与“per-cell 行不在归档”的说明。
- `admission-power-twin-8blocks.json`、
  `admission-power-twin-10blocks-simulated.json`：**未改**的 `admission_power.py`
  的原样输出。
- `host-check-m4-mini.json`：本机 M4 mini 的完整 host_check 输出。

这些 JSON 是**本机证据，不入 Git**（`docs/ARCHIVE.md`：记录留在产出的主机）。本次
快照的 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `usable-audit.json` | `2a781578b9dc8cad3067e51dd20ab01e73b883b732cfd063b2665a0c4a27eb46` |
| `admission-power-twin-8blocks.json` | `efb26a9a8cc73810b58b3c74de03b9f7a44895aa50fbf7244b59d7cef1b64339` |
| `admission-power-twin-10blocks-simulated.json` | `0eff1e30eafc9b714be2949cec681c5b0415c9698782a7c52c8ab7408a24cfc2` |
| `host-check-m4-mini.json` | `7613bbd312554c2f533b4ded316810d9087605c422f38b1bb9761e0f8f3a856b` |
| `receipts/minicpm5_m1pro_twin_8blocks.json` | `5fa27560e52733b61418de78815133e474fa624debfa376f937ef5b1b8d8daaf` |
| `receipts/minicpm5_m1pro_candidate_8blocks.json` | `0e0e4d265dd6a289dbb4475fae3c36b1a714a96d3b8578fcf7d39acaf83bfc9e` |

自检：

- MiniCPM5 的 HL/最坏块/p 与 `runs/m1p-minicpm-calibration/RESULT.md:93-105` 一致
  （+0.07 % / 0.32 % / 最小 p 0.273；candidate +0.02 % / 0.285 %）。
- Qwen3 的 `usable=true` 与 `runs/m1pro-starting-source-measure/RESULT.md:178-259`
  的 `tpot_twin.usable` / `ttft_twin.usable` 一致。
- `rank_stats.py`、`admission_power.py`、`host_check.py` 的 git diff 为 0（本轮只
  import / 调用，未编辑）。
- `device_runs: 0`；无 gate/bench；无 Metal 锁；无源改动。

TASK-DONE round110-m1pro-usable-audit-20261117
